"""Single, explicit output layout for every training and evaluation stage."""

from __future__ import annotations

import copy
import errno
import fcntl
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


STAGE_DIRECTORIES = {
    "teacher": "teacher",
    "student-supervised": "student_supervised",
    "distill": "distill",
}


@contextmanager
def _manifest_lock(path: Path):
    """Use an atomic directory lock when the mount does not support flock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except OSError as error:
            if error.errno != errno.ENOLCK:
                raise
            directory = path.with_name(path.name + ".dirlock")
            deadline = time.monotonic() + 30.0
            while True:
                try:
                    directory.mkdir()
                    break
                except FileExistsError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out waiting for {directory}")
                    time.sleep(0.1)
            try:
                yield
            finally:
                directory.rmdir()
        else:
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def default_run_id() -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    job_id = os.environ.get("SLURM_JOB_ID")
    return f"{timestamp}-job{job_id}" if job_id else timestamp


def _atomic_yaml_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)
        temporary = Path(handle.name)
    temporary.replace(path)


@dataclass(frozen=True)
class RunLayout:
    output_root: Path
    experiment: str
    run_id: str

    @property
    def run_dir(self) -> Path:
        return self.output_root / self.experiment / self.run_id

    @property
    def logs_dir(self) -> Path:
        return self.run_dir / "logs"

    @property
    def manifest_path(self) -> Path:
        return self.run_dir / "manifest.yaml"

    @property
    def resolved_config_path(self) -> Path:
        return self.run_dir / "resolved_config.yaml"

    def stage_dir(self, stage: str) -> Path:
        try:
            directory = STAGE_DIRECTORIES[stage]
        except KeyError as error:
            raise ValueError(f"unsupported stage: {stage}") from error
        return self.run_dir / directory

    def checkpoint_path(self, stage: str) -> Path:
        return self.stage_dir(stage) / "checkpoints" / "best.pt"

    def last_checkpoint_path(self, stage: str) -> Path:
        return self.stage_dir(stage) / "checkpoints" / "last.pt"

    def create(self, stage: str) -> None:
        stage_dir = self.stage_dir(stage)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (stage_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (stage_dir / "predictions").mkdir(parents=True, exist_ok=True)

    def initialize_metadata(
        self,
        config: dict[str, Any],
        stage: str,
        command: list[str],
    ) -> None:
        self.create(stage)
        lock_path = self.run_dir / ".manifest.lock"
        with _manifest_lock(lock_path):
            clean_config = copy.deepcopy(config)
            if self.resolved_config_path.exists():
                with self.resolved_config_path.open("r", encoding="utf-8") as handle:
                    existing = yaml.safe_load(handle)
                if existing != clean_config:
                    raise RuntimeError(
                        "run_id already exists with a different resolved configuration: "
                        f"{self.run_dir}"
                    )
            else:
                _atomic_yaml_write(self.resolved_config_path, clean_config)

            if self.manifest_path.exists():
                with self.manifest_path.open("r", encoding="utf-8") as handle:
                    manifest = yaml.safe_load(handle) or {}
            else:
                manifest = {
                    "artifact_version": "SOLAR_KD_CLEAN_V3_TEACHER",
                    "experiment": self.experiment,
                    "run_id": self.run_id,
                    "run_dir": str(self.run_dir),
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "stages": {},
                }
            manifest.setdefault("stages", {})[stage] = {
                "status": "initialized",
                "directory": str(self.stage_dir(stage)),
                "command": command,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }
            _atomic_yaml_write(self.manifest_path, manifest)

    def update_stage(self, stage: str, status: str, **extra: Any) -> None:
        lock_path = self.run_dir / ".manifest.lock"
        with _manifest_lock(lock_path):
            with self.manifest_path.open("r", encoding="utf-8") as handle:
                manifest = yaml.safe_load(handle) or {}
            stage_manifest = manifest.setdefault("stages", {}).setdefault(stage, {})
            stage_manifest.update(extra)
            stage_manifest["status"] = status
            stage_manifest["updated_at"] = datetime.now().isoformat(timespec="seconds")
            _atomic_yaml_write(self.manifest_path, manifest)


def build_layout(config: dict[str, Any], run_id: str | None = None) -> RunLayout:
    return RunLayout(
        output_root=Path(config["output"]["root"]),
        experiment=config["experiment"],
        run_id=run_id or default_run_id(),
    )
