"""Resolve runtime paths after moving the project, without rewriting protocols."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PREVIOUS_PROJECT_ROOT = Path(
    "/Data_PHD_Backup/phd20_maizhen_ning/lyh/solar_kd_clean"
)
_EXPORT_PROJECT_ROOT = Path("/data/phd20_maizhen_ning/lyh/solar_kd_clean")

# Use explicit field names: protocol descriptions, timestamps, hashes and URLs
# may contain path-like text but are not filesystem inputs.
_PATH_FIELDS = frozenset({
    "path",
    "dataset",
    "dataset_path",
    "local_mirror",
    "pretrained_path",
    "teacher_checkpoint",
    "student_checkpoint",
    "teacher_architecture_checkpoint",
    "student_initial_checkpoint",
    "reference_teacher_checkpoint",
    "best_checkpoint",
    "last_checkpoint",
    "checkpoint",
    "teacher_cache_path",
    "target_file",
    "source_protocol",
    "kd_source_protocol",
    "teacher_source_protocol",
    "teacher_reference_protocol",
    "student_reference_protocol",
    "source_ablation_protocol",
    "timestamp_source",
    "label_source_csv",
    "actual_dataset_at_prepare",
    "run_directory",
    "output_dir",
    "output_root",
})


def resolve_project_path(value: str | Path) -> Path:
    """Map old project paths to this checkout and anchor relative paths here.

    Absolute paths outside the old project root remain external dependencies.
    Resolution does not require a path to exist or create any files.
    """
    path = Path(value).expanduser()
    for previous_root in (_PREVIOUS_PROJECT_ROOT, _EXPORT_PROJECT_ROOT):
        if path.is_relative_to(previous_root):
            return (PROJECT_ROOT / path.relative_to(previous_root)).resolve()
    if not path.is_absolute():
        return (PROJECT_ROOT / path).resolve()
    return path


def normalize_config_paths(config: dict[str, Any]) -> dict[str, Any]:
    """Return a detached config with known filesystem fields made absolute.

    Nested initialization references use the same ``path`` field as other file
    references. Empty and optional paths are retained, and the source config
    (including any frozen protocol loaded from disk) is never modified.
    """
    def copy_value(value: Any, field: str | None = None) -> Any:
        if field in _PATH_FIELDS and isinstance(value, (str, Path)):
            return str(resolve_project_path(value)) if value else value
        if isinstance(value, dict):
            return {key: copy_value(item, key) for key, item in value.items()}
        if isinstance(value, list):
            return [copy_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(copy_value(item) for item in value)
        return deepcopy(value)

    return copy_value(config)
