from copy import deepcopy
from pathlib import Path

import pytest

from solar_kd.paths import PROJECT_ROOT, normalize_config_paths, resolve_project_path


OLD_ROOT = Path("/Data_PHD_Backup/phd20_maizhen_ning/lyh/solar_kd_clean")


def test_export_workspace_and_nested_kd_protocol_are_relocated():
    old = "/data/phd20_maizhen_ning/lyh/solar_kd_clean/paper_experiments/source/protocol.json"
    expected = PROJECT_ROOT / "paper_experiments/source/protocol.json"
    assert resolve_project_path(old) == expected
    assert normalize_config_paths({"kd_source_protocol": old})["kd_source_protocol"] == str(expected)


def test_old_project_paths_use_current_checkout_even_if_old_files_still_exist():
    assert resolve_project_path(OLD_ROOT) == PROJECT_ROOT
    assert resolve_project_path(OLD_ROOT / "weights/pretrained/dino.pth") == (
        PROJECT_ROOT / "weights/pretrained/dino.pth"
    )


@pytest.mark.parametrize("value", [
    "/Data_PHD_Backup/phd20_maizhen_ning/lyh/256_s3_f10T_5T_new_multi_6s.hdf5",
    "/Data_PHD_Backup/phd20_maizhen_ning/lyh/14_16_5T_ghi.csv",
    "/Data_PHD_Backup/phd20_maizhen_ning/lyh/solar_kd_clean_backup/best.pt",
    "/home/phd20_maizhen_ning/.cache/torch/hub/checkpoints/mobilenet.pth",
    "/tmp/solar_kd_clean_data/data.hdf5",
])
def test_external_dependencies_and_similar_prefixes_are_preserved(value):
    assert resolve_project_path(value) == Path(value)


def test_relative_paths_do_not_depend_on_working_directory(monkeypatch):
    monkeypatch.chdir(PROJECT_ROOT / "tests")
    assert resolve_project_path("weights/pretrained/dino.pth") == (
        PROJECT_ROOT / "weights/pretrained/dino.pth"
    )


def test_nested_config_paths_are_normalized_without_changing_source_or_metadata():
    old_weight = str(OLD_ROOT / "weights/pretrained/dino.pth")
    config = {
        "teacher_checkpoint": str(OLD_ROOT / "paper_experiments/teacher/best.pt"),
        "student_checkpoint": "/home/user/.cache/mobilenet.pth",
        "teacher_cache_path": "paper_experiments/cache/teacher.pt",
        "target_file": "paper_experiments/data/targets.npz",
        "source_protocol": "paper_experiments/source/protocol.json",
        "dataset": "/external/data.hdf5",
        "local_mirror": "/tmp/data.hdf5",
        "timestamp_source": "/external/timestamps.json",
        "label_source_csv": "/external/ghi.csv",
        "teacher_model": {"pretrained_path": old_weight},
        "initialization_reference": {
            "teacher": {"path": old_weight, "sha256": "unchanged"},
            "student": {
                "path": "/external/mobilenet.pth",
                "url": "https://download.pytorch.org/models/mobilenet.pth",
            },
        },
        "description": f"Read the original checkpoint at {old_weight}",
        "splits": {"train": {"indices": [2, 0], "timestamps": ["2016-01-01 12:00:00"]}},
        "references": [{"path": "weights/example.pth", "name": "weights/example.pth"}],
        "optional": {"pretrained_path": None, "teacher_checkpoint": ""},
    }
    original = deepcopy(config)
    normalized = normalize_config_paths(config)

    for field in ("teacher_checkpoint", "teacher_cache_path", "target_file", "source_protocol"):
        assert normalized[field] == str(resolve_project_path(config[field]))
    for field in ("dataset", "local_mirror", "timestamp_source", "label_source_csv", "student_checkpoint"):
        assert normalized[field] == config[field]
    assert normalized["teacher_model"]["pretrained_path"] == str(PROJECT_ROOT / "weights/pretrained/dino.pth")
    assert normalized["initialization_reference"]["teacher"]["path"] == str(PROJECT_ROOT / "weights/pretrained/dino.pth")
    assert normalized["initialization_reference"]["student"] == config["initialization_reference"]["student"]
    assert normalized["description"] == config["description"]
    assert normalized["splits"] == config["splits"]
    assert normalized["references"][0] == {
        "path": str(PROJECT_ROOT / "weights/example.pth"), "name": "weights/example.pth"
    }
    assert normalized["optional"] == config["optional"]
    assert config == original
    normalized["splits"]["train"]["indices"].append(99)
    assert config == original
