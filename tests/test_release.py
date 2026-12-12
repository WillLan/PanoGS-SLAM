"""Release wiring checks using only the repository and tiny synthetic files."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts import download_weights as weights
from scripts.compare_runs import compare
from system.pano_droid_gs_slam import load_config

ROOT = Path(__file__).resolve().parents[1]


def strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, str):
        yield value


@pytest.mark.parametrize("name", ["slam", "rar", "holo360d", "erp"])
def test_release_presets(name):
    cfg = load_config(ROOT / "configs" / f"{name}.yaml")
    assert cfg["Frontend"]["mode"] == "spherical_selfi_window"
    assert cfg["Runtime"]["async_photometric"]
    assert cfg["VoxelAnchorRefiner"]["iterations"] == 6
    runtime = cfg["SphericalSelfiRuntime"]
    assert runtime["local_ba"]["solver"] == "track_ba_v2"
    assert runtime["local_ba"]["matching"]["type"] == "superpoint_sphereglue"
    assert runtime["keyframes"]["mode"] == "parallax"
    backend = cfg["SphericalSelfiGlobalBackend"]
    assert backend["amb3r_backend"]["enabled"]
    assert backend["loop_closure"]["retrieval"]["method"] == "bow"
    assert cfg["Results"]["heldout_eval"]["enabled"] is (name != "erp")
    assert {Path(f).name for f in strings(cfg) if f.startswith("weights/")} == set(weights.ASSETS)
    for key, file in (("adapter_checkpoint", "adapter.pt"), ("stage2_checkpoint", "head.pt"),
                      ("VoxelAnchorRefiner", "refiner.pt")):
        assert cfg[key]["sha256"] == weights.ASSETS[file]["sha256"]


def test_reject_modified_file_with_same_size(tmp_path, monkeypatch):
    file = tmp_path / "example.pt"
    file.write_bytes(b"abc")
    meta = {"size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
    monkeypatch.setattr(weights, "ASSETS", {file.name: meta})
    weights.verify(tmp_path)
    file.write_bytes(b"xyz")
    with pytest.raises(ValueError, match="example.pt"):
        weights.verify(tmp_path)


def test_comparison_detects_keyframe_change_and_incompatible_pose_order(tmp_path):
    for path in [tmp_path / "a", tmp_path / "b"]:
        (path / "final_all_frames").mkdir(parents=True)
        decision = dict(frame_id=0, is_keyframe=path.name == "a", reason="test")
        (path / "keyframe_gate.json").write_text(json.dumps({"decisions": [decision]}))
        (path / "local_ba_windows.json").write_text("[]")
        (path / "loop_closure_windows.json").write_text("[]")
        pose_file = path / "final_all_frames/trajectory.json"
        pose = dict(frame_ids=[0], pose_convention="c2w", predicted_c2w=[[[1.0]]])
        pose_file.write_text(json.dumps(pose))
        summary = dict(frames=1, anchors=0, final_all_frames_ate_rmse=0,
                       final_all_frames_mean_psnr=1, final_all_frames_mean_ssim=1,
                       final_all_frames_mean_lpips=0,
                       amb3r_backend=dict(submap_nodes=1, submap_edges={}, optimizations=0))
        (path / "summary.json").write_text(json.dumps(summary))
    result = compare(tmp_path / "a", tmp_path / "b")
    assert result["keyframe_gate"]["different_rows"]["is_keyframe"] == 1
    assert result["max_abs_c2w_difference"] == 0
    pose_file.write_text(json.dumps({**pose, "frame_ids": [2]}))
    with pytest.raises(ValueError, match="incompatible"):
        compare(tmp_path / "a", tmp_path / "b")
