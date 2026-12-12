from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from frontend.pano_droid.dataset import (
    HOLO360D_CAM_FROM_PROJECT,
    discover_holo360d_images,
    load_holo360d_c2w,
)
from frontend.pano_droid.spherical_ba import se3_exp
from geometry.spherical_erp import erp_pixel_to_unit_ray
from system.pano_droid_gs_slam import iter_sequence_frames


def _upstream_holo360d_direction(u: np.ndarray, v: np.ndarray, height: int, width: int) -> np.ndarray:
    """Verbatim pixel map of upstream ``PanoramaToPerspective.depth_to_pointcloud``."""

    u_raw = (1.5 * width - u) % width
    theta = u_raw * (2 * np.pi) / width - np.pi
    phi = np.pi / 2 - v * np.pi / height
    return np.stack([np.cos(phi) * np.cos(theta), np.cos(phi) * np.sin(theta), np.sin(phi)], axis=-1)


def test_holo360d_axis_map_matches_upstream_erp_rays() -> None:
    height, width = 16, 32
    generator = np.random.default_rng(0)
    pixel = np.stack(
        [generator.uniform(0.0, width, 64), generator.uniform(0.0, height, 64)], axis=-1
    )
    project_ray = erp_pixel_to_unit_ray(torch.from_numpy(pixel), height, width).double().numpy()
    dataset_ray = _upstream_holo360d_direction(pixel[:, 0], pixel[:, 1], height, width)
    np.testing.assert_allclose(project_ray @ HOLO360D_CAM_FROM_PROJECT.T, dataset_ray, atol=1.0e-6)


def _write_scene(root: Path, poses_project: dict[str, np.ndarray]) -> Path:
    scene = root / "test" / "Indoor_000"
    (scene / "rgb").mkdir(parents=True)
    (scene / "poses").mkdir()
    lines = ["image x y z r0 r1 r2 r3 r4 r5 r6 r7 r8"]
    for name, c2w in poses_project.items():
        Image.new("RGB", (16, 8), color=(10, 20, 30)).save(scene / "rgb" / name)
        rotation_dataset_c2w = c2w[:3, :3] @ HOLO360D_CAM_FROM_PROJECT.T
        rotation_w2c = rotation_dataset_c2w.T
        values = [*c2w[:3, 3].tolist(), *rotation_w2c.reshape(-1).tolist()]
        lines.append(" ".join([name, *(f"{value:.9f}" for value in values)]))
    (scene / "poses" / "pose.txt").write_text("\n".join(lines) + "\n")
    return scene


def _project_poses() -> dict[str, np.ndarray]:
    names = ["100.0.jpg", "9.25.jpg", "10.5.jpg"]
    poses = {}
    for index, name in enumerate(names):
        xi = torch.tensor([0.3 * index, -0.1, 0.2, 0.05 * index, 0.4, -0.2 * index], dtype=torch.float64)
        poses[name] = se3_exp(xi).numpy()
    return poses


def test_holo360d_pose_round_trip_and_time_order(tmp_path: Path) -> None:
    poses = _project_poses()
    scene = _write_scene(tmp_path, poses)
    files = discover_holo360d_images(str(tmp_path), scene="Indoor_000", split="test")
    assert [Path(path).name for path in files] == ["9.25.jpg", "10.5.jpg", "100.0.jpg"]
    loaded = load_holo360d_c2w(str(tmp_path), scene="Indoor_000", split="test")
    for name, c2w in poses.items():
        np.testing.assert_allclose(loaded[name], c2w, atol=1.0e-5)
        np.testing.assert_allclose(loaded[str((scene / "rgb" / name).resolve())], c2w, atol=1.0e-5)


def test_holo360d_sequence_frames_carry_ground_truth(tmp_path: Path) -> None:
    poses = _project_poses()
    _write_scene(tmp_path, poses)
    config = {
        "Dataset": {
            "type": "holo360d",
            "dataset_path": str(tmp_path),
            "scene": "Indoor_000",
            "split": "test",
            "erp_resize_height": 4,
            "erp_resize_width": 8,
        }
    }
    frames = list(iter_sequence_frames(config))
    assert [Path(frame.meta["path"]).name for frame in frames] == ["9.25.jpg", "10.5.jpg", "100.0.jpg"]
    for frame in frames:
        assert frame.meta["gt_pose_source"] == "holo360d_lidar_slam"
        expected = torch.from_numpy(poses[Path(frame.meta["path"]).name]).float()
        torch.testing.assert_close(frame.meta["gt_c2w"], expected, atol=1.0e-5, rtol=0.0)
    assert not math.isnan(float(frames[0].image.sum()))
