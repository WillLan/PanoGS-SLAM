"""ERP sequence datasets for PanoDROID training."""

from __future__ import annotations

import glob
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .spherical_ba import se3_exp


def load_erp_image(path: str, resize: Optional[tuple[int, int]] = None) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    if resize is not None:
        image = image.resize((int(resize[1]), int(resize[0])), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def discover_erp_images(root: str, sequence: Optional[str] = None) -> list[str]:
    root_path = Path(root)
    candidates = []
    if sequence:
        candidates.append(root_path / "Sequences" / sequence)
        candidates.append(root_path / sequence)
    candidates.extend([root_path / "pano_images", root_path / "images", root_path / "rgb", root_path])
    exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
    for folder in candidates:
        if not folder.is_dir():
            continue
        files: list[str] = []
        for ext in exts:
            files.extend(glob.glob(str(folder / ext)))
        files = sorted(dict.fromkeys(files))
        if files:
            return files
    raise FileNotFoundError(f"No ERP images found under {root}")


def _numeric_frame_key(path: str | Path) -> tuple[int, str]:
    name = Path(path).name
    match = re.search(r"(\d+)", name)
    if match is None:
        return (0, name)
    return (int(match.group(1)), name)


def discover_ob3d_images(root: str, *, scene: str | None = None, split: str = "Egocentric") -> list[str]:
    """Discover PFGS360 OB3D ERP frames under ``scene/split/images``."""

    root_path = Path(root)
    candidates: list[Path] = []
    if scene:
        candidates.append(root_path / str(scene) / str(split) / "images")
        candidates.append(root_path / str(scene) / "images")
    candidates.append(root_path / str(split) / "images")
    candidates.append(root_path / "images")
    exts = ("*_rgb.png", "*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG")
    for folder in candidates:
        if not folder.is_dir():
            continue
        files: list[str] = []
        for ext in exts:
            files.extend(glob.glob(str(folder / ext)))
        files = sorted(dict.fromkeys(files), key=_numeric_frame_key)
        if files:
            return files
    raise FileNotFoundError(f"No OB3D ERP images found under {root} scene={scene!r} split={split!r}")


def discover_rar_pano_images(root: str, *, sequence: str) -> list[str]:
    """Discover the contiguous numeric frames of one RAR_pano sequence."""

    image_dir = Path(root) / str(sequence) / "images"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"RAR_pano image directory does not exist: {image_dir}")
    numeric_name = re.compile(r"^(?P<frame>\d+)\.(?:png|jpe?g)$", re.IGNORECASE)
    indexed: list[tuple[int, Path]] = []
    for path in image_dir.iterdir():
        if not path.is_file():
            continue
        match = numeric_name.fullmatch(path.name)
        if match is not None:
            indexed.append((int(match.group("frame")), path))
    if not indexed:
        raise FileNotFoundError(
            f"No numeric RAR_pano frames found under {image_dir}"
        )
    indexed.sort(key=lambda item: (item[0], item[1].name))
    frame_numbers = [item[0] for item in indexed]
    if len(frame_numbers) != len(set(frame_numbers)):
        raise ValueError(f"RAR_pano contains duplicate numeric frame ids: {image_dir}")
    expected = list(range(1, len(frame_numbers) + 1))
    if frame_numbers != expected:
        raise ValueError(f"RAR_pano frames are not contiguous: {image_dir}")
    return [str(path) for _, path in indexed]


def _opensfm_angle_axis_to_rotation(rotation: object) -> np.ndarray:
    vector = np.asarray(rotation, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("OpenSfM shot rotation must be a finite angle-axis vector")
    angle = float(np.linalg.norm(vector))
    if angle < 1.0e-12:
        return np.eye(3, dtype=np.float64)
    axis = vector / angle
    x, y, z = axis
    skew_axis = np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(angle) * skew_axis
        + (1.0 - math.cos(angle)) * (skew_axis @ skew_axis)
    )


def load_rar_pano_reconstruction_c2w(
    root: str,
    *,
    sequence: str,
) -> dict[str, np.ndarray]:
    """Load OpenSfM reconstruction poses as pseudo-GT camera-to-world poses.

    OpenSfM stores an angle-axis rotation and translation that map world points
    into a camera.  These reference poses are inverted here and are intended
    only for trajectory evaluation, never as input to the SLAM algorithm.
    """

    sequence_dir = Path(root) / str(sequence)
    reconstruction_path = sequence_dir / "reconstruction.json"
    if not reconstruction_path.is_file():
        raise FileNotFoundError(
            f"RAR_pano reconstruction does not exist: {reconstruction_path}"
        )
    with reconstruction_path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, list) or len(payload) != 1:
        raise ValueError(
            "RAR_pano reconstruction.json must contain exactly one reconstruction"
        )
    reconstruction = payload[0]
    if not isinstance(reconstruction, dict):
        raise ValueError("RAR_pano reconstruction entry must be a mapping")
    shots = reconstruction.get("shots")
    if not isinstance(shots, dict) or not shots:
        raise ValueError("RAR_pano reconstruction has no OpenSfM shots")

    image_dir = sequence_dir / "images"
    poses: dict[str, np.ndarray] = {}
    for name, shot in shots.items():
        if not isinstance(shot, dict):
            raise ValueError(f"Invalid OpenSfM shot payload for {name!r}")
        rotation_w2c = _opensfm_angle_axis_to_rotation(shot.get("rotation"))
        translation_w2c = np.asarray(shot.get("translation"), dtype=np.float64)
        if translation_w2c.shape != (3,) or not np.isfinite(
            translation_w2c
        ).all():
            raise ValueError(
                f"OpenSfM shot translation must be finite for {name!r}"
            )
        rotation_c2w = rotation_w2c.T
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = rotation_c2w.astype(np.float32)
        c2w[:3, 3] = (
            -rotation_c2w @ translation_w2c
        ).astype(np.float32)
        if not np.isfinite(c2w).all() or not np.isclose(
            np.linalg.det(c2w[:3, :3]), 1.0, atol=1.0e-4
        ):
            raise ValueError(f"Invalid OpenSfM pose for {name!r}")
        image_path = image_dir / str(name)
        poses[str(name)] = c2w
        poses[str(image_path.resolve())] = c2w
    return poses


# Holo360D ERP rays live in a z-up dataset camera (x back, y right, z up); see
# upstream ``PanoramaToPerspective.depth_to_pointcloud``.  Substituting the
# project ERP convention (+X right, +Y down, +Z forward) into that pixel map
# gives ``d_dataset = HOLO360D_CAM_FROM_PROJECT @ d_project``.
HOLO360D_CAM_FROM_PROJECT = np.array(
    [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)


def _holo360d_scene_dir(root: str, *, scene: str, split: str) -> Path:
    root_path = Path(root)
    for candidate in (root_path / str(split) / str(scene), root_path / str(scene)):
        if (candidate / "rgb").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Holo360D scene does not exist: root={root} split={split!r} scene={scene!r}"
    )


def _holo360d_timestamp(path: str | Path) -> float:
    return float(Path(path).stem)


def discover_holo360d_images(root: str, *, scene: str, split: str = "test") -> list[str]:
    """Discover Holo360D ERP frames ``<split>/<scene>/rgb/<timestamp>.jpg`` in time order."""

    rgb_dir = _holo360d_scene_dir(root, scene=scene, split=split) / "rgb"
    files = [
        path
        for path in rgb_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not files:
        raise FileNotFoundError(f"No Holo360D frames found under {rgb_dir}")
    files.sort(key=lambda path: (_holo360d_timestamp(path), path.name))
    return [str(path) for path in files]


def load_holo360d_c2w(root: str, *, scene: str, split: str = "test") -> dict[str, np.ndarray]:
    """Load Holo360D LiDAR-SLAM poses as project-convention camera-to-world poses.

    ``poses/pose.txt`` has one header line, then ``image x y z r0..r8`` where
    ``x y z`` is the camera centre and ``r0..r8`` is the row-major world-to-camera
    rotation of the dataset camera.  Poses are for evaluation only.
    """

    scene_dir = _holo360d_scene_dir(root, scene=scene, split=split)
    pose_path = scene_dir / "poses" / "pose.txt"
    if not pose_path.is_file():
        raise FileNotFoundError(f"Holo360D pose file does not exist: {pose_path}")
    poses: dict[str, np.ndarray] = {}
    with pose_path.open("r", encoding="utf-8") as stream:
        lines = stream.read().splitlines()
    for line in lines[1:]:
        fields = line.split()
        if not fields:
            continue
        if len(fields) < 13:
            raise ValueError(f"Malformed Holo360D pose line in {pose_path}: {line!r}")
        name = fields[0]
        center = np.asarray([float(value) for value in fields[1:4]], dtype=np.float64)
        rotation_w2c = np.asarray([float(value) for value in fields[4:13]], dtype=np.float64).reshape(3, 3)
        rotation_c2w = rotation_w2c.T @ HOLO360D_CAM_FROM_PROJECT
        if not np.isfinite(center).all() or not np.isclose(
            np.linalg.det(rotation_c2w), 1.0, atol=1.0e-4
        ):
            raise ValueError(f"Invalid Holo360D pose for {name!r}")
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = rotation_c2w.astype(np.float32)
        c2w[:3, 3] = center.astype(np.float32)
        poses[name] = c2w
        poses[str((scene_dir / "rgb" / name).resolve())] = c2w
    if not poses:
        raise ValueError(f"Holo360D pose file has no poses: {pose_path}")
    return poses


# ---------------------------------------------------------------------------
# Per-frame invalid-region masks (``Dataset.invalid_mask``).
#
# Camera-attached static occluders (the operator carrying a 360 camera, the
# rig, a vehicle roof) move rigidly with the camera, so every geometry and
# photometric consumer must ignore them.  The mask is attached to each frame as
# ``frame.meta["invalid_mask"]``: a CPU ``bool`` tensor of shape ``HxW`` at the
# loaded image resolution, ``True`` = invalid (occluder) pixel.
# ---------------------------------------------------------------------------

INVALID_MASK_SOURCES = ("holo360d_mask", "file_pattern")


@dataclass(frozen=True)
class InvalidRegionMaskConfig:
    """Validated ``Dataset.invalid_mask`` block (default disabled)."""

    enabled: bool = False
    source: str = "holo360d_mask"
    # Source mask pixels ``>= threshold`` are valid; lower values (0 =
    # operator/rig, intermediate = JPEG ringing) are invalid.
    threshold: int = 128
    # Dilation radius in pixels of the loaded (resized) frame resolution.
    dilate_px: int = 8
    # ``file_pattern`` only: ``str.format`` pattern with ``{stem}``, ``{name}``,
    # ``{image_dir}`` and ``{sequence_dir}`` (parent of the image directory).
    pattern: str | None = None
    # Missing mask files raise when required; otherwise the frame is all-valid.
    required: bool = True

    @classmethod
    def from_config(cls, config: dict | None) -> "InvalidRegionMaskConfig":
        dataset_cfg = dict((config or {}).get("Dataset", {}) or {})
        raw = dataset_cfg.get("invalid_mask")
        if raw is None:
            return cls()
        if isinstance(raw, bool):
            raw = {"enabled": raw}
        if not isinstance(raw, dict):
            raise ValueError("Dataset.invalid_mask must be a mapping")
        known = {"enabled", "source", "threshold", "dilate_px", "pattern", "required"}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"Unknown Dataset.invalid_mask keys: {unknown}")
        result = cls(
            enabled=bool(raw.get("enabled", False)),
            source=str(raw.get("source", "holo360d_mask")).strip().lower(),
            threshold=int(raw.get("threshold", 128)),
            dilate_px=int(raw.get("dilate_px", 8)),
            pattern=None if raw.get("pattern") is None else str(raw["pattern"]),
            required=bool(raw.get("required", True)),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.source not in INVALID_MASK_SOURCES:
            raise ValueError(
                f"Dataset.invalid_mask.source must be one of {INVALID_MASK_SOURCES}, "
                f"got {self.source!r}"
            )
        if not 1 <= int(self.threshold) <= 255:
            raise ValueError("Dataset.invalid_mask.threshold must be in [1, 255]")
        if int(self.dilate_px) < 0:
            raise ValueError("Dataset.invalid_mask.dilate_px must be non-negative")
        if self.source == "file_pattern" and not self.pattern:
            raise ValueError(
                "Dataset.invalid_mask.source=file_pattern requires Dataset.invalid_mask.pattern"
            )


def invalid_mask_path_for_image(
    image_path: str | Path,
    config: InvalidRegionMaskConfig,
) -> Path:
    """Resolve the mask file of one source frame.

    ``holo360d_mask``: ``<split>/<scene>/mask/<stem>.jpg`` next to ``rgb/``.
    """

    path = Path(image_path)
    if config.source == "holo360d_mask":
        mask_dir = path.parent.parent / "mask"
        for suffix in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
            candidate = mask_dir / f"{path.stem}{suffix}"
            if candidate.is_file():
                return candidate
        return mask_dir / f"{path.stem}.jpg"
    if config.source == "file_pattern":
        assert config.pattern is not None
        return Path(
            str(config.pattern).format(
                stem=path.stem,
                name=path.name,
                image_dir=str(path.parent),
                sequence_dir=str(path.parent.parent),
            )
        )
    raise ValueError(f"Unsupported invalid-mask source {config.source!r}")


def dilate_erp_mask(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Square binary dilation of an ``HxW`` ERP mask, wrapping in longitude."""

    value = torch.as_tensor(mask).bool()
    radius = int(radius)
    if radius <= 0 or not bool(value.any()):
        return value.clone()
    if value.ndim != 2:
        raise ValueError("dilate_erp_mask expects an HxW mask")
    width = int(value.shape[-1])
    flat = value.float().view(1, 1, *value.shape)
    # Longitude wraps (circular); latitude does not (pad with valid pixels).
    wrap = min(radius, width)
    flat = torch.cat([flat[..., -wrap:], flat, flat[..., :wrap]], dim=-1)
    if wrap < radius:
        flat = torch.nn.functional.pad(flat, (radius - wrap, radius - wrap, 0, 0))
    flat = torch.nn.functional.pad(flat, (0, 0, radius, radius))
    pooled = torch.nn.functional.max_pool2d(flat, kernel_size=2 * radius + 1, stride=1)
    return pooled[0, 0] > 0.5


def load_invalid_region_mask(
    path: str | Path,
    *,
    size: tuple[int, int] | None,
    threshold: int = 128,
    dilate_px: int = 8,
) -> torch.Tensor:
    """Load a valid-high mask image as an ``HxW`` bool *invalid* mask.

    Pixels ``>= threshold`` are valid.  The binary invalid mask is resized
    with nearest-neighbour sampling to ``size=(H, W)`` (when given) and then
    dilated by ``dilate_px`` pixels at that resolution.
    """

    with Image.open(path) as source:
        gray = np.asarray(source.convert("L"), dtype=np.uint8)
    invalid = gray < int(threshold)
    if size is not None:
        height, width = int(size[0]), int(size[1])
        if tuple(invalid.shape) != (height, width):
            resized = Image.fromarray(invalid.astype(np.uint8) * 255).resize(
                (width, height), Image.NEAREST
            )
            invalid = np.asarray(resized, dtype=np.uint8) >= 128
    return dilate_erp_mask(torch.from_numpy(np.ascontiguousarray(invalid)), int(dilate_px))


def invalid_mask_for_image(
    image_path: str | Path,
    config: InvalidRegionMaskConfig,
    *,
    size: tuple[int, int],
) -> tuple[torch.Tensor | None, Path]:
    """Return ``(invalid HxW bool mask or None, resolved mask path)``."""

    mask_path = invalid_mask_path_for_image(image_path, config)
    if not mask_path.is_file():
        if config.required:
            raise FileNotFoundError(
                f"Dataset.invalid_mask is enabled but the mask is missing: {mask_path}"
            )
        return None, mask_path
    return (
        load_invalid_region_mask(
            mask_path,
            size=size,
            threshold=config.threshold,
            dilate_px=config.dilate_px,
        ),
        mask_path,
    )


def load_ob3d_camera_c2w(image_path: str | Path) -> np.ndarray | None:
    """Load the neighboring OB3D camera JSON as a 4x4 pose when present."""

    path = Path(image_path)
    frame_key = _numeric_frame_key(path)[0]
    cam_path = path.parent.parent / "cameras" / f"{frame_key:05d}_cam.json"
    if not cam_path.is_file():
        return None
    with open(cam_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        if not payload:
            return None
        payload = payload[0]
    if not isinstance(payload, dict):
        return None
    extrinsics = payload.get("extrinsics", {})
    if not isinstance(extrinsics, dict):
        return None
    rotation = np.asarray(extrinsics.get("rotation"), dtype=np.float32)
    translation = np.asarray(extrinsics.get("translation"), dtype=np.float32)
    if rotation.shape != (3, 3) or translation.shape not in {(3,), (3, 1)}:
        return None
    # OB3D stores OpenCV/ERP world-to-camera extrinsics.  The project keeps
    # camera-to-world poses internally, without an OpenGL axis remap.
    rotation_c2w = rotation.T
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = rotation_c2w
    c2w[:3, 3] = -rotation_c2w @ translation.reshape(3)
    return c2w


def _quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    x, y, z, w = qx, qy, qz, qw
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3, dtype=np.float32)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def load_optional_c2w_poses(root: str, image_count: int, sequence: Optional[str] = None) -> Optional[list[np.ndarray]]:
    root_path = Path(root)
    pose_candidates = [
        root_path / "poses.txt",
        root_path / "gt.txt",
        root_path / "pose.txt",
    ]
    if sequence:
        pose_candidates.append(root_path / "GroundTruth" / f"{sequence}.txt")
    pose_path = next((p for p in pose_candidates if p.is_file()), None)
    if pose_path is None:
        return None
    rows = []
    with open(pose_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append(line.split())
    if not rows:
        return None
    poses = []
    for row in rows[:image_count]:
        numeric = []
        for token in row:
            try:
                numeric.append(float(token))
            except ValueError:
                pass
        if len(numeric) == 16:
            T = np.asarray(numeric, dtype=np.float32).reshape(4, 4)
        elif len(numeric) >= 7:
            vals = numeric[-7:]
            tx, ty, tz, qx, qy, qz, qw = vals
            T = np.eye(4, dtype=np.float32)
            T[:3, :3] = _quat_to_rot(qx, qy, qz, qw)
            T[:3, 3] = np.array([tx, ty, tz], dtype=np.float32)
        else:
            return None
        poses.append(T)
    if len(poses) < image_count:
        return None
    origin = poses[0][:3, 3].copy()
    for T in poses:
        T[:3, 3] -= origin
    return poses


class PanoSequenceDataset(Dataset):
    """Image-pair dataset for ERP sequences."""

    def __init__(
        self,
        root: str,
        *,
        sequence: Optional[str] = None,
        resize: Optional[tuple[int, int]] = None,
        stride: int = 1,
        begin: int = 0,
        end: Optional[int] = None,
    ) -> None:
        self.root = str(root)
        self.sequence = sequence
        self.resize = resize
        self.stride = max(1, int(stride))
        images = discover_erp_images(root, sequence=sequence)
        images = images[int(begin) : end]
        if len(images) <= self.stride:
            raise ValueError("Need at least two images for pair training.")
        self.images = images
        self.poses_c2w = load_optional_c2w_poses(root, len(images), sequence=sequence)

    def __len__(self) -> int:
        return len(self.images) - self.stride

    def __getitem__(self, idx: int) -> dict:
        j = idx + self.stride
        image0 = load_erp_image(self.images[idx], self.resize)
        image1 = load_erp_image(self.images[j], self.resize)
        sample = {
            "image0": image0,
            "image1": image1,
            "frame_id0": torch.tensor(idx, dtype=torch.long),
            "frame_id1": torch.tensor(j, dtype=torch.long),
        }
        if self.poses_c2w is not None:
            c2w0 = torch.from_numpy(self.poses_c2w[idx])
            c2w1 = torch.from_numpy(self.poses_c2w[j])
            rel = torch.linalg.inv(c2w1) @ c2w0
            sample["gt_relative_pose"] = rel.float()
        return sample


class SyntheticPanoPairDataset(Dataset):
    """Deterministic tiny dataset for smoke training and tests."""

    def __init__(self, length: int = 16, height: int = 32, width: int = 64) -> None:
        self.length = int(length)
        self.height = int(height)
        self.width = int(width)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict:
        gen = torch.Generator().manual_seed(int(idx))
        base = torch.rand(3, self.height, self.width, generator=gen)
        base = torch.nn.functional.avg_pool2d(base.unsqueeze(0), 3, stride=1, padding=1).squeeze(0)
        shift_u = int(idx % 5) - 2
        shift_v = int(idx % 3) - 1
        image1 = torch.roll(base, shifts=(-shift_v, -shift_u), dims=(1, 2))
        flow = torch.zeros(2, self.height, self.width)
        flow[0].fill_(float(shift_u))
        flow[1].fill_(float(shift_v))
        inv = torch.full((1, self.height, self.width), 0.2 + 0.01 * (idx % 4))
        xi = torch.tensor(
            [0.01 * shift_u, 0.002 * shift_v, 0.0, 0.0, 0.0, 0.001 * shift_u],
            dtype=torch.float32,
        )
        return {
            "image0": base,
            "image1": image1,
            "gt_flow": flow,
            "gt_inverse_depth": inv,
            "gt_relative_pose": se3_exp(xi),
            "frame_id0": torch.tensor(idx, dtype=torch.long),
            "frame_id1": torch.tensor(idx + 1, dtype=torch.long),
        }


def build_dataset_from_config(config: dict, *, train: bool = True) -> Dataset:
    ds_cfg = config.get("Dataset", {})
    if ds_cfg.get("synthetic", False):
        return SyntheticPanoPairDataset(
            length=int(ds_cfg.get("synthetic_length", 16)),
            height=int(ds_cfg.get("height", ds_cfg.get("erp_resize_height", 32))),
            width=int(ds_cfg.get("width", ds_cfg.get("erp_resize_width", 64))),
        )
    resize = None
    h = ds_cfg.get("erp_resize_height")
    w = ds_cfg.get("erp_resize_width")
    if h is not None and w is not None:
        resize = (int(h), int(w))
    root = ds_cfg.get("dataset_path")
    if root is None:
        raise ValueError("Dataset.dataset_path is required unless Dataset.synthetic=true.")
    return PanoSequenceDataset(
        root,
        sequence=ds_cfg.get("sequence"),
        resize=resize,
        stride=int(ds_cfg.get("pair_stride", 1)),
        begin=int(ds_cfg.get("begin", 0)),
        end=ds_cfg.get("end"),
    )
