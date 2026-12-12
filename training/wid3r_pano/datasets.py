"""ERP panorama datasets for fine-tuning Wid3R inside its own training framework.

The classes subclass Wid3R's ``datasets.base.base_dataset.BaseDataset`` (the
Wid3R repository root must be on ``sys.path``) and return views in the format of
Wid3R's ``Matterport3D`` dataset: ``img`` (3xHxW in [0, 1]), radial
``depthmap``, ``valid_mask``, camera-to-world ``camera_pose`` and a
``Spherical`` camera.  Camera axes follow both Wid3R and this project:
+X right, +Y down, +Z forward.

Every view gets an independent random rotation (``rotation_aug``): the ERP
image is resampled so that new direction ``d`` shows the original content at
``R d``, and the pose becomes ``c2w @ R``.  PAR captures have a constant
orientation and Holo360D is nearly upright, so without this the relative
rotations seen in training would be almost all identity.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

from training.wid3r_pano.bootstrap import setup_wid3r  # noqa: E402

setup_wid3r()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from cam_utils.camera import Spherical  # noqa: E402  (Wid3R)
from datasets.base.base_dataset import BaseDataset  # noqa: E402  (Wid3R)

cv2.setNumThreads(1)

# PAR body frame is NED (x forward, y right, z down); project camera is
# (x right, y down, z forward), so d_cam = P_BODY_TO_CAM @ d_body.
P_BODY_TO_CAM = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
M_NED_TO_ENU = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
# Holo360D dataset camera is z-up (x back, y right, z up); see
# frontend/pano_droid/dataset.py:HOLO360D_CAM_FROM_PROJECT.
HOLO360D_CAM_FROM_PROJECT = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def erp_ray_grid(height: int, width: int) -> np.ndarray:
    """Unit rays at ERP pixel centres in the project convention, HxWx3."""

    lon = ((np.arange(width) + 0.5) / width * 2.0 - 1.0) * math.pi
    lat = ((np.arange(height) + 0.5) / height - 0.5) * math.pi
    lon, lat = np.meshgrid(lon, lat)
    return np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], axis=-1)


def rays_to_erp_pixels(rays: np.ndarray, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    lon = np.arctan2(rays[..., 0], rays[..., 2])
    lat = np.arcsin(np.clip(rays[..., 1] / np.linalg.norm(rays, axis=-1).clip(1e-8), -1.0, 1.0))
    u = (lon / (2.0 * math.pi) + 0.5) * width - 0.5
    v = (lat / math.pi + 0.5) * height - 0.5
    return u.astype(np.float32), v.astype(np.float32)


def random_rotation(rng: np.random.Generator, full_prob: float, tilt_deg: float) -> np.ndarray:
    """Uniform SO(3) with prob ``full_prob``; otherwise random yaw plus a Gaussian tilt."""

    if rng.random() < full_prob:
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        w, x, y, z = q
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
    yaw = rng.uniform(-math.pi, math.pi)
    pitch, roll = np.deg2rad(rng.normal(scale=tilt_deg, size=2))
    # camera y axis points down, so yaw is a rotation about y
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    r_yaw = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    r_pitch = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    r_roll = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return r_yaw @ r_pitch @ r_roll


class _RayCache:
    def __init__(self) -> None:
        self._grids: dict[tuple[int, int], np.ndarray] = {}

    def get(self, height: int, width: int) -> np.ndarray:
        key = (height, width)
        if key not in self._grids:
            self._grids[key] = erp_ray_grid(height, width)
        return self._grids[key]


class PanoSequenceDataset(BaseDataset):
    """Shared sampling, augmentation and view packing for ERP sequences.

    Subclasses fill ``self.captures``: a list of dicts with ``name``,
    ``rgb`` (paths), ``depth`` (paths), ``c2w`` (Nx4x4, project convention) and
    ``centers`` (Nx3), and implement ``_read_rgb`` / ``_read_depth``.
    """

    dataset_label = "PanoSequence"
    min_depth = 0.05
    max_depth = 500.0

    def __init__(
        self,
        *,
        frame_num: int = 4,
        mode: str = "train",
        temporal_prob: float = 0.5,
        temporal_max_stride: int = 3,
        knn_pool: int = 24,
        rotation_aug: bool = True,
        rotation_full_prob: float = 0.4,
        rotation_tilt_deg: float = 15.0,
        rotation_identity_prob: float = 0.1,
        color_jitter: float = 0.15,
        epoch_length: int = 0,
        holdout_every: int = 0,
        return_sky_mask: bool = False,
        **kwargs,
    ):
        kwargs.pop("augs_dk", None)
        label = type(self).dataset_label
        super().__init__(frame_num=frame_num, mode=mode, **kwargs)
        self.dataset_label = label  # BaseDataset.__init__ overwrites it
        self.training = mode == "train"
        self.temporal_prob = float(temporal_prob)
        self.temporal_max_stride = int(temporal_max_stride)
        self.knn_pool = int(knn_pool)
        self.rotation_aug = bool(rotation_aug) and self.training
        self.rotation_full_prob = float(rotation_full_prob)
        self.rotation_tilt_deg = float(rotation_tilt_deg)
        self.rotation_identity_prob = float(rotation_identity_prob)
        self.color_jitter = float(color_jitter) if self.training else 0.0
        self.epoch_length = int(epoch_length)
        self.holdout_every = int(holdout_every)
        # Opt-in (Stage 1/2 sky-head training): add a per-view ``sky_mask``
        # for sources with sky labels.  Off for the Wid3R fine-tune.
        self.return_sky_mask = bool(return_sky_mask)
        self.captures: list[dict] = []
        # Not a dict: Wid3R's convert_attributes() turns dict attributes into pandas Series.
        self._ray_cache = _RayCache()

    def _finalize(self) -> None:
        if self.holdout_every > 0:
            keep = [
                cap for idx, cap in enumerate(self.captures)
                if (idx % self.holdout_every == 0) == (not self.training)
            ]
            self.captures = keep
        self.captures = [cap for cap in self.captures if len(cap["rgb"]) >= self.frame_num]
        self.total_frames = int(sum(len(cap["rgb"]) for cap in self.captures))
        self.capture_offsets = np.cumsum([len(cap["rgb"]) for cap in self.captures]).astype(np.int64)
        status = "Training" if self.training else "Test"
        print(f"{status}: {self.dataset_label} captures={len(self.captures)} frames={self.total_frames}", flush=True)

    def __len__(self) -> int:
        if self.epoch_length > 0:
            return self.epoch_length
        return max(1, self.total_frames)

    def _rays(self, height: int, width: int) -> np.ndarray:
        return self._ray_cache.get(height, width)

    def _sample_ids(self, cap: dict, rng: np.random.Generator) -> list[int]:
        count = len(cap["rgb"])
        n = self.frame_num
        # ``temporal: False`` marks captures whose frame order is not a trajectory
        # (e.g. Omni360 CityPark sample points): only the spatial kNN branch applies.
        if cap.get("temporal", True) and rng.random() < self.temporal_prob:
            stride = int(rng.integers(1, self.temporal_max_stride + 1))
            span = stride * (n - 1)
            if span >= count:
                stride, span = 1, n - 1
            start = int(rng.integers(0, count - span))
            return [start + stride * k for k in range(n)]
        anchor = int(rng.integers(0, count))
        dist = np.linalg.norm(cap["centers"] - cap["centers"][anchor], axis=1)
        dist[anchor] = np.inf
        pool = np.argsort(dist)[: min(self.knn_pool, count - 1)]
        weights = 1.0 / (1.0 + np.arange(len(pool)))
        chosen = rng.choice(pool, size=n - 1, replace=len(pool) < n - 1, p=weights / weights.sum())
        return [anchor, *[int(c) for c in chosen]]

    def _rotate(self, image, depth, valid, rotation, sky=None):
        height, width = depth.shape
        src = self._rays(height, width) @ rotation.T  # d_orig = R d_new
        u, v = rays_to_erp_pixels(src, height, width)
        image = cv2.remap(image, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        depth = cv2.remap(depth, u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)
        valid = cv2.remap(valid.astype(np.uint8), u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP) > 0
        if sky is not None:
            sky = cv2.remap(sky.astype(np.uint8), u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP) > 0
            return image, depth, valid, sky
        return image, depth, valid

    def _read_depth_and_sky(self, path: str) -> tuple[np.ndarray, np.ndarray | None]:
        """Depth plus a sky label map; ``None`` when the source has no sky labels."""

        return self._read_depth(path), None

    def _jitter(self, image: np.ndarray, params: tuple[float, float, float, float]) -> np.ndarray:
        brightness, contrast, saturation, gamma = params
        image = image.astype(np.float32) / 255.0
        gray = image.mean(axis=-1, keepdims=True)
        image = gray + (image - gray) * saturation
        image = (image - image.mean()) * contrast + image.mean()
        image = np.clip(image * brightness, 0.0, 1.0) ** gamma
        return image

    def _get_views(self, index, resolution, rng, is_flip=False):
        width, height = int(resolution[0]), int(resolution[1])
        # frame-weighted capture choice: long sequences are sampled proportionally more
        if self.epoch_length > 0:
            frame = int(rng.integers(0, self.total_frames))
        else:
            frame = int(index) % self.total_frames
        cap = self.captures[int(np.searchsorted(self.capture_offsets, frame, side="right"))]
        ids = self._sample_ids(cap, rng)
        self.this_views_info = dict(scene=cap["name"], idxs=ids)
        if self.color_jitter > 0:
            j = self.color_jitter
            jitter = (
                float(rng.uniform(1 - j, 1 + j)),
                float(rng.uniform(1 - j, 1 + j)),
                float(rng.uniform(1 - j, 1 + j)),
                float(rng.uniform(1 - j / 2, 1 + j / 2)),
            )
        else:
            jitter = None
        views = []
        for idx in ids:
            image = self._read_rgb(cap["rgb"][idx])
            sky = None
            if self.return_sky_mask:
                depth, sky = self._read_depth_and_sky(cap["depth"][idx])
            else:
                depth = self._read_depth(cap["depth"][idx])
            if image.shape[:2] != (height, width):
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            if depth.shape != (height, width):
                depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
            if sky is not None and sky.shape != (height, width):
                sky = cv2.resize(sky.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
            valid = np.isfinite(depth) & (depth > self.min_depth) & (depth < self.max_depth)
            depth = np.where(valid, depth, 0.0).astype(np.float32)
            c2w = cap["c2w"][idx].astype(np.float64)
            if self.rotation_aug and rng.random() >= self.rotation_identity_prob:
                rotation = random_rotation(rng, self.rotation_full_prob, self.rotation_tilt_deg)
                if sky is None:
                    image, depth, valid = self._rotate(image, depth, valid, rotation)
                else:
                    image, depth, valid, sky = self._rotate(image, depth, valid, rotation, sky)
                c2w = c2w.copy()
                c2w[:3, :3] = c2w[:3, :3] @ rotation
            if jitter is not None:
                image_f = self._jitter(image, jitter)
            else:
                image_f = image.astype(np.float32) / 255.0
            camera = Spherical(params=torch.tensor(
                [[1.0, 1.0, 1.0, 1.0, float(width), float(height), math.pi, math.pi / 2.0]],
                dtype=torch.float32,
            ))
            views.append(dict(
                img=torch.from_numpy(np.ascontiguousarray(image_f.transpose(2, 0, 1))).float(),
                depthmap=depth.astype(np.float32),
                camera_pose=torch.from_numpy(c2w).float(),
                camera=camera,
                dataset=self.dataset_label,
                filepath=str(cap["rgb"][idx]),
                valid_mask=valid,
            ))
            if sky is not None:
                views[-1]["sky_mask"] = sky
        return views


class ParAirsim360(PanoSequenceDataset):
    """PAR / ue58 AirSim360 captures: ``<root>/<capture>/{rgb,depth,poses.csv,meta.json}``."""

    dataset_label = "PAR"
    max_depth = 500.0

    def __init__(self, data_root, *, captures: list[str] | None = None, label: str = "PAR", **kwargs):
        super().__init__(**kwargs)
        self.dataset_label = label
        roots = data_root if isinstance(data_root, (list, tuple)) else [data_root]
        for root in roots:
            root = Path(str(root))
            for cap_dir in sorted(p for p in root.iterdir() if (p / "poses.csv").is_file()):
                if captures is not None and cap_dir.name not in captures:
                    continue
                rows = list(csv.DictReader((cap_dir / "poses.csv").open()))
                rgb, depth, c2w = [], [], []
                for row in rows:
                    frame = f"{int(row['frame_idx']):06d}"
                    qz, qw = float(row["qz_ned_body2world"]), float(row["qw_ned_body2world"])
                    yaw = 2.0 * math.atan2(qz, qw)
                    rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
                    pose = np.eye(4)
                    pose[:3, :3] = M_NED_TO_ENU @ rz @ P_BODY_TO_CAM.T
                    pose[:3, 3] = [float(row["x_enu"]), float(row["y_enu"]), float(row["z_enu"])]
                    rgb.append(str(cap_dir / "rgb" / f"frame_{frame}.png"))
                    depth.append(str(cap_dir / "depth" / f"frame_{frame}.exr"))
                    c2w.append(pose)
                c2w = np.stack(c2w)
                self.captures.append(dict(name=f"{root.name}/{cap_dir.name}", rgb=rgb, depth=depth, c2w=c2w, centers=c2w[:, :3, 3]))
        self._finalize()

    def _read_rgb(self, path: str) -> np.ndarray:
        image = cv2.imread(path, cv2.IMREAD_COLOR)  # stored BGR
        if image is None:
            raise RuntimeError(f"Cannot read {path}")
        return image[:, :, ::-1].copy()

    sky_depth_sentinel = 999.0

    def _read_depth(self, path: str) -> np.ndarray:
        return self._read_depth_and_sky(path)[0]

    def _read_depth_and_sky(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise RuntimeError(f"Cannot read {path}")
        if depth.ndim == 3:
            depth = depth[..., 0]
        depth = depth.astype(np.float32)
        sky = depth >= self.sky_depth_sentinel
        depth[sky] = 0.0
        return depth, sky


MANIFEST_STATS = ("median_depth", "valid_ratio", "sky_ratio")


def load_sequence_manifest(path: str | os.PathLike) -> dict:
    """One sequence manifest written by ``tools/build_head_training_manifests.py``.

    ``frames``: list of ``{id, rgb, depth, c2w (4x4, project convention), median_depth,
    valid_ratio, sky_ratio (None when the source has no sky labels), split}`` where
    ``split`` is ``train`` / ``val`` / ``guard`` and ``rgb`` / ``depth`` are relative to
    the source's ``data_root``.
    """

    with open(path) as handle:
        return json.load(handle)


def captures_from_manifest(manifest: dict, data_root: str | os.PathLike, *, split: str, name: str) -> list[dict]:
    """Captures of the frames whose manifest ``split`` equals ``split``.

    Temporal sequences are cut into runs of consecutive manifest frames so that a
    temporal window never bridges a held-out (``val`` / ``guard``) gap; non-temporal
    sequences (``temporal: false``, e.g. sample points) become one capture.  Per-frame
    manifest statistics are attached as arrays (``nan`` for unknown sky ratio).
    """

    root = Path(str(data_root))
    frames = manifest["frames"]
    keep = [k for k, frame in enumerate(frames) if frame["split"] == split]
    if not keep:
        return []
    temporal = bool(manifest.get("temporal", True))
    runs: list[list[int]] = []
    for k in keep:
        if runs and (not temporal or k == runs[-1][-1] + 1):
            runs[-1].append(k)
        else:
            runs.append([k])
    captures = []
    for r, run in enumerate(runs):
        sel = [frames[k] for k in run]
        c2w = np.asarray([f["c2w"] for f in sel], dtype=np.float64)
        cap = dict(
            name=name if len(runs) == 1 else f"{name}#{r}",
            rgb=[str(root / f["rgb"]) for f in sel],
            depth=[str(root / f["depth"]) for f in sel],
            c2w=c2w,
            centers=c2w[:, :3, 3],
            temporal=temporal,
            frame_ids=[str(f["id"]) for f in sel],
        )
        for key in MANIFEST_STATS:
            cap[key] = np.asarray([np.nan if f.get(key) is None else float(f[key]) for f in sel], dtype=np.float64)
        captures.append(cap)
    return captures


def _manifest_split(dataset: "PanoSequenceDataset") -> str:
    if dataset.holdout_every > 0:
        raise ValueError("Use either manifest_root (manifest split) or holdout_every, not both.")
    return "train" if dataset.training else "val"


class Holo360DCache(PanoSequenceDataset):
    """Resized Holo360D cache from ``tools/prepare_holo360d_cache.py`` (uint16 mm depth, 0 = invalid).

    With ``raw_root`` set, the frame list follows the raw dataset (every
    ``raw_stride``-th frame, as the cache tool selects them) and frames not yet
    cached are decoded from the raw 2880x1440 JPEG / EXR / mask on the fly.

    With ``manifest_root`` set, the frames, poses and train/val split come from the
    manifests ``<manifest_root>/holo360d/<scene>.json`` (``mode: train`` -> ``train``
    frames, otherwise ``val``); ``holdout_every`` must then be 0.
    """

    dataset_label = "Holo360D"
    max_depth = 65.0

    def __init__(self, data_root, *, split: str = "train", scenes: list[str] | None = None,
                 raw_root: str | None = None, raw_stride: int = 2,
                 manifest_root: str | None = None, **kwargs):
        super().__init__(**kwargs)
        cache_split = Path(str(data_root)) / split
        self.raw_root = str(raw_root) if raw_root else ""
        if manifest_root:
            want = _manifest_split(self)
            for path in sorted((Path(str(manifest_root)) / "holo360d").glob("*.json")):
                manifest = load_sequence_manifest(path)
                if manifest.get("raw_split", split) != split:
                    continue
                if scenes is not None and manifest["sequence"] not in scenes:
                    continue
                self.captures.extend(captures_from_manifest(
                    manifest, data_root, split=want, name=f"{split}/{manifest['sequence']}"))
            self._finalize()
            return
        list_root = Path(str(raw_root)) / split if raw_root else cache_split
        for scene_dir in sorted(p for p in list_root.iterdir() if (p / "rgb").is_dir()):
            if scenes is not None and scene_dir.name not in scenes:
                continue
            poses = {}
            lines = (scene_dir / "poses" / "pose.txt").read_text().splitlines()[1:]
            for line in lines:
                fields = line.split()
                if len(fields) < 13:
                    continue
                center = np.array([float(v) for v in fields[1:4]])
                r_w2c = np.array([float(v) for v in fields[4:13]]).reshape(3, 3)
                pose = np.eye(4)
                pose[:3, :3] = r_w2c.T @ HOLO360D_CAM_FROM_PROJECT
                pose[:3, 3] = center
                poses[Path(fields[0]).stem] = pose
            frames = sorted((scene_dir / "rgb").glob("*.jpg"), key=lambda p: (float(p.stem), p.name))
            if raw_root:
                frames = frames[:: max(1, int(raw_stride))]
            cache_dir = cache_split / scene_dir.name
            frames = [
                f for f in frames
                if f.stem in poses and (raw_root or (cache_dir / "depth" / f"{f.stem}.png").is_file())
            ]
            if not frames:
                continue
            c2w = np.stack([poses[f.stem] for f in frames])
            self.captures.append(dict(
                name=f"{split}/{scene_dir.name}",
                rgb=[str(cache_dir / "rgb" / f"{f.stem}.jpg") for f in frames],
                depth=[str(cache_dir / "depth" / f"{f.stem}.png") for f in frames],
                c2w=c2w,
                centers=c2w[:, :3, 3],
            ))
        self._finalize()

    def _raw_paths(self, cache_path: str) -> tuple[Path, Path, Path]:
        path = Path(cache_path)
        scene, split = path.parent.parent.name, path.parent.parent.parent.name
        raw = Path(self.raw_root) / split / scene
        return raw / "rgb" / f"{path.stem}.jpg", raw / "depth" / "mesh_depth" / f"{path.stem}.exr", raw / "mask" / f"{path.stem}.jpg"

    def _read_rgb(self, path: str) -> np.ndarray:
        image = cv2.imread(path, cv2.IMREAD_COLOR) if os.path.exists(path) else None
        if image is None and self.raw_root:
            image = cv2.imread(str(self._raw_paths(path)[0]), cv2.IMREAD_COLOR)
            if image is not None:
                image = cv2.resize(image, (1008, 504), interpolation=cv2.INTER_AREA)
        if image is None:
            raise RuntimeError(f"Cannot read {path}")
        return image[:, :, ::-1].copy()

    def _read_depth(self, path: str) -> np.ndarray:
        depth = cv2.imread(path, cv2.IMREAD_UNCHANGED) if os.path.exists(path) else None
        if depth is None and self.raw_root:
            from tools.prepare_holo360d_cache import resize_depth

            _, exr, mask_path = self._raw_paths(path)
            raw = cv2.imread(str(exr), cv2.IMREAD_UNCHANGED)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if raw is None or mask is None:
                raise RuntimeError(f"Cannot read raw Holo360D depth for {path}")
            raw = (raw[..., 0] if raw.ndim == 3 else raw).astype(np.float32)
            mask = mask[..., 0] if mask.ndim == 3 else mask
            valid = (mask >= 128) & np.isfinite(raw) & (raw > 0) & (raw < 65.0)
            return resize_depth(raw, valid, 1008, 504, edge_ratio=1.05, min_valid_fraction=0.999)
        if depth is None:
            raise RuntimeError(f"Cannot read {path}")
        return depth.astype(np.float32) / 1000.0


# Omni360-Scene (HF Insta360-Research/AirSim360, Omni360-Scene/<scene>/*.zip extracted into
# <root>/<scene>/): ERP PNG ``panorama_<id>.png``, HDF5 ``Depth_<id>.h5`` (key ``depth``,
# Euclidean range along the ray in metres, far plane 1000), semantic PNG with the class id in
# the alpha channel (``sky`` = 3 in all three semantic lists).  Poses: ``<pose_root>/<csv>``,
# one row per frame id (row index), UE/AirSim world in centimetres, Euler angles in degrees.
# Same layout as frontend/pano_vggt/matching_dataset.py:_SCENE_LAYOUTS.
OMNI360_SCENE_LAYOUTS = {
    "DTW": dict(rgb_dirs=("dtw_Raw",), depth_dir="dtw_Depth", seg_dir="dtw_seg_panorama",
                pose_file="DowntownWest_record.csv", temporal=True),
    "NYC": dict(rgb_dirs=("nyc_Raw",), depth_dir="nyc_Depth", seg_dir="nyc_seg_panorama",
                pose_file="NYC_record.csv", temporal=True),
    # 20000 random sample points, not a trajectory: windows come from spatial neighbours only
    "CityPark": dict(rgb_dirs=("citypark_Raw_Part1", "citypark_Raw_Part2", "citypark_Raw_Part3"),
                     depth_dir="citypark_Depth", seg_dir="cpk_seg_panorama",
                     pose_file="CityPark_record.csv", temporal=False),
}
OMNI360_SKY_CLASS_ID = 3
_OMNI360_RGB_RE = re.compile(r"panorama_(\d+)\.png$", re.IGNORECASE)
_OMNI360_DEPTH_RE = re.compile(r"Depth_(\d+)\.h5$", re.IGNORECASE)
# project (x right, y down, z forward) -> UE (x forward, y right, z up): v_ue = M @ v_project
M_PROJECT_TO_UE = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def _axis_rotation(axis: str, degrees: float) -> np.ndarray:
    a = math.radians(float(degrees))
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == "y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def omni360_pose_to_c2w(x: float, y: float, z: float, roll: float, pitch: float, yaw: float,
                        *, translation_scale: float = 0.01) -> np.ndarray:
    """Omni360 pose CSV row -> camera-to-world in the project convention (metres).

    ``R_ue = Rz(yaw) Ry(-pitch) Rx(-roll)`` and ``R = M^T R_ue M`` with the UE<->project axis
    map ``M``.  UE rotators: positive yaw turns right, positive pitch looks up, positive roll
    lowers the right side; the right-handed ``Ry(+a)`` / ``Rx(+a)`` do the opposite, hence the
    negated pitch / roll.  Checked by GT-depth reprojection on CityPark (the only scene with
    non-zero pitch / roll, +-10 deg): median relative error 0.024-0.031 with negated pitch and
    roll vs 0.18-0.23 for the other sign combinations.  For DTW / NYC (pitch = roll = 0) this
    equals ``frontend/pano_vggt/matching_dataset._euler_degrees_to_c2w``, which uses
    ``Ry(pitch) Rx(roll)`` and is therefore off for CityPark.
    """

    r_ue = _axis_rotation("z", yaw) @ _axis_rotation("y", -pitch) @ _axis_rotation("x", -roll)
    pose = np.eye(4)
    pose[:3, :3] = M_PROJECT_TO_UE.T @ r_ue @ M_PROJECT_TO_UE
    pose[:3, 3] = M_PROJECT_TO_UE.T @ (np.array([x, y, z], dtype=np.float64) * float(translation_scale))
    return pose


def read_omni360_pose_csv(path: str | os.PathLike) -> np.ndarray:
    """Rows of ``x, y, z, roll, pitch, yaw`` (header names are matched case-insensitively,
    CityPark uses ``X,Y,Z,Roll,Pitch,Yaw`` and DTW / NYC ``x,y,z,pitch,roll,yaw``)."""

    with open(path, newline="") as handle:
        rows = [{k.strip().lower(): float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
    return np.asarray([[r["x"], r["y"], r["z"], r["roll"], r["pitch"], r["yaw"]] for r in rows], dtype=np.float64)


def _omni360_ids(folder: Path, pattern: re.Pattern) -> dict[int, Path]:
    out: dict[int, Path] = {}
    if folder.is_dir():
        for path in folder.iterdir():
            match = pattern.match(path.name)
            if match is not None and not path.name.startswith("._"):
                out[int(match.group(1))] = path
    return out


class Omni360Scene(PanoSequenceDataset):
    """Omni360-Scene (CityPark / DTW / NYC) ERP frames with GT ray depth, poses and sky labels.

    ``data_root`` holds ``<scene>/<layout dirs>`` (see ``OMNI360_SCENE_LAYOUTS``); the pose
    CSVs live in ``pose_root`` (default ``<data_root>/poses``).  Depth is the Euclidean range
    along the ray; pixels at the far plane (``far_plane``, 1000 in the data) are sky.
    ``sky_source``: ``depth`` (far plane), ``semantic`` (class ``sky`` in the segmentation
    alpha channel) or ``union`` (default; either marks sky).  Sky pixels are never valid depth.

    Hold-out: with ``manifest_root`` the frames, poses and split come from
    ``<manifest_root>/omni360/<scene>.json`` (``mode: train`` -> ``train`` frames, otherwise
    ``val``; ``guard`` frames are in neither) and ``holdout_every`` must be 0.  Without a
    manifest every frame is used, one capture per scene.  Frames of non-temporal scenes
    (CityPark) are grouped by spatial nearest neighbours only.
    """

    dataset_label = "Omni360"
    max_depth = 500.0

    def __init__(self, data_root, *, scenes: list[str] | None = None, pose_root: str | None = None,
                 manifest_root: str | None = None, label: str = "Omni360", sky_source: str = "union",
                 far_plane: float = 1000.0, max_depth: float | None = None,
                 pose_translation_scale: float = 0.01, **kwargs):
        super().__init__(**kwargs)
        self.dataset_label = label
        if sky_source not in ("depth", "semantic", "union"):
            raise ValueError(f"sky_source must be depth, semantic or union, got {sky_source!r}")
        self.sky_source = sky_source
        self.far_plane = float(far_plane)
        if max_depth is not None:
            self.max_depth = float(max_depth)
        root = Path(str(data_root))
        names = list(scenes) if scenes is not None else list(OMNI360_SCENE_LAYOUTS)
        unknown = [s for s in names if s not in OMNI360_SCENE_LAYOUTS]
        if unknown:
            raise ValueError(f"Unknown Omni360 scenes {unknown}; expected {list(OMNI360_SCENE_LAYOUTS)}")
        if manifest_root:
            want = _manifest_split(self)
            for scene in names:
                manifest = load_sequence_manifest(Path(str(manifest_root)) / "omni360" / f"{scene}.json")
                self.captures.extend(captures_from_manifest(manifest, root, split=want, name=scene))
            self._finalize()
            return
        poses_dir = Path(str(pose_root)) if pose_root else root / "poses"
        for scene in names:
            layout = OMNI360_SCENE_LAYOUTS[scene]
            if scenes is None and not ((root / scene).is_dir() and (poses_dir / layout["pose_file"]).is_file()):
                print(f"{label}: scene {scene} not found under {root} / {poses_dir}, skipped", flush=True)
                continue
            rgb: dict[int, Path] = {}
            for sub in layout["rgb_dirs"]:
                rgb.update(_omni360_ids(root / scene / sub, _OMNI360_RGB_RE))
            depth = _omni360_ids(root / scene / layout["depth_dir"], _OMNI360_DEPTH_RE)
            rows = read_omni360_pose_csv(poses_dir / layout["pose_file"])
            ids = sorted(i for i in rgb if i in depth and i < len(rows))
            if not ids:
                continue
            c2w = np.stack([omni360_pose_to_c2w(*rows[i], translation_scale=pose_translation_scale) for i in ids])
            self.captures.append(dict(
                name=scene,
                rgb=[str(rgb[i]) for i in ids],
                depth=[str(depth[i]) for i in ids],
                c2w=c2w,
                centers=c2w[:, :3, 3],
                temporal=bool(layout["temporal"]),
                frame_ids=[str(i) for i in ids],
            ))
        self._finalize()

    @staticmethod
    def semantic_path(depth_path: str) -> Path:
        """Segmentation PNG of the frame whose depth file is ``depth_path``."""

        path = Path(depth_path)
        layout = next(v for v in OMNI360_SCENE_LAYOUTS.values() if v["depth_dir"] == path.parent.name)
        frame = _OMNI360_DEPTH_RE.match(path.name).group(1)
        return path.parent.parent / layout["seg_dir"] / f"panorama_{frame}.png"

    def _read_rgb(self, path: str) -> np.ndarray:
        image = cv2.imread(path, cv2.IMREAD_COLOR)  # stored BGR(A); alpha dropped
        if image is None:
            raise RuntimeError(f"Cannot read {path}")
        return image[:, :, ::-1].copy()

    def _read_depth(self, path: str) -> np.ndarray:
        return self._read_depth_and_sky(path)[0]

    def _read_depth_and_sky(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        import h5py

        with h5py.File(path, "r") as handle:
            depth = np.asarray(handle["depth"], dtype=np.float32)
        far = ~np.isfinite(depth) | (depth >= self.far_plane * 0.999)
        sky = far
        if self.sky_source != "depth":
            seg = cv2.imread(str(self.semantic_path(path)), cv2.IMREAD_UNCHANGED)
            if seg is not None and seg.ndim == 3 and seg.shape[2] == 4:
                labels = seg[..., 3]
                if labels.shape != depth.shape:
                    labels = cv2.resize(labels, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST)
                semantic = labels == OMNI360_SKY_CLASS_ID
                sky = semantic if self.sky_source == "semantic" else (far | semantic)
            elif self.sky_source == "semantic":
                raise RuntimeError(f"Missing or non-RGBA segmentation for {path}")
        depth = np.where(sky | far, 0.0, depth).astype(np.float32)
        return depth, sky


def check_convention(dataset: PanoSequenceDataset, pairs: int = 5, seed: int = 0,
                     min_baseline: float = 0.0) -> list[float]:
    """Median relative depth error after reprojecting frame i into a neighbour j (no augmentation).

    ``j`` is the nearest frame at least ``min_baseline`` metres away (default 0: the nearest
    frame).  Near-duplicate pairs barely separate right from wrong conventions, so a few
    metres of baseline make the check discriminative.
    """

    rng = np.random.default_rng(seed)
    errors = []
    for _ in range(pairs):
        cap = dataset.captures[int(rng.integers(0, len(dataset.captures)))]
        i = int(rng.integers(0, len(cap["rgb"]) - 1))
        dist = np.linalg.norm(cap["centers"] - cap["centers"][i], axis=1)
        dist[i] = np.inf
        dist[dist < float(min_baseline)] = np.inf
        if not np.isfinite(dist).any():
            continue
        j = int(np.argmin(dist))
        di, dj = dataset._read_depth(cap["depth"][i]), dataset._read_depth(cap["depth"][j])
        h, w = dj.shape
        di = cv2.resize(di, (w, h), interpolation=cv2.INTER_NEAREST)
        rays = erp_ray_grid(h, w)
        ok = (di > dataset.min_depth) & (di < dataset.max_depth)
        pts = rays[ok] * di[ok, None]
        world = pts @ cap["c2w"][i][:3, :3].T + cap["c2w"][i][:3, 3]
        local = (world - cap["c2w"][j][:3, 3]) @ cap["c2w"][j][:3, :3]
        rng_j = np.linalg.norm(local, axis=1)
        u, v = rays_to_erp_pixels(local, h, w)
        ui = np.clip(np.round(u).astype(int) % w, 0, w - 1)
        vi = np.clip(np.round(v).astype(int), 0, h - 1)
        target = dj[vi, ui]
        good = (target > dataset.min_depth) & (target < dataset.max_depth)
        rel = np.abs(rng_j[good] - target[good]) / target[good]
        errors.append(float(np.median(rel)))
    return errors


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check pose/ERP conventions of the training datasets.")
    parser.add_argument("--par-root", nargs="*", default=[])
    parser.add_argument("--holo-root", default=None)
    args = parser.parse_args()
    if args.par_root:
        ds = ParAirsim360(args.par_root, resolution=[[1008, 504]], frame_num=4, mode="test")
        print("PAR median rel depth err", np.round(check_convention(ds), 4))
    if args.holo_root:
        ds = Holo360DCache(args.holo_root, resolution=[[1008, 504]], frame_num=4, mode="test")
        print("Holo360D median rel depth err", np.round(check_convention(ds), 4))
