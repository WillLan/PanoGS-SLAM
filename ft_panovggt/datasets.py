"""ERP datasets in PanoVGGT's official training format (``BaseDataset.get_data``).

Each sample is a window of ``img_per_seq`` panoramas with GT depth and c2w
poses, processed by PanoVGGT's own ``process_one_image`` (official per-frame
pitch/yaw/roll ERP rotation augmentation, camera/world point maps, validity).

Window sampling: with probability ``temporal_prob`` the frames are drawn from a
random span of ``img_per_seq..max_span`` consecutive frames (default up to 16,
so neighbouring views are several frames apart); otherwise from the spatial
nearest neighbours of a random anchor (PAR/ue58 captures teleport between
waypoints, so temporal neighbours are not always close).
"""

from __future__ import annotations

import csv
import math
import os
import random
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from ft_panovggt.bootstrap import setup_panovggt  # noqa: E402

setup_panovggt()

from panovggt.Projection import EquirecRotate  # noqa: E402
from training.data.base_dataset import BaseDataset  # noqa: E402
from training.data.datasets.panocity import PanoCityDataset  # noqa: E402

cv2.setNumThreads(1)

P_BODY_TO_CAM = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
M_NED_TO_ENU = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
HOLO360D_CAM_FROM_PROJECT = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def par_captures(roots, captures=None) -> list[dict]:
    out = []
    for root in ([roots] if isinstance(roots, (str, Path)) else roots):
        root = Path(str(root))
        for cap_dir in sorted(p for p in root.iterdir() if (p / "poses.csv").is_file()):
            if captures is not None and cap_dir.name not in captures:
                continue
            rgb, depth, c2w = [], [], []
            for row in csv.DictReader((cap_dir / "poses.csv").open()):
                frame = f"{int(row['frame_idx']):06d}"
                yaw = 2.0 * math.atan2(float(row["qz_ned_body2world"]), float(row["qw_ned_body2world"]))
                rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
                pose = np.eye(4)
                pose[:3, :3] = M_NED_TO_ENU @ rz @ P_BODY_TO_CAM.T
                pose[:3, 3] = [float(row["x_enu"]), float(row["y_enu"]), float(row["z_enu"])]
                rgb.append(str(cap_dir / "rgb" / f"frame_{frame}.png"))
                depth.append(str(cap_dir / "depth" / f"frame_{frame}.exr"))
                c2w.append(pose)
            c2w = np.stack(c2w)
            out.append(dict(name=f"{root.name}/{cap_dir.name}", rgb=rgb, depth=depth, c2w=c2w, kind="par"))
    return out


def holo_captures(cache_root, raw_root, split="train", raw_stride=2, scenes=None, raw_fallback=False) -> list[dict]:
    out = []
    for scene_dir in sorted(p for p in (Path(raw_root) / split).iterdir() if (p / "rgb").is_dir()):
        if scenes is not None and scene_dir.name not in scenes:
            continue
        poses = {}
        for line in (scene_dir / "poses" / "pose.txt").read_text().splitlines()[1:]:
            fields = line.split()
            if len(fields) < 13:
                continue
            pose = np.eye(4)
            pose[:3, :3] = np.array([float(v) for v in fields[4:13]]).reshape(3, 3).T @ HOLO360D_CAM_FROM_PROJECT
            pose[:3, 3] = [float(v) for v in fields[1:4]]
            poses[Path(fields[0]).stem] = pose
        frames = sorted((scene_dir / "rgb").glob("*.jpg"), key=lambda p: (float(p.stem), p.name))[:: max(1, raw_stride)]
        cache = Path(cache_root) / split / scene_dir.name
        frames = [f for f in frames if f.stem in poses]
        if not raw_fallback:
            # frames the cache tool could not decode (corrupt source EXR) are absent
            frames = [f for f in frames if (cache / "depth" / f"{f.stem}.png").is_file()]
        if not frames:
            continue
        out.append(dict(
            name=f"holo/{scene_dir.name}",
            rgb=[str(cache / "rgb" / f"{f.stem}.jpg") for f in frames],
            depth=[str(cache / "depth" / f"{f.stem}.png") for f in frames],
            raw=[(str(f), str(scene_dir / "depth" / "mesh_depth" / f"{f.stem}.exr"), str(scene_dir / "mask" / f"{f.stem}.jpg")) for f in frames],
            c2w=np.stack([poses[f.stem] for f in frames]),
            kind="holo",
        ))
    return out


class PanoSeqDataset(BaseDataset):
    def __init__(
        self,
        common_conf,
        kind: str,
        split: str = "train",
        data_root=None,
        cache_root: str | None = None,
        raw_root: str | None = None,
        raw_fallback: bool = False,
        len_train: int = 100000,
        len_test: int = 1000,
        holdout_every: int = 0,
        temporal_prob: float = 0.5,
        max_span: int = 16,
        knn_pool: int = 24,
        depth_max: float = 500.0,
        augmentation: dict | None = None,
        target_resolution=(518, 1036),
    ):
        super().__init__(common_conf=common_conf)
        self.training = bool(common_conf.training) and split == "train"
        self.split = split
        self.dataset_length = int(len_train if split == "train" else len_test)
        self.augmentation = augmentation if augmentation is not None else common_conf.augs
        self.temporal_prob = float(temporal_prob)
        self.max_span = int(max_span)
        self.knn_pool = int(knn_pool)
        self.depth_max = float(depth_max)
        self.target_resolution = tuple(int(v) for v in target_resolution)
        self._equi_cache = {}
        if kind == "par":
            caps = par_captures(data_root)
        elif kind == "holo":
            caps = holo_captures(cache_root, raw_root, split="train", raw_fallback=raw_fallback)
        else:
            raise ValueError(f"Unknown dataset kind {kind!r}")
        if holdout_every > 0:
            caps = [c for i, c in enumerate(caps) if (i % holdout_every == 0) == (split != "train")]
        self.captures = [c for c in caps if len(c["rgb"]) >= 2]
        self.frame_offsets = np.cumsum([len(c["rgb"]) for c in self.captures])
        print(f"[PanoSeqDataset] {kind} {split}: captures={len(self.captures)} frames={int(self.frame_offsets[-1]) if len(self.captures) else 0}", flush=True)

    def __len__(self) -> int:
        return self.dataset_length

    _get_equi_rotate = PanoCityDataset._get_equi_rotate
    _prepare_augmentation_params = PanoCityDataset._prepare_augmentation_params
    _c2w_to_w2c = staticmethod(PanoCityDataset._c2w_to_w2c)

    def _sample_ids(self, cap: dict, n: int) -> list[int]:
        count = len(cap["rgb"])
        if random.random() < self.temporal_prob or count <= n:
            span = random.randint(min(n, count), max(min(n, count), min(self.max_span, count)))
            start = random.randint(0, count - span)
            ids = sorted(random.sample(range(start, start + span), min(n, span)))
            while len(ids) < n:
                ids.append(random.choice(ids))
            return ids
        centers = cap["c2w"][:, :3, 3]
        anchor = random.randrange(count)
        dist = np.linalg.norm(centers - centers[anchor], axis=1)
        dist[anchor] = np.inf
        pool = np.argsort(dist)[: min(self.knn_pool, count - 1)]
        weights = 1.0 / (1.0 + np.arange(len(pool)))
        chosen = np.random.choice(pool, size=n - 1, replace=len(pool) < n - 1, p=weights / weights.sum())
        return [anchor, *[int(c) for c in chosen]]

    def _read(self, cap: dict, idx: int):
        h, w = self.target_resolution
        rgb_path, depth_path = cap["rgb"][idx], cap["depth"][idx]
        if cap["kind"] == "holo" and not os.path.exists(depth_path):
            from tools.prepare_holo360d_cache import resize_depth

            raw_rgb, raw_depth, raw_mask = cap["raw"][idx]
            image = cv2.imread(raw_rgb, cv2.IMREAD_COLOR)
            depth = cv2.imread(raw_depth, cv2.IMREAD_UNCHANGED)
            mask = cv2.imread(raw_mask, cv2.IMREAD_UNCHANGED)
            depth = (depth[..., 0] if depth.ndim == 3 else depth).astype(np.float32)
            mask = mask[..., 0] if mask.ndim == 3 else mask
            valid = (mask >= 128) & np.isfinite(depth) & (depth > 0) & (depth < self.depth_max)
            depth = resize_depth(depth, valid, w, h, edge_ratio=1.05, min_valid_fraction=0.999)
        else:
            image = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
            depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
            if depth is None or image is None:
                raise IOError(f"Cannot read {rgb_path} / {depth_path}")
            depth = (depth[..., 0] if depth.ndim == 3 else depth).astype(np.float32)
            if cap["kind"] == "holo":
                depth = depth / 1000.0  # cache stores uint16 millimetres, 0 = invalid
            else:
                depth[depth >= 999.0] = 0.0  # AirSim sky / out-of-range sentinel
            if depth.shape != (h, w):
                depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
        if image.shape[:2] != (h, w):
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1) / 255.0
        depth[~np.isfinite(depth)] = 0.0
        return image, depth[None]

    def get_data(self, seq_index=None, img_per_seq=None, seq_name=None, ids=None, aspect_ratio=1.0):
        error = None
        for _ in range(8):  # an unreadable frame must not kill a multi-hour run
            try:
                return self._get_window(int(img_per_seq or 4))
            except Exception as exc:
                error = exc
                print(f"[PanoSeqDataset] resampling after read error: {exc}", flush=True)
        raise RuntimeError(f"PanoSeqDataset failed 8 times in a row: {error}")

    def _get_window(self, n: int):
        frame = random.randrange(int(self.frame_offsets[-1]))
        cap = self.captures[int(np.searchsorted(self.frame_offsets, frame, side="right"))]
        ids = self._sample_ids(cap, n)
        shape = self.target_resolution
        equi_rotate = self._get_equi_rotate(shape[0])
        batch = {k: [] for k in ["images", "depths", "extrinsics", "cam_points", "world_points", "point_masks", "original_sizes"]}
        for idx in ids:
            image, depth = self._read(cap, idx)
            out = self.process_one_image(
                image=image,
                depth_map=depth,
                extrinsic_w2c=self._c2w_to_w2c(cap["c2w"][idx].astype(np.float32)),
                shape=shape,
                equi_rotate=equi_rotate,
                R_delta=self._prepare_augmentation_params(),
                depth_max=self.depth_max,
            )
            batch["images"].append(out["rgb"])
            batch["depths"].append(out["depth_tensor"])
            batch["extrinsics"].append(out["extrinsic"])
            batch["cam_points"].append(out["cam_coords"])
            batch["world_points"].append(out["world_coords"])
            batch["point_masks"].append(out["valid_mask"])
            batch["original_sizes"].append(np.array(shape))
        return {"seq_name": cap["name"], "ids": ids, "frame_num": len(ids), **batch}
