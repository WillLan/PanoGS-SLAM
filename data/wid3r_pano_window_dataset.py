"""Window dataset with GT geometry on top of the Wid3R fine-tuning loaders.

Wraps the ERP sequence datasets of ``training/wid3r_pano/datasets.py``
(``ParAirsim360`` for PAR / ue58, ``Holo360DCache`` for Holo360D,
``Omni360Scene`` for Omni360-Scene) without
duplicating their readers, pose conventions or SO(3) augmentation.  Each item
is one window of ``views_per_sample`` panoramas with

* ``images``     Vx3xHxW in [0, 1]
* ``depths``     VxHxW GT Euclidean ray depth (0 where invalid)
* ``valid``      VxHxW bool GT validity
* ``poses_c2w``  Vx4x4 GT camera-to-world, re-anchored so view 0 is identity
* ``frame_ids``  V long (unique per window, only used as Gaussian-head ids)
* ``sky``        VxHxW bool sky label (PAR/ue58 depth sentinel, Omni360 far plane /
  semantic sky) and
  ``sky_known`` (False for sources without sky labels, e.g. Holo360D).

Optional global context (``context_windows=K > 0``; default 0 = off): the
source samples one sequence of ``V + K * (V - context_overlap)`` frames that
is split into ``K`` earlier context windows followed by the current window
(consecutive windows share ``context_overlap`` frames, like SLAM chunks).
The keys above then describe the current (last) window, and the item also
carries ``context_images`` KxVx3xHxW, ``context_depths`` / ``context_valid``
/ ``context_sky`` KxVxHxW, ``context_frame_ids`` KxV and
``context_poses_c2w`` KxVx4x4.  All poses are re-anchored to the current
window's view 0, so ``context_poses_c2w`` holds the GT pose of every context
view in the current window frame.

Sampling is driven by a per-item ``numpy`` generator seeded with
``(seed, epoch, index)`` so DataLoader workers and DDP ranks never repeat the
Wid3R ``BaseDataset`` RNG stream.  The Wid3R repository is imported lazily
(``WID3R_ROOT`` or ``wid3r_root``), so unit tests can inject fake sources.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

_SOURCE_CLASSES = ("ParAirsim360", "Holo360DCache", "Omni360Scene")


@dataclass
class WindowSource:
    name: str
    dataset: Any
    weight: float


def _resolve_source_class(name: str, wid3r_root: str | None):
    if name not in _SOURCE_CLASSES:
        raise ValueError(f"Unsupported Wid3R window source class {name!r}; expected one of {_SOURCE_CLASSES}.")
    from training.wid3r_pano.bootstrap import setup_wid3r

    setup_wid3r(wid3r_root)
    from training.wid3r_pano import datasets as wid3r_pano_datasets

    return getattr(wid3r_pano_datasets, name)


class Wid3RPanoWindowDataset(Dataset):
    """Weighted mixture of Wid3R ERP sequence datasets returning GT windows."""

    def __init__(
        self,
        sources: Sequence[WindowSource],
        *,
        length: int,
        image_size: tuple[int, int],
        views_per_sample: int = 4,
        seed: int = 1234,
        split: str = "train",
        anchor_first_view: bool = True,
        max_retries: int = 5,
        context_windows: int = 0,
        context_overlap: int = 1,
    ) -> None:
        if not sources:
            raise ValueError("Wid3RPanoWindowDataset needs at least one source.")
        self.sources = list(sources)
        weights = np.asarray([max(0.0, float(src.weight)) for src in self.sources], dtype=np.float64)
        if weights.sum() <= 0:
            raise ValueError("Wid3R window source weights must have a positive sum.")
        self.weights = weights / weights.sum()
        self.length = int(length)
        self.height, self.width = (int(v) for v in image_size)
        self.views = int(views_per_sample)
        self.seed = int(seed)
        self.split = str(split)
        self.anchor_first_view = bool(anchor_first_view)
        self.max_retries = max(1, int(max_retries))
        self.context_windows = int(context_windows)
        self.context_overlap = int(context_overlap)
        if self.context_windows < 0:
            raise ValueError("context_windows must be non-negative.")
        if self.context_windows > 0 and not 0 <= self.context_overlap < self.views:
            raise ValueError("context_overlap must be in [0, views_per_sample).")
        self.epoch = 0

    @property
    def frames_per_item(self) -> int:
        """Frames each source must return: current window plus context windows."""

        return frames_per_item(self.views, self.context_windows, self.context_overlap)

    def window_frame_indices(self) -> list[list[int]]:
        """Sequence positions of the K context windows followed by the current one."""

        stride = self.views - self.context_overlap if self.context_windows > 0 else self.views
        return [
            list(range(k * stride, k * stride + self.views))
            for k in range(self.context_windows + 1)
        ]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.length

    def _rng(self, index: int, attempt: int) -> np.random.Generator:
        epoch = self.epoch if self.split == "train" else 0
        return np.random.default_rng([self.seed, epoch, int(index), int(attempt)])

    def __getitem__(self, index: int) -> dict[str, Any]:
        error: Exception | None = None
        for attempt in range(self.max_retries):
            rng = self._rng(index, attempt)
            source = self.sources[int(rng.choice(len(self.sources), p=self.weights))]
            try:
                views = source.dataset._get_views(int(rng.integers(0, 2**31 - 1)), (self.width, self.height), rng)
                return self._pack(views, source.name, index)
            except Exception as exc:  # corrupt frame: resample like Wid3R BaseDataset
                error = exc
        raise RuntimeError(f"Wid3R window {index} failed after {self.max_retries} attempts") from error

    def _pack(self, views: list[dict[str, Any]], source_name: str, index: int) -> dict[str, Any]:
        if len(views) != self.frames_per_item:
            raise ValueError(
                f"Source {source_name} returned {len(views)} views, expected {self.frames_per_item}."
            )
        images = torch.stack([torch.as_tensor(view["img"]).float() for view in views])
        if tuple(images.shape[-2:]) != (self.height, self.width):
            raise ValueError(f"Source image size {tuple(images.shape[-2:])} != {(self.height, self.width)}.")
        depths = torch.stack([torch.as_tensor(np.asarray(view["depthmap"], dtype=np.float32)) for view in views])
        valid = torch.stack([torch.as_tensor(np.asarray(view["valid_mask"], dtype=bool)) for view in views])
        valid = valid & (depths > 0) & torch.isfinite(depths)
        depths = torch.where(valid, depths, torch.zeros_like(depths))
        c2w = np.stack([np.asarray(torch.as_tensor(view["camera_pose"]).double().numpy()) for view in views])
        windows = self.window_frame_indices()
        current = windows[-1]
        if self.anchor_first_view:
            c2w = np.linalg.inv(c2w[current[0]])[None] @ c2w
        sky_known = all("sky_mask" in view for view in views)
        if sky_known:
            sky = torch.stack([torch.as_tensor(np.asarray(view["sky_mask"], dtype=bool)) for view in views])
        else:
            sky = torch.zeros_like(valid)
        images = images.clamp(0.0, 1.0)
        poses = torch.from_numpy(c2w).float()
        frame_ids = torch.arange(len(views), dtype=torch.long) + int(index) * 1000
        item = {
            "images": images[current],
            "depths": depths[current],
            "valid": valid[current],
            "poses_c2w": poses[current],
            "frame_ids": frame_ids[current],
            "sky": sky[current],
            "sky_known": bool(sky_known),
            "dataset": str(views[0].get("dataset", source_name)),
            "source": source_name,
            "files": [str(views[i].get("filepath", "")) for i in current],
        }
        if self.context_windows > 0:
            context = torch.as_tensor(windows[:-1], dtype=torch.long)
            item.update(
                {
                    "context_images": images[context],
                    "context_depths": depths[context],
                    "context_valid": valid[context],
                    "context_poses_c2w": poses[context],
                    "context_frame_ids": frame_ids[context],
                    "context_sky": sky[context],
                }
            )
        return item


_CONTEXT_KEYS = (
    "context_images",
    "context_depths",
    "context_valid",
    "context_poses_c2w",
    "context_frame_ids",
    "context_sky",
)


def frames_per_item(views: int, context_windows: int = 0, context_overlap: int = 1) -> int:
    """Sequence length of one current window plus ``context_windows`` earlier ones."""

    views, context_windows = int(views), int(context_windows)
    if context_windows <= 0:
        return views
    return views + context_windows * (views - int(context_overlap))


def wid3r_window_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("Cannot collate an empty Wid3R window batch.")
    out: dict[str, Any] = {}
    for key in ("images", "depths", "valid", "poses_c2w", "frame_ids", "sky"):
        out[key] = torch.stack([sample[key] for sample in batch])
    present = [key in sample for sample in batch for key in _CONTEXT_KEYS]
    if any(present):
        if not all(present):
            raise ValueError("Cannot collate Wid3R windows with and without global context.")
        for key in _CONTEXT_KEYS:
            out[key] = torch.stack([sample[key] for sample in batch])
    out["sky_known"] = torch.tensor([bool(sample["sky_known"]) for sample in batch])
    for key in ("dataset", "source", "files"):
        out[key] = [sample[key] for sample in batch]
    out["scene_ids"] = list(out["dataset"])
    return out


def build_wid3r_window_dataset(
    config: dict[str, Any],
    *,
    split: str,
    image_size: tuple[int, int],
    seed: int = 1234,
) -> Wid3RPanoWindowDataset:
    """Build from a ``dataset`` config block with ``kind: wid3r_pano``.

    ``sources``: list of ``{name, class, weight, kwargs, train_kwargs,
    val_kwargs}``; ``class`` is ``ParAirsim360``, ``Holo360DCache`` or
    ``Omni360Scene``.  The validation split uses ``mode: test`` (no
    rotation/colour augmentation) and the sources' hold-out: ``holdout_every``,
    or the manifest split when a source has ``manifest_root``.  Raises ``ValueError`` when the
    split has no sources (callers treat that as "no validation").
    """

    split = str(split)
    views = int(config.get("views_per_sample", 4))
    context_windows = int(config.get("context_windows", 0) or 0)
    context_overlap = int(config.get("context_overlap", 1))
    height, width = (int(v) for v in image_size)
    entries = list(config.get("sources", []) or [])
    if split != "train":
        entries = [entry for entry in entries if entry.get("val", True)]
    if not entries:
        raise ValueError(f"No Wid3R window sources configured for split {split!r}.")
    lengths = dict(config.get("length", {}) or {})
    length = int(lengths.get(split, lengths.get("val", 64) if split != "train" else 100000))
    wid3r_root = config.get("wid3r_root")
    sources = []
    for entry in entries:
        cls = _resolve_source_class(str(entry["class"]), wid3r_root)
        kwargs = dict(entry.get("kwargs", {}) or {})
        kwargs.update(dict(entry.get("train_kwargs" if split == "train" else "val_kwargs", {}) or {}))
        kwargs.setdefault("frame_num", frames_per_item(views, context_windows, context_overlap))
        kwargs.setdefault("mode", "train" if split == "train" else "test")
        kwargs.setdefault("epoch_length", 1)  # rng-driven, frame-weighted capture choice
        kwargs["resolution"] = [[width, height]]
        sources.append(
            WindowSource(
                name=str(entry.get("name", entry["class"])),
                dataset=cls(**kwargs),
                weight=float(entry.get("weight", 1.0)),
            )
        )
    return Wid3RPanoWindowDataset(
        sources,
        length=length,
        image_size=(height, width),
        views_per_sample=views,
        seed=int(seed) + (0 if split == "train" else 7919),
        split=split,
        anchor_first_view=bool(config.get("anchor_first_view", True)),
        context_windows=context_windows,
        context_overlap=context_overlap,
    )
