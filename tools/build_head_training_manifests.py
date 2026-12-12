"""Per-sequence training manifests for the Gaussian head / refiner retraining.

For every training sequence (Holo360D train scenes, Omni360-Scene CityPark / DTW / NYC) this
writes ``<out>/<source>/<sequence>.json`` with, per frame: the camera-to-world pose (project
convention), the median valid depth, the valid-pixel ratio, the sky ratio (``null`` for
Holo360D, which has no sky labels) and the hold-out ``split`` (``train`` / ``val`` /
``guard``) taken from the split file (``configs/data_splits/head_refiner_training_v1.yaml``).
The baseline / median-depth parallax that the head's held-out-view sampler needs follows
from ``c2w`` and ``median_depth``.  ``<out>/index.json`` summarises frame counts per split.

The evaluation datasets (OB3D, RaR, Holo360D test) are rejected: the split file lists them
under ``forbidden`` and every sequence name and frame path is checked before writing.

    WID3R_ROOT=... python tools/build_head_training_manifests.py \
        --split-file configs/data_splits/head_refiner_training_v1.yaml \
        --omni-root .../PanoGS-SLAM_data/Omni360-Scene \
        --holo-cache-root .../PanoGS-SLAM_data/Holo360D_1008x504 \
        --out .../PanoGS-SLAM_data/manifests --workers 32
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SPLITS = ("train", "val", "guard")


def load_split(path: str | os.PathLike) -> dict:
    with open(path) as handle:
        return yaml.safe_load(handle)


def forbidden_names(split_cfg: dict) -> set[str]:
    forbidden = split_cfg.get("forbidden", {}) or {}
    names: set[str] = set()
    for key, values in forbidden.items():
        if key != "path_markers":
            names.update(str(v) for v in values or [])
    return names


def check_no_forbidden(split_cfg: dict, sequences: Iterable[tuple[str, Iterable[str]]]) -> None:
    """Raise if a sequence name or any frame path refers to an evaluation dataset.

    ``sequences``: ``(sequence_name, frame_paths)`` pairs.
    """

    names = forbidden_names(split_cfg)
    markers = [str(m) for m in (split_cfg.get("forbidden", {}) or {}).get("path_markers", []) or []]
    for name, paths in sequences:
        if str(name) in names or str(name).split("/")[-1] in names:
            raise ValueError(f"Sequence {name!r} is an evaluation scene and must not be used for training.")
        for path in paths:
            parts = set(Path(str(path)).parts)
            if parts & names:
                raise ValueError(f"Frame path {path!r} of {name!r} lies in an evaluation scene.")
            hit = [m for m in markers if m in str(path)]
            if hit:
                raise ValueError(f"Frame path {path!r} of {name!r} matches forbidden marker(s) {hit}.")


def check_split_file(split_cfg: dict) -> None:
    """Static checks of the split file itself (no data needed)."""

    names = forbidden_names(split_cfg)
    holo = split_cfg.get("holo360d", {}) or {}
    train, val = set(holo.get("train_scenes", []) or []), set(holo.get("val_scenes", []) or [])
    if train & val:
        raise ValueError(f"Holo360D scenes in both train and val: {sorted(train & val)}")
    bad = (train | val) & names
    if bad:
        raise ValueError(f"Holo360D training/validation scenes include evaluation scenes: {sorted(bad)}")
    bad = set((split_cfg.get("omni360", {}) or {})) & names
    if bad:
        raise ValueError(f"Omni360 scenes include evaluation scenes: {sorted(bad)}")


def _guard(split: list[str], centers: np.ndarray, radius: float) -> list[str]:
    val = np.flatnonzero(np.asarray(split) == "val")
    if radius <= 0 or val.size == 0:
        return split
    out = list(split)
    val_centers = centers[val]
    for start in range(0, len(centers), 2048):
        chunk = centers[start:start + 2048]
        d2 = ((chunk[:, None, :] - val_centers[None, :, :]) ** 2).sum(-1).min(axis=1)
        for k in np.flatnonzero(d2 < radius * radius):
            if out[start + k] == "train":
                out[start + k] = "guard"
    return out


def assign_omni360_split(scene_cfg: dict, centers: np.ndarray, ue_xy: np.ndarray) -> list[str]:
    """Per-frame split for one Omni360 scene (frames in manifest order).

    ``val_frame_fraction: [a, b]`` holds out the contiguous frame interval
    ``[floor(a*n), floor(b*n))``; ``val_box_ue_m: {x: [..], y: [..]}`` holds out the frames
    whose UE world (x, y) in metres lies in the box.  Training frames within
    ``guard_radius_m`` of any validation camera centre become ``guard``.
    """

    n = len(centers)
    split = ["train"] * n
    if "val_frame_fraction" in scene_cfg:
        a, b = (float(v) for v in scene_cfg["val_frame_fraction"])
        lo, hi = int(np.floor(a * n)), int(np.floor(b * n))
        for k in range(lo, hi):
            split[k] = "val"
    elif "val_box_ue_m" in scene_cfg:
        box = scene_cfg["val_box_ue_m"]
        (x0, x1), (y0, y1) = box["x"], box["y"]
        inside = (ue_xy[:, 0] >= x0) & (ue_xy[:, 0] < x1) & (ue_xy[:, 1] >= y0) & (ue_xy[:, 1] < y1)
        for k in np.flatnonzero(inside):
            split[k] = "val"
    else:
        raise ValueError(f"Omni360 scene config needs val_frame_fraction or val_box_ue_m: {scene_cfg}")
    return _guard(split, centers, float(scene_cfg.get("guard_radius_m", 0.0)))


def frame_stats(depth: np.ndarray, sky: np.ndarray | None, min_depth: float, max_depth: float) -> dict:
    valid = np.isfinite(depth) & (depth > min_depth) & (depth < max_depth)
    return dict(
        median_depth=float(np.median(depth[valid])) if valid.any() else None,
        valid_ratio=float(valid.mean()),
        sky_ratio=None if sky is None else float(np.asarray(sky, dtype=bool).mean()),
    )


_DATASET = None  # set in the parent before forking the pool


def _stats_worker(task: tuple[str, bool]) -> dict:
    path, with_sky = task
    ds = _DATASET
    try:
        if with_sky:
            depth, sky = ds._read_depth_and_sky(path)
        else:
            depth, sky = ds._read_depth(path), None
        return frame_stats(depth, sky, ds.min_depth, ds.max_depth)
    except Exception as exc:  # unreadable frame: recorded and excluded from every split
        return dict(error=f"{type(exc).__name__}: {exc}")


def _frames(cap: dict, data_root: Path, stats: list[dict], split: list[str]) -> list[dict]:
    frames = []
    for k in range(len(cap["rgb"])):
        st = stats[k]
        entry = dict(
            id=str(cap.get("frame_ids", [Path(p).stem for p in cap["rgb"]])[k]),
            rgb=os.path.relpath(cap["rgb"][k], data_root),
            depth=os.path.relpath(cap["depth"][k], data_root),
            c2w=np.round(cap["c2w"][k], 6).tolist(),
            median_depth=st.get("median_depth"),
            valid_ratio=st.get("valid_ratio"),
            sky_ratio=st.get("sky_ratio"),
            split=split[k] if "error" not in st else "guard",
        )
        if "error" in st:
            entry["error"] = st["error"]
        frames.append(entry)
    return frames


def _write(out: Path, source: str, sequence: str, payload: dict) -> dict:
    path = out / source / f"{sequence}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)
    counts = {s: sum(f["split"] == s for f in payload["frames"]) for s in SPLITS}
    errors = sum("error" in f for f in payload["frames"])
    return dict(source=source, sequence=sequence, frames=len(payload["frames"]), errors=errors, **counts)


def _compute_stats(ds, cap: dict, with_sky: bool, workers: int) -> list[dict]:
    global _DATASET
    _DATASET = ds
    tasks = [(p, with_sky) for p in cap["depth"]]
    with Pool(max(1, workers)) as pool:
        return pool.map(_stats_worker, tasks, chunksize=16)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split-file", type=Path, default=REPO / "configs/data_splits/head_refiner_training_v1.yaml")
    parser.add_argument("--omni-root", type=Path, default=None)
    parser.add_argument("--omni-pose-root", type=Path, default=None)
    parser.add_argument("--omni-scenes", nargs="*", default=None)
    parser.add_argument("--holo-cache-root", type=Path, default=None)
    parser.add_argument("--holo-scenes", nargs="*", default=None, help="subset (default: all in the split file)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--wid3r-root", default=os.environ.get("WID3R_ROOT"))
    args = parser.parse_args()

    split_cfg = load_split(args.split_file)
    check_split_file(split_cfg)
    split_sha = hashlib.sha256(args.split_file.read_bytes()).hexdigest()
    from training.wid3r_pano.bootstrap import setup_wid3r

    setup_wid3r(args.wid3r_root)
    from training.wid3r_pano.datasets import M_PROJECT_TO_UE, Holo360DCache, Omni360Scene

    common = dict(frame_num=2, mode="test", resolution=[[64, 32]], rotation_aug=False, color_jitter=0.0)
    summary = []
    if args.omni_root is not None:
        omni_cfg = split_cfg.get("omni360", {}) or {}
        for scene in args.omni_scenes or list(omni_cfg):
            if args.skip_existing and (args.out / "omni360" / f"{scene}.json").is_file():
                continue
            ds = Omni360Scene(args.omni_root, scenes=[scene], pose_root=args.omni_pose_root, **common)
            if not ds.captures:
                print(f"omni360 {scene}: no frames found, skipped", flush=True)
                continue
            cap = ds.captures[0]
            check_no_forbidden(split_cfg, [(scene, cap["rgb"] + cap["depth"])])
            ue_xy = (cap["centers"] @ M_PROJECT_TO_UE.T)[:, :2]
            split = assign_omni360_split(omni_cfg[scene], cap["centers"], ue_xy)
            stats = _compute_stats(ds, cap, True, args.workers)
            payload = dict(source="omni360", sequence=scene, temporal=bool(cap.get("temporal", True)),
                           split_file=str(args.split_file.name), split_sha256=split_sha,
                           sky_source=ds.sky_source, far_plane=ds.far_plane,
                           min_depth=ds.min_depth, max_depth=ds.max_depth,
                           frames=_frames(cap, args.omni_root, stats, split))
            summary.append(_write(args.out, "omni360", scene, payload))
            print(summary[-1], flush=True)
    if args.holo_cache_root is not None:
        holo_cfg = split_cfg.get("holo360d", {}) or {}
        raw_split = holo_cfg.get("raw_split", "train")
        roles = {s: "train" for s in holo_cfg.get("train_scenes", [])}
        roles.update({s: "val" for s in holo_cfg.get("val_scenes", [])})
        for scene in args.holo_scenes or sorted(roles):
            if args.skip_existing and (args.out / "holo360d" / f"{scene}.json").is_file():
                continue
            if not (args.holo_cache_root / raw_split / scene / "depth").is_dir():
                print(f"holo360d {scene}: not cached yet, skipped", flush=True)
                continue
            ds = Holo360DCache(args.holo_cache_root, split=raw_split, scenes=[scene], **common)
            if not ds.captures:
                print(f"holo360d {scene}: no cached frames, skipped", flush=True)
                continue
            cap = ds.captures[0]
            check_no_forbidden(split_cfg, [(scene, cap["rgb"] + cap["depth"])])
            stats = _compute_stats(ds, cap, False, args.workers)
            payload = dict(source="holo360d", sequence=scene, raw_split=raw_split, temporal=True,
                           split_file=str(args.split_file.name), split_sha256=split_sha,
                           min_depth=ds.min_depth, max_depth=ds.max_depth,
                           frames=_frames(cap, args.holo_cache_root, stats, [roles[scene]] * len(cap["rgb"])))
            summary.append(_write(args.out, "holo360d", scene, payload))
            print(summary[-1], flush=True)
    index_path = args.out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else {"sequences": {}}
    for row in summary:
        index["sequences"][f"{row['source']}/{row['sequence']}"] = row
    index.update(split_file=str(args.split_file.name), split_sha256=split_sha)
    args.out.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=1, sort_keys=True))
    print(f"wrote {len(summary)} manifests; index {index_path}", flush=True)


if __name__ == "__main__":
    main()
