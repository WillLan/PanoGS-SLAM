"""Check pose / depth conventions of the head-training sources by GT-depth reprojection.

For frame pairs (i, j) with a baseline in ``[--min-baseline, --max-baseline]`` metres, the
depth of i is lifted to 3D with the dataset's own reader and ``c2w`` (project convention),
moved into j and compared with j's depth at the reprojected ERP pixel.  The median relative
depth error is reported per pair and overall, for two depth hypotheses:

* ``ray``: the stored value is the Euclidean range along the pixel ray (what the training
  code assumes);
* ``cube_planar``: the stored value is planar depth of the cube face the ray falls in
  (``range * max(|x|,|y|,|z|)`` of the unit ray), i.e. an ERP stitched from planar cube-map
  depth.

A correct convention gives ~0.01; a wrong pose convention or the wrong depth hypothesis
gives clearly larger errors (the gap is largest for pixels near the cube-face corners).

    WID3R_ROOT=... python tools/check_training_data_conventions.py omni360 \
        --root .../Omni360-Scene --scene CityPark --pairs 12 --max-baseline 15
    WID3R_ROOT=... python tools/check_training_data_conventions.py holo360d \
        --root .../Holo360D_1008x504 --scene Indoor_003 --pairs 12
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

HYPOTHESES = ("ray", "cube_planar")


def erp_rays(height: int, width: int) -> np.ndarray:
    """Unit rays of the ERP pixel centres (project convention: +X right, +Y down, +Z forward)."""

    lon = ((np.arange(width) + 0.5) / width * 2.0 - 1.0) * np.pi
    lat = ((np.arange(height) + 0.5) / height - 0.5) * np.pi
    lon, lat = np.meshgrid(lon, lat)
    return np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)


def to_range(value: np.ndarray, rays: np.ndarray, hypothesis: str) -> np.ndarray:
    """Range along the ray for a stored depth ``value`` under ``hypothesis``."""

    if hypothesis == "ray":
        return value
    if hypothesis == "cube_planar":
        return value / np.abs(rays).max(axis=-1)
    raise ValueError(hypothesis)


def pair_error(depth_i: np.ndarray, depth_j: np.ndarray, c2w_i: np.ndarray, c2w_j: np.ndarray,
               hypothesis: str, *, min_depth: float, max_depth: float,
               eval_max_depth: float | None = None, inlier_tol: float = 0.02) -> tuple[float, int, float]:
    """Median relative range error of i reprojected into j, the number of compared pixels and
    the inlier ratio (fraction of compared pixels with relative error < ``inlier_tol``; robust
    to pixels occluded in j, which a correct convention still gets wrong)."""

    h, w = depth_j.shape
    if depth_i.shape != depth_j.shape:
        raise ValueError(f"depth shapes differ: {depth_i.shape} vs {depth_j.shape}")
    rays = erp_rays(h, w)
    range_i = to_range(depth_i, rays, hypothesis)
    range_j = to_range(depth_j, rays, hypothesis)
    upper = max_depth if eval_max_depth is None else min(max_depth, eval_max_depth)
    ok = (depth_i > min_depth) & (depth_i < max_depth) & (range_i < upper)
    world = (rays[ok] * range_i[ok, None]) @ c2w_i[:3, :3].T + c2w_i[:3, 3]
    local = (world - c2w_j[:3, 3]) @ c2w_j[:3, :3]
    dist = np.linalg.norm(local, axis=1)
    lon = np.arctan2(local[:, 0], local[:, 2])
    lat = np.arcsin(np.clip(local[:, 1] / np.maximum(dist, 1e-9), -1.0, 1.0))
    u = np.round((lon / (2 * np.pi) + 0.5) * w - 0.5).astype(int) % w
    v = np.clip(np.round((lat / np.pi + 0.5) * h - 0.5).astype(int), 0, h - 1)
    stored = depth_j[v, u]
    good = (stored > min_depth) & (stored < max_depth)
    if not good.any():
        return float("nan"), 0, float("nan")
    target = range_j[v, u][good]
    rel = np.abs(dist[good] - target) / target
    return float(np.median(rel)), int(good.sum()), float((rel < inlier_tol).mean())


def pick_pairs(centers: np.ndarray, count: int, min_baseline: float, max_baseline: float,
               rng: np.random.Generator, max_tries: int = 20000,
               max_frame_gap: int = 0) -> list[tuple[int, int, float]]:
    """Random pairs with a baseline in range; ``max_frame_gap > 0`` also keeps j within that many
    frames of i (temporal sequences: indoors, a nearby frame from much later may sit behind a
    wall, which no convention can reproject)."""
    pairs: list[tuple[int, int, float]] = []
    for _ in range(max_tries):
        if len(pairs) >= count:
            break
        i = int(rng.integers(0, len(centers)))
        dist = np.linalg.norm(centers - centers[i], axis=1)
        cand = np.flatnonzero((dist >= min_baseline) & (dist <= max_baseline))
        cand = cand[cand != i]
        if max_frame_gap > 0:
            cand = cand[np.abs(cand - i) <= max_frame_gap]
        if cand.size == 0:
            continue
        j = int(rng.choice(cand))
        pairs.append((i, j, float(dist[j])))
    return pairs


def _downsample(depth: np.ndarray, factor: int) -> np.ndarray:
    return depth[::factor, ::factor] if factor > 1 else depth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", choices=("omni360", "holo360d"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--pose-root", type=Path, default=None, help="Omni360 pose CSV dir (default <root>/poses)")
    parser.add_argument("--split", default="train", help="Holo360D raw split")
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--min-baseline", type=float, default=0.5)
    parser.add_argument("--max-baseline", type=float, default=10.0)
    parser.add_argument("--eval-max-depth", type=float, default=60.0)
    parser.add_argument("--max-frame-gap", type=int, default=0, help="temporal neighbours only (0: any)")
    parser.add_argument("--downsample", type=int, default=4, help="integer depth subsampling (speed)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--wid3r-root", default=os.environ.get("WID3R_ROOT"))
    args = parser.parse_args()

    from training.wid3r_pano.bootstrap import setup_wid3r

    setup_wid3r(args.wid3r_root)
    from training.wid3r_pano.datasets import Holo360DCache, Omni360Scene

    common = dict(frame_num=2, mode="test", resolution=[[64, 32]], rotation_aug=False, color_jitter=0.0)
    if args.source == "omni360":
        ds = Omni360Scene(args.root, scenes=[args.scene], pose_root=args.pose_root, **common)
    else:
        ds = Holo360DCache(args.root, split=args.split, scenes=[args.scene], **common)
    if not ds.captures:
        raise SystemExit(f"{args.source}/{args.scene}: no frames")
    cap = ds.captures[0]
    rng = np.random.default_rng(args.seed)
    pairs = pick_pairs(cap["centers"], args.pairs, args.min_baseline, args.max_baseline, rng,
                       max_frame_gap=args.max_frame_gap if cap.get("temporal", True) else 0)
    if not pairs:
        raise SystemExit(f"no pairs with baseline in [{args.min_baseline}, {args.max_baseline}] m")
    rows = []
    for i, j, base in pairs:
        di = _downsample(ds._read_depth(cap["depth"][i]), args.downsample)
        dj = _downsample(ds._read_depth(cap["depth"][j]), args.downsample)
        row = dict(i=cap.get("frame_ids", list(range(len(cap["rgb"]))))[i],
                   j=cap.get("frame_ids", list(range(len(cap["rgb"]))))[j], baseline_m=round(base, 3))
        for hyp in HYPOTHESES:
            err, n, inl = pair_error(di, dj, cap["c2w"][i], cap["c2w"][j], hyp, min_depth=ds.min_depth,
                                     max_depth=ds.max_depth, eval_max_depth=args.eval_max_depth)
            row[hyp] = round(err, 5)
            row[f"{hyp}_inlier"] = round(inl, 4)
            row[f"{hyp}_pixels"] = n
        rows.append(row)
        print(row, flush=True)
    summary = dict(source=args.source, scene=args.scene, frames=len(cap["rgb"]), pairs=len(rows),
                   depth_shape=list(dj.shape), downsample=args.downsample,
                   baseline_m=[args.min_baseline, args.max_baseline], max_frame_gap=args.max_frame_gap,
                   eval_max_depth=args.eval_max_depth)
    for hyp in HYPOTHESES:
        vals = np.array([r[hyp] for r in rows], dtype=np.float64)
        summary[f"median_rel_err_{hyp}"] = float(np.nanmedian(vals))
        summary[f"median_inlier2pct_{hyp}"] = float(np.nanmedian([r[f"{hyp}_inlier"] for r in rows]))
    summary["rows"] = rows
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
