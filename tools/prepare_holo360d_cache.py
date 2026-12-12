"""Build a resized Holo360D cache for backbone training and SLAM evaluation.

Holo360D frames are 2880x1440 ERP JPEGs with float32 EXR mesh depth and a JPEG
validity mask (255 valid; 0 marks the operator / rig region near the nadir;
intermediate values are JPEG ringing).  Decoding those at training time is too
expensive for the 16-core training host, so this tool writes, per frame:

* ``rgb/<stem>.jpg``: RGB resized with INTER_AREA,
* ``depth/<stem>.png`` (unless ``--rgb-only``): uint16 radial depth in
  millimetres; 0 marks invalid pixels (mask < 128, non-finite, beyond
  ``--max-depth``, or depth discontinuities that would mix surfaces when
  downsampled),
* ``poses/pose.txt``: copied unchanged (the project loader reads it).

    OPENCV_IO_ENABLE_OPENEXR=1 python tools/prepare_holo360d_cache.py \
        --root datasets/Holo360D --split train \
        --out datasets/Holo360D_1008x504 \
        --width 1008 --height 504 --stride 2 --workers 4
"""

from __future__ import annotations

import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)


def _read_exr(path: Path) -> np.ndarray:
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise RuntimeError(f"Cannot read depth {path}")
    if depth.ndim == 3:
        depth = depth[..., 0]
    return depth.astype(np.float32)


def resize_depth(
    depth: np.ndarray,
    valid: np.ndarray,
    width: int,
    height: int,
    *,
    edge_ratio: float,
    min_valid_fraction: float,
) -> np.ndarray:
    """Area-downsample radial depth, dropping cells that straddle invalid pixels or edges."""

    kernel = np.ones((3, 3), np.uint8)
    filled = np.where(valid, depth, 0.0).astype(np.float32)
    local_max = cv2.dilate(filled, kernel)
    local_min = cv2.erode(np.where(valid, depth, 1.0e6).astype(np.float32), kernel)
    edge = local_max > edge_ratio * np.maximum(local_min, 1.0e-6)
    keep = valid & ~edge
    weight = keep.astype(np.float32)
    total = cv2.resize(np.where(keep, depth, 0.0), (width, height), interpolation=cv2.INTER_AREA)
    fraction = cv2.resize(weight, (width, height), interpolation=cv2.INTER_AREA)
    out = np.zeros((height, width), np.float32)
    good = fraction >= min_valid_fraction
    out[good] = total[good] / fraction[good]
    return out


def _process_frame(task: tuple) -> tuple[str, float]:
    try:
        return _process_frame_unsafe(task)
    except Exception as exc:  # unreadable source frames are skipped, not fatal
        return f"ERROR {task[0]}: {exc}", -2.0


def _process_frame_unsafe(task: tuple) -> tuple[str, float]:
    (rgb_path, depth_path, mask_path, out_rgb, out_depth, width, height, max_depth, edge_ratio,
     min_valid_fraction, rgb_only, jpeg_quality) = task
    if Path(out_rgb).exists() and (rgb_only or Path(out_depth).exists()):
        return out_rgb, -1.0
    image = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read image {rgb_path}")
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    cv2.imwrite(out_rgb, small, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    if rgb_only:
        return out_rgb, -1.0
    depth = _read_exr(Path(depth_path))
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise RuntimeError(f"Cannot read mask {mask_path}")
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape != depth.shape:
        mask = cv2.resize(mask, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST)
    valid = (mask >= 128) & np.isfinite(depth) & (depth > 0.0) & (depth < max_depth)
    small_depth = resize_depth(
        depth, valid, width, height, edge_ratio=edge_ratio, min_valid_fraction=min_valid_fraction
    )
    depth_mm = np.clip(np.round(small_depth * 1000.0), 0, 65535).astype(np.uint16)
    cv2.imwrite(out_depth, depth_mm)
    return out_rgb, float((depth_mm > 0).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1008)
    parser.add_argument("--height", type=int, default=504)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-depth", type=float, default=65.0)
    parser.add_argument("--edge-ratio", type=float, default=1.05)
    parser.add_argument("--min-valid-fraction", type=float, default=0.999)
    parser.add_argument("--depth-source", default="mesh_depth", choices=["mesh_depth", "pointcloud_depth"])
    parser.add_argument("--rgb-only", action="store_true")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    split_root = args.root / args.split
    scenes = args.scenes or sorted(p.name for p in split_root.iterdir() if (p / "rgb").is_dir())
    tasks = []
    for scene in scenes:
        src = split_root / scene
        dst = args.out / args.split / scene
        (dst / "rgb").mkdir(parents=True, exist_ok=True)
        (dst / "poses").mkdir(parents=True, exist_ok=True)
        if not args.rgb_only:
            (dst / "depth").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "poses" / "pose.txt", dst / "poses" / "pose.txt")
        frames = sorted((src / "rgb").glob("*.jpg"), key=lambda p: (float(p.stem), p.name))
        for frame in frames[:: max(1, args.stride)]:
            tasks.append((
                str(frame),
                str(src / "depth" / args.depth_source / f"{frame.stem}.exr"),
                str(src / "mask" / f"{frame.stem}.jpg"),
                str(dst / "rgb" / f"{frame.stem}.jpg"),
                str(dst / "depth" / f"{frame.stem}.png"),
                args.width,
                args.height,
                args.max_depth,
                args.edge_ratio,
                args.min_valid_fraction,
                args.rgb_only,
                args.jpeg_quality,
            ))
    print(f"scenes={len(scenes)} frames={len(tasks)}", flush=True)
    done = 0
    failed = 0
    fractions = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for name, fraction in pool.map(_process_frame, tasks, chunksize=8):
            done += 1
            if fraction == -2.0:
                failed += 1
                print(name, flush=True)
            elif fraction >= 0.0:
                fractions.append(fraction)
            if done % 2000 == 0:
                mean = float(np.mean(fractions)) if fractions else float("nan")
                print(f"{done}/{len(tasks)} mean_valid_fraction={mean:.3f}", flush=True)
    print(f"done frames={done} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
