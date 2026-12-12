"""PanoDROID front-end plus panoramic Gaussian backend SLAM runner."""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw

from backend.pano_gs import PFGS360Renderer, PanoGaussianMap, PanoGaussianMapper
from frontend.pano_droid.adapter import build_frontend_from_config
from frontend.pano_droid.dataset import (
    InvalidRegionMaskConfig,
    discover_erp_images,
    discover_holo360d_images,
    discover_ob3d_images,
    discover_rar_pano_images,
    load_erp_image,
    invalid_mask_for_image,
    load_holo360d_c2w,
    load_ob3d_camera_c2w,
    load_rar_pano_reconstruction_c2w,
)
from frontend.pano_droid.interfaces import FrontendOutput, PanoFrame
from frontend.spherical_selfi.keyframe_gate import resolve_nonkeyframe_poses
from frontend.pano_droid.spherical_camera import erp_pixel_to_bearing, pixel_grid
from frontend.pano_droid.spherical_ba import se3_exp, skew
from geometry.pose import relative_c2w
from system.heldout_eval import (
    MASKED_METRIC_PROTOCOL,
    HeldoutFrameSelector,
    masked_psnr,
    masked_ssim,
    split_image_metrics,
    zero_invalid_pixels,
)
from system.runtime_stage_profile import WINDOW_STAGE_EVENT, WindowStageProfiler
from system.rebuttal_export import export_rebuttal_protocol
from geometry.trajectory_metrics import (
    c2w_trajectory_metrics,
    pfgs360_normalized_trajectory_alignment,
    sim3_align_c2w_trajectory,
)
from mapping.gaussian_initializer import GaussianInitializer


_CPU_THREADPOOL_LIMITER = None


def _resolve_cpu_threading_config(config: dict) -> dict[str, int] | None:
    runtime = dict(config.get("Runtime", {}) or {})
    threading = dict(runtime.get("cpu_threading", {}) or {})
    if not bool(threading.get("enabled", False)):
        return None
    intraop = max(1, int(threading.get("intraop_threads", 8)))
    return {
        "intraop_threads": intraop,
        "interop_threads": max(1, int(threading.get("interop_threads", 2))),
        "native_threads": max(
            1,
            int(threading.get("native_threads", intraop)),
        ),
        "opencv_threads": max(1, int(threading.get("opencv_threads", 2))),
    }


def _configure_cpu_threading(config: dict) -> dict[str, int] | None:
    global _CPU_THREADPOOL_LIMITER

    resolved = _resolve_cpu_threading_config(config)
    if resolved is None:
        return None
    native_threads = int(resolved["native_threads"])
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = str(native_threads)
    os.environ["OPENCV_FOR_THREADS_NUM"] = str(resolved["opencv_threads"])

    torch.set_num_threads(int(resolved["intraop_threads"]))
    requested_interop = int(resolved["interop_threads"])
    try:
        torch.set_num_interop_threads(requested_interop)
    except RuntimeError as error:
        if int(torch.get_num_interop_threads()) != requested_interop:
            raise RuntimeError(
                "CPU inter-op threads must be configured before SLAM work starts"
            ) from error

    try:
        from threadpoolctl import threadpool_limits

        _CPU_THREADPOOL_LIMITER = threadpool_limits(limits=native_threads)
    except ImportError:
        _CPU_THREADPOOL_LIMITER = None

    try:
        import cv2

        cv2.setNumThreads(int(resolved["opencv_threads"]))
    except ImportError:
        pass
    return {
        **resolved,
        "torch_intraop_applied": int(torch.get_num_threads()),
        "torch_interop_applied": int(torch.get_num_interop_threads()),
    }


def _deep_merge_config(base: dict, override: dict) -> dict:
    output = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(output.get(key), dict):
            output[key] = _deep_merge_config(output[key], value)
        else:
            output[key] = value
    return output


def load_config(path: str | Path) -> dict:
    config_path = Path(path).resolve()
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    base_path = config.pop("base_config", None)
    if base_path is None:
        return config
    resolved_base = Path(base_path)
    if not resolved_base.is_absolute():
        resolved_base = config_path.parent / resolved_base
    return _deep_merge_config(load_config(resolved_base), config)


def _requires_refiner_insertion_dedup(spherical_global_cfg: dict) -> bool:
    strategy = str(
        (spherical_global_cfg.get("map_optimization", {}) or {}).get(
            "strategy", "legacy"
        )
    ).strip().lower()
    return strategy != "pfgs360_full_50_50"


def _se3_log(T: torch.Tensor) -> torch.Tensor:
    """SE(3) logarithm matching ``se3_exp``'s ``[tx, ty, tz, rx, ry, rz]`` convention."""

    mat = T.detach().float()
    if mat.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 transform, got {tuple(mat.shape)}")
    R = mat[:3, :3]
    t = mat[:3, 3]
    cos_theta = ((torch.trace(R) - 1.0) * 0.5).clamp(-1.0, 1.0)
    theta = torch.acos(cos_theta)
    vee = torch.stack(
        [
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ]
    )
    if float(theta.detach().cpu()) < 1.0e-5:
        omega = 0.5 * vee
    else:
        omega = theta / (2.0 * torch.sin(theta).clamp_min(1.0e-8)) * vee
    K = skew(omega)
    theta_w = torch.linalg.norm(omega).clamp_min(1.0e-8)
    theta2 = theta_w * theta_w
    eye = torch.eye(3, device=mat.device, dtype=mat.dtype)
    if float(theta_w.detach().cpu()) < 1.0e-5:
        V = eye + 0.5 * K + (1.0 / 6.0) * (K @ K)
    else:
        V = eye + ((1.0 - torch.cos(theta_w)) / theta2) * K
        V = V + ((theta_w - torch.sin(theta_w)) / (theta2 * theta_w)) * (K @ K)
    rho = torch.linalg.solve(V, t)
    return torch.cat([rho, omega], dim=0)


def _se3_blend_pose(source_c2w: torch.Tensor, target_c2w: torch.Tensor, alpha: float) -> torch.Tensor:
    """Move ``source_c2w`` toward ``target_c2w`` by ``alpha`` on SE(3)."""

    source = source_c2w.detach().float()
    target = target_c2w.detach().float()
    a = float(alpha)
    if a >= 1.0:
        return target.clone()
    if a <= 0.0:
        return source.clone()
    delta = target @ torch.linalg.inv(source)
    xi = _se3_log(delta).to(device=source.device, dtype=source.dtype)
    return (se3_exp(a * xi) @ source).detach()


def _load_panocity_gt_poses(root: str) -> dict[str, np.ndarray]:
    root_path = Path(root)
    block_dir = root_path.parent if root_path.name == "pano_images" else root_path
    image_dir = block_dir / "pano_images"
    if not image_dir.is_dir():
        return {}
    pose_files = sorted(block_dir.glob("*poses*.json"))
    if not pose_files:
        return {}
    pose_path = next((p for p in pose_files if ".1." not in p.name), pose_files[0])
    with open(pose_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    frames = payload.get("frames", payload)
    if not isinstance(frames, list):
        return {}
    out: dict[str, np.ndarray] = {}
    for frame in frames:
        name = frame.get("name")
        mat = frame.get("transformation_matrix")
        if name is None or mat is None:
            continue
        c2w = np.asarray(mat, dtype=np.float32)
        if c2w.shape != (4, 4):
            continue
        image_path = image_dir / str(name)
        out[str(image_path.resolve())] = c2w
        out[str(name)] = c2w
    return out


def prefetch_frames(frames: Iterable[PanoFrame], depth: int) -> Iterable[PanoFrame]:
    """Yield ``frames`` in order, loaded ahead by a background thread.

    ``depth`` <= 0 returns the iterator unchanged.  Loading (image decode,
    resize, masks) is I/O / CPU work independent of SLAM state, so the frame
    sequence and contents are identical; exceptions are re-raised in order.
    """

    if int(depth) <= 0:
        yield from frames
        return
    import queue
    import threading

    buffer: "queue.Queue[tuple[str, object]]" = queue.Queue(maxsize=int(depth))
    stop = threading.Event()

    def produce() -> None:
        try:
            for frame in frames:
                while not stop.is_set():
                    try:
                        buffer.put(("frame", frame), timeout=0.5)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
            buffer.put(("end", None))
        except BaseException as exc:  # re-raised in the consumer
            buffer.put(("error", exc))

    worker = threading.Thread(target=produce, name="frame-prefetch", daemon=True)
    worker.start()
    try:
        while True:
            kind, value = buffer.get()
            if kind == "end":
                return
            if kind == "error":
                raise value  # type: ignore[misc]
            yield value  # type: ignore[misc]
    finally:
        stop.set()


def iter_sequence_frames(config: dict) -> Iterable[PanoFrame]:
    ds_cfg = config.get("Dataset", {})
    if ds_cfg.get("synthetic", False):
        from frontend.pano_droid.dataset import SyntheticPanoPairDataset

        ds = SyntheticPanoPairDataset(
            length=int(ds_cfg.get("synthetic_length", 4)),
            height=int(ds_cfg.get("height", ds_cfg.get("erp_resize_height", 32))),
            width=int(ds_cfg.get("width", ds_cfg.get("erp_resize_width", 64))),
        )
        yielded_first = False
        for idx in range(len(ds)):
            sample = ds[idx]
            if not yielded_first:
                yielded_first = True
                yield PanoFrame(image=sample["image0"], timestamp=float(idx), frame_id=idx)
            yield PanoFrame(image=sample["image1"], timestamp=float(idx + 1), frame_id=idx + 1)
        return

    root = ds_cfg.get("dataset_path")
    if root is None:
        raise ValueError("Dataset.dataset_path is required unless Dataset.synthetic=true.")
    dataset_type = str(ds_cfg.get("type", ds_cfg.get("dataset_type", "")) or "").lower()
    if dataset_type in {"ob3d", "ob3d_pfgs360", "pfgs360_ob3d"}:
        files = discover_ob3d_images(
            root,
            scene=ds_cfg.get("scene", ds_cfg.get("sequence")),
            split=str(ds_cfg.get("split", "Egocentric")),
        )
    elif dataset_type == "rar_pano":
        sequence = ds_cfg.get("scene", ds_cfg.get("sequence"))
        if sequence is None:
            raise ValueError("RAR_pano Dataset.scene or Dataset.sequence is required")
        files = discover_rar_pano_images(root, sequence=str(sequence))
    elif dataset_type == "holo360d":
        holo_scene = ds_cfg.get("scene", ds_cfg.get("sequence"))
        if holo_scene is None:
            raise ValueError("Holo360D Dataset.scene or Dataset.sequence is required")
        holo_split = str(ds_cfg.get("split", "test"))
        files = discover_holo360d_images(root, scene=str(holo_scene), split=holo_split)
    else:
        files = discover_erp_images(root, sequence=ds_cfg.get("sequence"))
    begin = int(ds_cfg.get("begin", 0))
    end = ds_cfg.get("end")
    frame_stride = int(ds_cfg.get("frame_stride", 1))
    if frame_stride <= 0:
        raise ValueError("Dataset.frame_stride must be a positive integer.")
    indexed_files = list(enumerate(files))[begin:end:frame_stride]
    invalid_mask_cfg = InvalidRegionMaskConfig.from_config(config)
    h = ds_cfg.get("erp_resize_height")
    w = ds_cfg.get("erp_resize_width")
    resize = (int(h), int(w)) if h is not None and w is not None else None
    if dataset_type == "rar_pano":
        gt_poses = load_rar_pano_reconstruction_c2w(
            root,
            sequence=str(ds_cfg.get("scene", ds_cfg.get("sequence"))),
        )
    elif dataset_type == "holo360d":
        gt_poses = load_holo360d_c2w(root, scene=str(holo_scene), split=holo_split)
    elif dataset_type in {"ob3d", "ob3d_pfgs360", "pfgs360_ob3d"}:
        gt_poses = {}
    else:
        gt_poses = _load_panocity_gt_poses(root)
    for frame_id, path in indexed_files:
        gt = gt_poses.get(str(Path(path).resolve()))
        if gt is None:
            gt = gt_poses.get(Path(path).name)
        if gt is None and dataset_type in {"ob3d", "ob3d_pfgs360", "pfgs360_ob3d"}:
            gt = load_ob3d_camera_c2w(path)
        meta = {"path": path, "source_frame_index": int(frame_id)}
        if gt is not None:
            meta["gt_c2w"] = torch.from_numpy(gt).float()
            if dataset_type == "rar_pano":
                meta["gt_pose_source"] = "opensfm_reconstruction_pseudo_gt"
            elif dataset_type == "holo360d":
                meta["gt_pose_source"] = "holo360d_lidar_slam"
        image = load_erp_image(path, resize=resize)
        if invalid_mask_cfg.enabled:
            invalid_mask, invalid_mask_path = invalid_mask_for_image(
                path,
                invalid_mask_cfg,
                size=(int(image.shape[-2]), int(image.shape[-1])),
            )
            meta["invalid_mask_path"] = str(invalid_mask_path)
            if invalid_mask is not None:
                meta["invalid_mask"] = invalid_mask
                meta["invalid_mask_fraction"] = float(invalid_mask.float().mean())
        yield PanoFrame(
            image=image,
            timestamp=float(frame_id),
            frame_id=frame_id,
            meta=meta,
        )


def _chronological_previous_frame_ids(
    frame_ids: Iterable[int],
) -> dict[int, int]:
    ordered = sorted({int(frame_id) for frame_id in frame_ids})
    return {
        current: previous
        for previous, current in zip(ordered, ordered[1:])
    }


def _relative_pose_from_chronological_previous(
    poses_c2w: dict[int, torch.Tensor],
    previous_frame_by_id: dict[int, int],
    frame_id: int,
    fallback: torch.Tensor | None,
) -> torch.Tensor | None:
    previous_frame = previous_frame_by_id.get(int(frame_id))
    if previous_frame is None:
        return fallback
    previous_pose = poses_c2w.get(previous_frame)
    current_pose = poses_c2w.get(int(frame_id))
    if previous_pose is None or current_pose is None:
        return fallback
    return relative_c2w(previous_pose, current_pose).detach().cpu().float()


def _scalar_to_rgb(values: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if valid is None:
        valid = np.isfinite(values)
    else:
        valid = valid & np.isfinite(values)
    if not bool(valid.any()):
        return np.zeros((*values.shape, 3), dtype=np.uint8)
    lo, hi = np.percentile(values[valid], [2.0, 98.0])
    if hi <= lo:
        hi = lo + 1.0
    x = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    rgb[~valid] = 0.0
    return (255.0 * rgb).astype(np.uint8)


def _image_tensor_to_pil(image: torch.Tensor) -> Image.Image:
    img = image.detach().cpu().float().clamp(0.0, 1.0)
    if img.ndim == 3 and img.shape[0] == 1:
        img = img.repeat(3, 1, 1)
    if img.ndim != 3 or img.shape[0] != 3:
        raise ValueError(f"Expected source image as 3xHxW, got {tuple(img.shape)}")
    arr = (255.0 * img.permute(1, 2, 0).numpy()).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _cubemap_faces_to_pil(faces: torch.Tensor) -> Image.Image:
    tensor = faces.detach().cpu().float().clamp(0.0, 1.0)
    if tensor.ndim != 4 or tensor.shape[0] != 6 or tensor.shape[1] != 3:
        raise ValueError(f"Expected cubemap faces as 6x3xSxS, got {tuple(tensor.shape)}")
    tiles = [_image_tensor_to_pil(tensor[i]) for i in range(6)]
    width = sum(tile.width for tile in tiles)
    height = max(tile.height for tile in tiles) + 24
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    x = 0
    labels = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
    for label, tile in zip(labels, tiles):
        canvas.paste(tile, (x, 24))
        draw.text((x + 6, 6), label, fill=(0, 0, 0))
        x += tile.width
    return canvas


def _scalar_tensor_to_pil(value: torch.Tensor) -> Image.Image:
    tensor = value.detach().cpu().float()
    if tensor.ndim == 3:
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise ValueError(f"Expected scalar image as HxW or 1xHxW, got {tuple(tensor.shape)}")
    valid = torch.isfinite(tensor)
    return Image.fromarray(_scalar_to_rgb(tensor.numpy(), valid.numpy()), mode="RGB")


def _mask_tensor_to_pil(value: torch.Tensor) -> Image.Image:
    tensor = value.detach().cpu().bool()
    while tensor.ndim > 2:
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise ValueError(f"Expected mask image as HxW, 1xHxW, or Bx1xHxW, got {tuple(value.shape)}")
    arr = tensor.numpy().astype(np.uint8) * 255
    return Image.fromarray(arr, mode="L").convert("RGB")


def _inverse_depth_to_pil(inverse_depth: torch.Tensor) -> Image.Image:
    inv = inverse_depth.detach().cpu().float()
    if inv.ndim == 3:
        inv = inv[0]
    if inv.ndim != 2:
        raise ValueError(f"Expected inverse depth as HxW or 1xHxW, got {tuple(inv.shape)}")
    valid = torch.isfinite(inv) & (inv > 1e-6)
    depth = torch.zeros_like(inv)
    depth[valid] = 1.0 / inv[valid].clamp_min(1e-6)
    return Image.fromarray(_scalar_to_rgb(depth.numpy(), valid.numpy()), mode="RGB")


def _resize_to_max_width(image: Image.Image, max_width: int) -> Image.Image:
    if image.size[0] <= int(max_width):
        return image
    scale = float(max_width) / float(image.size[0])
    return image.resize((int(max_width), max(1, int(image.size[1] * scale))), Image.BILINEAR)


def _pose_xyz_from_meta(frame: PanoFrame) -> np.ndarray | None:
    meta = frame.meta or {}
    gt = meta.get("gt_c2w")
    if gt is None:
        return None
    gt_t = torch.as_tensor(gt).detach().cpu().float()
    if gt_t.shape != (4, 4):
        return None
    return gt_t[:3, 3].numpy()


def _align_xyz_umeyama_sim3(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, bool]:
    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    valid = np.isfinite(pred).all(axis=1) & np.isfinite(gt).all(axis=1)
    if int(valid.sum()) < 3:
        return pred, False
    src = pred[valid]
    tgt = gt[valid]
    src_mean = src.mean(axis=0)
    tgt_mean = tgt.mean(axis=0)
    src_c = src - src_mean
    tgt_c = tgt - tgt_mean
    cov = src_c.T @ tgt_c / max(1, src.shape[0])
    u, s, vh = np.linalg.svd(cov)
    rot = vh.T @ u.T
    if np.linalg.det(rot) < 0:
        vh = vh.copy()
        vh[-1] *= -1.0
        rot = vh.T @ u.T
    var_src = np.mean(np.sum(src_c * src_c, axis=1))
    scale = float(np.sum(s) / max(var_src, 1e-8))
    trans = tgt_mean - scale * (rot @ src_mean)
    return scale * (pred @ rot.T) + trans, True


def _compute_ape_translation(
    pred: np.ndarray,
    gt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], bool]:
    """Return Sim(3)-aligned predictions and APE translation per frame."""

    aligned, sim3_aligned = _align_xyz_umeyama_sim3(pred, gt)
    gt = np.asarray(gt, dtype=np.float32)
    valid = np.isfinite(aligned).all(axis=1) & np.isfinite(gt).all(axis=1)
    ape = np.full((len(aligned),), np.nan, dtype=np.float32)
    ape[valid] = np.linalg.norm(aligned[valid] - gt[valid], axis=1)
    finite = np.isfinite(ape)
    metrics: dict[str, float] = {}
    if finite.any():
        vals = ape[finite].astype(np.float64)
        metrics = {
            "rmse": float(np.sqrt(np.mean(vals * vals))),
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "max": float(np.max(vals)),
        }
    return aligned, ape, metrics, sim3_aligned


def _compute_pfgs360_ape_translation(
    pred: np.ndarray,
    gt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float], bool]:
    """Return the official PFGS360 normalized alignment and APE per frame."""

    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    valid = np.isfinite(pred).all(axis=1) & np.isfinite(gt).all(axis=1)
    aligned = np.full_like(pred, np.nan, dtype=np.float64)
    normalized_gt = np.full_like(gt, np.nan, dtype=np.float64)
    ape = np.full((len(pred),), np.nan, dtype=np.float64)
    if int(valid.sum()) < 2:
        return aligned, normalized_gt, ape, {}, False
    try:
        aligned_valid, normalized_gt_valid, error_valid, metrics = (
            pfgs360_normalized_trajectory_alignment(
                torch.from_numpy(pred[valid]),
                torch.from_numpy(gt[valid]),
            )
        )
    except ValueError:
        return aligned, normalized_gt, ape, {}, False
    aligned[valid] = aligned_valid.cpu().numpy()
    normalized_gt[valid] = normalized_gt_valid.cpu().numpy()
    ape[valid] = error_valid.cpu().numpy()
    return aligned, normalized_gt, ape, metrics, True


def _align_xyz_for_plot(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    aligned, _ = _align_xyz_umeyama_sim3(pred, gt)
    return aligned


def _xyz_to_y_up_plot(xyz: np.ndarray) -> np.ndarray:
    """Map project coordinates to Matplotlib coordinates with original Y vertical."""

    xyz = np.asarray(xyz, dtype=np.float32)
    if xyz.size == 0:
        return xyz.reshape(-1, 3)
    return np.stack([xyz[:, 0], xyz[:, 2], xyz[:, 1]], axis=1)


def _finite_mean(values: list[float]) -> float:
    finite = [float(v) for v in values if np.isfinite(float(v))]
    if not finite:
        return 0.0
    return float(np.mean(np.asarray(finite, dtype=np.float64)))


def _summarize_dense_ba_stats(frontend) -> dict:
    """Aggregate internal PanoVGGT-M3 dense BA diagnostics without changing public outputs."""

    history = list(getattr(frontend, "dense_ba_stats_history", []) or [])
    last = getattr(frontend, "last_dense_ba_stats", None)
    enabled = bool(getattr(last, "enabled", False)) if last is not None else bool(history)
    if not history:
        return {
            "enabled": enabled,
            "shadow_mode": bool(getattr(last, "shadow_mode", True)) if last is not None else True,
            "chunks": 0,
            "successes": 0,
            "fallbacks": 0,
            "success_ratio": 0.0,
            "used_refined": 0,
            "used_refined_ratio": 0.0,
            "fallback_reasons": {},
            "mean_angular_residual_deg": 0.0,
            "mean_initial_angular_residual_deg": 0.0,
            "mean_valid_factor_ratio": 0.0,
            "mean_pose_update": 0.0,
            "max_pose_update": 0.0,
            "mean_pose_rot_update_deg": 0.0,
            "mean_depth_update": 0.0,
            "max_depth_update": 0.0,
            "pose_only_solver_ratio": 0.0,
            "mean_used_factors": 0.0,
            "mean_pose_variables": 0.0,
            "mean_depth_variables": 0.0,
            "mean_pose_solve_sec": 0.0,
            "time_budget_stops": 0,
        }

    successes = [item for item in history if bool(getattr(item, "success", False))]
    fallbacks = [item for item in history if not bool(getattr(item, "success", False))]
    reasons: dict[str, int] = {}
    for item in fallbacks:
        reason = str(getattr(item, "fallback_reason", None) or "unknown")
        reasons[reason] = reasons.get(reason, 0) + 1

    pose_update = [float(getattr(item, "pose_update_norm", {}).get("mean", 0.0)) for item in history]
    pose_update_max = [float(getattr(item, "pose_update_norm", {}).get("max", 0.0)) for item in history]
    pose_rot_update = [float(getattr(item, "pose_update_norm", {}).get("rot_max_deg", 0.0)) for item in history]
    depth_update = [float(getattr(item, "depth_update_norm", {}).get("mean", 0.0)) for item in history]
    depth_update_max = [float(getattr(item, "depth_update_norm", {}).get("max", 0.0)) for item in history]
    pose_only_count = sum(int(str(getattr(item, "solver_mode", "")) == "pose_only_factor_graph") for item in history)
    used_factors = [float(getattr(item, "used_factors", 0)) for item in history]
    pose_variables = [float(getattr(item, "num_pose_variables", 0)) for item in history]
    depth_variables = [float(getattr(item, "num_depth_variables", 0)) for item in history]
    pose_solve_sec = [float(getattr(item, "pose_solve_sec", 0.0)) for item in history]
    time_budget_stops = sum(int(bool(getattr(item, "stopped_by_time_budget", False))) for item in history)
    chunk_count = len(history)
    used_refined = sum(int(bool(getattr(item, "used_refined", False))) for item in history)
    return {
        "enabled": True,
        "shadow_mode": bool(getattr(history[-1], "shadow_mode", True)),
        "chunks": int(chunk_count),
        "successes": int(len(successes)),
        "fallbacks": int(len(fallbacks)),
        "success_ratio": float(len(successes) / chunk_count) if chunk_count else 0.0,
        "used_refined": int(used_refined),
        "used_refined_ratio": float(used_refined / chunk_count) if chunk_count else 0.0,
        "fallback_reasons": reasons,
        "mean_angular_residual_deg": _finite_mean([float(getattr(item, "mean_residual_deg", 0.0)) for item in history]),
        "mean_initial_angular_residual_deg": _finite_mean([float(getattr(item, "initial_mean_residual_deg", 0.0)) for item in history]),
        "mean_valid_factor_ratio": _finite_mean([float(getattr(item, "valid_factor_ratio", 0.0)) for item in history]),
        "mean_pose_update": _finite_mean(pose_update),
        "max_pose_update": float(max(pose_update_max)) if pose_update_max else 0.0,
        "mean_pose_rot_update_deg": _finite_mean(pose_rot_update),
        "mean_depth_update": _finite_mean(depth_update),
        "max_depth_update": float(max(depth_update_max)) if depth_update_max else 0.0,
        "pose_only_solver_ratio": float(pose_only_count / chunk_count) if chunk_count else 0.0,
        "mean_used_factors": _finite_mean(used_factors),
        "mean_pose_variables": _finite_mean(pose_variables),
        "mean_depth_variables": _finite_mean(depth_variables),
        "mean_pose_solve_sec": _finite_mean(pose_solve_sec),
        "time_budget_stops": int(time_budget_stops),
    }


def _flatten_dense_ba_summary(summary: dict) -> dict[str, float | int | bool]:
    return {
        f"dense_ba_{key}": value
        for key, value in summary.items()
        if isinstance(value, (bool, int, float))
    }


_COMPACT_SLAM_WANDB_KEYS = frozenset(
    {
        "slam/frame_id",
        "slam/anchors",
        "slam/keyframes",
        "slam/status",
        "backend/loss",
        "backend/trajectory_vs_gt",
        "backend/render_vs_gt_panorama",
        "backend/kf_opt_loss",
        "backend/kf_opt_psnr",
        "backend/kf_render_opt",
        "backend/kf_depth_opt",
        "backend/post_opt_window_frames",
        "backend/post_opt_window_depths",
        "backend/post_opt_window_id",
        "backend/post_opt_frame_count",
        "backend/post_opt_mean_loss",
        "backend/post_opt_mean_psnr",
        "backend/sky_pruned",
        "m3/chunk",
        "m3/ba_success",
        "m3/valid_factor_ratio",
        "m3/residual_drop_deg",
        "m3/match_lines",
        "m3/sky_mask",
        "mapping/depth_insertion",
        "mapping/keyframe_frame_id",
        "mapping/keyframe_inserted_gaussians",
        "mapping/new_gaussians_inserted",
    }
)
_COMPACT_SLAM_WANDB_PREFIXES = ("mapping/depth_insertion_",)

_SLAM_CORE_VISUAL_WANDB_KEYS = frozenset(
    {
        "slam/frame_id",
        "slam/frame_index",
        "frontend/trajectory_vs_gt",
        "backend/trajectory_vs_gt",
        "slam/trajectory_vs_gt",
        "slam/final_trajectory_vs_gt",
        "slam/final_ate_rmse",
        "slam/final_sim3_ate_rmse",
        "slam/final_se3_ate_rmse",
        "slam/final_pfgs360_ate",
        "slam/final_scale_drift_percent",
        "slam/final_path_length_scale_ratio",
        "frontend/pfgs360_ate",
        "backend/pfgs360_ate",
        "slam/pfgs360_ate",
        "backend/render_vs_gt_panorama",
        "backend/new_gaussians_per_chunk",
        "backend/total_anchors",
        "backend/total_anchor_delta",
        "backend/pfgs360_new_anchor_admission",
        "backend/sky_sphere",
        "backend/cubemap_sky",
        "backend/selfi_global_map_anchor_scale",
        "backend/selfi_global_map_root_relative_scale",
        "backend/selfi_global_map_anchor_fallback",
        "backend/selfi_global_map_anchor_fallback_rate",
    }
)


class SlamRuntimeLogger:
    """Runtime W&B and local visualization logger for online SLAM runs."""

    def __init__(self, config: dict, output_dir: Path) -> None:
        wb_cfg = config.get("WeightsAndBiases", {})
        vis_cfg = config.get("Visualization", {})
        trajectory_eval_cfg = dict(config.get("TrajectoryEvaluation", {}) or {})
        self.trajectory_ate_mode = str(
            trajectory_eval_cfg.get("ate_mode", "standard")
        ).strip().lower()
        if self.trajectory_ate_mode not in {
            "standard",
            "pfgs360_official",
            "both",
        }:
            raise ValueError(
                "TrajectoryEvaluation.ate_mode must be 'standard', "
                "'pfgs360_official', or 'both'"
            )
        self.output_dir = output_dir
        self.log_every = max(1, int(wb_cfg.get("log_every", vis_cfg.get("log_every", 10))))
        self.save_kf_opt = bool(vis_cfg.get("save_kf_opt", True))
        self.kf_opt_log_every = max(1, int(vis_cfg.get("kf_opt_log_every", 1)))
        self.kf_opt_max_width = max(320, int(vis_cfg.get("kf_opt_max_width", 1920)))
        self.post_opt_all_frames = bool(vis_cfg.get("post_opt_all_frames", False))
        # Visualization.per_frame_every (default 0 = unchanged): when > 0, the
        # per-frame panels (trajectory comparison, depth, backend render) and
        # the per-window post-optimization renders are produced only every N
        # frames / windows; -1 disables them.  Final artifacts (trajectory,
        # all-frame renders, metrics) are unaffected.  Used for timing runs.
        self.per_frame_every = int(vis_cfg.get("per_frame_every", 0))
        if self.per_frame_every < -1:
            raise ValueError("Visualization.per_frame_every must be -1, 0 or positive")
        self.post_opt_log_depth = bool(vis_cfg.get("post_opt_log_depth", False))
        self.log_keyframes = bool(wb_cfg.get("log_keyframes", True))
        self.results_cfg = config.get("Results", {})
        self.runtime_log_preset = str(
            wb_cfg.get("runtime_log_preset", wb_cfg.get("log_preset", "")) or ""
        ).strip().lower()
        self.compact_slam_wandb = self.runtime_log_preset in {"compact", "compact_slam", "minimal", "minimal_slam"}
        self.slam_core_visual_wandb = self.runtime_log_preset in {
            "slam_core_visuals",
            "slam_core",
        }
        filtered_wandb = self.compact_slam_wandb or self.slam_core_visual_wandb
        self.log_image_paths = bool(wb_cfg.get("log_image_paths", not filtered_wandb))
        self.log_keyframe_inserted_gaussians = bool(
            wb_cfg.get("log_keyframe_inserted_gaussians", self.compact_slam_wandb)
        )
        mode = str(wb_cfg.get("mode") or "online")
        self.wandb_enabled = bool(wb_cfg.get("enabled", False)) and mode != "disabled"
        self.save_local = bool(vis_cfg.get("save_local", self.wandb_enabled))
        self.visualization_dir = output_dir / "visualizations"
        if self.save_local:
            self.visualization_dir.mkdir(parents=True, exist_ok=True)
        self.run = None
        self._wandb = None
        self.wandb_mode = mode
        self.wandb_init_error: str | None = None
        self._step = 0
        self._frame_step_by_id: dict[int, int] = {}
        self._core_pending_payloads: dict[int, dict[str, object]] = {}
        self._core_committed_steps: set[int] = set()
        self._last_m3_chunk_logged: int | None = None
        self._kf_opt_count = 0
        self._frontend_pose_history: list[tuple[int, np.ndarray]] = []
        self._backend_pose_history: list[tuple[int, np.ndarray]] = []
        self._frontend_raw_pose_history: list[tuple[int, np.ndarray]] = []
        self._frontend_sim3_pose_history: list[tuple[int, np.ndarray]] = []
        self._backend_graph_pose_history: list[tuple[int, np.ndarray]] = []
        self._backend_global_pose_history: list[tuple[int, np.ndarray]] = []
        self._slam_final_pose_history: list[tuple[int, np.ndarray]] = []
        self._backend_graph_revision = 0
        self._backend_global_revision = 0
        self._gt_pose_history: list[tuple[int, np.ndarray]] = []

        if self.wandb_enabled:
            try:
                import wandb
            except ImportError as exc:
                raise RuntimeError(
                    "WeightsAndBiases.enabled=true requires the 'wandb' package. "
                    "Install it or set WeightsAndBiases.mode=disabled."
                ) from exc
            self._wandb = wandb
            init_kwargs = {
                "project": str(wb_cfg.get("project") or "PanoGS-SLAM"),
                "entity": wb_cfg.get("entity") or None,
                "name": wb_cfg.get("run_name") or None,
                "dir": str(output_dir),
                "config": config,
                "tags": wb_cfg.get("tags") or None,
                "group": wb_cfg.get("group") or None,
            }
            try:
                self.run = wandb.init(mode=mode, **init_kwargs)
            except Exception as exc:
                if mode != "online":
                    raise
                self.wandb_init_error = repr(exc)
                self.wandb_mode = "offline"
                self.run = wandb.init(mode="offline", **init_kwargs)

    @property
    def run_url(self) -> str | None:
        if self.run is None:
            return None
        url = getattr(self.run, "url", None)
        return str(url) if url else None

    @staticmethod
    def _upsert_pose_history(
        history: list[tuple[int, np.ndarray]],
        frame_id: int,
        position: np.ndarray,
    ) -> list[tuple[int, np.ndarray]]:
        values = {
            int(existing_frame): existing_position
            for existing_frame, existing_position in history
        }
        values[int(frame_id)] = np.asarray(position).copy()
        return [(frame, values[frame]) for frame in sorted(values)]

    def replace_geometry_history(
        self,
        updates: dict[int, object],
        *,
        revision: int,
        record_backend_graph: bool = True,
    ) -> None:
        """Replace the live canonical mirror and optionally freeze graph-pre-photo."""

        staged: list[tuple[int, np.ndarray]] = []
        for frame_id, update in sorted(updates.items()):
            pose = torch.as_tensor(getattr(update, "pose_c2w")).detach().cpu().float()
            if tuple(pose.shape) != (4, 4) or not bool(torch.isfinite(pose).all()):
                raise ValueError(
                    f"Invalid logger geometry snapshot pose for frame {frame_id}"
                )
            staged.append((int(frame_id), pose[:3, 3].numpy().copy()))
        self._frontend_pose_history = list(staged)
        self._backend_pose_history = list(staged)
        self._backend_global_pose_history = list(staged)
        self._slam_final_pose_history = list(staged)
        if record_backend_graph:
            self._backend_graph_pose_history = list(staged)
            self._backend_graph_revision = int(revision)
        self._backend_global_revision = int(revision)
        if self.run is not None and self._wandb is not None:
            self._log_wandb_payload(
                {
                    "trajectory/frontend_raw_revision": 0,
                    "trajectory/backend_graph_revision": int(
                        self._backend_graph_revision
                    ),
                    "trajectory/backend_global_revision": int(revision),
                    "trajectory/backend_global_frames": len(staged),
                },
                step=max(1, int(self._step) + 1),
            )

    def record_frontend_raw(self, output: FrontendOutput) -> None:
        """Record the immutable frontend publication before backend revisioning."""

        frame_id = int(output.frame_id)
        if any(existing == frame_id for existing, _ in self._frontend_raw_pose_history):
            return
        pose = output.pose_c2w.detach().cpu().float()
        if tuple(pose.shape) != (4, 4) or not bool(torch.isfinite(pose).all()):
            return
        self._frontend_raw_pose_history = self._upsert_pose_history(
            self._frontend_raw_pose_history,
            frame_id,
            pose[:3, 3].numpy(),
        )

    def replace_frontend_sim3_history(
        self,
        poses_c2w: dict[int, torch.Tensor],
    ) -> None:
        """Replace the feedback-free point-map Sim(3) trajectory mirror."""

        staged: list[tuple[int, np.ndarray]] = []
        for frame_id, pose in sorted(poses_c2w.items()):
            value = torch.as_tensor(pose).detach().cpu().float()
            if tuple(value.shape) != (4, 4) or not bool(
                torch.isfinite(value).all()
            ):
                raise ValueError(
                    f"Invalid frontend Sim(3) pose for frame {int(frame_id)}"
                )
            staged.append(
                (int(frame_id), value[:3, 3].numpy().copy())
            )
        self._frontend_sim3_pose_history = staged

    def _wandb_step(self, step: int | None = None) -> int:
        return max(1, int(self._step if step is None else step))

    def _should_log_wandb_key(self, key: str) -> bool:
        if self.slam_core_visual_wandb:
            return key in _SLAM_CORE_VISUAL_WANDB_KEYS
        if not self.compact_slam_wandb:
            return True
        if key.endswith("_png"):
            return False
        if key in _COMPACT_SLAM_WANDB_KEYS:
            return True
        return any(key.startswith(prefix) for prefix in _COMPACT_SLAM_WANDB_PREFIXES)

    def _filter_wandb_payload(self, payload: dict) -> dict:
        if not self.compact_slam_wandb and not self.slam_core_visual_wandb:
            return payload
        return {key: value for key, value in payload.items() if self._should_log_wandb_key(str(key))}

    def _log_wandb_payload(self, payload: dict, *, step: int | None = None) -> None:
        if self.run is None:
            return
        filtered = self._filter_wandb_payload(payload)
        if filtered:
            if self.slam_core_visual_wandb:
                # Core visual logging is committed exactly once per processed
                # frame.  Calls made by alignment, mapping, rendering, and pose
                # visualization accumulate here until the frame snapshot is
                # complete, avoiding both duplicate W&B steps and out-of-order
                # media writes.
                frame_step = self._wandb_step(step)
                if frame_step not in self._core_committed_steps:
                    self._core_pending_payloads.setdefault(frame_step, {}).update(
                        filtered
                    )
            else:
                self.run.log(filtered, step=self._wandb_step(step))

    def _flush_core_frame(self, step: int) -> None:
        """Commit one consolidated core-visual payload for one processed frame."""

        if self.run is None or not self.slam_core_visual_wandb:
            return
        frame_step = self._wandb_step(step)
        if frame_step in self._core_committed_steps:
            return
        payload = self._core_pending_payloads.pop(frame_step, {})
        if not payload:
            return
        payload.setdefault("slam/frame_index", int(frame_step))
        self.run.log(payload, step=frame_step)
        self._core_committed_steps.add(frame_step)

    def _frame_step(self, frame_id: int) -> int:
        return self._frame_step_by_id.get(int(frame_id), self._wandb_step())

    def observe(
        self,
        output: FrontendOutput,
        source_frame: PanoFrame,
        *,
        anchor_count: int,
        keyframe_count: int,
        backend_loss: float | None,
        backend_pose_c2w: torch.Tensor | None = None,
        slam_refined_poses_c2w: dict[int, torch.Tensor] | None = None,
        backend_render_pkg: dict | None = None,
        defer_trajectory_logging: bool = False,
    ) -> None:
        self._step += 1
        self._frame_step_by_id[int(output.frame_id)] = int(self._step)
        pose = output.pose_c2w.detach().cpu().float()
        if pose.shape == (4, 4):
            self.record_frontend_raw(output)
            self._frontend_pose_history = self._upsert_pose_history(
                self._frontend_pose_history,
                int(output.frame_id),
                pose[:3, 3].numpy(),
            )
        backend_pose = backend_pose_c2w.detach().cpu().float() if backend_pose_c2w is not None else None
        if backend_pose is not None and backend_pose.shape == (4, 4):
            self._backend_pose_history = self._upsert_pose_history(
                self._backend_pose_history,
                int(output.frame_id),
                backend_pose[:3, 3].numpy(),
            )
        gt_xyz = _pose_xyz_from_meta(source_frame)
        if gt_xyz is not None:
            self._gt_pose_history = self._upsert_pose_history(
                self._gt_pose_history,
                int(output.frame_id),
                gt_xyz,
            )

        payload: dict[str, float | int | str] = {
            "slam/frame_id": int(output.frame_id),
            "slam/keyframe": int(bool(output.is_keyframe)),
            "slam/keyframe_score": float(output.keyframe_score),
            "slam/pose_confidence": float(output.pose_confidence),
            "slam/anchors": int(anchor_count),
            "slam/keyframes": int(keyframe_count),
            "slam/status": str(output.tracking_status),
        }
        if output.ba_residual is not None:
            payload["slam/ba_residual"] = float(output.ba_residual)
        if backend_loss is not None:
            payload["backend/loss"] = float(backend_loss)
        if output.valid_world_points_mask is not None:
            valid_world = output.valid_world_points_mask.detach().cpu().bool()
            payload["frontend/valid_world_points"] = int(valid_world.sum().item())
        if output.world_points is not None:
            payload["frontend/world_points_finite"] = int(torch.isfinite(output.world_points).all(dim=-1).sum().item())

        self._log_wandb_payload(payload, step=self._step)

        if not defer_trajectory_logging:
            self._refresh_slam_pose_history(slam_refined_poses_c2w)

        if not self._should_visualize(output):
            return
        image_payload = {}
        if not defer_trajectory_logging:
            image_payload.update(self._trajectory_comparison_payload(output))
        depth_path = None
        if output.inverse_depth is not None:
            depth_path = self._save_depth_panel(output, source_frame)
            if self.run is not None and self._wandb is not None:
                image_payload["frontend/depth"] = self._wandb.Image(str(depth_path))
                image_payload["slam/depth"] = self._wandb.Image(str(depth_path))
        backend_rgb_path = None
        backend_depth_path = None
        if backend_render_pkg is not None:
            backend_rgb_path = self._save_backend_render_panel(output, source_frame, backend_render_pkg)
            backend_depth_path = self._save_backend_depth_panel(output, backend_render_pkg)
        if self.run is not None and self._wandb is not None:
            if depth_path is not None:
                image_payload["slam/depth_png"] = str(depth_path)
            if backend_rgb_path is not None:
                image_payload["backend/render_vs_gt_panorama"] = self._wandb.Image(str(backend_rgb_path))
                image_payload["backend/render_vs_gt_png"] = str(backend_rgb_path)
            if backend_depth_path is not None:
                image_payload["backend/render_depth"] = self._wandb.Image(str(backend_depth_path))
                image_payload["backend/render_depth_png"] = str(backend_depth_path)
            self._log_wandb_payload(image_payload, step=self._step)
        if not defer_trajectory_logging:
            self._flush_core_frame(self._step)

    def observe_trajectory_comparison(
        self,
        output: FrontendOutput,
        *,
        slam_refined_poses_c2w: dict[int, torch.Tensor] | None = None,
    ) -> None:
        """Compare immutable frontend, graph-pre-photo, and post-photo poses."""

        self._refresh_slam_pose_history(slam_refined_poses_c2w)
        if not self._should_visualize(output):
            return
        payload = self._trajectory_comparison_payload(output)
        frame_step = self._frame_step(int(output.frame_id))
        self._log_wandb_payload(payload, step=frame_step)
        self._flush_core_frame(frame_step)

    def _refresh_slam_pose_history(
        self,
        slam_refined_poses_c2w: dict[int, torch.Tensor] | None,
    ) -> None:
        slam_base = (
            self._backend_global_pose_history
            or self._backend_pose_history
            or self._frontend_raw_pose_history
        )
        self._slam_final_pose_history = list(slam_base)
        for frame_id, refined_pose in sorted(
            (slam_refined_poses_c2w or {}).items()
        ):
            pose_cpu = refined_pose.detach().cpu().float()
            if tuple(pose_cpu.shape) != (4, 4) or not bool(
                torch.isfinite(pose_cpu).all()
            ):
                continue
            self._slam_final_pose_history = self._upsert_pose_history(
                self._slam_final_pose_history,
                int(frame_id),
                pose_cpu[:3, 3].numpy(),
            )

    def _pfgs360_metrics_for_history(
        self,
        history: list[tuple[int, np.ndarray]],
    ) -> dict[str, float]:
        if self.trajectory_ate_mode not in {"pfgs360_official", "both"}:
            return {}
        gt_by_id = {int(frame_id): xyz for frame_id, xyz in self._gt_pose_history}
        paired = [
            (np.asarray(position), np.asarray(gt_by_id[int(frame_id)]))
            for frame_id, position in history
            if int(frame_id) in gt_by_id
        ]
        if len(paired) < 2:
            return {}
        predicted = np.asarray([value[0] for value in paired], dtype=np.float64)
        target = np.asarray([value[1] for value in paired], dtype=np.float64)
        _, _, _, metrics, accepted = _compute_pfgs360_ape_translation(
            predicted,
            target,
        )
        return metrics if accepted else {}

    def _trajectory_comparison_payload(
        self,
        output: FrontendOutput,
    ) -> dict[str, object]:
        max_frame_id = int(output.frame_id)

        def prefix(
            history: list[tuple[int, np.ndarray]],
        ) -> list[tuple[int, np.ndarray]]:
            return [
                (int(frame_id), position)
                for frame_id, position in history
                if int(frame_id) <= max_frame_id
            ]

        frontend_history = prefix(
            self._frontend_sim3_pose_history
            or self._frontend_raw_pose_history
            or self._frontend_pose_history
        )
        backend_history = prefix(
            self._backend_graph_pose_history
            or self._backend_global_pose_history
            or self._backend_pose_history
        )
        slam_history = prefix(self._slam_final_pose_history)
        frontend_traj_path = self._save_trajectory_panel(
            output,
            kind="frontend",
            pred_history=frontend_history,
        )
        backend_traj_path = self._save_trajectory_panel(
            output,
            kind="backend",
            pred_history=backend_history,
        )
        slam_traj_path = self._save_trajectory_panel(
            output,
            kind="slam",
            pred_history=slam_history,
        )
        if self.run is None or self._wandb is None:
            return {}
        payload: dict[str, object] = {
            "frontend/trajectory_vs_gt": self._wandb.Image(
                str(frontend_traj_path)
            ),
            "backend/trajectory_vs_gt": self._wandb.Image(
                str(backend_traj_path)
            ),
            "slam/trajectory_vs_gt": self._wandb.Image(str(slam_traj_path)),
            # Preserve the legacy key outside the strict preset.
            "slam/trajectory": self._wandb.Image(str(slam_traj_path)),
            "frontend/trajectory_png": str(frontend_traj_path),
            "backend/trajectory_png": str(backend_traj_path),
        }
        for metric_prefix, history in (
            ("frontend", frontend_history),
            ("backend", backend_history),
            ("slam", slam_history),
        ):
            metrics = self._pfgs360_metrics_for_history(history)
            if "pfgs360_ate" in metrics:
                payload[f"{metric_prefix}/pfgs360_ate"] = float(
                    metrics["pfgs360_ate"]
                )
        return payload


    def observe_keyframe_opt(self, diagnostic, *, step: int | None = None) -> None:
        """Save and log post-optimization keyframe render diagnostics."""

        if diagnostic is None:
            return
        self._kf_opt_count += 1
        frame_id = int(getattr(diagnostic, "frame_id"))
        log_step = self._wandb_step(step)
        payload: dict[str, float | int] = {
            "backend/kf_opt_frame_id": frame_id,
            "backend/kf_opt_loss": float(getattr(diagnostic, "loss", 0.0)),
            "backend/kf_opt_psnr": float(getattr(diagnostic, "psnr", 0.0)),
            "backend/kf_opt_anchor_count": int(getattr(diagnostic, "anchor_count", 0)),
        }
        self._log_wandb_payload(payload, step=log_step)

        should_log_image = self.save_kf_opt and (
            self._kf_opt_count == 1 or self._kf_opt_count % self.kf_opt_log_every == 0
        )
        if not should_log_image:
            return

        render_panel = self._make_keyframe_opt_render_panel(diagnostic)
        depth_panel = self._make_keyframe_opt_depth_panel(diagnostic)
        render_path = None
        depth_path = None
        if self.save_local:
            render_path = self._save_keyframe_opt_image(
                render_panel,
                self.output_dir / "kf_renders_opt",
                frame_id=frame_id,
            )
            depth_path = self._save_keyframe_opt_image(
                depth_panel,
                self.output_dir / "kf_depths_opt",
                frame_id=frame_id,
            )

        if self.run is not None and self._wandb is not None:
            image_payload = {
                "backend/kf_render_opt": self._wandb.Image(str(render_path) if render_path is not None else render_panel),
                "backend/kf_depth_opt": self._wandb.Image(str(depth_path) if depth_path is not None else depth_panel),
            }
            if render_path is not None:
                image_payload["backend/kf_render_opt_png"] = str(render_path)
            if depth_path is not None:
                image_payload["backend/kf_depth_opt_png"] = str(depth_path)
            self._log_wandb_payload(image_payload, step=log_step)

    def observe_post_optimized_window(
        self,
        diagnostics: list,
        *,
        window_id: int,
        step: int | None = None,
    ) -> None:
        """Log every frame rendered after a successful spherical window update."""

        if not self.post_opt_all_frames:
            return
        valid = [diagnostic for diagnostic in diagnostics if diagnostic is not None]
        if not valid:
            return

        log_step = self._wandb_step(step)
        render_media = []
        depth_media = []
        losses: list[float] = []
        psnrs: list[float] = []
        for diagnostic in valid:
            frame_id = int(getattr(diagnostic, "frame_id"))
            loss = float(getattr(diagnostic, "loss", 0.0))
            psnr = float(getattr(diagnostic, "psnr", 0.0))
            losses.append(loss)
            psnrs.append(psnr)
            caption = (
                f"window={int(window_id)} frame={frame_id} "
                f"loss={loss:.4f} PSNR={psnr:.2f}dB "
                f"anchors={int(getattr(diagnostic, 'anchor_count', 0))}"
            )

            render_panel = self._make_keyframe_opt_render_panel(diagnostic)
            render_path = None
            if self.save_local:
                render_path = self._save_post_opt_window_image(
                    render_panel,
                    window_id=int(window_id),
                    frame_id=frame_id,
                    suffix="render_vs_gt",
                )
            if self.run is not None and self._wandb is not None:
                render_media.append(
                    self._wandb.Image(
                        str(render_path) if render_path is not None else render_panel,
                        caption=caption,
                    )
                )

            if self.post_opt_log_depth:
                depth_panel = self._make_keyframe_opt_depth_panel(diagnostic)
                depth_path = None
                if self.save_local:
                    depth_path = self._save_post_opt_window_image(
                        depth_panel,
                        window_id=int(window_id),
                        frame_id=frame_id,
                        suffix="depth",
                    )
                if self.run is not None and self._wandb is not None:
                    depth_media.append(
                        self._wandb.Image(
                            str(depth_path) if depth_path is not None else depth_panel,
                            caption=caption,
                        )
                    )

        payload: dict[str, object] = {
            "backend/post_opt_window_id": int(window_id),
            "backend/post_opt_frame_count": int(len(valid)),
            "backend/post_opt_mean_loss": float(np.mean(losses)),
            "backend/post_opt_mean_psnr": float(np.mean(psnrs)),
        }
        if render_media:
            payload["backend/post_opt_window_frames"] = render_media
        if depth_media:
            payload["backend/post_opt_window_depths"] = depth_media
        self._log_wandb_payload(payload, step=log_step)

    def observe_keyframe_inserted_gaussians(
        self,
        *,
        frame_id: int,
        inserted_count: int,
        step: int | None = None,
    ) -> None:
        if not self.log_keyframe_inserted_gaussians:
            return
        self._log_wandb_payload(
            {
                "mapping/keyframe_frame_id": int(frame_id),
                "mapping/keyframe_inserted_gaussians": int(inserted_count),
                "mapping/new_gaussians_inserted": int(inserted_count),
            },
            step=step,
        )

    def observe_keyframe_decision(self, decision: dict, *, step: int | None = None) -> None:
        if self.run is None:
            return
        payload: dict[str, float | int | str] = {
            "kf/frame_id": int(decision.get("frame_id", -1)),
            "kf/accepted": int(bool(decision.get("accepted", False))),
            "kf/keyframe_score": float(decision.get("keyframe_score", 0.0)),
        }
        for source, target in (
            ("frame_mean_pair_conf", "kf/frame_mean_pair_conf"),
            ("low_pair_conf_ratio", "kf/low_pair_conf_ratio"),
            ("match_coverage", "kf/match_coverage"),
            ("translation_delta", "kf/translation_delta"),
            ("median_depth", "kf/median_depth"),
            ("translation_depth_ratio", "kf/translation_depth_ratio"),
            ("m3_keyframe_score", "kf/m3_keyframe_score"),
            ("map_coverage_deficit", "kf/map_coverage_deficit"),
            ("matching_uncertainty", "kf/matching_uncertainty"),
            ("graph_connectivity_deficit", "kf/graph_connectivity_deficit"),
            ("parallax_score", "kf/parallax_score"),
            ("keyframe_gap", "kf/keyframe_gap"),
        ):
            value = decision.get(source)
            if value is not None:
                payload[target] = float(value)
        quantiles = decision.get("pair_conf_quantiles")
        if isinstance(quantiles, dict):
            for key, value in quantiles.items():
                payload[f"kf/pair_conf_{key}"] = float(value)
        reasons = decision.get("reasons") or []
        if reasons:
            payload["kf/reason"] = ",".join(str(item) for item in reasons)
        self._log_wandb_payload(payload, step=step)

    def observe_profile(self, profile: dict, *, step: int | None = None) -> None:
        if self.run is None:
            return
        event = str(profile.get("event", "runtime")).replace(" ", "_")
        payload: dict[str, float] = {}
        for key, value in profile.items():
            if key == "event" or isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                payload[f"profile/{event}/{key}"] = float(value)
        if payload:
            self._log_wandb_payload(payload, step=step)


    def observe_pfgs360_new_anchor_admission(
        self,
        diagnostic: dict,
        *,
        step: int | None = None,
    ) -> Path | None:
        """Save per-view DIA/anchor overlays and log one fixed W&B panel."""

        views = list(diagnostic.get("views", ()) or ())
        if not views:
            return None
        image_size = tuple(int(value) for value in diagnostic.get("image_size", (0, 0)))
        if len(image_size) != 2 or min(image_size) <= 0:
            return None
        height, width = image_size

        def point_mask(indices) -> np.ndarray:
            mask = np.zeros(height * width, dtype=bool)
            if torch.is_tensor(indices):
                values = indices.detach().cpu().long().numpy()
            else:
                values = np.asarray(indices if indices is not None else [], dtype=np.int64)
            values = values[(values >= 0) & (values < mask.size)]
            mask[values] = True
            return mask.reshape(height, width)

        rows: list[Image.Image] = []
        local_paths: list[Path] = []
        for view in views:
            frame_id = int(view["frame_id"])
            rgb = _image_tensor_to_pil(view["image"])
            if rgb.size != (width, height):
                rgb = rgb.resize((width, height), Image.BILINEAR)
            rgb_array = np.asarray(rgb).astype(np.float32)
            mono = torch.as_tensor(view["mono_inlier_mask"]).detach().cpu().bool()
            while mono.ndim > 2:
                mono = mono[0]
            mono_np = mono.numpy()
            candidate = point_mask(view.get("candidate_pixels"))
            rejected = point_mask(view.get("hash_rejected_pixels"))
            inserted = point_mask(view.get("inserted_pixels"))

            overlay = rgb_array.copy()
            overlay[mono_np] = 0.55 * overlay[mono_np] + 0.45 * np.array(
                [40.0, 120.0, 255.0]
            )
            overlay[candidate] = 0.45 * overlay[candidate] + 0.55 * np.array(
                [255.0, 210.0, 30.0]
            )
            overlay[rejected] = 0.30 * overlay[rejected] + 0.70 * np.array(
                [255.0, 40.0, 40.0]
            )
            overlay[inserted] = 0.25 * overlay[inserted] + 0.75 * np.array(
                [30.0, 255.0, 80.0]
            )
            masks = []
            for mask, color in (
                (mono_np, (40, 120, 255)),
                (candidate, (255, 210, 30)),
                (rejected, (255, 40, 40)),
                (inserted, (30, 255, 80)),
            ):
                panel = np.zeros((height, width, 3), dtype=np.uint8)
                panel[mask] = np.asarray(color, dtype=np.uint8)
                masks.append(Image.fromarray(panel, mode="RGB"))
            panels = [rgb, *masks, Image.fromarray(overlay.clip(0, 255).astype(np.uint8), mode="RGB")]
            title_h = 28
            row = Image.new("RGB", (len(panels) * width, height + title_h), "white")
            labels = ("rgb", "DIA mono-inlier", "anchor candidate", "Hash rejected", "inserted", "overlay")
            draw = ImageDraw.Draw(row)
            for index, (panel, label) in enumerate(zip(panels, labels)):
                row.paste(panel, (index * width, title_h))
                draw.text((index * width + 6, 7), label, fill=(0, 0, 0))
            rows.append(row)
            if self.save_local:
                directory = self.visualization_dir / "pfgs360_new_anchor_admission"
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / (
                    f"window_{int(diagnostic.get('window_id', -1)):06d}_"
                    f"frame_{frame_id:06d}.png"
                )
                _resize_to_max_width(row, self.kf_opt_max_width).save(path)
                local_paths.append(path)

        panel_width = max(value.width for value in rows)
        panel_height = sum(value.height for value in rows)
        combined = Image.new("RGB", (panel_width, panel_height), "white")
        offset = 0
        for row in rows:
            combined.paste(row, (0, offset))
            offset += row.height
        combined = _resize_to_max_width(combined, self.kf_opt_max_width)
        combined_path = None
        if self.save_local:
            directory = self.visualization_dir / "pfgs360_new_anchor_admission"
            directory.mkdir(parents=True, exist_ok=True)
            combined_path = directory / (
                f"window_{int(diagnostic.get('window_id', -1)):06d}.png"
            )
            combined.save(combined_path)
        if self.run is not None and self._wandb is not None:
            self._log_wandb_payload(
                {
                    "backend/pfgs360_new_anchor_admission": self._wandb.Image(
                        str(combined_path) if combined_path is not None else combined
                    )
                },
                step=step,
            )
        return combined_path

    def observe_sky_sphere(
        self,
        diagnostic: dict,
        *,
        step: int | None = None,
    ) -> Path | None:
        """Save and publish one fixed sky-background diagnostic panel."""

        if not isinstance(diagnostic, dict):
            return None
        panels = [
            _image_tensor_to_pil(diagnostic["target"]),
            _image_tensor_to_pil(diagnostic["scene_rgb"]),
            _image_tensor_to_pil(diagnostic["sky_rgb"]),
            _image_tensor_to_pil(diagnostic["composite_rgb"]),
            _scalar_tensor_to_pil(diagnostic["sky_probability"]),
            _scalar_tensor_to_pil(diagnostic["sky_alpha"]),
        ]
        labels = (
            "GT",
            "scene-only",
            "sky-only",
            "composite",
            "sky probability",
            "sky alpha",
        )
        width = max(panel.width for panel in panels)
        height = max(panel.height for panel in panels)
        title_height = 28
        canvas = Image.new(
            "RGB",
            (len(panels) * width, height + title_height),
            "white",
        )
        draw = ImageDraw.Draw(canvas)
        for index, (panel, label) in enumerate(zip(panels, labels)):
            if panel.size != (width, height):
                panel = panel.resize((width, height), Image.BILINEAR)
            canvas.paste(panel, (index * width, title_height))
            draw.text((index * width + 6, 7), label, fill=(0, 0, 0))
        canvas = _resize_to_max_width(canvas, self.kf_opt_max_width)
        path = None
        mode = str(diagnostic.get("mode", "sky_sphere")).strip().lower()
        key = (
            "backend/cubemap_sky"
            if mode == "cubemap"
            else "backend/sky_sphere"
        )
        if self.save_local:
            directory = self.visualization_dir / (
                "cubemap_sky" if mode == "cubemap" else "sky_sphere"
            )
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / (
                f"window_{int(diagnostic.get('window_id', -1)):06d}_"
                f"frame_{int(diagnostic.get('frame_id', -1)):06d}.png"
            )
            canvas.save(path)
        if self.run is not None and self._wandb is not None:
            self._log_wandb_payload(
                {
                    key: self._wandb.Image(
                        str(path) if path is not None else canvas
                    )
                },
                step=step,
            )
        return path


    def observe_sky_mask(
        self,
        *,
        frame_id: int,
        sky_mask: torch.Tensor | None,
        step: int | None = None,
    ) -> Path | None:
        if sky_mask is None:
            return None
        try:
            image = _mask_tensor_to_pil(sky_mask)
        except Exception:
            return None
        path = None
        if self.save_local:
            out_dir = self.visualization_dir / "sky_masks"
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"frame_{int(frame_id):06d}.png"
            image.save(path)
        if self.run is not None and self._wandb is not None:
            self._log_wandb_payload(
                {"m3/sky_mask": self._wandb.Image(str(path) if path is not None else image)},
                step=step,
            )
        return path

    def save_keyframe_diagnostic(self, diagnostic, *, render_dir: Path, depth_dir: Path) -> tuple[Path | None, Path | None]:
        if diagnostic is None:
            return None, None
        render_panel = self._make_keyframe_opt_render_panel(diagnostic)
        depth_panel = self._make_keyframe_opt_depth_panel(diagnostic)
        frame_id = int(getattr(diagnostic, "frame_id"))
        render_path = self._save_keyframe_opt_image(render_panel, render_dir, frame_id=frame_id)
        depth_path = self._save_keyframe_opt_image(depth_panel, depth_dir, frame_id=frame_id)
        return render_path, depth_path

    def log_image_file(self, key: str, path: Path, *, step: int | None = None) -> None:
        if self.run is None or self._wandb is None:
            return
        if not self._should_log_wandb_key(key):
            return
        try:
            payload = {key: self._wandb.Image(str(path))}
            if self.log_image_paths:
                payload[f"{key}_png"] = str(path)
            self._log_wandb_payload(payload, step=step)
        except Exception:
            return

    def observe_rendered_overlap_alignment(
        self,
        diagnostic: dict[str, torch.Tensor] | None,
        *,
        window_id: int,
        step: int | None = None,
    ) -> Path | None:
        if not diagnostic:
            return None

        frame_ids_tensor = diagnostic.get("frame_ids")
        frame_ids = (
            [int(value) for value in frame_ids_tensor.detach().cpu().reshape(-1)]
            if torch.is_tensor(frame_ids_tensor)
            else [None]
        )
        frame_count = max(1, len(frame_ids))

        def frame_tensor(value: torch.Tensor, frame_index: int) -> torch.Tensor:
            tensor = value.detach().cpu()
            if (
                frame_count > 1
                and tensor.ndim >= 3
                and int(tensor.shape[0]) == frame_count
            ):
                tensor = tensor[frame_index]
            while tensor.ndim > 2:
                tensor = tensor[0]
            return tensor

        def scalar_panel(
            name: str,
            label: str,
            *,
            frame_index: int,
            positive: bool = False,
        ) -> Image.Image:
            value = diagnostic.get(name)
            if not torch.is_tensor(value):
                panel = Image.new("RGB", (640, 320), "black")
            else:
                tensor = frame_tensor(value, frame_index).float()
                valid = torch.isfinite(tensor)
                if positive:
                    valid &= tensor > 0.0
                panel = Image.fromarray(
                    _scalar_to_rgb(tensor.numpy(), valid.numpy()),
                    mode="RGB",
                )
            ImageDraw.Draw(panel).text((8, 8), label, fill=(255, 255, 255))
            return panel

        def mask_overlay(frame_index: int, label: str) -> Image.Image:
            sky = frame_tensor(diagnostic["sky_mask"], frame_index).bool()
            valid = frame_tensor(diagnostic["valid_mask"], frame_index).bool()
            inlier = frame_tensor(diagnostic["inlier_mask"], frame_index).bool()
            rgb = np.zeros((*sky.shape, 3), dtype=np.uint8)
            rgb[valid.numpy()] = np.array([64, 128, 255], dtype=np.uint8)
            rgb[sky.numpy()] = np.array([255, 160, 0], dtype=np.uint8)
            rgb[inlier.numpy()] = np.array([0, 255, 64], dtype=np.uint8)
            panel = Image.fromarray(rgb, mode="RGB")
            ImageDraw.Draw(panel).text(
                (8, 8),
                f"{label} mask: orange=sky blue=valid green=inlier",
                fill=(255, 255, 255),
            )
            return panel

        panels: list[Image.Image] = []
        for frame_index, frame_id in enumerate(frame_ids):
            prefix = (
                f"frame {frame_id}"
                if frame_id is not None
                else "shared frame"
            )
            panels.extend(
                [
                    scalar_panel(
                        "local_depth",
                        f"{prefix}: current depth",
                        frame_index=frame_index,
                        positive=True,
                    ),
                    scalar_panel(
                        "aligned_local_depth",
                        f"{prefix}: scale-aligned current depth",
                        frame_index=frame_index,
                        positive=True,
                    ),
                    scalar_panel(
                        "global_depth",
                        f"{prefix}: previous depth",
                        frame_index=frame_index,
                        positive=True,
                    ),
                    scalar_panel(
                        "relative_error",
                        f"{prefix}: relative depth error",
                        frame_index=frame_index,
                    ),
                    scalar_panel(
                        "local_alpha",
                        f"{prefix}: current alpha",
                        frame_index=frame_index,
                    ),
                    scalar_panel(
                        "global_alpha",
                        f"{prefix}: previous alpha",
                        frame_index=frame_index,
                    ),
                    mask_overlay(frame_index, prefix),
                    Image.new("RGB", (640, 320), "black"),
                ]
            )
        target_size = panels[0].size
        panels = [
            panel
            if panel.size == target_size
            else panel.resize(target_size, Image.Resampling.NEAREST)
            for panel in panels
        ]
        width, height = target_size
        canvas = Image.new(
            "RGB",
            (4 * width, 2 * frame_count * height),
            "black",
        )
        for index, panel in enumerate(panels):
            canvas.paste(panel, ((index % 4) * width, (index // 4) * height))
        canvas = _resize_to_max_width(canvas, max(960, self.kf_opt_max_width))
        path = None
        if self.save_local:
            directory = self.visualization_dir / "rendered_overlap_alignment"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"window_{int(window_id):06d}.png"
            canvas.save(path)
        if self.run is not None and self._wandb is not None:
            payload = {
                "backend/rendered_overlap_alignment": self._wandb.Image(
                    str(path) if path is not None else canvas
                )
            }
            if path is not None and self.log_image_paths:
                payload["backend/rendered_overlap_alignment_png"] = str(path)
            self._log_wandb_payload(payload, step=step)
        return path

    def log_artifact_file(self, path: Path) -> None:
        if self.run is None:
            return
        try:
            self.run.save(str(path), base_path=str(self.output_dir))
        except Exception:
            return

    def _make_keyframe_opt_render_panel(self, diagnostic) -> Image.Image:
        target = _image_tensor_to_pil(getattr(diagnostic, "target"))
        render = _image_tensor_to_pil(getattr(diagnostic, "render"))
        if render.size != target.size:
            render = render.resize(target.size, Image.BILINEAR)
        w, h = target.size
        canvas = Image.new("RGB", (2 * w, h + 28), "white")
        canvas.paste(target, (0, 28))
        canvas.paste(render, (w, 28))
        draw = ImageDraw.Draw(canvas)
        phase = str(getattr(diagnostic, "phase", None) or "post-opt")
        label = (
            f"KF {int(getattr(diagnostic, 'frame_id')):04d} [{phase}] "
            f"loss={float(getattr(diagnostic, 'loss', 0.0)):.4f} "
            f"PSNR={float(getattr(diagnostic, 'psnr', 0.0)):.2f}dB "
            f"anchors={int(getattr(diagnostic, 'anchor_count', 0))}"
        )
        draw.text((8, 7), "target panorama", fill=(0, 0, 0))
        draw.text((w + 8, 7), label, fill=(0, 0, 0))
        return _resize_to_max_width(canvas, self.kf_opt_max_width)

    def _make_keyframe_opt_depth_panel(self, diagnostic) -> Image.Image:
        render_depth = getattr(diagnostic, "depth", None)
        target_depth = getattr(diagnostic, "target_depth", None)
        if not torch.is_tensor(render_depth) and not torch.is_tensor(target_depth):
            image = Image.new("RGB", (900, 480), "white")
            ImageDraw.Draw(image).text((20, 20), "no optimized keyframe depth", fill=(0, 0, 0))
            return image

        def depth_panel(value, label: str) -> Image.Image:
            if not torch.is_tensor(value):
                panel = Image.new("RGB", (900, 480), "black")
                ImageDraw.Draw(panel).text((8, 8), label, fill=(255, 255, 255))
                return panel
            depth_t = value.detach().cpu().float()
            while depth_t.ndim > 2:
                depth_t = depth_t[0]
            if depth_t.ndim != 2:
                panel = Image.new("RGB", (900, 480), "black")
                ImageDraw.Draw(panel).text((8, 8), f"bad depth shape: {tuple(value.shape)}", fill=(255, 255, 255))
                return panel
            valid = torch.isfinite(depth_t) & (depth_t > 1e-6)
            panel = Image.fromarray(_scalar_to_rgb(depth_t.numpy(), valid.numpy()), mode="RGB")
            ImageDraw.Draw(panel).text((8, 8), label, fill=(255, 255, 255))
            return panel

        target_panel = depth_panel(target_depth, "frontend keyframe depth")
        render_panel = depth_panel(render_depth, "render depth")
        if render_panel.size != target_panel.size:
            render_panel = render_panel.resize(target_panel.size, Image.BILINEAR)
        w, h = target_panel.size
        canvas = Image.new("RGB", (2 * w, h), "white")
        canvas.paste(target_panel, (0, 0))
        canvas.paste(render_panel, (w, 0))
        return _resize_to_max_width(canvas, self.kf_opt_max_width)

    def _save_keyframe_opt_image(self, image: Image.Image, directory: Path, *, frame_id: int) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        fmt = str(self.results_cfg.get("kf_render_format", "png")).lower().strip()
        ext = "jpg" if fmt in {"jpg", "jpeg"} else "png"
        path = directory / f"kf_{int(frame_id):04d}.{ext}"
        if ext == "jpg":
            quality = max(1, min(100, int(self.results_cfg.get("kf_jpeg_quality", 95))))
            image.convert("RGB").save(path, quality=quality)
        else:
            image.save(path)
        return path

    def _save_post_opt_window_image(
        self,
        image: Image.Image,
        *,
        window_id: int,
        frame_id: int,
        suffix: str,
    ) -> Path:
        directory = self.visualization_dir / "post_opt" / f"window_{int(window_id):06d}"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"frame_{int(frame_id):06d}_{suffix}.png"
        image.save(path)
        return path


    def per_frame_visuals_due(self, index: int) -> bool:
        """``Visualization.per_frame_every`` gate (always true at the default 0)."""

        if self.per_frame_every == 0:
            return True
        if self.per_frame_every < 0:
            return False
        return int(index) % self.per_frame_every == 0

    def _should_visualize(self, output: FrontendOutput) -> bool:
        if not self.save_local:
            return False
        if not self.per_frame_visuals_due(int(output.frame_id)):
            return False
        if self.slam_core_visual_wandb:
            return True
        return self._step == 1 or self._step % self.log_every == 0 or (
            self.log_keyframes and bool(output.is_keyframe)
        )

    def _save_depth_panel(self, output: FrontendOutput, source_frame: PanoFrame) -> Path:
        rgb = _image_tensor_to_pil(source_frame.image)
        depth = _inverse_depth_to_pil(output.inverse_depth)
        if depth.size != rgb.size:
            depth = depth.resize(rgb.size, Image.BILINEAR)
        w, h = rgb.size
        canvas = Image.new("RGB", (2 * w, h + 26), "white")
        canvas.paste(rgb, (0, 26))
        canvas.paste(depth, (w, 26))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 6), "source ERP", fill=(0, 0, 0))
        draw.text((w + 8, 6), "pred depth", fill=(0, 0, 0))
        canvas = _resize_to_max_width(canvas, 1600)
        path = self.visualization_dir / f"frame_{int(output.frame_id):06d}_depth.png"
        canvas.save(path)
        return path

    def _save_trajectory_panel(
        self,
        output: FrontendOutput,
        *,
        kind: str,
        pred_history: list[tuple[int, np.ndarray]],
    ) -> Path:
        path = self.visualization_dir / f"frame_{int(output.frame_id):06d}_{kind}_trajectory_vs_gt.png"
        legacy_path = self.visualization_dir / f"frame_{int(output.frame_id):06d}_trajectory.png" if kind == "frontend" else None
        display_name = {
            "frontend": "Frontend point-map Sim(3)-aligned",
            "backend": "Backend graph pre-photo",
            "slam": "SLAM post-photo",
            "slam_final": "Final SLAM post-photo",
            "backend_final": "Final backend keyframes",
        }.get(kind, kind)
        positions = np.asarray([p for _, p in pred_history], dtype=np.float32)
        frame_ids = np.asarray([fid for fid, _ in pred_history], dtype=np.float32)
        if positions.size == 0:
            image = Image.new("RGB", (900, 640), "white")
            ImageDraw.Draw(image).text((20, 20), "no valid trajectory", fill=(0, 0, 0))
            image.save(path)
            if legacy_path is not None:
                shutil.copyfile(path, legacy_path)
            return path
        gt_by_id = {fid: xyz for fid, xyz in self._gt_pose_history}
        gt_positions = np.asarray([gt_by_id.get(int(fid), np.full(3, np.nan)) for fid in frame_ids], dtype=np.float32)
        has_gt = bool(np.isfinite(gt_positions).all(axis=1).any())
        positions_plot = positions
        gt_positions_plot = gt_positions
        ape_errors = None
        ape_metrics: dict[str, float] = {}
        pfgs360_metrics: dict[str, float] = {}
        sim3_aligned = False
        pfgs360_aligned = False
        if has_gt:
            positions_plot, ape_errors, ape_metrics, sim3_aligned = _compute_ape_translation(
                positions,
                gt_positions,
            )
            if self.trajectory_ate_mode in {"pfgs360_official", "both"}:
                (
                    pfgs360_positions,
                    pfgs360_gt,
                    pfgs360_errors,
                    pfgs360_metrics,
                    pfgs360_aligned,
                ) = _compute_pfgs360_ape_translation(positions, gt_positions)
                if (
                    self.trajectory_ate_mode == "pfgs360_official"
                    and pfgs360_aligned
                ):
                    positions_plot = pfgs360_positions
                    gt_positions_plot = pfgs360_gt
                    ape_errors = pfgs360_errors
        try:
            import matplotlib

            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d.art3d import Line3DCollection

            fig = plt.figure(figsize=(8.5, 6.2), dpi=120)
            ax = fig.add_subplot(111, projection="3d")
            plot_pred = _xyz_to_y_up_plot(positions_plot)
            all_for_limits = [plot_pred]
            valid_gt = np.zeros((len(frame_ids),), dtype=bool)
            plot_gt = None
            if has_gt:
                valid_gt = np.isfinite(gt_positions_plot).all(axis=1)
                plot_gt_all = _xyz_to_y_up_plot(gt_positions_plot)
                plot_gt = plot_gt_all[valid_gt]
                all_for_limits.append(plot_gt)
                ax.plot(
                    plot_gt[:, 0],
                    plot_gt[:, 1],
                    plot_gt[:, 2],
                    color="#6b7280",
                    linestyle="--",
                    linewidth=1.6,
                    label="GT",
                )
            if len(plot_pred) >= 2:
                segments = np.stack([plot_pred[:-1], plot_pred[1:]], axis=1)
                if ape_errors is not None and np.isfinite(ape_errors).any():
                    endpoint_errors = np.stack([ape_errors[:-1], ape_errors[1:]], axis=1)
                    finite_counts = np.isfinite(endpoint_errors).sum(axis=1)
                    segment_errors = np.divide(
                        np.nansum(endpoint_errors, axis=1),
                        np.maximum(finite_counts, 1),
                    )
                    segment_errors[finite_counts == 0] = np.nan
                    finite = np.isfinite(segment_errors)
                    if finite.any():
                        fill = float(np.nanmedian(segment_errors[finite]))
                        segment_errors = np.where(finite, segment_errors, fill)
                    else:
                        segment_errors = np.zeros((len(segments),), dtype=np.float32)
                    line_collection = Line3DCollection(segments, cmap="turbo", linewidth=2.2)
                    line_collection.set_array(segment_errors.astype(np.float32))
                    line_collection.set_label(f"{display_name} pred")
                    ax.add_collection3d(line_collection)
                    fig.colorbar(
                        line_collection,
                        ax=ax,
                        shrink=0.75,
                        pad=0.08,
                        label=(
                            "PFGS360 normalized APE"
                            if self.trajectory_ate_mode == "pfgs360_official"
                            else "APE translation"
                        ),
                    )
                else:
                    line_collection = Line3DCollection(segments, colors="#1f77b4", linewidth=2.2)
                    line_collection.set_label(f"{display_name} pred")
                    ax.add_collection3d(line_collection)
            else:
                ax.plot(
                    plot_pred[:, 0],
                    plot_pred[:, 1],
                    plot_pred[:, 2],
                    color="#1f77b4",
                    linewidth=2.2,
                    label=f"{display_name} pred",
                )
            ax.scatter(plot_pred[0, 0], plot_pred[0, 1], plot_pred[0, 2], c="limegreen", s=64, label="start")
            ax.scatter(plot_pred[-1, 0], plot_pred[-1, 1], plot_pred[-1, 2], c="red", s=64, label="latest")
            limits_pts = np.concatenate([arr for arr in all_for_limits if arr.size], axis=0)
            center = 0.5 * (limits_pts.min(axis=0) + limits_pts.max(axis=0))
            radius = max(float((limits_pts.max(axis=0) - limits_pts.min(axis=0)).max()) * 0.55, 1e-3)
            ax.set_xlim(center[0] - radius, center[0] + radius)
            ax.set_ylim(center[1] - radius, center[1] + radius)
            ax.set_zlim(center[2] - radius, center[2] + radius)
            ax.set_xlabel("X")
            ax.set_ylabel("Z")
            ax.set_zlabel("Y")
            if has_gt:
                align_text = "Sim(3) Umeyama" if sim3_aligned else "unaligned (<3 GT matches)"
                metric_lines: list[str] = []
                if (
                    self.trajectory_ate_mode in {"standard", "both"}
                    and ape_metrics
                ):
                    unit = "m" if self.trajectory_ate_mode == "standard" else "GT units"
                    metric_lines.append(
                        f"ATE RMSE ({align_text})={ape_metrics['rmse']:.3f} {unit}, "
                        f"mean={ape_metrics['mean']:.3f}, max={ape_metrics['max']:.3f}"
                    )
                if (
                    self.trajectory_ate_mode in {"pfgs360_official", "both"}
                    and pfgs360_aligned
                    and pfgs360_metrics
                ):
                    metric_lines.append(
                        "PFGS360 normalized ATE="
                        f"{pfgs360_metrics['pfgs360_ate']:.6f}, "
                        f"mean={pfgs360_metrics['pfgs360_ate_mean']:.6f}, "
                        f"max={pfgs360_metrics['pfgs360_ate_max']:.6f}"
                    )
                metric_text = "" if not metric_lines else "\n" + "\n".join(metric_lines)
                ax.set_title(f"{display_name} trajectory vs GT{metric_text}")
            else:
                ax.set_title(f"{display_name} trajectory (GT unavailable)")
            ax.view_init(elev=24, azim=-58)
            ax.legend(loc="upper left")
            fig.tight_layout()
            fig.savefig(path, facecolor="white")
            plt.close(fig)
        except Exception:
            self._save_topdown_trajectory(path, positions_plot)
        if legacy_path is not None:
            shutil.copyfile(path, legacy_path)
        return path

    def log_final_slam_trajectory(
        self,
        poses: list[tuple[int, torch.Tensor]],
        *,
        trajectory_metrics: dict[str, float],
        fallback_ate_rmse: float | None,
        step: int,
    ) -> str | None:
        """Log the final all-frame graph-plus-photometric trajectory."""

        if not poses or not self.save_local:
            return None
        history = [
            (int(frame_id), pose.detach().cpu().float()[:3, 3].numpy())
            for frame_id, pose in poses
            if tuple(pose.shape) == (4, 4)
            and bool(torch.isfinite(pose).all())
        ]
        if not history:
            return None
        dummy = FrontendOutput(
            frame_id=history[-1][0],
            timestamp=float(history[-1][0]),
            pose_c2w=torch.eye(4),
            relative_pose=None,
            pose_confidence=0.0,
            inverse_depth=None,
            depth_confidence=None,
            spherical_flow=None,
            keyframe_score=0.0,
            is_keyframe=False,
            ba_residual=None,
            tracking_status="final_slam_trajectory",
        )
        path = self._save_trajectory_panel(
            dummy,
            kind="slam_final",
            pred_history=history,
        )
        sim3_ate = trajectory_metrics.get("sim3_ate_rmse", fallback_ate_rmse)
        pfgs360_ate = trajectory_metrics.get("pfgs360_ate")
        primary_ate = (
            pfgs360_ate
            if self.trajectory_ate_mode == "pfgs360_official"
            else sim3_ate
        )
        payload: dict[str, object] = {}
        if self.run is not None and self._wandb is not None:
            payload["slam/final_trajectory_vs_gt"] = self._wandb.Image(str(path))
        if primary_ate is not None:
            payload["slam/final_ate_rmse"] = float(primary_ate)
        if (
            self.trajectory_ate_mode in {"standard", "both"}
            and sim3_ate is not None
        ):
            payload["slam/final_sim3_ate_rmse"] = float(sim3_ate)
        if (
            self.trajectory_ate_mode in {"pfgs360_official", "both"}
            and pfgs360_ate is not None
        ):
            payload["slam/final_pfgs360_ate"] = float(pfgs360_ate)
        se3_ate = trajectory_metrics.get("se3_ate_rmse")
        if se3_ate is not None:
            payload["slam/final_se3_ate_rmse"] = float(se3_ate)
        scale_drift = trajectory_metrics.get("scale_drift_percent")
        if scale_drift is not None:
            payload["slam/final_scale_drift_percent"] = float(scale_drift)
        path_length_ratio = trajectory_metrics.get("path_length_scale_ratio")
        if path_length_ratio is not None:
            payload["slam/final_path_length_scale_ratio"] = float(
                path_length_ratio
            )
        if self.slam_core_visual_wandb and self.run is not None:
            # The final all-frame result is a run summary, not an extra
            # timeline event.  A 100-frame run therefore remains Step 1..100.
            summary = getattr(self.run, "summary", None)
            if summary is not None:
                summary.update(payload)
        else:
            self._log_wandb_payload(payload, step=step)
        return str(path)

    def _save_backend_render_panel(
        self,
        output: FrontendOutput,
        source_frame: PanoFrame,
        render_pkg: dict,
    ) -> Path:
        target = _image_tensor_to_pil(source_frame.image)
        render = _image_tensor_to_pil(render_pkg["render"])
        if render.size != target.size:
            render = render.resize(target.size, Image.BILINEAR)
        w, h = target.size
        canvas = Image.new("RGB", (2 * w, h + 26), "white")
        canvas.paste(target, (0, 26))
        canvas.paste(render, (w, 26))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 6), "target panorama", fill=(0, 0, 0))
        draw.text((w + 8, 6), "backend render", fill=(0, 0, 0))
        canvas = _resize_to_max_width(canvas, 1600)
        path = self.visualization_dir / f"frame_{int(output.frame_id):06d}_backend_render_vs_gt.png"
        canvas.save(path)
        return path

    def observe_core_post_opt_render(self, diagnostic) -> None:
        """Replace a frame's buffered render with its post-optimization result."""

        if (
            not self.slam_core_visual_wandb
            or diagnostic is None
            or not self.save_local
        ):
            return
        frame_id = int(getattr(diagnostic, "frame_id"))
        frame_step = self._frame_step_by_id.get(frame_id)
        if frame_step is None or frame_step in self._core_committed_steps:
            return
        panel = self._make_keyframe_opt_render_panel(diagnostic)
        path = self.visualization_dir / (
            f"frame_{frame_id:06d}_backend_render_vs_gt.png"
        )
        panel.save(path)
        if self.run is not None and self._wandb is not None:
            self._log_wandb_payload(
                {
                    "backend/render_vs_gt_panorama": self._wandb.Image(str(path)),
                },
                step=frame_step,
            )

    def _save_backend_depth_panel(self, output: FrontendOutput, render_pkg: dict) -> Path:
        depth = render_pkg.get("depth")
        if depth is None:
            image = Image.new("RGB", (900, 480), "white")
            ImageDraw.Draw(image).text((20, 20), "no backend depth", fill=(0, 0, 0))
        else:
            image = _inverse_depth_to_pil(depth.detach().clamp_min(1e-6).reciprocal())
            image = _resize_to_max_width(image, 1200)
        path = self.visualization_dir / f"frame_{int(output.frame_id):06d}_backend_render_depth.png"
        image.save(path)
        return path

    def log_final_backend_trajectory(self, poses: list[tuple[int, torch.Tensor]], *, step: int) -> str | None:
        if not poses or not self.save_local:
            return None
        history = [(int(fid), pose.detach().cpu().float()[:3, 3].numpy()) for fid, pose in poses if pose.shape == (4, 4)]
        if not history:
            return None
        dummy = FrontendOutput(
            frame_id=history[-1][0],
            timestamp=float(history[-1][0]),
            pose_c2w=torch.eye(4),
            relative_pose=None,
            pose_confidence=0.0,
            inverse_depth=None,
            depth_confidence=None,
            spherical_flow=None,
            keyframe_score=0.0,
            is_keyframe=False,
            ba_residual=None,
            tracking_status="final_backend_trajectory",
        )
        path = self._save_trajectory_panel(dummy, kind="backend_final", pred_history=history)
        if self.run is not None and self._wandb is not None:
            self._log_wandb_payload(
                {"backend/final_trajectory_vs_gt": self._wandb.Image(str(path))},
                step=self._step + 1,
            )
        return str(path)

    def observe_backend_snapshot(self, snapshot, *, step: int) -> None:
        """Log asynchronous legacy backend snapshots."""

        poses = getattr(snapshot, "poses_c2w", {}) or {}
        for frame_id, pose in sorted(poses.items()):
            pose_cpu = pose.detach().cpu().float()
            if pose_cpu.shape != (4, 4):
                continue
            self._backend_pose_history = self._upsert_pose_history(
                self._backend_pose_history,
                int(frame_id),
                pose_cpu[:3, 3].numpy(),
            )
        if not self.save_local or not poses:
            return
        latest_id = int(max(poses))
        dummy = FrontendOutput(
            frame_id=latest_id,
            timestamp=float(latest_id),
            pose_c2w=torch.eye(4),
            relative_pose=None,
            pose_confidence=0.0,
            inverse_depth=None,
            depth_confidence=None,
            spherical_flow=None,
            keyframe_score=0.0,
            is_keyframe=True,
            ba_residual=None,
            tracking_status=f"backend_snapshot_{getattr(snapshot, 'tag', 'unknown')}",
        )
        path = self._save_trajectory_panel(dummy, kind="backend", pred_history=self._backend_pose_history)
        if self.run is not None and self._wandb is not None:
            payload = {
                "backend/trajectory_vs_gt": self._wandb.Image(str(path)),
                "backend/trajectory_png": str(path),
            }
            render_path = getattr(snapshot, "render_path", None)
            if render_path:
                payload["backend/render_vs_gt_panorama"] = self._wandb.Image(str(render_path))
                payload["backend/render_vs_gt_png"] = str(render_path)
            depth_path = getattr(snapshot, "depth_path", None)
            if depth_path:
                payload["backend/render_depth"] = self._wandb.Image(str(depth_path))
                payload["backend/render_depth_png"] = str(depth_path)
            self._log_wandb_payload(payload, step=self._step + 1)

    @staticmethod
    def _save_topdown_trajectory(path: Path, positions: np.ndarray) -> None:
        image = Image.new("RGB", (900, 640), "white")
        draw = ImageDraw.Draw(image)
        pts = positions[:, [0, 2]]
        mn = pts.min(axis=0)
        mx = pts.max(axis=0)
        span = np.maximum(mx - mn, 1e-3)
        norm = (pts - mn) / span
        xy = np.stack([40 + norm[:, 0] * 820, 600 - norm[:, 1] * 560], axis=-1)
        draw.line([tuple(p) for p in xy], fill=(31, 119, 180), width=3)
        for p in xy:
            draw.ellipse((p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3), fill=(31, 119, 180))
        draw.text((20, 20), "top-down trajectory fallback", fill=(0, 0, 0))
        image.save(path)

    def finish(self, summary: dict | None = None) -> None:
        if self.run is None:
            return
        if self.slam_core_visual_wandb:
            for frame_step in sorted(self._core_pending_payloads):
                self._flush_core_frame(frame_step)
        if summary:
            self.run.summary.update(summary)
        self.run.finish()


class PanoDroidGSSlamSystem:
    """Small orchestration layer matching the original SLAM staging."""

    def __init__(self, config: dict) -> None:
        self.config = config
        if not config["SphericalSelfiGlobalBackend"]["enabled"]:
            raise ValueError("This release requires SphericalSelfiGlobalBackend.")
        if config["Runtime"].get("async_backend"):
            raise ValueError("Use Runtime.async_photometric for this release.")
        self._apply_feedforward_window_frontend_defaults(config)
        self.frontend = build_frontend_from_config(config)
        mapping_cfg = config.get("Mapping", {})
        frontend_mode = str(config.get("Frontend", {}).get("mode", "graph")).lower()
        default_seed_source = "world_points_only" if frontend_mode == "panovggt_long" else "depth_pose"
        novel_cfg = (mapping_cfg.get("NovelGaussianInsertion", {}) or {})
        self.initializer = GaussianInitializer(
            max_seeds_per_keyframe=int(mapping_cfg.get("max_seeds_per_keyframe", 2048)),
            min_confidence=float(mapping_cfg.get("min_depth_confidence", 0.15)),
            sky_mask_enable=bool(mapping_cfg.get("sky_mask_enable", False)),
            sky_mask_top_ratio=float(mapping_cfg.get("sky_mask_top_ratio", 0.58)),
            sky_mask_min_blue=float(mapping_cfg.get("sky_mask_min_blue", 0.35)),
            sky_mask_blue_margin=float(mapping_cfg.get("sky_mask_blue_margin", 0.05)),
            sky_mask_cloud_brightness=float(mapping_cfg.get("sky_mask_cloud_brightness", 0.72)),
            sky_mask_cloud_saturation=float(mapping_cfg.get("sky_mask_cloud_saturation", 0.22)),
            sky_mask_texture_threshold=float(mapping_cfg.get("sky_mask_texture_threshold", 0.08)),
            sky_mask_source=str(mapping_cfg.get("sky_mask_source", "heuristic")),
            voxel_sizes=tuple(config.get("Hierarchical", {}).get("voxel_size_lis", [0.12, 0.45, 1.8])),
            seed_source=str(mapping_cfg.get("seed_source", default_seed_source)),
            insertion_strategy=str(novel_cfg.get("strategy", "legacy")),
            pfgs360_voxel_size=float(novel_cfg.get("voxel_size", 0.12)),
            pfgs360_gaussian_scale_mode=str(novel_cfg.get("gaussian_scale_mode", "voxel")),
            pfgs360_gaussian_scale_factor=float(novel_cfg.get("gaussian_scale_factor", 1.25)),
            pfgs360_gaussian_scale_min=float(novel_cfg.get("gaussian_scale_min", 0.008)),
            pfgs360_gaussian_scale_max=float(novel_cfg.get("gaussian_scale_max", 0.08)),
            pfgs360_gaussian_scale_lat_cos_min=float(novel_cfg.get("gaussian_scale_lat_cos_min", 0.25)),
            temporal_pair_conf_min=float(novel_cfg.get("temporal_pair_conf_min", 0.70)),
        )
        map_cfg = config.get("MapRepresentation", {}) if isinstance(config, dict) else {}
        map_mode = str(map_cfg.get("mode", "anchor_scaffold_panorama") or "anchor_scaffold_panorama").lower()
        if map_mode == "anchor_scaffold_panorama":
            self.map = PanoGaussianMap(config=config)
        else:
            raise ValueError(
                "Unsupported MapRepresentation.mode "
                f"{map_mode!r}; expected 'anchor_scaffold_panorama'."
            )
        render_cfg = config.get("Renderer", {})
        self.renderer = PFGS360Renderer(
            config=config,
            extra_gsplat360_roots=list(render_cfg.get("extra_gsplat360_roots", [])),
            allow_fallback=bool(render_cfg.get("allow_smoke_fallback", True)),
        )
        self.mapper = PanoGaussianMapper(
            self.map,
            renderer=self.renderer,
            lr=float(config.get("Mapping", {}).get("lr", 2e-3)),
        )
        self.spherical_selfi_global_backend = None
        spherical_global_cfg = config.get("SphericalSelfiGlobalBackend", {})
        if isinstance(spherical_global_cfg, dict) and bool(spherical_global_cfg.get("enabled", False)):
            if not isinstance(self.map, PanoGaussianMap):
                raise ValueError(
                    "SphericalSelfiGlobalBackend requires MapRepresentation.mode='anchor_scaffold_panorama'."
                )
            from backend.pano_gs.spherical_selfi_global import SphericalSelfiGlobalBackend

            # Runtime Fibonacci/window/sky settings are the shared source of
            # truth.  Backend-local values remain valid explicit overrides.
            spherical_global_cfg = dict(spherical_global_cfg)
            graph_cfg = dict(spherical_global_cfg.get("global_graph", {}) or {})
            runtime_cfg = dict(config.get("SphericalSelfiRuntime", {}) or {})
            fibonacci_cfg = dict(runtime_cfg.get("fibonacci", {}) or {})
            window_cfg = dict(runtime_cfg.get("window", {}) or {})
            sky_cfg = dict(runtime_cfg.get("sky", {}) or {})
            inherited = {
                "fibonacci_seed": fibonacci_cfg.get("seed"),
                "fibonacci_oversample_factor": fibonacci_cfg.get("oversample_factor"),
                "min_depth": fibonacci_cfg.get("min_depth"),
                "max_depth": fibonacci_cfg.get("max_depth"),
                "expected_overlap_frames": window_cfg.get("expected_overlap_frames"),
                "enforce_exact_overlap": window_cfg.get("enforce_exact_overlap"),
                "sky_threshold": sky_cfg.get("threshold"),
            }
            for key, value in inherited.items():
                if value is not None:
                    graph_cfg.setdefault(key, value)
            spherical_global_cfg["global_graph"] = graph_cfg
            voxel_cfg = dict(config.get("VoxelAnchorRefiner", {}) or {})
            voxel_refiner_enabled = bool(voxel_cfg.get("enabled", False))
            spherical_global_cfg["_voxel_anchor_refiner_enabled"] = (
                voxel_refiner_enabled
            )
            if voxel_refiner_enabled:
                rendered_cfg = dict(
                    spherical_global_cfg.get("rendered_overlap_alignment", {}) or {}
                )
                dedup_cfg = dict(
                    spherical_global_cfg.get("insertion_dedup", {}) or {}
                )
                if not bool(rendered_cfg.get("enabled", False)):
                    raise ValueError(
                        "VoxelAnchorRefiner requires "
                        "SphericalSelfiGlobalBackend.rendered_overlap_alignment.enabled=true"
                    )
                if (
                    _requires_refiner_insertion_dedup(spherical_global_cfg)
                    and not bool(dedup_cfg.get("enabled", False))
                ):
                    raise ValueError(
                        "VoxelAnchorRefiner requires "
                        "SphericalSelfiGlobalBackend.insertion_dedup.enabled=true"
                    )
                voxel_sizes = tuple(
                    float(value)
                    for value in voxel_cfg.get(
                        "voxel_sizes", (0.04, 0.08, 0.16, 0.32)
                    )
                )
                fusion_sizes = tuple(
                    float(value)
                    for value in (
                        spherical_global_cfg.get("voxel_fusion", {}) or {}
                    ).get("voxel_sizes", (0.04, 0.08, 0.16, 0.32))
                )
                if voxel_sizes != fusion_sizes:
                    raise ValueError(
                        "VoxelAnchorRefiner.voxel_sizes must exactly match "
                        "SphericalSelfiGlobalBackend.voxel_fusion.voxel_sizes"
                    )
                adapter_dim = int(voxel_cfg.get("adapter_dim", 24))
                head_cfg = dict(config.get("head", {}) or {})
                if int(head_cfg.get("feature_dim", 24)) != adapter_dim:
                    raise ValueError(
                        "VoxelAnchorRefiner.adapter_dim must match head.feature_dim"
                    )
                iterations = int(voxel_cfg.get("iterations", 3))
                if str(voxel_cfg.get("architecture", "")).strip().lower() == "neighbour_attention":
                    # The v5 refiner is trained with a random 1..max_iterations
                    # count, so any count in that range is in distribution.
                    maximum = int(dict(voxel_cfg.get("v5", {}) or {}).get("max_iterations", 8))
                    if not 1 <= iterations <= maximum:
                        raise ValueError(
                            f"v5 VoxelAnchorRefiner.iterations must be in [1, {maximum}]"
                        )
                elif iterations != 3:
                    raise ValueError(
                        "VoxelAnchorRefiner requires exactly three refinement iterations"
                    )
                if int(head_cfg.get("rgb_sh_degree", 2)) != 2:
                    raise ValueError(
                        "VoxelAnchorRefiner requires head.rgb_sh_degree=2"
                    )
                if int(spherical_global_cfg.get("rgb_sh_degree", 2)) != 2:
                    raise ValueError(
                        "VoxelAnchorRefiner requires "
                        "SphericalSelfiGlobalBackend.rgb_sh_degree=2"
                    )
                if bool(render_cfg.get("allow_smoke_fallback", True)):
                    raise ValueError(
                        "VoxelAnchorRefiner formal integration requires the real "
                        "gsplat360 renderer (Renderer.allow_smoke_fallback=false)"
                    )

            self.spherical_selfi_global_backend = SphericalSelfiGlobalBackend(
                self.map,
                mapper=self.mapper,
                renderer=self.renderer,
                pose_canonicalized_packet_refiner=getattr(
                    self.frontend,
                    "refine_pose_canonicalized_packet",
                    None,
                ),
                packet_refiner_release=getattr(
                    self.frontend,
                    "release_pose_canonicalized_refiner_inputs",
                    None,
                ),
                config=spherical_global_cfg,
                # Private side channel for BoW loop verification; only used
                # when loop_closure.retrieval.method is bow/hybrid.
                loop_keypoint_matcher=(
                    getattr(self.frontend, "match_loop_keypoints", None)
                    if getattr(self.frontend, "loop_keypoints_enabled", False)
                    else None
                ),
                # Joint PanoVGGT forward for amb3r_backend (default off).
                joint_geometry_forward=(
                    getattr(self.frontend, "joint_geometry_forward", None)
                    if getattr(self.frontend, "joint_frame_sources_enabled", False)
                    else None
                ),
            )
        self._configure_runtime_instrumentation(config)

    def _configure_runtime_instrumentation(self, config: dict) -> None:
        """Attach the per-window stage profiler and held-out selector.

        Both are inert unless enabled by config: the profiler only exists when
        ``RuntimeProfiling.enabled`` is true (and only synchronizes CUDA when
        ``Runtime.profile_sync_cuda`` is true); the held-out selector only
        changes behavior when ``Results.heldout_eval.enabled`` is true.
        """

        backend = self.spherical_selfi_global_backend
        spherical_enabled = backend is not None and bool(
            getattr(backend, "enabled", False)
        )
        profile_cfg = config.get("RuntimeProfiling", {})
        profiling_enabled = isinstance(profile_cfg, dict) and bool(
            profile_cfg.get("enabled", False)
        )
        runtime_cfg = config.get("Runtime", {})
        sync_cuda = isinstance(runtime_cfg, dict) and bool(
            runtime_cfg.get("profile_sync_cuda", False)
        )
        self.stage_profiler = (
            WindowStageProfiler(sync_cuda=sync_cuda)
            if profiling_enabled and spherical_enabled
            else None
        )
        self.heldout_selector = HeldoutFrameSelector.from_config(config)
        if self.heldout_selector.enabled:
            if not spherical_enabled:
                raise ValueError(
                    "Results.heldout_eval requires SphericalSelfiGlobalBackend"
                )
            strategy = str(
                dict(
                    dict(config.get("SphericalSelfiGlobalBackend", {}) or {}).get(
                        "map_optimization", {}
                    )
                    or {}
                ).get("strategy", "")
            ).strip().lower()
            if strategy not in {"pfgs360_full_50_50", "pfgs360_official_chunkwise"}:
                raise ValueError(
                    "Results.heldout_eval currently supports only the PFGS360 "
                    "map_optimization strategies"
                )
            results_cfg = dict(config.get("Results", {}) or {})
            if not bool(
                results_cfg.get(
                    "render_final_all_frames",
                    results_cfg.get("save_final_all_frame_renders", False),
                )
            ):
                raise ValueError(
                    "Results.heldout_eval requires Results.render_final_all_frames"
                )
            # The SkySphere excludes held-out frames from its initialisation
            # and optimisation (optimize_sky_sphere excluded_frame_ids); the
            # cubemap SkyBox does not implement that exclusion yet.
            sky_cfg = config.get("SkyBox", {})
            if isinstance(sky_cfg, dict) and bool(sky_cfg.get("enabled", False)):
                raise ValueError(
                    "Results.heldout_eval does not support SkyBox.enabled"
                )
        if spherical_enabled:
            backend.stage_profiler = self.stage_profiler
            backend.heldout_selector = (
                self.heldout_selector if self.heldout_selector.enabled else None
            )
            if hasattr(self.frontend, "stage_profiler"):
                self.frontend.stage_profiler = self.stage_profiler
            if hasattr(self.frontend, "heldout_selector"):
                self.frontend.heldout_selector = (
                    self.heldout_selector if self.heldout_selector.enabled else None
                )
            records = getattr(self.frontend, "nonkeyframe_records", None)
            if callable(records) and hasattr(backend, "nonkeyframe_records_provider"):
                backend.nonkeyframe_records_provider = records

    @staticmethod
    def _apply_feedforward_window_frontend_defaults(config: dict) -> None:
        frontend_mode = str(config.get("Frontend", {}).get("mode", "graph")).lower()
        if frontend_mode != "panovggt_long":
            return
        backend_cfg = config.get("BackendOptimization", {})
        if not isinstance(backend_cfg, dict):
            return
        ff_cfg = backend_cfg.get("FeedForwardWindow", {})
        ff_enabled = isinstance(ff_cfg, dict) and bool(ff_cfg.get("enabled", False))
        chunk_enabled = bool(backend_cfg.get("optimize_after_every_chunk", False))
        if not ff_enabled and not chunk_enabled:
            return
        history_keyframes = max(
            0,
            int(
                ff_cfg.get(
                    "history_keyframes",
                    backend_cfg.get("recent_keyframe_observation_frames", 2),
                )
                if isinstance(ff_cfg, dict)
                else backend_cfg.get("recent_keyframe_observation_frames", 2)
            ),
        )
        pano_cfg = config.setdefault("PanoVGGT", {})
        if not isinstance(pano_cfg, dict):
            return
        joint_cfg = pano_cfg.setdefault("JointInference", {})
        if isinstance(joint_cfg, dict):
            joint_cfg["max_history_frames"] = history_keyframes

    def _backend_feedback_cfg(self) -> dict:
        cfg = self.config.get("BackendFeedback", {})
        return cfg if isinstance(cfg, dict) else {}

    def _backend_feedback_enabled(self) -> bool:
        return bool(self._backend_feedback_cfg().get("enabled", False))

    @staticmethod
    def _pose_det(pose: torch.Tensor) -> float:
        return float(torch.linalg.det(pose[:3, :3].detach().float()).cpu())

    def _backend_feedback_hard_gate(
        self,
        *,
        frame_id: int,
        pose_c2w: torch.Tensor,
        metrics: dict,
        first_keyframe_id: int | None,
        registered_keyframes: set[int],
    ) -> dict:
        cfg = self._backend_feedback_cfg()
        min_steps = int(cfg.get("min_optimization_steps", 1))
        require_loss = bool(cfg.get("require_finite_loss", True))
        reject_first = bool(cfg.get("reject_first_keyframe_pose_feedback", True))
        min_det = float(cfg.get("min_rotation_det", 0.5))
        max_det = float(cfg.get("max_rotation_det", 1.5))
        steps_raw = metrics.get("steps", 0.0)
        steps = float(steps_raw.detach().cpu()) if torch.is_tensor(steps_raw) else float(steps_raw or 0.0)
        loss_raw = metrics.get("loss")
        loss = float(loss_raw.detach().cpu()) if torch.is_tensor(loss_raw) else (float(loss_raw) if loss_raw is not None else None)
        decision = {
            "frame_id": int(frame_id),
            "accepted": False,
            "reason": "unknown",
            "steps": steps,
            "loss": loss,
            "is_first_keyframe": bool(first_keyframe_id is not None and int(frame_id) == int(first_keyframe_id)),
            "det_rotation": None,
        }
        if int(frame_id) not in registered_keyframes:
            decision["reason"] = "not_registered_keyframe"
            return decision
        if decision["is_first_keyframe"] and reject_first:
            decision["reason"] = "first_keyframe_rejected"
            return decision
        if steps < float(min_steps):
            decision["reason"] = "insufficient_optimization_steps"
            return decision
        if require_loss and (loss is None or not np.isfinite(loss)):
            decision["reason"] = "nonfinite_loss"
            return decision
        if not torch.is_tensor(pose_c2w) or tuple(pose_c2w.shape) != (4, 4):
            decision["reason"] = "invalid_pose_shape"
            return decision
        pose = pose_c2w.detach().float()
        if not bool(torch.isfinite(pose).all()):
            decision["reason"] = "nonfinite_pose"
            return decision
        expected_bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], device=pose.device, dtype=pose.dtype)
        if not bool(torch.allclose(pose[3], expected_bottom, atol=1.0e-4, rtol=1.0e-4)):
            decision["reason"] = "invalid_homogeneous_row"
            return decision
        det = self._pose_det(pose)
        decision["det_rotation"] = det
        if not np.isfinite(det) or det < min_det or det > max_det:
            decision["reason"] = "invalid_rotation_determinant"
            return decision
        decision["accepted"] = True
        decision["reason"] = "accepted"
        return decision

    def _collect_backend_feedback_updates(
        self,
        metrics: dict,
    ) -> tuple[dict[int, torch.Tensor], list[dict]]:
        if not self._backend_feedback_enabled():
            return {}, []
        cfg = self._backend_feedback_cfg()
        registered = {int(kf.frame_id) for kf in self.mapper.keyframes}
        window_keyframes = set(int(fid) for fid in getattr(self.mapper.stats, "last_window_keyframes", []))
        eligible = window_keyframes if window_keyframes else registered
        first_id = int(self.mapper.keyframes[0].frame_id) if self.mapper.keyframes else None
        alpha = float(cfg.get("blend_alpha", 1.0))
        current_poses = getattr(self.frontend, "pose_by_frame", {})
        updates: dict[int, torch.Tensor] = {}
        decisions: list[dict] = []
        for frame_id, refined_pose in self.mapper.refined_keyframe_poses():
            fid = int(frame_id)
            if fid not in eligible:
                continue
            decision = self._backend_feedback_hard_gate(
                frame_id=fid,
                pose_c2w=refined_pose,
                metrics=metrics,
                first_keyframe_id=first_id,
                registered_keyframes=registered,
            )
            if decision["accepted"]:
                current = current_poses.get(fid) if isinstance(current_poses, dict) else None
                if torch.is_tensor(current) and tuple(current.shape) == (4, 4):
                    update = _se3_blend_pose(current.detach().cpu(), refined_pose.detach().cpu(), alpha)
                else:
                    update = refined_pose.detach().cpu().float()
                updates[fid] = update
                decision["blend_alpha"] = alpha
            decisions.append(decision)
        return updates, decisions

    def _apply_backend_feedback_updates(self, updates: dict[int, torch.Tensor]) -> int:
        if not updates:
            return 0
        apply_updates = getattr(self.frontend, "apply_backend_pose_updates", None)
        if not callable(apply_updates):
            self.mapper.stats.notes.append("backend feedback skipped: frontend has no apply_backend_pose_updates")
            return 0
        try:
            apply_updates(
                updates,
                update_last_keyframe_anchor=bool(
                    self._backend_feedback_cfg().get("update_last_keyframe_anchor", True)
                ),
            )
        except TypeError:
            apply_updates(updates)
        return len(updates)

    def run(self, *, max_frames: int | None = None) -> dict:
        run_started_unix = time.time()
        run_started_perf = time.perf_counter()
        self.frontend.initialize({"config": self.config})
        results_cfg = self.config.get("Results", {})
        output_dir = Path(results_cfg.get("save_dir", "outputs/pano_droid_gs_slam"))
        output_dir.mkdir(parents=True, exist_ok=True)
        logger = SlamRuntimeLogger(self.config, output_dir)
        if torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except RuntimeError:
                pass
        refine_steps = int(self.config.get("Mapping", {}).get("refine_steps_per_keyframe", 0))
        mapping_cfg = self.config.get("Mapping", {})
        novel_cfg = mapping_cfg.get("NovelGaussianInsertion", {}) if isinstance(mapping_cfg, dict) else {}
        novel_cfg = novel_cfg if isinstance(novel_cfg, dict) else {}
        replace_fuse_enabled = (
            bool(novel_cfg.get("enabled", False))
            and str(novel_cfg.get("strategy", "legacy")).lower() == "pfgs360_replace_fuse"
        )
        first_chunk_multiframe_init = bool(novel_cfg.get("first_chunk_multiframe_init", False))
        insert_keyframe_policy = str(novel_cfg.get("insert_keyframe_policy", "frontend") or "frontend").lower()
        insert_keyframe_block_size = max(
            1,
            int(
                novel_cfg.get(
                    "insert_keyframe_block_size",
                    (self.config.get("PanoVGGT", {}) or {}).get("chunk_size", 1),
                )
            ),
        )
        force_chunk_block_insertions = bool(
            replace_fuse_enabled and insert_keyframe_policy in {"new_block_last", "chunk_block_last"}
        )
        bootstrap_cfg = mapping_cfg.get("BootstrapOptimization", {}) if isinstance(mapping_cfg, dict) else {}
        bootstrap_enabled = bool(bootstrap_cfg.get("enabled", False))
        bootstrap_steps = int(bootstrap_cfg.get("first_keyframe_steps", 0))
        bootstrap_save_every = max(1, int(bootstrap_cfg.get("save_every", 25)))
        backend_cfg = self.config.get("BackendOptimization", {})
        feedforward_cfg = backend_cfg.get("FeedForwardWindow", {}) if isinstance(backend_cfg, dict) else {}
        feedforward_cfg = feedforward_cfg if isinstance(feedforward_cfg, dict) else {}
        feedforward_window_enabled = bool(feedforward_cfg.get("enabled", False)) or bool(
            backend_cfg.get("optimize_after_every_chunk", False)
        )
        frontend_mode = str(self.config.get("Frontend", {}).get("mode", "") or "").lower()
        resplat_fusion_cfg = self.config.get("ReSplatFusion", {})
        resplat_fusion_cfg = resplat_fusion_cfg if isinstance(resplat_fusion_cfg, dict) else {}
        resplat_direct_fusion_enabled = bool(resplat_fusion_cfg.get("enabled", False)) and frontend_mode in {
            "pano_resplat_online",
            "panoresplat_online",
            "resplat_online",
        }
        spherical_selfi_global_enabled = bool(
            self.spherical_selfi_global_backend is not None
            and getattr(self.spherical_selfi_global_backend, "enabled", False)
        )
        resplat_global_cfg = backend_cfg.get("ReSplatGlobal", {}) if isinstance(backend_cfg, dict) else {}
        resplat_global_cfg = resplat_global_cfg if isinstance(resplat_global_cfg, dict) else {}
        resplat_global_iters = int(resplat_global_cfg.get("iters", 20))
        non_keyframe_steps = int(backend_cfg.get("non_keyframe_steps", 0))
        pano_cfg = self.config.get("PanoVGGT", {})
        keyframe_anchor_cfg = pano_cfg.get("KeyframeAnchor", {}) if isinstance(pano_cfg, dict) else {}
        decision_logging_enabled = bool(keyframe_anchor_cfg.get("enabled", False))
        decision_path = output_dir / "keyframe_decisions.jsonl"
        decision_file = open(decision_path, "w", encoding="utf-8") if decision_logging_enabled else None
        feedback_cfg = self._backend_feedback_cfg()
        feedback_logging_enabled = self._backend_feedback_enabled() and bool(feedback_cfg.get("log_decisions", True))
        feedback_path = output_dir / "backend_feedback_decisions.jsonl"
        feedback_file = open(feedback_path, "w", encoding="utf-8") if feedback_logging_enabled else None
        profile_cfg = self.config.get("RuntimeProfiling", {})
        profiling_enabled = bool(profile_cfg.get("enabled", False)) if isinstance(profile_cfg, dict) else False
        profile_path = output_dir / str(profile_cfg.get("path", "runtime_profile.jsonl")) if profiling_enabled else None
        profile_file = open(profile_path, "w", encoding="utf-8") if profile_path is not None else None
        keyframe_decision_count = 0
        backend_feedback_decision_count = 0
        backend_feedback_applied_count = 0
        last_profiled_frontend_chunk: int | None = None
        last_optimized_frontend_chunk: int | None = None
        last_feedforward_metrics: dict = {}
        recent_feedforward_chunks: list[tuple[int | None, list[int]]] = []
        frame_cache: dict[int, PanoFrame] = {}
        final_frame_records: dict[int, dict] = {}
        local_ba_window_records: list[dict] = []
        loop_window_records: list[dict] = []
        whitening_window_records: list[dict] = []
        frontend_sky_cache: dict[
            int, tuple[torch.Tensor | None, torch.Tensor | None]
        ] = {}
        chunk_keyframe_anchor_frame_id: int | None = None
        frame_count = 0
        keyframes = 0
        resplat_fusion_count = 0
        last_status = None
        frontend_sky_required = str(mapping_cfg.get("sky_mask_source", "heuristic") or "heuristic").lower() in {
            "panovggt",
            "panovggt_head",
            "pano_vggt",
            "m3",
            "m3_head",
        }

        profile_write_lock = threading.Lock()

        def write_profile(event: str, **values) -> None:
            if not profiling_enabled:
                return
            profile = {"event": str(event), **values}
            if profile_file is not None:
                line = json.dumps(profile, sort_keys=True) + "\n"
                with profile_write_lock:
                    profile_file.write(line)
                    profile_file.flush()

        stage_profiler = getattr(self, "stage_profiler", None)
        heldout_selector = getattr(self, "heldout_selector", None)
        invalid_mask_enabled = InvalidRegionMaskConfig.from_config(self.config).enabled

        def emit_window_stage_profiles(*, final: bool = False) -> None:
            if stage_profiler is None:
                return
            if final:
                through = None
            else:
                window_order = list(
                    getattr(self.spherical_selfi_global_backend, "window_order", [])
                    or []
                )
                if not window_order:
                    return
                through = max(int(value) for value in window_order)
            for record in stage_profiler.pop_records_through(through):
                record.pop("event", None)
                write_profile(WINDOW_STAGE_EVENT, **record)
                logger.observe_profile({"event": WINDOW_STAGE_EVENT, **record})

        def frontend_sky_for_frame(
            frame_id: int,
            image: torch.Tensor,
        ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
            cached = frontend_sky_cache.get(int(frame_id))
            if cached is not None:
                return cached
            height, width = int(image.shape[-2]), int(image.shape[-1])
            probability_getter = getattr(
                self.frontend, "sky_probability_for_frame", None
            )
            probability = (
                probability_getter(
                    int(frame_id),
                    image_size=(height, width),
                )
                if callable(probability_getter)
                else None
            )
            mask_getter = getattr(self.frontend, "sky_mask_for_frame", None)
            mask = (
                mask_getter(int(frame_id), image_size=(height, width))
                if callable(mask_getter)
                else None
            )
            if mask is None and frontend_sky_required:
                raise RuntimeError(
                    f"frame {int(frame_id)}: Mapping.sky_mask_source=panovggt_head requires PanoVGGT sky head mask."
                )
            if mask is None and bool(mapping_cfg.get("sky_mask_enable", False)):
                mask = self.initializer._configured_sky_mask(
                    image,
                    (height, width),
                    device=torch.device("cpu"),
                    insertion_hints=None,
                )
            normalized_mask = (
                None if mask is None else mask.detach().cpu().bool()
            )
            normalized_probability = (
                None
                if probability is None
                else probability.detach().cpu().to(torch.float16)
            )
            if normalized_probability is None and normalized_mask is not None:
                normalized_probability = normalized_mask.to(torch.float16)
            result = (normalized_mask, normalized_probability)
            frontend_sky_cache[int(frame_id)] = result
            return result

        def frontend_sky_mask_for_frame(
            frame_id: int,
            image: torch.Tensor,
        ) -> torch.Tensor | None:
            return frontend_sky_for_frame(frame_id, image)[0]

        def current_frontend_chunk_frame_ids_full() -> list[int]:
            ids: list[int] = []
            profile = getattr(self.frontend, "last_profile", None)
            if isinstance(profile, dict) and "frame_start" in profile and "frame_end" in profile:
                try:
                    start = int(profile.get("frame_start"))
                    end = int(profile.get("frame_end"))
                    if end >= start:
                        ids.extend(range(start, end + 1))
                except (TypeError, ValueError):
                    ids.clear()
            return [int(fid) for fid in ids]

        def backend_effective_keyframe_flag(out: FrontendOutput) -> bool:
            nonlocal chunk_keyframe_anchor_frame_id
            if not force_chunk_block_insertions:
                return bool(out.is_keyframe)
            ids = current_frontend_chunk_frame_ids_full()
            if chunk_keyframe_anchor_frame_id is None:
                if ids:
                    chunk_keyframe_anchor_frame_id = int(min(ids))
                else:
                    chunk_keyframe_anchor_frame_id = int(out.frame_id)
            rel = int(out.frame_id) - int(chunk_keyframe_anchor_frame_id)
            return bool(rel >= 0 and ((rel + 1) % int(insert_keyframe_block_size) == 0))

        def world_points_from_inverse_depth(
            inverse_depth: torch.Tensor,
            pose_c2w: torch.Tensor,
            image_hw: tuple[int, int],
        ) -> torch.Tensor:
            height, width = int(image_hw[0]), int(image_hw[1])
            inv = inverse_depth.detach().float()
            if inv.ndim == 2:
                inv = inv.unsqueeze(0)
            elif inv.ndim == 3 and int(inv.shape[0]) != 1:
                inv = inv[:1]
            if tuple(inv.shape[-2:]) != (height, width):
                inv = F.interpolate(inv.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False)[0]
            depth = inv.clamp_min(1.0e-6).reciprocal()
            pixels = pixel_grid(height, width, device=depth.device, dtype=depth.dtype)
            bearings = erp_pixel_to_bearing(pixels, height, width).to(device=depth.device, dtype=depth.dtype)
            cam_points = bearings * depth[0].unsqueeze(-1)
            pose = pose_c2w.detach().to(device=depth.device, dtype=depth.dtype)
            if tuple(pose.shape) != (4, 4):
                raise ValueError(f"Expected pose_c2w as 4x4, got {tuple(pose.shape)}")
            return (cam_points.reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3].view(1, 3)).reshape(height, width, 3)


        def source_invalid_mask(source_frame: PanoFrame) -> torch.Tensor | None:
            """``Dataset.invalid_mask`` of a loaded frame (None when disabled)."""

            if not invalid_mask_enabled:
                return None
            value = (source_frame.meta or {}).get("invalid_mask")
            if value is None:
                return None
            return torch.as_tensor(value).detach().cpu().bool()

        def remember_final_frame(
            out: FrontendOutput,
            source_frame: PanoFrame,
            sky_mask: torch.Tensor | None,
            sky_probability: torch.Tensor | None,
        ) -> None:
            gt_pose = None
            meta = source_frame.meta or {}
            if meta.get("gt_c2w") is not None:
                gt_pose = torch.as_tensor(meta["gt_c2w"]).detach().cpu().float()
            final_frame_records[int(out.frame_id)] = {
                "image": source_frame.image.detach().cpu().float(),
                "pose_c2w": out.pose_c2w.detach().cpu().float(),
                "gt_c2w": gt_pose,
                "sky_mask": None if sky_mask is None else sky_mask.detach().cpu().bool(),
                "sky_probability": (
                    None
                    if sky_probability is None
                    else sky_probability.detach().cpu().to(torch.float16)
                ),
            }
            frame_invalid_mask = source_invalid_mask(source_frame)
            if frame_invalid_mask is not None:
                final_frame_records[int(out.frame_id)]["invalid_mask"] = frame_invalid_mask

        def update_frontend_graph_window_hint(out) -> None:
            if not bool(backend_cfg.get("use_frontend_graph_window", False)):
                return
            setter = getattr(self.mapper, "set_frontend_graph_window_ids", None)
            if not callable(setter):
                return
            ids: list[int] = []
            decisions = getattr(self.frontend, "keyframe_decision_history", None)
            if isinstance(decisions, list):
                for decision in reversed(decisions):
                    if int(decision.get("frame_id", -1)) != int(out.frame_id):
                        continue
                    ids.extend(int(fid) for fid in decision.get("recent_history_ids", ()) if fid is not None)
                    anchor_id = decision.get("anchor_frame_id")
                    if anchor_id is not None:
                        ids.append(int(anchor_id))
                    break
            ids.append(int(out.frame_id))
            setter(ids)

        def drain_keyframe_decisions(*, step: int | None = None) -> None:
            nonlocal keyframe_decision_count
            if decision_file is None:
                return
            pop_decisions = getattr(self.frontend, "pop_keyframe_decisions", None)
            if not callable(pop_decisions):
                return
            for decision in pop_decisions():
                decision_file.write(json.dumps(decision, sort_keys=True) + "\n")
                decision_file.flush()
                keyframe_decision_count += 1
                logger.observe_keyframe_decision(decision, step=step)

        def drain_frontend_keyframe_graph_pose_updates() -> int:
            pop_updates = getattr(self.frontend, "pop_keyframe_graph_pose_updates", None)
            apply_updates = getattr(self.mapper, "apply_frontend_pose_updates", None)
            if not callable(pop_updates) or not callable(apply_updates):
                return 0
            updates = pop_updates()
            if not updates:
                return 0
            return int(apply_updates(updates))

        def recent_chunk_observation_chunks() -> int:
            return max(
                1,
                int(
                    backend_cfg.get(
                        "recent_chunk_observation_chunks",
                        feedforward_cfg.get("recent_chunk_observation_chunks", 1),
                    )
                ),
            )

        def current_frontend_chunk_index() -> int | None:
            profile = getattr(self.frontend, "last_profile", None)
            if not isinstance(profile, dict) or "chunk_index" not in profile:
                return None
            try:
                return int(profile.get("chunk_index"))
            except (TypeError, ValueError):
                return None


        def recent_backend_scope_frame_ids() -> list[int]:
            chunks: list[list[int]] = []
            for _, chunk_ids in recent_feedforward_chunks[-2:]:
                ids: list[int] = []
                for fid in chunk_ids:
                    value = int(fid)
                    if value not in ids:
                        ids.append(value)
                if ids:
                    chunks.append(ids)
            current_ids: list[int] = []
            for fid in current_frontend_chunk_frame_ids_full():
                value = int(fid)
                if value not in current_ids:
                    current_ids.append(value)
            if current_ids and current_ids not in chunks:
                chunks.append(current_ids)
            chunks = chunks[-2:]
            out: list[int] = []
            for chunk_ids in chunks:
                for fid in chunk_ids:
                    value = int(fid)
                    if value not in out:
                        out.append(value)
            return out

        def recent_chunk_keyframe_ids_for_backend_scope() -> list[int]:
            ids = recent_backend_scope_frame_ids()
            registered = {int(kf.frame_id) for kf in self.mapper.keyframes}
            return [int(fid) for fid in ids if int(fid) in registered]


        pending_spherical_selfi_geometry_updates: dict[int, object] = {}
        spherical_selfi_local_inverse_depth: dict[int, torch.Tensor] = {}
        spherical_selfi_global_pose: dict[int, torch.Tensor] = {}
        spherical_selfi_geometry_by_frame: dict[int, object] = {}
        spherical_selfi_output_by_frame: dict[int, FrontendOutput] = {}
        spherical_selfi_geometry_revision = 0

        def apply_spherical_selfi_geometry_updates(
            updates: dict[int, object],
            outputs: list[FrontendOutput],
            *,
            complete_snapshot: bool = False,
            revision: int | None = None,
            geometry_reason: str | None = None,
        ) -> None:
            nonlocal spherical_selfi_geometry_revision
            if not updates:
                return
            if revision is not None and int(revision) <= spherical_selfi_geometry_revision:
                return

            staged_local_inverse = dict(spherical_selfi_local_inverse_depth)
            staged_geometry = (
                {} if complete_snapshot else dict(spherical_selfi_geometry_by_frame)
            )
            staged_poses = (
                {} if complete_snapshot else dict(spherical_selfi_global_pose)
            )
            for frame_id, update in updates.items():
                frame = int(frame_id)
                pose = torch.as_tensor(getattr(update, "pose_c2w")).detach().cpu().float()
                depth_scale = float(getattr(update, "depth_scale"))
                if (
                    tuple(pose.shape) != (4, 4)
                    or not bool(torch.isfinite(pose).all())
                    or not math.isfinite(depth_scale)
                    or depth_scale <= 0.0
                ):
                    raise RuntimeError(
                        f"Invalid atomic geometry update for frame {frame}"
                    )
                staged_geometry[frame] = update
                staged_poses[frame] = pose

            previous_frame_by_id = _chronological_previous_frame_ids(
                staged_poses
            )

            staged_output_by_frame = dict(spherical_selfi_output_by_frame)
            current_output_ids = {int(output.frame_id) for output in outputs}
            for output in outputs:
                staged_output_by_frame[int(output.frame_id)] = output
            for frame_id, output in list(staged_output_by_frame.items()):
                update = staged_geometry.get(frame_id)
                if update is None:
                    continue
                pose = staged_poses[frame_id]
                depth_scale = float(getattr(update, "depth_scale"))
                inverse_depth = None
                if output.inverse_depth is not None:
                    staged_local_inverse.setdefault(
                        frame_id, output.inverse_depth.detach().cpu().float().clone()
                    )
                if frame_id in current_output_ids and frame_id in staged_local_inverse:
                    inverse_depth = staged_local_inverse[frame_id] / depth_scale
                world_points = None
                if inverse_depth is not None:
                    world_points = world_points_from_inverse_depth(
                        inverse_depth,
                        pose,
                        (
                            int(inverse_depth.shape[-2]),
                            int(inverse_depth.shape[-1]),
                        ),
                    ).detach().cpu().float()
                relative_pose = output.relative_pose
                relative_pose = _relative_pose_from_chronological_previous(
                    staged_poses,
                    previous_frame_by_id,
                    frame_id,
                    relative_pose,
                )
                staged_output_by_frame[frame_id] = replace(
                    output,
                    pose_c2w=pose,
                    relative_pose=relative_pose,
                    inverse_depth=inverse_depth,
                    world_points=world_points,
                )

            staged_outputs = [
                staged_output_by_frame.get(int(output.frame_id), output)
                for output in outputs
            ]
            compact_output_by_frame = {
                int(frame_id): replace(
                    output,
                    inverse_depth=None,
                    depth_confidence=None,
                    spherical_flow=None,
                    world_points=None,
                    world_points_confidence=None,
                    valid_world_points_mask=None,
                )
                for frame_id, output in staged_output_by_frame.items()
            }
            staged_final_records = {
                int(frame_id): dict(record)
                for frame_id, record in final_frame_records.items()
            }
            for frame_id, pose in staged_poses.items():
                record = staged_final_records.get(int(frame_id))
                if record is not None:
                    record["pose_c2w"] = pose.clone()

            target_revision = int(
                revision or spherical_selfi_geometry_revision + 1
            )
            mapper_state = self.mapper.snapshot_frontend_geometry_state()
            logger_state = {
                "frontend": list(logger._frontend_pose_history),
                "backend": list(logger._backend_pose_history),
                "frontend_raw": list(logger._frontend_raw_pose_history),
                "frontend_sim3": list(logger._frontend_sim3_pose_history),
                "backend_graph": list(logger._backend_graph_pose_history),
                "backend_global": list(logger._backend_global_pose_history),
                "slam_final": list(logger._slam_final_pose_history),
                "backend_graph_revision": int(logger._backend_graph_revision),
                "backend_global_revision": int(logger._backend_global_revision),
            }
            try:
                if complete_snapshot:
                    self.mapper.apply_frontend_geometry_snapshot(
                        updates,
                        revision=target_revision,
                    )
                else:
                    self.mapper.apply_frontend_geometry_updates(
                        updates,
                        revision=target_revision,
                    )
                logger.replace_geometry_history(
                    staged_geometry,
                    revision=target_revision,
                    record_backend_graph=(
                        geometry_reason is not None
                        and not str(geometry_reason).startswith("mapper_pose")
                    ),
                )
            except Exception:
                self.mapper.restore_frontend_geometry_state(mapper_state)
                logger._frontend_pose_history = logger_state["frontend"]
                logger._backend_pose_history = logger_state["backend"]
                logger._frontend_raw_pose_history = logger_state["frontend_raw"]
                logger._frontend_sim3_pose_history = logger_state[
                    "frontend_sim3"
                ]
                logger._backend_graph_pose_history = logger_state[
                    "backend_graph"
                ]
                logger._backend_global_pose_history = logger_state[
                    "backend_global"
                ]
                logger._slam_final_pose_history = logger_state["slam_final"]
                logger._backend_graph_revision = logger_state[
                    "backend_graph_revision"
                ]
                logger._backend_global_revision = logger_state[
                    "backend_global_revision"
                ]
                raise

            spherical_selfi_geometry_by_frame.clear()
            spherical_selfi_geometry_by_frame.update(staged_geometry)
            spherical_selfi_global_pose.clear()
            spherical_selfi_global_pose.update(staged_poses)
            spherical_selfi_local_inverse_depth.clear()
            spherical_selfi_local_inverse_depth.update(staged_local_inverse)
            spherical_selfi_output_by_frame.clear()
            spherical_selfi_output_by_frame.update(compact_output_by_frame)
            final_frame_records.clear()
            final_frame_records.update(staged_final_records)
            if complete_snapshot:
                pending_spherical_selfi_geometry_updates.clear()
            pending_spherical_selfi_geometry_updates.update(
                {
                    frame_id: update
                    for frame_id, update in staged_geometry.items()
                    if frame_id not in staged_output_by_frame
                }
            )
            outputs[:] = staged_outputs
            if revision is not None:
                spherical_selfi_geometry_revision = int(revision)

        def consume_spherical_selfi_geometry_updates(
            outputs: list[FrontendOutput],
        ) -> None:
            pop_batch = getattr(
                self.spherical_selfi_global_backend,
                "pop_frame_geometry_update_batch",
                None,
            )
            batch = pop_batch() if callable(pop_batch) else None
            if batch is not None:
                try:
                    apply_spherical_selfi_geometry_updates(
                        dict(getattr(batch, "updates")),
                        outputs,
                        complete_snapshot=bool(
                            getattr(batch, "complete_snapshot", False)
                        ),
                        revision=int(getattr(batch, "revision")),
                        geometry_reason=str(
                            getattr(batch, "reason", "geometry_refresh")
                        ),
                    )
                except Exception:
                    # The backend graph/map transaction has already produced
                    # this immutable revision.  Preserve it for an exact retry
                    # if a downstream mapper/logger mirror rejects the commit.
                    self.spherical_selfi_global_backend._pending_geometry_batch = (
                        batch
                    )
                    self.spherical_selfi_global_backend._geometry_updates = dict(
                        getattr(batch, "updates")
                    )
                    raise
                return
            updates = (
                self.spherical_selfi_global_backend.pop_frame_geometry_updates()
            )
            apply_spherical_selfi_geometry_updates(updates, outputs)

        def drain_spherical_selfi_windows(
            outputs: list[FrontendOutput],
            packets: list | None = None,
        ) -> None:
            for output in outputs:
                logger.record_frontend_raw(output)
                if output.inverse_depth is not None:
                    spherical_selfi_local_inverse_depth.setdefault(
                        int(output.frame_id),
                        output.inverse_depth.detach().cpu().float().clone(),
                    )
                spherical_selfi_output_by_frame[int(output.frame_id)] = replace(
                    output,
                    inverse_depth=None,
                    depth_confidence=None,
                    spherical_flow=None,
                    world_points=None,
                    world_points_confidence=None,
                    valid_world_points_mask=None,
                )
            ready_pending = {
                int(output.frame_id): pending_spherical_selfi_geometry_updates[
                    int(output.frame_id)
                ]
                for output in outputs
                if int(output.frame_id)
                in pending_spherical_selfi_geometry_updates
            }
            if ready_pending:
                apply_spherical_selfi_geometry_updates(
                    ready_pending,
                    outputs,
                )
                for frame_id in ready_pending:
                    pending_spherical_selfi_geometry_updates.pop(
                        int(frame_id), None
                    )
            if spherical_selfi_global_enabled:
                consume = getattr(self.frontend, "consume_local_gaussian_windows", None)
                if not callable(consume):
                    raise RuntimeError(
                        "SphericalSelfiGlobalBackend is enabled but the frontend does not expose "
                        "consume_local_gaussian_windows()."
                    )
                # Runtime.async_backend: the main thread consumed the packets
                # of this batch when it was queued.
                for packet in (consume() if packets is None else packets):
                    section_start = time.perf_counter()
                    try:
                        result = (
                            self.spherical_selfi_global_backend.process_packet(
                                packet
                            )
                        )
                    except Exception as exc:
                        elapsed = float(time.perf_counter() - section_start)
                        try:
                            failure_payload: dict[str, Any] = {}
                            consume_failure = getattr(
                                self.spherical_selfi_global_backend,
                                "consume_overlap_alignment_failure",
                                None,
                            )
                            failure_diagnostic = (
                                consume_failure()
                                if callable(consume_failure)
                                else None
                            )
                            if isinstance(failure_diagnostic, dict):
                                failure_dir = (
                                    logger.visualization_dir
                                    / "alignment_failures"
                                )
                                failure_dir.mkdir(parents=True, exist_ok=True)
                                failure_path = (
                                    failure_dir
                                    / f"window_{int(packet.window_id):06d}.json"
                                )
                                failure_path.write_text(
                                    json.dumps(
                                        failure_diagnostic,
                                        indent=2,
                                        sort_keys=True,
                                        default=str,
                                    ),
                                    encoding="utf-8",
                                )
                                failure_payload[
                                    "backend/selfi_failure_diagnostics_json"
                                ] = str(failure_path)
                                for key, value in failure_diagnostic.items():
                                    metric = (
                                        "backend/selfi_failure_"
                                        f"{str(key).strip().lower()}"
                                    )
                                    if isinstance(value, bool):
                                        failure_payload[metric] = int(value)
                                    elif isinstance(value, (int, float)):
                                        failure_payload[metric] = float(value)
                                    elif isinstance(value, str):
                                        failure_payload[metric] = value
                                    elif isinstance(value, (list, tuple)):
                                        for index, item in enumerate(value):
                                            if isinstance(item, bool):
                                                failure_payload[
                                                    f"{metric}_{index}"
                                                ] = int(item)
                                            elif isinstance(item, (int, float)):
                                                failure_payload[
                                                    f"{metric}_{index}"
                                                ] = float(item)
                            consume_overlap = getattr(
                                self.spherical_selfi_global_backend,
                                "consume_rendered_overlap_diagnostic",
                                None,
                            )
                            if callable(consume_overlap):
                                logger.observe_rendered_overlap_alignment(
                                    consume_overlap(),
                                    window_id=int(packet.window_id),
                                    step=max(1, int(logger._step) + 1),
                                )
                            logger._log_wandb_payload(
                                {
                                    "backend/selfi_window_id": int(
                                        packet.window_id
                                    ),
                                    "backend/selfi_window_failed": 1,
                                    "backend/selfi_failure": repr(exc),
                                    "backend/selfi_failure_seconds": elapsed,
                                    **failure_payload,
                                },
                                step=max(1, int(logger._step) + 1),
                            )
                            write_profile(
                                "backend_spherical_selfi_window_failure",
                                window_id=float(packet.window_id),
                                total_sec=elapsed,
                            )
                        except Exception:
                            pass
                        raise
                    pointmap_pose_snapshot = getattr(
                        self.spherical_selfi_global_backend,
                        "pointmap_sim3_aligned_pose_snapshot",
                        None,
                    )
                    if callable(pointmap_pose_snapshot):
                        sim3_poses = pointmap_pose_snapshot()
                        if sim3_poses:
                            logger.replace_frontend_sim3_history(sim3_poses)
                    elapsed = float(time.perf_counter() - section_start)
                    fusion_profile = {
                        f"fusion_{key}": float(value)
                        for key, value in result.fusion.items()
                        if isinstance(value, (int, float)) and not isinstance(value, bool)
                    }
                    # Upgrade-plan P4 (fusion_v2) post-alignment Refiner and
                    # two-stage Sim(3) diagnostics; absent when disabled.
                    fusion_profile.update(
                        {
                            f"alignment_{key}": float(value)
                            for key, value in dict(
                                result.diagnostics.get("alignment", {}) or {}
                            ).items()
                            if str(key).startswith(("fusion_v2_", "two_stage_"))
                            and isinstance(value, (int, float))
                        }
                    )
                    gpu_memory_mb = (
                        float(torch.cuda.memory_allocated(self.map.get_xyz.device) / (1024.0 * 1024.0))
                        if self.map.get_xyz.device.type == "cuda"
                        else 0.0
                    )
                    gpu_peak_memory_mb = (
                        float(
                            torch.cuda.max_memory_allocated(self.map.get_xyz.device)
                            / (1024.0 * 1024.0)
                        )
                        if self.map.get_xyz.device.type == "cuda"
                        else 0.0
                    )
                    loop_statistics = dict(
                        result.diagnostics.get("loop_statistics", {}) or {}
                    )
                    loop_profile = {
                        f"loop_{name}": float(loop_statistics.get(name, 0.0) or 0.0)
                        for name in (
                            "retrieved",
                            "verified",
                            "committed",
                            "retrieval_ms",
                            "verification_ms",
                            "transaction_ms",
                        )
                    }
                    if loop_statistics:
                        loop_window_records.append(
                            {"window_id": int(result.window_id), **loop_statistics}
                        )
                    whitening_statistics = result.diagnostics.get("whitening_statistics")
                    if whitening_statistics:
                        whitening_window_records.append(
                            {"window_id": int(result.window_id), **whitening_statistics}
                        )
                    write_profile(
                        "backend_spherical_selfi_window",
                        window_id=float(result.window_id),
                        aligned=float(result.aligned),
                        loops=float(result.loop_accepted),
                        **loop_profile,
                        requested=float(result.fusion.get("requested", 0)),
                        window_compacted=float(result.fusion.get("window_compacted", 0)),
                        deduplicated=float(result.fusion.get("deduplicated", 0)),
                        anchors_after=float(result.fusion.get("anchors_after", self.map.anchor_count())),
                        moved=float(result.correction.get("moved", 0)),
                        gpu_memory_mb=gpu_memory_mb,
                        gpu_peak_memory_mb=gpu_peak_memory_mb,
                        total_sec=elapsed,
                        **fusion_profile,
                    )
                    wandb_payload = {
                        "backend/selfi_window_id": int(result.window_id),
                        "backend/new_gaussians_per_chunk": int(
                            result.fusion.get("chunk_anchor_delta", 0)
                        ),
                        "backend/selfi_loop_accepted": int(result.loop_accepted),
                        **{
                            f"backend/selfi_{name}": value
                            for name, value in loop_profile.items()
                        },
                        "backend/selfi_window_compacted": int(result.fusion.get("window_compacted", 0)),
                        "backend/selfi_global_anchors": int(result.fusion.get("anchors_after", self.map.anchor_count())),
                        "backend/selfi_graph_objective": 0.0 if result.graph is None else float(result.graph.final_objective),
                        "backend/selfi_graph_initial_objective": 0.0 if result.graph is None else float(result.graph.initial_objective),
                        "backend/selfi_graph_objective_reduction": 0.0 if result.graph is None else float(result.graph.initial_objective - result.graph.final_objective),
                        "backend/selfi_graph_iterations": 0 if result.graph is None else int(result.graph.iterations),
                        "backend/selfi_graph_pcg_iterations": 0 if result.graph is None else int(result.graph.pcg_iterations),
                        "backend/selfi_graph_pcg_relative_residual": 0.0 if result.graph is None else float(result.graph.pcg_relative_residual),
                        "backend/selfi_graph_reason": "none" if result.graph is None else str(result.graph.reason),
                        "backend/selfi_graph_final_damping": 0.0 if result.graph is None else float(result.graph.final_damping),
                        "backend/selfi_graph_gain_ratio": 0.0 if result.graph is None else float(result.graph.gain_ratio),
                        "backend/selfi_graph_rejected_trials": 0 if result.graph is None else int(result.graph.rejected_trials),
                        "backend/selfi_global_ba_scheduled": int(bool(result.diagnostics.get("global_ba_scheduled", False))),
                        "backend/selfi_map_saturated": int(result.fusion.get("map_saturated", 0)),
                        "backend/selfi_gpu_memory_mb": gpu_memory_mb,
                        "backend/selfi_gpu_peak_memory_mb": gpu_peak_memory_mb,
                    }
                    alignment_diag = dict(result.diagnostics.get("alignment", {}) or {})
                    boundary_diag = dict(result.diagnostics.get("boundary_factor", {}) or {})
                    for metric_name, source_name in (
                        ("chunk_scale_normalization", "chunk_scale_normalization"),
                        ("canonical_rotation_mismatch_deg", "canonical_rotation_mismatch_deg"),
                        ("canonical_translation_mismatch", "canonical_translation_mismatch"),
                        (
                            "raw_ba_to_canonical_rotation_error_deg",
                            "raw_ba_to_canonical_rotation_error_deg",
                        ),
                        (
                            "raw_ba_to_canonical_center_error",
                            "raw_ba_to_canonical_center_error",
                        ),
                        ("overlap_residual", "overlap_residual"),
                        ("overlap_inlier_ratio", "overlap_inlier_ratio"),
                        ("shared_scale", "shared_scale"),
                        ("absolute_scale", "absolute_scale"),
                        ("global_map_anchor_scale", "map_anchor_scale"),
                        (
                            "global_map_root_relative_scale",
                            "root_relative_scale",
                        ),
                        (
                            "global_map_packet_log_scale_difference",
                            "map_packet_log_scale_difference",
                        ),
                        ("s_shared", "s_shared"),
                        ("s_absolute", "s_absolute"),
                        ("scale_c", "c"),
                        ("rendered_valid_points", "valid_points"),
                        ("rendered_inlier_ratio", "inlier_ratio"),
                        (
                            "rendered_median_relative_error",
                            "median_relative_error",
                        ),
                        ("rendered_p90_relative_error", "p90_relative_error"),
                        ("rendered_render_seconds", "render_seconds"),
                        ("rendered_scale_solve_seconds", "scale_solve_seconds"),
                        ("alignment_seconds", "alignment_seconds"),
                        ("measurement_scale", "measurement_scale"),
                        ("measurement_rotation_deg", "measurement_rotation_deg"),
                        (
                            "measurement_translation_norm",
                            "measurement_translation_norm",
                        ),
                        (
                            "full_sim3_current_covariance_ratio",
                            "full_sim3_current_covariance_ratio",
                        ),
                        (
                            "full_sim3_previous_covariance_ratio",
                            "full_sim3_previous_covariance_ratio",
                        ),
                        (
                            "full_sim3_raw_current_covariance_ratio",
                            "full_sim3_raw_current_covariance_ratio",
                        ),
                        (
                            "full_sim3_raw_previous_covariance_ratio",
                            "full_sim3_raw_previous_covariance_ratio",
                        ),
                        (
                            "full_sim3_train_inlier_ratio",
                            "full_sim3_train_inlier_ratio",
                        ),
                        (
                            "full_sim3_holdout_inlier_ratio",
                            "full_sim3_holdout_inlier_ratio",
                        ),
                        (
                            "full_sim3_holdout_median_residual",
                            "full_sim3_holdout_median_residual",
                        ),
                        (
                            "full_sim3_rotation_correction_deg",
                            "full_sim3_rotation_correction_deg",
                        ),
                        (
                            "full_sim3_translation_correction",
                            "full_sim3_translation_correction",
                        ),
                        (
                            "fallback_train_inlier_ratio",
                            "fallback_train_inlier_ratio",
                        ),
                        (
                            "fallback_holdout_inlier_ratio",
                            "fallback_holdout_inlier_ratio",
                        ),
                        ("bridge_previous_owner_scale", "bridge_previous_owner_scale"),
                        ("bridge_relative_owner_scale", "bridge_relative_owner_scale"),
                        ("bridge_train_inlier_ratio", "bridge_train_inlier_ratio"),
                        ("bridge_holdout_inlier_ratio", "bridge_holdout_inlier_ratio"),
                        (
                            "bridge_train_median_relative_error",
                            "bridge_train_median_relative_error",
                        ),
                        (
                            "bridge_holdout_median_relative_error",
                            "bridge_holdout_median_relative_error",
                        ),
                        ("bridge_global_pose_baseline", "bridge_global_pose_baseline"),
                        ("bridge_local_pose_baseline", "bridge_local_pose_baseline"),
                        (
                            "bridge_depth_consensus_error_threshold",
                            "bridge_depth_consensus_error_threshold",
                        ),
                        (
                            "bridge_depth_consensus_train_inlier_ratio",
                            "bridge_depth_consensus_train_inlier_ratio",
                        ),
                        (
                            "bridge_depth_consensus_holdout_inlier_ratio",
                            "bridge_depth_consensus_holdout_inlier_ratio",
                        ),
                        (
                            "bridge_factor_relative_error_threshold",
                            "bridge_factor_relative_error_threshold",
                        ),
                        ("post_refiner_scale", "post_refiner_scale"),
                        (
                            "post_refiner_candidate_scale",
                            "post_refiner_candidate_scale",
                        ),
                        (
                            "post_refiner_scale_relative_change",
                            "post_refiner_scale_relative_change",
                        ),
                        ("post_refiner_final_scale", "post_refiner_final_scale"),
                        (
                            "post_refiner_final_candidate_scale",
                            "post_refiner_final_candidate_scale",
                        ),
                        (
                            "post_refiner_factor_relative_error_threshold",
                            "post_refiner_factor_relative_error_threshold",
                        ),
                        (
                            "post_refiner_final_scale_relative_change",
                            "post_refiner_final_scale_relative_change",
                        ),
                    ):
                        value = alignment_diag.get(source_name)
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            wandb_payload[f"backend/selfi_{metric_name}"] = float(value)
                    wandb_payload["backend/selfi_alignment_accepted"] = int(
                        bool(alignment_diag.get("accepted", False))
                    )
                    wandb_payload["backend/selfi_full_sim3_accepted"] = int(
                        bool(alignment_diag.get("full_sim3_accepted", False))
                    )
                    wandb_payload["backend/selfi_fallback_accepted"] = int(
                        bool(alignment_diag.get("fallback_accepted", False))
                    )
                    if alignment_diag.get("mode") == "two_frame_global_map_full_sim3":
                        global_map_results = [
                            dict(item.diagnostics.get("alignment", {}) or {})
                            for item in self.spherical_selfi_global_backend.results
                            if dict(item.diagnostics.get("alignment", {}) or {}).get("mode")
                            == "two_frame_global_map_full_sim3"
                            and dict(item.diagnostics.get("alignment", {}) or {}).get("reason")
                            != "first_window"
                        ]
                        fallback_count = sum(
                            int(bool(item.get("fallback_used", False)))
                            for item in global_map_results
                        )
                        wandb_payload["backend/selfi_global_map_anchor_fallback"] = int(
                            bool(alignment_diag.get("fallback_used", False))
                        )
                        wandb_payload[
                            "backend/selfi_global_map_anchor_fallback_rate"
                        ] = float(fallback_count) / float(max(1, len(global_map_results)))
                    wandb_payload[
                        "backend/selfi_bridge_depth_consensus_fallback_used"
                    ] = int(
                        bool(
                            alignment_diag.get(
                                "bridge_depth_consensus_fallback_used", False
                            )
                        )
                    )
                    wandb_payload[
                        "backend/selfi_post_refiner_scale_recheck_accepted"
                    ] = int(
                        bool(
                            alignment_diag.get(
                                "post_refiner_scale_recheck_accepted", False
                            )
                        )
                    )
                    wandb_payload[
                        "backend/selfi_post_refiner_final_scale_recheck_accepted"
                    ] = int(
                        bool(
                            alignment_diag.get(
                                "post_refiner_final_scale_recheck_accepted", False
                            )
                        )
                    )
                    wandb_payload["backend/selfi_alignment_method"] = str(
                        alignment_diag.get("alignment_method", "none")
                    )
                    for source_name in (
                        "full_sim3_current_singular_values",
                        "full_sim3_previous_singular_values",
                        "full_sim3_raw_current_singular_values",
                        "full_sim3_raw_previous_singular_values",
                        "per_frame_valid_points",
                        "per_frame_inlier_ratio",
                        "full_sim3_per_frame_inlier_ratio",
                        "full_sim3_per_frame_median_residual",
                        "full_sim3_shared_rotation_errors_deg",
                        "full_sim3_shared_center_errors",
                        "fallback_per_frame_inlier_ratio",
                        "fallback_shared_rotation_errors_deg",
                        "fallback_shared_center_errors",
                        "bridge_per_frame_depth_scale",
                        "bridge_global_previous_consistency_ratio",
                        "bridge_per_frame_inlier_ratio",
                        "bridge_per_frame_median_relative_error",
                        "bridge_shared_rotation_errors_deg",
                        "bridge_shared_center_errors",
                        "post_refiner_per_frame_inlier_ratio",
                        "post_refiner_per_frame_median_relative_error",
                        "pose_frame_scale",
                        "pose_frame_rotation_deg",
                        "pose_frame_translation_norm",
                    ):
                        values = alignment_diag.get(source_name)
                        if not isinstance(values, (list, tuple)):
                            continue
                        for frame_index, value in enumerate(values):
                            if isinstance(value, (int, float)) and not isinstance(
                                value, bool
                            ):
                                wandb_payload[
                                    f"backend/selfi_{source_name}_{frame_index}"
                                ] = float(value)
                    pose_translations = alignment_diag.get(
                        "pose_frame_translation"
                    )
                    if isinstance(pose_translations, (list, tuple)):
                        for frame_index, translation in enumerate(
                            pose_translations
                        ):
                            if not isinstance(translation, (list, tuple)):
                                continue
                            for axis, value in zip("xyz", translation):
                                if isinstance(value, (int, float)) and not isinstance(
                                    value, bool
                                ):
                                    wandb_payload[
                                        "backend/selfi_pose_frame_"
                                        f"translation_{axis}_{frame_index}"
                                    ] = float(value)
                    for metric_name in (
                        "raw_boundary_matches",
                        "hard_gated_boundary_matches",
                        "raw_chunk_stride_matches",
                        "hard_gated_chunk_stride_matches",
                        "train_matches",
                        "holdout_matches",
                        "sky_rejected",
                        "umeyama_inlier_ratio",
                        "rotation_error_vs_local_ba_deg",
                        "translation_error_vs_local_ba",
                        "train_median_angular_error_deg",
                        "train_median_relative_depth_error",
                        "holdout_median_angular_error_deg",
                        "holdout_median_relative_depth_error",
                        "source_spherical_coverage",
                        "target_spherical_coverage",
                        "support_score",
                        "descriptor_score",
                        "angular_score",
                        "depth_score",
                        "information_confidence",
                        "s2_information_scale",
                        "depth_information_scale",
                        "effective_s2_information",
                        "effective_depth_information",
                    ):
                        value = boundary_diag.get(metric_name)
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            wandb_payload[f"backend/selfi_{metric_name}"] = float(value)
                    wandb_payload.update(
                        {
                            f"backend/selfi_{key}": float(value)
                            for key, value in result.fusion.items()
                            if isinstance(value, (int, float)) and not isinstance(value, bool)
                        }
                    )
                    seam_diag = dict(
                        result.diagnostics.get(
                            "post_optimization_seam_check", {}
                        )
                        or {}
                    )
                    wandb_payload.update(
                        {
                            "backend/selfi_seam_check_accepted": int(
                                bool(seam_diag.get("accepted", True))
                            ),
                            "backend/selfi_seam_check_factor_count": int(
                                seam_diag.get("factor_count", 0)
                            ),
                            "backend/selfi_seam_check_max_rotation_deg": float(
                                seam_diag.get("max_rotation_error_deg", 0.0)
                            ),
                            "backend/selfi_seam_check_max_center_error": float(
                                seam_diag.get("max_center_error", 0.0)
                            ),
                        }
                    )
                    logger._log_wandb_payload(
                        wandb_payload,
                        step=max(1, int(logger._step) + 1),
                    )
                    consume_overlap = getattr(
                        self.spherical_selfi_global_backend,
                        "consume_rendered_overlap_diagnostic",
                        None,
                    )
                    if callable(consume_overlap):
                        logger.observe_rendered_overlap_alignment(
                            consume_overlap(),
                            window_id=result.window_id,
                            step=max(1, int(logger._step) + 1),
                        )
            consume_ba = getattr(self.frontend, "consume_local_ba_diagnostics", None)
            if callable(consume_ba):
                for diagnostic in consume_ba():
                    ba_diagnostic = diagnostic.get("ba_diagnostics") or {}
                    def finite_optional(value):
                        if value is None:
                            return None
                        scalar = float(value)
                        return scalar if np.isfinite(scalar) else None

                    def finite_sequence(value):
                        if not isinstance(value, (list, tuple)):
                            return []
                        return [
                            float(item)
                            for item in value
                            if isinstance(item, (int, float)) and np.isfinite(float(item))
                        ]

                    gradient_norms = finite_sequence(ba_diagnostic.get("gradient_norms"))
                    pose_step_norms = finite_sequence(ba_diagnostic.get("pose_step_norms"))
                    depth_step_norms = finite_sequence(ba_diagnostic.get("depth_step_norms"))
                    trial_gain_ratios = finite_sequence(ba_diagnostic.get("trial_gain_ratios"))
                    published_pose_twist_norms = finite_sequence(
                        ba_diagnostic.get("published_pose_twist_norms")
                    )
                    published_translation_update_norms = finite_sequence(
                        ba_diagnostic.get("published_translation_update_norms")
                    )
                    published_rotation_update_deg = finite_sequence(
                        ba_diagnostic.get("published_rotation_update_deg")
                    )
                    affine_accepted = ba_diagnostic.get("depth_affine_accepted") or []
                    depth_affine_frames = ba_diagnostic.get("depth_affine_frames") or []
                    pager_diagnostic = diagnostic.get("pager_depth") or {}
                    pager_scales = finite_sequence(pager_diagnostic.get("scales"))
                    pager_log_mad = finite_sequence(pager_diagnostic.get("log_mad"))
                    pager_valid_ratios = finite_sequence(
                        pager_diagnostic.get("valid_ratios")
                    )

                    record = {
                        "window_id": int(diagnostic["window_id"]),
                        "frame_ids": [int(value) for value in diagnostic["frame_ids"]],
                        "matcher": str(diagnostic["matcher"]),
                        "accepted": bool(diagnostic["accepted"]),
                        "num_factors": int(diagnostic["num_factors"]),
                        "initial_median_residual_deg": diagnostic.get("initial_median_residual_deg"),
                        "final_median_residual_deg": diagnostic.get("final_median_residual_deg"),
                        "matching_sec": float(diagnostic["matching_sec"]),
                        "ba_sec": float(diagnostic["ba_sec"]),
                        "reason": ba_diagnostic.get("reason"),
                        "initial_objective": finite_optional(
                            ba_diagnostic.get("initial_objective")
                        ),
                        "final_objective": finite_optional(
                            ba_diagnostic.get("final_objective")
                        ),
                        "accepted_steps": ba_diagnostic.get("accepted_steps"),
                        "stage1_accepted": bool(
                            ba_diagnostic.get("stage1_accepted", diagnostic["accepted"])
                        ),
                        "stage1_reason": ba_diagnostic.get("stage1_reason"),
                        "stage2_attempted": bool(
                            ba_diagnostic.get("stage2_attempted", False)
                        ),
                        "stage2_accepted": bool(
                            ba_diagnostic.get("stage2_accepted", False)
                        ),
                        "stage2_reason": ba_diagnostic.get("stage2_reason"),
                        "pre_filter_factors": int(
                            ba_diagnostic.get("pre_filter_factors", diagnostic["num_factors"])
                        ),
                        "angular_inliers": int(
                            ba_diagnostic.get("angular_inliers", diagnostic["num_factors"])
                        ),
                        "angular_outliers": int(
                            ba_diagnostic.get("angular_outliers", 0)
                        ),
                        "sim3_candidates": int(
                            ba_diagnostic.get("sim3_candidates", diagnostic["num_factors"])
                        ),
                        "sim3_outliers": int(
                            ba_diagnostic.get("sim3_outliers", 0)
                        ),
                        "post_filter_inliers": int(
                            ba_diagnostic.get("post_filter_inliers", diagnostic["num_factors"])
                        ),
                        "post_filter_inlier_ratio": finite_optional(
                            ba_diagnostic.get("post_filter_inlier_ratio")
                        ),
                        "jacobian_mode": ba_diagnostic.get("jacobian_mode"),
                        "max_factor_jacobian_norm": finite_optional(
                            ba_diagnostic.get("max_factor_jacobian_norm")
                        ),
                        "analytic_autodiff_max_abs": finite_optional(
                            ba_diagnostic.get("analytic_autodiff_max_abs")
                        ),
                        "final_damping": finite_optional(ba_diagnostic.get("final_damping")),
                        "gradient_norms": gradient_norms,
                        "pose_step_norms": pose_step_norms,
                        "depth_step_norms": depth_step_norms,
                        "trial_gain_ratios": trial_gain_ratios,
                        "published_pose_updated": bool(
                            ba_diagnostic.get("published_pose_updated", False)
                        ),
                        "published_pose_twist_norms": published_pose_twist_norms,
                        "published_translation_update_norms": (
                            published_translation_update_norms
                        ),
                        "published_rotation_update_deg": published_rotation_update_deg,
                        "depth_affine_accepted": [bool(value) for value in affine_accepted],
                        "depth_affine_frames": [
                            dict(value)
                            for value in depth_affine_frames
                            if isinstance(value, dict)
                        ],
                        "depth_parameterization": ba_diagnostic.get(
                            "depth_parameterization"
                        ),
                        "normalized_depth_shift": finite_sequence(
                            ba_diagnostic.get("normalized_depth_shift")
                        ),
                        "depth_shift": finite_sequence(
                            ba_diagnostic.get("depth_shift")
                        ),
                        "validation_passed": bool(
                            ba_diagnostic.get("validation_passed", False)
                        ),
                        "validation_support_ok": bool(
                            ba_diagnostic.get("validation_support_ok", False)
                        ),
                        "validation_angular_ok": bool(
                            ba_diagnostic.get("validation_angular_ok", False)
                        ),
                        "validation_sim3_ok": bool(
                            ba_diagnostic.get("validation_sim3_ok", False)
                        ),
                        "validation_initial_median_deg": finite_optional(
                            ba_diagnostic.get("validation_initial_median_deg")
                        ),
                        "validation_final_median_deg": finite_optional(
                            ba_diagnostic.get("validation_final_median_deg")
                        ),
                        "pager_depth": {
                            "enabled": bool(pager_diagnostic.get("enabled", False)),
                            "scales": pager_scales,
                            "log_mad": pager_log_mad,
                            "valid_pixels": [
                                int(value)
                                for value in pager_diagnostic.get("valid_pixels", [])
                                if isinstance(value, (int, float))
                            ],
                            "valid_ratios": pager_valid_ratios,
                            "inference_sec": float(
                                pager_diagnostic.get("inference_sec", 0.0)
                            ),
                            "alignment_sec": float(
                                pager_diagnostic.get("alignment_sec", 0.0)
                            ),
                            "cache_hits": int(pager_diagnostic.get("cache_hits", 0)),
                            "cache_misses": int(
                                pager_diagnostic.get("cache_misses", 0)
                            ),
                            "cache_hit_ratio": float(
                                pager_diagnostic.get("cache_hit_ratio", 0.0)
                            ),
                            "cache_entries": int(
                                pager_diagnostic.get("cache_entries", 0)
                            ),
                        },
                    }
                    if "invalid_mask_fraction" in diagnostic:
                        # Dataset.invalid_mask: per-view masked pixel fraction.
                        record["invalid_mask_fraction"] = finite_sequence(
                            diagnostic.get("invalid_mask_fraction")
                        )
                    if isinstance(ba_diagnostic.get("latitude_bands"), dict):
                        # track BA v2: final geodesic residual per |latitude| band.
                        record["latitude_bands"] = ba_diagnostic["latitude_bands"]
                    local_ba_window_records.append(record)
                    local_ba_payload = {
                        "local_ba/window_id": record["window_id"],
                        "local_ba/accepted": int(record["accepted"]),
                        "local_ba/valid_factors": record["num_factors"],
                        "local_ba/matching_sec": record["matching_sec"],
                        "local_ba/ba_sec": record["ba_sec"],
                        "local_ba/accepted_steps": int(record["accepted_steps"] or 0),
                        "local_ba/stage1_accepted": int(record["stage1_accepted"]),
                        "local_ba/stage2_attempted": int(record["stage2_attempted"]),
                        "local_ba/stage2_accepted": int(record["stage2_accepted"]),
                        "local_ba/pre_filter_factors": record["pre_filter_factors"],
                        "local_ba/angular_inliers": record["angular_inliers"],
                        "local_ba/angular_outliers": record["angular_outliers"],
                        "local_ba/sim3_candidates": record["sim3_candidates"],
                        "local_ba/sim3_outliers": record["sim3_outliers"],
                        "local_ba/post_filter_inliers": record["post_filter_inliers"],
                        "local_ba/affine_accepted_frames": int(
                            sum(record["depth_affine_accepted"])
                        ),
                        "local_ba/published_pose_updated": int(
                            record["published_pose_updated"]
                        ),
                        "local_ba/validation_passed": int(
                            record["validation_passed"]
                        ),
                    }
                    if record.get("invalid_mask_fraction"):
                        local_ba_payload["local_ba/invalid_mask_fraction"] = float(
                            np.mean(record["invalid_mask_fraction"])
                        )
                    optional_scalars = {
                        "local_ba/max_factor_jacobian_norm": record["max_factor_jacobian_norm"],
                        "local_ba/analytic_autodiff_max_abs": record["analytic_autodiff_max_abs"],
                        "local_ba/final_damping": record["final_damping"],
                        "local_ba/post_filter_inlier_ratio": record[
                            "post_filter_inlier_ratio"
                        ],
                        "local_ba/gradient_norm": gradient_norms[-1] if gradient_norms else None,
                        "local_ba/pose_step_norm": max(pose_step_norms) if pose_step_norms else None,
                        "local_ba/depth_step_norm": max(depth_step_norms) if depth_step_norms else None,
                        "local_ba/lm_gain_ratio": (
                            float(np.mean(trial_gain_ratios)) if trial_gain_ratios else None
                        ),
                        "local_ba/published_pose_twist_norm_max": (
                            max(published_pose_twist_norms[1:])
                            if len(published_pose_twist_norms) > 1
                            else None
                        ),
                        "local_ba/published_translation_update_max": (
                            max(published_translation_update_norms[1:])
                            if len(published_translation_update_norms) > 1
                            else None
                        ),
                        "local_ba/published_rotation_update_deg_max": (
                            max(published_rotation_update_deg[1:])
                            if len(published_rotation_update_deg) > 1
                            else None
                        ),
                        "local_ba/validation_initial_median_deg": record[
                            "validation_initial_median_deg"
                        ],
                        "local_ba/validation_final_median_deg": record[
                            "validation_final_median_deg"
                        ],
                    }
                    local_ba_payload.update(
                        {key: value for key, value in optional_scalars.items() if value is not None}
                    )
                    if record["initial_median_residual_deg"] is not None:
                        local_ba_payload["local_ba/initial_residual_deg"] = float(
                            record["initial_median_residual_deg"]
                        )
                    if record["final_median_residual_deg"] is not None:
                        local_ba_payload["local_ba/final_residual_deg"] = float(
                            record["final_median_residual_deg"]
                        )
                    logger._log_wandb_payload(
                        local_ba_payload,
                        step=max(1, int(logger._step) + 1),
                    )
            if spherical_selfi_global_enabled:
                # Historical observations must follow graph-loop corrections too;
                # replacing only the not-yet-emitted FrontendOutput would leave the
                # photometric replay cameras at stale poses.
                consume_spherical_selfi_geometry_updates(outputs)

        def optimize_spherical_selfi_windows(outputs: list[FrontendOutput]) -> None:
            if not spherical_selfi_global_enabled:
                return
            section_start = time.perf_counter()
            metrics = self.spherical_selfi_global_backend.run_pending_map_optimization()
            finish_spherical_selfi_optimization(outputs, metrics, section_start)

        def finish_spherical_selfi_optimization(
            outputs: list[FrontendOutput],
            metrics: dict[str, float],
            section_start: float,
            *,
            async_job_sec: float | None = None,
        ) -> None:
            nonlocal last_feedforward_metrics
            if not metrics:
                return
            if async_job_sec is not None:
                # Runtime.async_photometric: total_sec below spans submit to
                # join (overlapped with frontend tracking); the worker's own
                # wall time is reported separately.
                metrics = {**metrics, "async_job_sec": float(async_job_sec)}
            anchor_admission = self.mapper.consume_pfgs360_anchor_admission()
            if anchor_admission is not None:
                logger.observe_pfgs360_new_anchor_admission(
                    anchor_admission,
                    step=max(1, int(logger._step) + 1),
                )
            sky_sphere_diagnostic = self.mapper.consume_sky_sphere_diagnostic()
            if sky_sphere_diagnostic is not None:
                logger.observe_sky_sphere(
                    sky_sphere_diagnostic,
                    step=max(1, int(logger._step) + 1),
                )
            consume_spherical_selfi_geometry_updates(outputs)
            last_feedforward_metrics = dict(metrics)
            successful_steps = float(metrics.get("steps", 0.0))
            rolled_back = float(metrics.get("window_rollback", 0.0)) > 0.0
            if (
                logger.post_opt_all_frames or logger.slam_core_visual_wandb
            ) and successful_steps > 0.0 and not rolled_back and logger.per_frame_visuals_due(
                int(metrics.get("spherical_selfi_window_id", 0))
            ):
                window_id = int(metrics.get("spherical_selfi_window_id", -1))
                diagnostics = []
                for frame_id in self.mapper.stats.last_window_observations:
                    try:
                        diagnostic = self.mapper.render_keyframe_diagnostic(int(frame_id))
                    except Exception as exc:
                        self.mapper.stats.notes.append(
                            f"window {window_id} frame {int(frame_id)}: post-opt render failed: {exc!r}"
                        )
                        continue
                    if diagnostic is not None:
                        logger.observe_core_post_opt_render(diagnostic)
                        diagnostics.append(diagnostic)
                logger.observe_post_optimized_window(
                    diagnostics,
                    window_id=window_id,
                    step=max(1, int(logger._step)),
                )
            scalar_metrics = {
                str(key): float(value)
                for key, value in metrics.items()
                if isinstance(value, (int, float))
                and math.isfinite(float(value))
            }
            if scalar_metrics:
                payload = {
                        f"backend/map_optimization/{key}": value
                        for key, value in scalar_metrics.items()
                }
                total_anchors = int(self.map.anchor_count())
                total_anchor_delta = int(
                    scalar_metrics.get(
                        "dia_anchor_net_map_change",
                        scalar_metrics.get("bootstrap_inserted", 0.0),
                    )
                )
                payload["backend/total_anchors"] = total_anchors
                payload["backend/total_anchor_delta"] = total_anchor_delta
                if "dia_growth_inserted" in scalar_metrics:
                    payload["backend/new_gaussians_per_chunk"] = int(
                        scalar_metrics["dia_growth_inserted"]
                    )
                    payload["backend/selfi_global_anchors"] = int(
                        self.map.anchor_count()
                    )
                logger._log_wandb_payload(
                    payload, step=max(1, int(logger._step))
                )
            write_profile(
                "backend_spherical_selfi_map_optimization",
                optimize_steps=float(metrics.get("steps", 0.0)),
                optimize_loss=float(metrics.get("loss", 0.0)),
                total_sec=float(time.perf_counter() - section_start),
                **{
                    f"metric_{key}": value
                    for key, value in scalar_metrics.items()
                    if key not in {"steps", "loss"}
                },
            )

        def log_spherical_selfi_trajectory_comparisons(
            outputs: list[FrontendOutput],
        ) -> None:
            if not spherical_selfi_global_enabled:
                return
            refined_poses = dict(self.mapper.refined_keyframe_poses())
            for output in outputs:
                logger.observe_trajectory_comparison(
                    output,
                    slam_refined_poses_c2w=refined_poses,
                )

        def process_output(out) -> None:
            nonlocal keyframes, last_status, backend_feedback_decision_count, backend_feedback_applied_count
            nonlocal last_profiled_frontend_chunk
            process_start = time.perf_counter()
            output_profile: dict[str, float | int] = {
                "frame_id": int(out.frame_id),
                "is_keyframe": int(bool(out.is_keyframe)),
            }
            metrics: dict = {}
            last_status = out.tracking_status
            source_frame = frame_cache.get(int(out.frame_id))
            if source_frame is None:
                self.mapper.stats.notes.append(f"frame {out.frame_id}: missing source frame for frontend output")
                output_profile["missing_source_frame"] = 1
                output_profile["total_sec"] = float(time.perf_counter() - process_start)
                write_profile("process_output", **output_profile)
                return
            backend_image = source_frame.image
            frontend_is_keyframe = bool(out.is_keyframe)
            effective_is_keyframe = backend_effective_keyframe_flag(out)
            output_profile["frontend_is_keyframe"] = int(frontend_is_keyframe)
            output_profile["effective_is_keyframe"] = int(effective_is_keyframe)
            if force_chunk_block_insertions:
                output_profile["insert_keyframe_policy_active"] = 1
                output_profile["insert_keyframe_block_size"] = int(insert_keyframe_block_size)
            if effective_is_keyframe != frontend_is_keyframe:
                out = replace(out, is_keyframe=bool(effective_is_keyframe))
            output_profile["is_keyframe"] = int(bool(out.is_keyframe))
            sky_mask, sky_probability = frontend_sky_for_frame(
                int(out.frame_id), backend_image
            )
            remember_final_frame(
                out,
                replace(source_frame, image=backend_image),
                sky_mask,
                sky_probability,
            )
            if (feedforward_window_enabled or resplat_direct_fusion_enabled or spherical_selfi_global_enabled) and out.inverse_depth is not None:
                section_start = time.perf_counter()
                observation_invalid_mask = source_invalid_mask(source_frame)
                self.mapper.register_observation(
                    out,
                    backend_image,
                    is_keyframe=bool(out.is_keyframe),
                    sky_mask=sky_mask,
                    sky_probability=sky_probability,
                    **(
                        {}
                        if observation_invalid_mask is None
                        else {"invalid_mask": observation_invalid_mask}
                    ),
                )
                if spherical_selfi_global_enabled:
                    geometry_update = spherical_selfi_geometry_by_frame.get(int(out.frame_id))
                    local_inverse = spherical_selfi_local_inverse_depth.get(int(out.frame_id))
                    if geometry_update is not None and local_inverse is not None:
                        self.mapper.set_spherical_selfi_observation_geometry(
                            int(out.frame_id),
                            target_depth_local=local_inverse.clamp_min(1.0e-6).reciprocal(),
                            depth_scale=float(getattr(geometry_update, "depth_scale")),
                            owner_window_id=int(
                                getattr(
                                    geometry_update,
                                    "depth_owner_window_id",
                                    getattr(geometry_update, "owner_window_id"),
                                )
                            ),
                            depth_confidence=out.depth_confidence,
                            sky_mask=sky_mask,
                        )
                output_profile["mapper_register_observation_sec"] = float(time.perf_counter() - section_start)
            elif (
                spherical_selfi_global_enabled
                and not bool(out.is_keyframe)
                and out.inverse_depth is None
                and (
                    getattr(self.spherical_selfi_global_backend, "nonkeyframe_views_online", False)
                    or getattr(self.spherical_selfi_global_backend, "nonkeyframe_views_final", False)
                )
            ):
                # pfgs360.nonkeyframe_views: keep the RGB of keyframe-gated
                # non-keyframes for frozen-pose JOINT views (held-out excluded).
                if heldout_selector is None or not heldout_selector.enabled or not heldout_selector.is_heldout(
                    int(out.frame_id)
                ):
                    observation_invalid_mask = source_invalid_mask(source_frame)
                    self.mapper.register_nonkeyframe_view(
                        frame_id=int(out.frame_id),
                        image=backend_image,
                        sky_mask=sky_mask,
                        sky_probability=sky_probability,
                        **(
                            {}
                            if observation_invalid_mask is None
                            else {"invalid_mask": observation_invalid_mask}
                        ),
                    )
            output_wandb_step = max(1, int(logger._step) + 1)
            logger.observe_sky_mask(frame_id=int(out.frame_id), sky_mask=sky_mask, step=output_wandb_step)
            frontend_profile = getattr(self.frontend, "last_profile", None)
            if isinstance(frontend_profile, dict):
                chunk_index = int(frontend_profile.get("chunk_index", -1))
                if chunk_index >= 0 and chunk_index != last_profiled_frontend_chunk:
                    last_profiled_frontend_chunk = chunk_index
                    chunk_profile: dict[str, float | int] = {}
                    for key, value in frontend_profile.items():
                        if isinstance(value, bool):
                            continue
                        if isinstance(value, (int, float)):
                            chunk_profile[str(key)] = float(value)
                    write_profile("frontend_chunk", **chunk_profile)
            backend_loss = None
            keyframe_opt_diagnostic = None
            for key, value in metrics.items():
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)) and str(key).startswith("profile_"):
                    output_profile[str(key)] = float(value)
            backend_pose = self.mapper.refined_pose_c2w(int(out.frame_id))
            render_pose = backend_pose if backend_pose is not None else out.pose_c2w.detach().cpu()
            backend_render_pkg = None
            if self.map.anchor_count() > 0 and logger.per_frame_visuals_due(int(out.frame_id)):
                try:
                    section_start = time.perf_counter()
                    backend_render_pkg = self.mapper.render_view(
                        image=source_frame.image,
                        c2w=render_pose,
                        sky_mask=sky_mask,
                    )
                    output_profile["backend_render_view_sec"] = float(time.perf_counter() - section_start)
                except Exception as exc:
                    self.mapper.stats.notes.append(f"frame {out.frame_id}: backend visualization render failed: {exc!r}")
            section_start = time.perf_counter()
            logger.observe(
                out,
                source_frame,
                anchor_count=self.map.anchor_count(),
                keyframe_count=keyframes,
                backend_loss=backend_loss,
                backend_pose_c2w=backend_pose,
                slam_refined_poses_c2w=dict(
                    self.mapper.refined_keyframe_poses()
                ),
                backend_render_pkg=backend_render_pkg,
                defer_trajectory_logging=spherical_selfi_global_enabled,
            )
            output_profile["logger_observe_sec"] = float(time.perf_counter() - section_start)
            section_start = time.perf_counter()
            logger.observe_keyframe_opt(keyframe_opt_diagnostic, step=output_wandb_step)
            output_profile["logger_keyframe_opt_sec"] = float(time.perf_counter() - section_start)
            section_start = time.perf_counter()
            drain_keyframe_decisions(step=output_wandb_step)
            output_profile["drain_keyframe_decisions_sec"] = float(time.perf_counter() - section_start)
            output_profile["total_sec"] = float(time.perf_counter() - process_start)
            write_profile("process_output", **output_profile)

        def save_final_all_frame_renders() -> dict | None:
            enabled = bool(
                results_cfg.get(
                    "render_final_all_frames",
                    results_cfg.get("save_final_all_frame_renders", False),
                )
            )
            if not enabled:
                return None
            root = output_dir / "final_all_frames"
            panel_dir = root / "render_vs_gt"
            render_dir = root / "render_rgb"
            scene_dir = root / "scene_rgb"
            sky_dir = root / "sky_rgb"
            sky_alpha_dir = root / "sky_alpha"
            sky_probability_dir = root / "sky_probability"
            trajectory_dir = root / "trajectory"
            panel_dir.mkdir(parents=True, exist_ok=True)
            render_dir.mkdir(parents=True, exist_ok=True)
            trajectory_dir.mkdir(parents=True, exist_ok=True)
            image_metric_mode = str(
                results_cfg.get("final_image_metrics", "psnr_only") or "psnr_only"
            ).strip().lower()
            if image_metric_mode not in {"psnr_only", "pfgs360_official"}:
                raise ValueError(
                    "Results.final_image_metrics must be 'psnr_only' or "
                    "'pfgs360_official'."
                )
            official_image_metrics = image_metric_mode == "pfgs360_official"
            lpips_metric = None
            ssim_function = None
            metric_device = (
                self.map.get_xyz.device
                if self.map.anchor_count() > 0
                else torch.device("cuda" if torch.cuda.is_available() else "cpu")
            )
            if official_image_metrics:
                try:
                    from pytorch_msssim import ssim as pfgs360_ssim
                    from torchmetrics.image.lpip import (
                        LearnedPerceptualImagePatchSimilarity,
                    )
                except ImportError as exc:
                    raise RuntimeError(
                        "PFGS360 final image metrics require pytorch-msssim and "
                        "torchmetrics with LPIPS support."
                    ) from exc
                ssim_function = pfgs360_ssim
                lpips_metric = LearnedPerceptualImagePatchSimilarity(
                    net_type="alex",
                    normalize=True,
                ).eval().to(metric_device)
            records = final_frame_records
            if not records:
                metrics = {
                    "render_count": 0,
                    "mean_psnr": None,
                    "mean_ssim": None,
                    "mean_lpips": None,
                    "mean_sky_psnr": None,
                    "mean_sky_lpips": None,
                    "ate_rmse": None,
                    "ate_count": 0,
                }
                with open(root / "metrics.json", "w", encoding="utf-8") as f:
                    json.dump(metrics, f, indent=2)
                return {"root": str(root), "metrics": metrics}

            per_frame: list[dict] = []
            psnrs: list[float] = []
            ssims: list[float] = []
            lpips_values: list[float] = []
            sky_psnrs: list[float] = []
            sky_lpips_values: list[float] = []
            # Dataset.invalid_mask: valid-pixel metrics under ``masked_*``.
            masked_psnrs: list[float] = []
            masked_ssims: list[float] = []
            masked_lpips_values: list[float] = []
            invalid_pixel_ratios: list[float] = []
            masked_metrics_active = any(
                torch.is_tensor(record.get("invalid_mask"))
                for record in records.values()
            )
            pred_xyz: list[np.ndarray] = []
            gt_xyz: list[np.ndarray] = []
            trajectory_frame_ids: list[int] = []
            predicted_poses: list[torch.Tensor] = []
            target_poses: list[torch.Tensor] = []
            pose_by_frame: dict[int, torch.Tensor] = {}
            for frame_id in sorted(records):
                rec = records[int(frame_id)]
                pose = self.mapper.refined_pose_c2w(int(frame_id))
                if pose is None:
                    pose = rec["pose_c2w"]
                pose_by_frame[int(frame_id)] = pose.detach().cpu().float()
            # Keyframe gating: non-keyframes follow their host keyframe's final
            # pose (relative translation scaled by the host window's Sim(3)
            # scale) or are interpolated between neighbouring keyframes.
            nonkeyframe_records = (
                self.frontend.nonkeyframe_records()
                if callable(getattr(self.frontend, "nonkeyframe_records", None))
                else {}
            )
            if nonkeyframe_records:
                keyframe_poses = {
                    int(frame_id): pose
                    for frame_id, pose in pose_by_frame.items()
                    if int(frame_id) not in nonkeyframe_records
                }
                backend_for_scale = getattr(self, "spherical_selfi_global_backend", None)
                resolved_nonkeyframes = resolve_nonkeyframe_poses(
                    nonkeyframe_records,
                    base_pose=lambda value: keyframe_poses.get(int(value)),
                    window_scale=(
                        backend_for_scale.window_global_scale
                        if backend_for_scale is not None
                        and callable(getattr(backend_for_scale, "window_global_scale", None))
                        else (lambda value: None)
                    ),
                )
                for frame_id, pose in resolved_nonkeyframes.items():
                    if int(frame_id) in pose_by_frame:
                        pose_by_frame[int(frame_id)] = pose.detach().cpu().float()
            if bool(results_cfg.get("rebuttal_protocol_export", False)):
                # docs/rebuttal_baseline_protocol.md: input-frame trajectory,
                # interpolated held-out render poses and their renders.
                export_selector = getattr(self, "heldout_selector", None)
                export_heldout = [
                    int(frame_id)
                    for frame_id in records
                    if export_selector is not None
                    and bool(getattr(export_selector, "enabled", False))
                    and export_selector.is_heldout(int(frame_id))
                ]

                def render_for_export(frame_id: int, pose: torch.Tensor):
                    rec = records[int(frame_id)]
                    pkg = self.mapper.render_view(
                        image=rec["image"], c2w=pose, sky_mask=rec.get("sky_mask")
                    )
                    if pkg is None or not torch.is_tensor(pkg.get("render")):
                        return None
                    return pkg["render"], pkg.get("depth")

                export_rebuttal_protocol(
                    output_dir / "rebuttal_protocol",
                    pose_by_frame,
                    export_heldout,
                    render_for_export,
                )
            for frame_id in sorted(records):
                rec = records[int(frame_id)]
                pose = pose_by_frame[int(frame_id)]
                gt_pose = rec.get("gt_c2w")
                if (
                    torch.is_tensor(gt_pose)
                    and tuple(gt_pose.shape) == (4, 4)
                    and tuple(pose.shape) == (4, 4)
                ):
                    trajectory_frame_ids.append(int(frame_id))
                    predicted_poses.append(pose)
                    target_poses.append(gt_pose.detach().cpu().float())
                    pred_xyz.append(pose[:3, 3].numpy())
                    gt_xyz.append(gt_pose.detach().cpu().float()[:3, 3].numpy())
            for frame_id in sorted(records):
                rec = records[int(frame_id)]
                image = rec["image"]
                pose = pose_by_frame[int(frame_id)]
                sky_mask = rec.get("sky_mask")
                try:
                    pkg = self.mapper.render_view(image=image, c2w=pose, sky_mask=sky_mask)
                except Exception as exc:
                    self.mapper.stats.notes.append(f"frame {int(frame_id)}: final all-frame render failed: {exc!r}")
                    continue
                if pkg is None or not torch.is_tensor(pkg.get("render")):
                    continue
                render_metric = pkg["render"].detach().to(
                    device=metric_device,
                    dtype=torch.float32,
                ).clamp(0.0, 1.0)
                target_metric = image.detach().to(
                    device=metric_device,
                    dtype=torch.float32,
                ).clamp(0.0, 1.0)
                if tuple(render_metric.shape[-2:]) != tuple(target_metric.shape[-2:]):
                    render_metric = F.interpolate(
                        render_metric.unsqueeze(0),
                        size=tuple(int(v) for v in target_metric.shape[-2:]),
                        mode="bilinear",
                        align_corners=False,
                    )[0]
                mse = torch.mean(
                    (render_metric - target_metric).square()
                ).clamp_min(1.0e-12)
                psnr = float((-10.0 * torch.log10(mse)).item())
                psnrs.append(psnr)
                ssim_value = None
                lpips_value = None
                sky_psnr = None
                sky_lpips_value = None
                sky_pixel_ratio = None
                if official_image_metrics:
                    assert ssim_function is not None and lpips_metric is not None
                    with torch.no_grad():
                        ssim_value = float(
                            ssim_function(
                                render_metric.unsqueeze(0),
                                target_metric.unsqueeze(0),
                                data_range=1.0,
                                size_average=True,
                            ).item()
                        )
                        lpips_value = float(
                            lpips_metric(
                                render_metric.unsqueeze(0),
                                target_metric.unsqueeze(0),
                            ).item()
                        )
                    ssims.append(ssim_value)
                    lpips_values.append(lpips_value)
                if torch.is_tensor(sky_mask):
                    sky_metric_mask = sky_mask.detach().to(
                        device=metric_device,
                        dtype=torch.float32,
                    )
                    while sky_metric_mask.ndim > 2:
                        sky_metric_mask = sky_metric_mask[0]
                    if tuple(sky_metric_mask.shape) != tuple(
                        target_metric.shape[-2:]
                    ):
                        sky_metric_mask = F.interpolate(
                            sky_metric_mask.view(
                                1, 1, *sky_metric_mask.shape
                            ),
                            size=tuple(
                                int(value)
                                for value in target_metric.shape[-2:]
                            ),
                            mode="nearest",
                        )[0, 0]
                    sky_metric_mask = (sky_metric_mask >= 0.5).float()
                    sky_pixel_ratio = float(sky_metric_mask.mean().item())
                    if bool(sky_metric_mask.bool().any()):
                        sky_mse = (
                            (
                                (render_metric - target_metric).square()
                                * sky_metric_mask.unsqueeze(0)
                            ).sum()
                            / (
                                3.0
                                * sky_metric_mask.sum().clamp_min(1.0)
                            )
                        ).clamp_min(1.0e-12)
                        sky_psnr = float(
                            (-10.0 * torch.log10(sky_mse)).item()
                        )
                        sky_psnrs.append(sky_psnr)
                        if official_image_metrics:
                            assert lpips_metric is not None
                            with torch.no_grad():
                                sky_lpips_value = float(
                                    lpips_metric(
                                        (
                                            render_metric
                                            * sky_metric_mask.unsqueeze(0)
                                        ).unsqueeze(0),
                                        (
                                            target_metric
                                            * sky_metric_mask.unsqueeze(0)
                                        ).unsqueeze(0),
                                    ).item()
                                )
                            sky_lpips_values.append(sky_lpips_value)

                masked_values: dict[str, float | None] = {}
                invalid_metric_mask = rec.get("invalid_mask")
                if masked_metrics_active:
                    if torch.is_tensor(invalid_metric_mask):
                        valid_metric_mask = ~invalid_metric_mask.detach().to(
                            device=metric_device
                        ).bool()
                    else:
                        valid_metric_mask = torch.ones(
                            tuple(target_metric.shape[-2:]),
                            device=metric_device,
                            dtype=torch.bool,
                        )
                    masked_psnr_value = masked_psnr(
                        render_metric, target_metric, valid_metric_mask
                    )
                    masked_ssim_value = None
                    masked_lpips_value = None
                    if official_image_metrics:
                        assert lpips_metric is not None
                        with torch.no_grad():
                            masked_ssim_value = masked_ssim(
                                render_metric, target_metric, valid_metric_mask
                            )
                            masked_lpips_value = float(
                                lpips_metric(
                                    zero_invalid_pixels(
                                        render_metric, valid_metric_mask
                                    ).unsqueeze(0),
                                    zero_invalid_pixels(
                                        target_metric, valid_metric_mask
                                    ).unsqueeze(0),
                                ).item()
                            )
                    invalid_ratio = float(
                        1.0
                        - F.interpolate(
                            valid_metric_mask.float().view(
                                1, 1, *valid_metric_mask.shape[-2:]
                            ),
                            size=tuple(int(v) for v in target_metric.shape[-2:]),
                            mode="nearest",
                        ).mean().item()
                    )
                    masked_values = {
                        "masked_psnr": masked_psnr_value,
                        "masked_ssim": masked_ssim_value,
                        "masked_lpips": masked_lpips_value,
                        "invalid_pixel_ratio": invalid_ratio,
                    }
                    if masked_psnr_value is not None:
                        masked_psnrs.append(masked_psnr_value)
                    if masked_ssim_value is not None:
                        masked_ssims.append(masked_ssim_value)
                    if masked_lpips_value is not None:
                        masked_lpips_values.append(masked_lpips_value)
                    invalid_pixel_ratios.append(invalid_ratio)

                render = render_metric.detach().cpu()
                target = target_metric.detach().cpu()

                target_img = _image_tensor_to_pil(target)
                render_img = _image_tensor_to_pil(render)
                render_path = render_dir / f"frame_{int(frame_id):06d}.png"
                render_img.save(render_path)
                scene_path = None
                sky_path = None
                sky_alpha_path = None
                sky_probability_path = None
                if torch.is_tensor(pkg.get("scene_rgb")):
                    scene_dir.mkdir(parents=True, exist_ok=True)
                    scene_path = scene_dir / f"frame_{int(frame_id):06d}.png"
                    _image_tensor_to_pil(pkg["scene_rgb"]).save(scene_path)
                if torch.is_tensor(pkg.get("sky_rgb")):
                    sky_dir.mkdir(parents=True, exist_ok=True)
                    sky_path = sky_dir / f"frame_{int(frame_id):06d}.png"
                    _image_tensor_to_pil(pkg["sky_rgb"]).save(sky_path)
                if torch.is_tensor(pkg.get("sky_alpha")):
                    sky_alpha_dir.mkdir(parents=True, exist_ok=True)
                    sky_alpha_path = (
                        sky_alpha_dir / f"frame_{int(frame_id):06d}.png"
                    )
                    _scalar_tensor_to_pil(pkg["sky_alpha"]).save(
                        sky_alpha_path
                    )
                if torch.is_tensor(rec.get("sky_probability")):
                    sky_probability_dir.mkdir(parents=True, exist_ok=True)
                    sky_probability_path = (
                        sky_probability_dir
                        / f"frame_{int(frame_id):06d}.png"
                    )
                    _scalar_tensor_to_pil(rec["sky_probability"]).save(
                        sky_probability_path
                    )
                w, h = target_img.size
                canvas = Image.new("RGB", (2 * w, h + 26), "white")
                canvas.paste(target_img, (0, 26))
                canvas.paste(render_img, (w, 26))
                draw = ImageDraw.Draw(canvas)
                draw.text((8, 6), "target panorama", fill=(0, 0, 0))
                metric_label = f"PSNR={psnr:.2f}dB"
                if ssim_value is not None and lpips_value is not None:
                    metric_label += (
                        f" SSIM={ssim_value:.4f} LPIPS={lpips_value:.4f}"
                    )
                draw.text((w + 8, 6), metric_label, fill=(0, 0, 0))
                canvas = _resize_to_max_width(canvas, int(results_cfg.get("final_all_frames_max_width", 1600)))
                panel_path = panel_dir / f"frame_{int(frame_id):06d}.png"
                canvas.save(panel_path)
                per_frame.append(
                    {
                        "frame_id": int(frame_id),
                        "psnr": psnr,
                        "ssim": ssim_value,
                        "lpips": lpips_value,
                        "sky_psnr": sky_psnr,
                        "sky_lpips": sky_lpips_value,
                        "sky_pixel_ratio": sky_pixel_ratio,
                        "render_rgb": str(render_path),
                        "scene_rgb": (
                            None if scene_path is None else str(scene_path)
                        ),
                        "sky_rgb": (
                            None if sky_path is None else str(sky_path)
                        ),
                        "sky_alpha": (
                            None
                            if sky_alpha_path is None
                            else str(sky_alpha_path)
                        ),
                        "sky_probability": (
                            None
                            if sky_probability_path is None
                            else str(sky_probability_path)
                        ),
                        "render_vs_gt": str(panel_path),
                        **masked_values,
                    }
                )

            heldout_image_metrics = None
            if heldout_selector is not None and heldout_selector.enabled:
                for record in per_frame:
                    record["heldout"] = bool(
                        heldout_selector.is_heldout(int(record["frame_id"]))
                    )
                heldout_image_metrics = split_image_metrics(
                    per_frame, heldout_selector
                )
            ate_metrics: dict[str, float] = {}
            if len(pred_xyz) >= 1 and len(pred_xyz) == len(gt_xyz):
                _, _, ate_metrics, _ = _compute_ape_translation(
                    np.asarray(pred_xyz, dtype=np.float32),
                    np.asarray(gt_xyz, dtype=np.float32),
                )
            trajectory_metrics: dict[str, float] = {}
            aligned_predicted_poses: torch.Tensor | None = None
            alignment_payload: dict[str, object] | None = None
            if len(predicted_poses) >= 2:
                predicted_stack = torch.stack(predicted_poses, dim=0)
                target_stack = torch.stack(target_poses, dim=0)
                trajectory_metrics = c2w_trajectory_metrics(
                    predicted_stack,
                    target_stack,
                    include_pfgs360=logger.trajectory_ate_mode
                    in {"pfgs360_official", "both"},
                )
                aligned_predicted_poses, alignment = sim3_align_c2w_trajectory(
                    predicted_stack,
                    target_stack,
                )
                alignment_payload = {
                    "scale": float(alignment["scale"].detach().cpu()),
                    "rotation": alignment["rotation"].detach().cpu().tolist(),
                    "translation": alignment["translation"].detach().cpu().tolist(),
                }
            trajectory_payload = {
                "pose_convention": "c2w",
                "frame_ids": trajectory_frame_ids,
                "predicted_c2w": [pose.tolist() for pose in predicted_poses],
                "target_c2w": [pose.tolist() for pose in target_poses],
                "metrics": trajectory_metrics,
            }
            trajectory_path = root / "trajectory.json"
            with open(trajectory_path, "w", encoding="utf-8") as f:
                json.dump(trajectory_payload, f, indent=2)
            pose_exports = (
                ("predicted_c2w.json", predicted_poses),
                ("gt_c2w.json", target_poses),
            )
            for filename, poses in pose_exports:
                with open(trajectory_dir / filename, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "pose_convention": "c2w",
                            "frame_ids": trajectory_frame_ids,
                            "poses": [pose.tolist() for pose in poses],
                        },
                        f,
                        indent=2,
                    )
            if aligned_predicted_poses is not None:
                with open(
                    trajectory_dir / "sim3_aligned_predicted_c2w.json",
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(
                        {
                            "pose_convention": "c2w",
                            "frame_ids": trajectory_frame_ids,
                            "poses": aligned_predicted_poses.detach().cpu().tolist(),
                            "alignment": alignment_payload,
                        },
                        f,
                        indent=2,
                    )
            with open(
                trajectory_dir / "metrics.json",
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(trajectory_metrics, f, indent=2)
            final_trajectory_png = logger.log_final_slam_trajectory(
                sorted(pose_by_frame.items()),
                trajectory_metrics=trajectory_metrics,
                fallback_ate_rmse=ate_metrics.get("rmse"),
                step=max(1, int(logger._step) + 1),
            )
            trajectory_png = None
            if final_trajectory_png is not None:
                trajectory_png = trajectory_dir / "trajectory_sim3.png"
                shutil.copy2(final_trajectory_png, trajectory_png)
            primary_ate_rmse = (
                trajectory_metrics.get("pfgs360_ate")
                if logger.trajectory_ate_mode == "pfgs360_official"
                else ate_metrics.get("rmse")
            )
            metrics = {
                "render_count": int(len(per_frame)),
                "image_metric_protocol": image_metric_mode,
                "sky_metric_protocol": (
                    "binary_sky_mask_psnr_and_lpips_zeroed_outside_mask"
                ),
                "mean_psnr": float(np.mean(psnrs)) if psnrs else None,
                "mean_ssim": float(np.mean(ssims)) if ssims else None,
                "mean_lpips": (
                    float(np.mean(lpips_values)) if lpips_values else None
                ),
                "mean_sky_psnr": (
                    float(np.mean(sky_psnrs)) if sky_psnrs else None
                ),
                "mean_sky_lpips": (
                    float(np.mean(sky_lpips_values))
                    if sky_lpips_values
                    else None
                ),
                "ate_rmse": primary_ate_rmse,
                "ate_count": int(len(pred_xyz)),
                **trajectory_metrics,
            }
            if masked_metrics_active:
                metrics.update(
                    {
                        "masked_metric_protocol": MASKED_METRIC_PROTOCOL,
                        "mean_masked_psnr": (
                            float(np.mean(masked_psnrs)) if masked_psnrs else None
                        ),
                        "mean_masked_ssim": (
                            float(np.mean(masked_ssims)) if masked_ssims else None
                        ),
                        "mean_masked_lpips": (
                            float(np.mean(masked_lpips_values))
                            if masked_lpips_values
                            else None
                        ),
                        "mean_invalid_pixel_ratio": (
                            float(np.mean(invalid_pixel_ratios))
                            if invalid_pixel_ratios
                            else None
                        ),
                    }
                )
            if logger.trajectory_ate_mode != "standard":
                metrics["ate_mode"] = logger.trajectory_ate_mode
            payload = {
                "metrics": metrics,
                "frames": per_frame,
                "trajectory": str(trajectory_path),
                "trajectory_dir": str(trajectory_dir),
                "trajectory_png": (
                    str(trajectory_png) if trajectory_png is not None else None
                ),
            }
            if heldout_image_metrics is not None:
                payload["heldout_image_metrics"] = heldout_image_metrics
            with open(root / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            with open(
                root / "render_metrics.csv",
                "w",
                encoding="utf-8",
                newline="",
            ) as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=(
                        "frame_id",
                        "psnr",
                        "ssim",
                        "lpips",
                        "sky_psnr",
                        "sky_lpips",
                        "sky_pixel_ratio",
                        *(
                            (
                                "masked_psnr",
                                "masked_ssim",
                                "masked_lpips",
                                "invalid_pixel_ratio",
                            )
                            if masked_metrics_active
                            else ()
                        ),
                    ),
                )
                writer.writeheader()
                writer.writerows(
                    {
                        key: record.get(key)
                        for key in writer.fieldnames
                    }
                    for record in per_frame
                )
            logger._log_wandb_payload(
                {
                    f"final_pose/{key}": value
                    for key, value in trajectory_metrics.items()
                },
                step=max(1, int(logger._step) + 1),
            )
            if heldout_image_metrics is not None:
                return {
                    "root": str(root),
                    "metrics": metrics,
                    "heldout_image_metrics": heldout_image_metrics,
                }
            return {"root": str(root), "metrics": metrics}

        def save_final_artifacts() -> dict:
            artifacts: dict[str, object] = {
                "final_ply": None,
                "final_checkpoint": None,
                "final_mlp_state": None,
                "final_keyframe_render_count": 0,
                "final_all_frames": None,
                "final_skybox_erp_preview": None,
                "final_skybox_faces": None,
                "final_sky_sphere_ply": None,
                "final_sky_sphere_metadata": None,
            }
            if bool(results_cfg.get("save_final_ply", False)):
                try:
                    ply_path = output_dir / "point_cloud" / "final" / "point_cloud.ply"
                    self.map.save_ply(ply_path)
                    artifacts["final_ply"] = str(ply_path)
                    logger.log_artifact_file(ply_path)
                except Exception as exc:
                    self.mapper.stats.notes.append(f"final ply save failed: {exc!r}")
            if bool(results_cfg.get("save_final_checkpoint", False)):
                try:
                    ckpt_path = output_dir / "checkpoints" / "final_gaussian_map.pt"
                    self.map.save_checkpoint(ckpt_path)
                    artifacts["final_checkpoint"] = str(ckpt_path)
                    logger.log_artifact_file(ckpt_path)
                    neural_cfg = self.config.get("NeuralScaffold", {}) if isinstance(self.config, dict) else {}
                    if bool(neural_cfg.get("save_mlp", False)) and hasattr(self.map, "save_mlp_state"):
                        mlp_path = ckpt_path.parent / "mlp_state.pth"
                        self.map.save_mlp_state(mlp_path)
                        artifacts["final_mlp_state"] = str(mlp_path)
                        logger.log_artifact_file(mlp_path)
                except Exception as exc:
                    self.mapper.stats.notes.append(f"final checkpoint save failed: {exc!r}")
            if self.map.has_sky_sphere:
                try:
                    sky_sphere_dir = output_dir / "sky_sphere"
                    sky_sphere_dir.mkdir(parents=True, exist_ok=True)
                    sky_sphere_ply = sky_sphere_dir / "sky_sphere.ply"
                    saved_ply = self.map.save_sky_sphere_ply(sky_sphere_ply)
                    if saved_ply is not None:
                        artifacts["final_sky_sphere_ply"] = str(saved_ply)
                        logger.log_artifact_file(Path(saved_ply))
                    metadata_path = sky_sphere_dir / "metadata.json"
                    metadata_path.write_text(
                        json.dumps(
                            self.map.sky_sphere.metadata(),
                            indent=2,
                            sort_keys=True,
                        ),
                        encoding="utf-8",
                    )
                    artifacts["final_sky_sphere_metadata"] = str(
                        metadata_path
                    )
                    logger.log_artifact_file(metadata_path)
                except Exception as exc:
                    self.mapper.stats.notes.append(
                        f"final SkySphere save failed: {exc!r}"
                    )
            if bool(results_cfg.get("save_final_keyframe_renders", False)):
                stride = max(1, int(results_cfg.get("final_keyframe_render_stride", 1)))
                max_count = int(results_cfg.get("final_keyframe_render_max", 0))
                selected = self.mapper.keyframes[::stride]
                if max_count > 0 and len(selected) > max_count:
                    selected = selected[-max_count:]
                render_dir = output_dir / "final_kf_renders"
                depth_dir = output_dir / "final_kf_depths"
                saved = 0
                for keyframe in selected:
                    try:
                        diagnostic = self.mapper.render_keyframe_diagnostic(int(keyframe.frame_id))
                        render_path, depth_path = logger.save_keyframe_diagnostic(
                            diagnostic,
                            render_dir=render_dir,
                            depth_dir=depth_dir,
                        )
                        if render_path is not None:
                            saved += 1
                            logger.log_image_file("backend/final_kf_render", render_path)
                        if depth_path is not None:
                            logger.log_image_file("backend/final_kf_depth", depth_path)
                    except Exception as exc:
                        self.mapper.stats.notes.append(
                            f"frame {keyframe.frame_id}: final keyframe render save failed: {exc!r}"
                        )
                artifacts["final_keyframe_render_count"] = int(saved)
            if bool(results_cfg.get("save_skybox_previews", False)) and self.map.has_skybox:
                try:
                    sky_dir = output_dir / "skybox"
                    sky_dir.mkdir(parents=True, exist_ok=True)
                    preview = self.map.skybox_erp_preview(
                        height=int(results_cfg.get("skybox_preview_height", 256)),
                        width=int(results_cfg.get("skybox_preview_width", 512)),
                    )
                    if preview is not None:
                        preview_path = sky_dir / "final_erp_preview.png"
                        _image_tensor_to_pil(preview).save(preview_path)
                        artifacts["final_skybox_erp_preview"] = str(preview_path)
                        logger.log_image_file("skybox/final_erp_preview", preview_path)
                    faces = self.map.get_skybox_faces
                    if torch.is_tensor(faces):
                        faces_path = sky_dir / "final_cubemap_faces.png"
                        _cubemap_faces_to_pil(faces).save(faces_path)
                        artifacts["final_skybox_faces"] = str(faces_path)
                        logger.log_image_file("skybox/final_cubemap_faces", faces_path)
                except Exception as exc:
                    self.mapper.stats.notes.append(f"final skybox preview save failed: {exc!r}")
            final_all_frames = save_final_all_frame_renders()
            if final_all_frames is not None:
                artifacts["final_all_frames"] = final_all_frames
            return artifacts

        # Runtime.async_photometric (default false): the pending photometric
        # map optimization runs in a worker thread overlapped with the next
        # frames' frontend tracking, and is joined before the next window
        # reaches the backend (alignment / map write) and before finalization.
        async_photometric = None
        if bool(dict(self.config.get("Runtime", {}) or {}).get("async_photometric", False)):
            if not spherical_selfi_global_enabled:
                raise ValueError(
                    "Runtime.async_photometric requires SphericalSelfiGlobalBackend"
                )
            if self._backend_feedback_enabled():
                raise ValueError(
                    "Runtime.async_photometric is incompatible with BackendFeedback.enabled"
                )
            from system.async_photometric import AsyncPhotometricRunner

            async_photometric = AsyncPhotometricRunner(self.map.get_xyz.device)


        def frontend_has_windows() -> bool:
            probe = getattr(self.frontend, "has_local_gaussian_windows", None)
            # Unknown frontends: assume a window may be pending (always join).
            return bool(probe()) if callable(probe) else True

        def submit_async_photometric(outputs: list[FrontendOutput]) -> bool:
            backend = self.spherical_selfi_global_backend
            pending = getattr(backend, "_pending_map_optimization", None)
            seam = getattr(backend, "_pending_seam_owner_windows", None)
            if not pending and not seam:
                return False
            async_photometric.submit(
                backend.run_pending_map_optimization,
                context=(list(outputs), time.perf_counter()),
            )
            return True

        def join_async_photometric() -> None:
            joined = async_photometric.wait()
            if joined is None:
                return
            metrics, (job_outputs, submitted_at), job_sec = joined
            finish_spherical_selfi_optimization(
                job_outputs,
                metrics or {},
                submitted_at,
                async_job_sec=job_sec,
            )
            emit_window_stage_profiles()
            log_spherical_selfi_trajectory_comparisons(job_outputs)

        def run_backend_batch(outputs: list[FrontendOutput], packets: list | None) -> None:
            """Synchronous backend of one batch (also the async-backend job)."""

            drain_spherical_selfi_windows(outputs, packets)
            for ready in outputs:
                process_output(ready)
            optimize_spherical_selfi_windows(outputs)
            emit_window_stage_profiles()
            log_spherical_selfi_trajectory_comparisons(outputs)
            for ready in outputs:
                frame_cache.pop(int(ready.frame_id), None)


        try:
            # Runtime.frame_prefetch (default 0 = off): frames loaded ahead
            # by a background thread.
            prefetch = int(dict(self.config.get("Runtime", {}) or {}).get("frame_prefetch", 0))
            for frame in prefetch_frames(iter_sequence_frames(self.config), prefetch):
                if max_frames is not None and frame_count >= int(max_frames):
                    break
                frame_start = time.perf_counter()
                frame_cache[int(frame.frame_id)] = frame
                if heldout_selector is not None:
                    heldout_selector.register(int(frame.frame_id))
                section_start = time.perf_counter()
                out = self.frontend.track(frame)
                frontend_track_sec = float(time.perf_counter() - section_start)
                last_status = out.tracking_status
                pop_ready = getattr(self.frontend, "pop_ready_outputs", None)
                section_start = time.perf_counter()
                outputs = pop_ready() if callable(pop_ready) else [out]
                pop_ready_sec = float(time.perf_counter() - section_start)
                if async_photometric is not None:
                    if not outputs and not frontend_has_windows():
                        # Nothing new for the backend: keep the photometric
                        # job running behind the next frame's tracking.
                        write_profile(
                            "input_frame",
                            frame_id=int(frame.frame_id),
                            frontend_track_sec=frontend_track_sec,
                            pop_ready_sec=pop_ready_sec,
                            ready_outputs=0.0,
                            async_photometric_in_flight=float(async_photometric.busy),
                            total_sec=float(time.perf_counter() - frame_start),
                        )
                        frame_count += 1
                        continue
                    join_async_photometric()
                drain_spherical_selfi_windows(outputs)
                for ready in outputs:
                    process_output(ready)
                if async_photometric is None:
                    optimize_spherical_selfi_windows(outputs)
                    emit_window_stage_profiles()
                    log_spherical_selfi_trajectory_comparisons(outputs)
                elif not submit_async_photometric(outputs):
                    emit_window_stage_profiles()
                    log_spherical_selfi_trajectory_comparisons(outputs)
                # else: stage profiles and trajectory comparisons read state
                # the worker mutates; they are emitted at the join.
                for ready in outputs:
                    frame_cache.pop(int(ready.frame_id), None)
                write_profile(
                    "input_frame",
                    frame_id=int(frame.frame_id),
                    frontend_track_sec=frontend_track_sec,
                    pop_ready_sec=pop_ready_sec,
                    ready_outputs=float(len(outputs)),
                    total_sec=float(time.perf_counter() - frame_start),
                )
                frame_count += 1

            if async_photometric is not None:
                join_async_photometric()
            flush = getattr(self.frontend, "flush", None)
            if callable(flush):
                section_start = time.perf_counter()
                flushed = 0
                flushed_outputs = []
                for ready in flush():
                    flushed += 1
                    flushed_outputs.append(ready)
                drain_spherical_selfi_windows(flushed_outputs)
                for ready in flushed_outputs:
                    process_output(ready)
                optimize_spherical_selfi_windows(flushed_outputs)
                emit_window_stage_profiles()
                log_spherical_selfi_trajectory_comparisons(flushed_outputs)
                for ready in flushed_outputs:
                    frame_cache.pop(int(ready.frame_id), None)
                write_profile("frontend_flush", flushed_outputs=float(flushed), total_sec=float(time.perf_counter() - section_start))

            section_start = time.perf_counter()
            structure_ba_summary = None
            amb3r_summary = None
            if spherical_selfi_global_enabled:
                spherical_final = self.spherical_selfi_global_backend.finalize()
                # P5b: compact structure-BA statistics (present only when the
                # structure BA / keyframe graph is enabled).
                if isinstance(spherical_final.get("structure_ba"), dict):
                    structure_ba_summary = {
                        key: value
                        for key, value in spherical_final["structure_ba"].items()
                        if key != "records"
                    }
                # amb3r_backend statistics (present only when enabled).
                if isinstance(spherical_final.get("amb3r_backend"), dict):
                    amb3r_summary = spherical_final["amb3r_backend"]
                consume_spherical_selfi_geometry_updates([])
                final_metrics = {
                    key: float(value)
                    for key, value in spherical_final.items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                }
                # Sequence-end refinement scalars (final_steps), profiled as
                # profile_final_map_* (diagnostics only).
                final_map = spherical_final.get("map_optimization")
                if isinstance(final_map, dict):
                    final_metrics.update(
                        {
                            f"profile_final_map_{key}": float(value)
                            for key, value in final_map.items()
                            if str(key).startswith("final_")
                            and isinstance(value, (int, float))
                            and not isinstance(value, bool)
                        }
                    )
            else:
                final_metrics = self.mapper.finalize_optimization()
            final_metrics["profile_backend_finalize_call_sec"] = float(time.perf_counter() - section_start)
            emit_window_stage_profiles(final=True)
            write_profile("finalize_optimization", **{
                key: float(value)
                for key, value in final_metrics.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool) and str(key).startswith("profile_")
            })
            if decision_file is not None:
                decision_file.close()
            if feedback_file is not None:
                feedback_file.close()
            final_backend_traj = logger.log_final_backend_trajectory(
                self.mapper.refined_keyframe_poses(),
                step=frame_count,
            )
            final_evaluation_started = time.perf_counter()
            final_artifacts = save_final_artifacts()
            final_evaluation_sec = float(
                time.perf_counter() - final_evaluation_started
            )
            runtime_total_wall_sec = float(
                time.perf_counter() - run_started_perf
            )
            runtime_finished_unix = time.time()
            peak_gpu_memory_bytes = None
            if torch.cuda.is_available():
                try:
                    peak_gpu_memory_bytes = int(torch.cuda.max_memory_allocated())
                except RuntimeError:
                    peak_gpu_memory_bytes = None
            runtime_payload = {
                "started_unix": float(run_started_unix),
                "finished_unix": float(runtime_finished_unix),
                "total_wall_sec": runtime_total_wall_sec,
                "frames": int(frame_count),
                "seconds_per_frame": (
                    runtime_total_wall_sec / frame_count if frame_count > 0 else None
                ),
                "fps": (
                    frame_count / runtime_total_wall_sec
                    if runtime_total_wall_sec > 0.0
                    else None
                ),
                "final_evaluation_sec": final_evaluation_sec,
                "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
                "runtime_profile": (
                    str(profile_path) if profile_path is not None else None
                ),
            }
            runtime_path = output_dir / "runtime.json"
            with open(runtime_path, "w", encoding="utf-8") as f:
                json.dump(runtime_payload, f, indent=2)
            final_all_frames = final_artifacts.get("final_all_frames")
            final_all_metrics = (
                final_all_frames.get("metrics")
                if isinstance(final_all_frames, dict)
                and isinstance(final_all_frames.get("metrics"), dict)
                else {}
            )
            dense_ba_summary = _summarize_dense_ba_stats(self.frontend)
            local_ba_path = output_dir / "local_ba_windows.json"
            with open(local_ba_path, "w", encoding="utf-8") as f:
                json.dump(local_ba_window_records, f, indent=2)
            gate_summary_fn = getattr(self.frontend, "keyframe_gate_summary", None)
            gate_summary = gate_summary_fn() if callable(gate_summary_fn) else None
            if gate_summary is not None:
                with open(output_dir / "keyframe_gate.json", "w", encoding="utf-8") as f:
                    json.dump(gate_summary, f, indent=2, default=str)
            if whitening_window_records:
                # Unified graph whitening: per-window variance components
                # (tools/calibrate_graph_whitening.py aggregates them).
                with open(output_dir / "graph_whitening_windows.json", "w", encoding="utf-8") as f:
                    json.dump(whitening_window_records, f, indent=2, default=str)
            backend_for_links = getattr(self, "spherical_selfi_global_backend", None)
            if backend_for_links is not None and hasattr(backend_for_links, "whitening_link_records"):
                link_records = backend_for_links.whitening_link_records()
                if link_records:
                    with open(output_dir / "graph_link_covariances.json", "w", encoding="utf-8") as f:
                        json.dump(link_records, f)
            loop_closure_path = None
            loop_closure_summary = None
            if loop_window_records:
                loop_closure_path = output_dir / "loop_closure_windows.json"
                with open(loop_closure_path, "w", encoding="utf-8") as f:
                    json.dump(loop_window_records, f, indent=2, default=str)
                loop_closure_summary = {
                    "windows": len(loop_window_records),
                    "method": loop_window_records[-1].get("method"),
                    "commit_gate": loop_window_records[-1].get("commit_gate"),
                    **{
                        f"total_{name}": int(
                            sum(int(record.get(name, 0) or 0) for record in loop_window_records)
                        )
                        for name in ("retrieved", "verified", "committed")
                    },
                    **{
                        f"mean_{name}": float(
                            np.mean([float(record.get(name, 0.0) or 0.0) for record in loop_window_records])
                        )
                        for name in ("retrieval_ms", "verification_ms", "transaction_ms")
                    },
                    "max_retrieval_ms": float(
                        max(float(record.get("retrieval_ms", 0.0) or 0.0) for record in loop_window_records)
                    ),
                }
            accepted_local_ba = sum(int(record["accepted"]) for record in local_ba_window_records)
            local_ba_summary = {
                "windows": int(len(local_ba_window_records)),
                "accepted": int(accepted_local_ba),
                "accepted_ratio": (
                    float(accepted_local_ba / len(local_ba_window_records))
                    if local_ba_window_records
                    else 0.0
                ),
                "mean_valid_factors": (
                    float(np.mean([record["num_factors"] for record in local_ba_window_records]))
                    if local_ba_window_records
                    else 0.0
                ),
                "mean_matching_sec": (
                    float(np.mean([record["matching_sec"] for record in local_ba_window_records]))
                    if local_ba_window_records
                    else 0.0
                ),
                "mean_ba_sec": (
                    float(np.mean([record["ba_sec"] for record in local_ba_window_records]))
                    if local_ba_window_records
                    else 0.0
                ),
            }
            summary = {
                **(
                    {"structure_ba": structure_ba_summary}
                    if structure_ba_summary is not None
                    else {}
                ),
                **({"amb3r_backend": amb3r_summary} if amb3r_summary is not None else {}),
                "frames": frame_count,
                "keyframes": keyframes,
                "anchors": self.map.anchor_count(),
                "last_tracking_status": last_status,
                "map_mode": self.map.map_mode,
                "renderer": self.config.get("Training", {}).get("panorama_render_mode", "pfgs360_gsplat"),
                "pose_conventions": {
                    "dataset_input": (
                        "w2c"
                        if str(self.config.get("Dataset", {}).get("type", "")).lower() == "ob3d"
                        else str(self.config.get("Dataset", {}).get("pose_convention", "c2w"))
                    ),
                    "internal": "c2w",
                    "camera_axes": "+X right, +Y down, +Z forward",
                },
                "backend_last_loss": self.mapper.stats.last_loss,
                "backend_last_phase": self.mapper.stats.last_phase,
                "backend_optimization_steps": self.mapper.stats.optimization_steps,
                "backend_pose_delta_norm": self.mapper.stats.last_pose_delta_norm,
                "backend_last_window_size": self.mapper.stats.last_window_size,
                "backend_last_window_keyframes": self.mapper.stats.last_window_keyframes,
                "backend_last_active_keyframes": self.mapper.stats.last_active_keyframes,
                "backend_last_window_observations": self.mapper.stats.last_window_observations,
                "backend_last_feedforward_current_frames": self.mapper.stats.last_feedforward_current_frames,
                "backend_last_feedforward_history_frames": self.mapper.stats.last_feedforward_history_frames,
                "backend_last_sampled_keyframes": self.mapper.stats.last_sampled_keyframes,
                "backend_last_trainable_pose_count": self.mapper.stats.last_trainable_pose_count,
                "backend_last_feedforward_opacity_resets": self.mapper.stats.last_feedforward_opacity_resets,
                "backend_last_feedforward_pruned": self.mapper.stats.last_feedforward_pruned,
                "backend_last_replace_deleted": self.mapper.stats.last_replace_deleted,
                "backend_last_replace_fused": self.mapper.stats.last_replace_fused,
                "backend_last_replace_compacted": self.mapper.stats.last_replace_compacted,
                "backend_last_dense_seed_candidates": self.mapper.stats.last_dense_seed_candidates,
                "backend_last_insert_mask_seed_candidates": self.mapper.stats.last_insert_mask_seed_candidates,
                "backend_last_voxel_seed_candidates": self.mapper.stats.last_voxel_seed_candidates,
                "backend_last_replace_fused_existing": self.mapper.stats.last_replace_fused_existing,
                "backend_last_replace_fused_new_duplicate": self.mapper.stats.last_replace_fused_new_duplicate,
                "backend_last_replace_newly_inserted": self.mapper.stats.last_replace_newly_inserted,
                "backend_resplat_fusion_count": int(resplat_fusion_count),
                "backend_last_resplat_fused": self.mapper.stats.last_resplat_fused,
                "backend_last_resplat_inserted": self.mapper.stats.last_resplat_inserted,
                "backend_last_resplat_skipped": self.mapper.stats.last_resplat_skipped,
                "backend_last_pred_depth_generated_seeds": self.mapper.stats.last_pred_depth_generated_seeds,
                "backend_last_pred_depth_invalid_pixels": self.mapper.stats.last_pred_depth_invalid_pixels,
                "backend_last_insert_mask_pixels": self.mapper.stats.last_insert_mask_pixels,
                "backend_last_anchor_count_before_insert": self.mapper.stats.last_anchor_count_before_insert,
                "backend_last_anchor_count_after_insert": self.mapper.stats.last_anchor_count_after_insert,
                "backend_last_sky_pruned": self.mapper.stats.last_sky_pruned,
                "backend_last_sky_compacted": self.mapper.stats.last_sky_compacted,
                "backend_last_feedforward_metrics": last_feedforward_metrics,
                "backend_final_metrics": final_metrics,
                "final_all_frames_ate_rmse": final_all_metrics.get("ate_rmse"),
                "final_all_frames_se3_ate_rmse": final_all_metrics.get("se3_ate_rmse"),
                "final_all_frames_rpe_delta_1_translation_rmse": final_all_metrics.get("rpe_delta_1_translation_rmse"),
                "final_all_frames_rpe_delta_1_rotation_mean_deg": final_all_metrics.get("rpe_delta_1_rotation_mean_deg"),
                "final_all_frames_scale_drift_percent": final_all_metrics.get("scale_drift_percent"),
                "final_all_frames_trajectory_metrics": {
                    key: value
                    for key, value in final_all_metrics.items()
                    if key
                    not in {
                        "render_count",
                        "image_metric_protocol",
                        "mean_psnr",
                        "mean_ssim",
                        "mean_lpips",
                        "mean_sky_psnr",
                        "mean_sky_lpips",
                        "ate_count",
                        "masked_metric_protocol",
                        "mean_masked_psnr",
                        "mean_masked_ssim",
                        "mean_masked_lpips",
                        "mean_invalid_pixel_ratio",
                    }
                },
                "final_all_frames_mean_psnr": final_all_metrics.get("mean_psnr"),
                "final_all_frames_mean_ssim": final_all_metrics.get("mean_ssim"),
                "final_all_frames_mean_lpips": final_all_metrics.get("mean_lpips"),
                "final_all_frames_mean_sky_psnr": final_all_metrics.get(
                    "mean_sky_psnr"
                ),
                "final_all_frames_mean_sky_lpips": final_all_metrics.get(
                    "mean_sky_lpips"
                ),
                **(
                    {
                        "final_all_frames_mean_masked_psnr": final_all_metrics.get(
                            "mean_masked_psnr"
                        ),
                        "final_all_frames_mean_masked_ssim": final_all_metrics.get(
                            "mean_masked_ssim"
                        ),
                        "final_all_frames_mean_masked_lpips": final_all_metrics.get(
                            "mean_masked_lpips"
                        ),
                        "final_all_frames_mean_invalid_pixel_ratio": final_all_metrics.get(
                            "mean_invalid_pixel_ratio"
                        ),
                    }
                    if "mean_masked_psnr" in final_all_metrics
                    else {}
                ),
                "runtime": runtime_payload,
                "runtime_path": str(runtime_path),
                "backend_final_trajectory_png": final_backend_traj,
                "artifacts": final_artifacts,
                "dense_ba": dense_ba_summary,
                "local_ba": local_ba_summary,
                "local_ba_windows_path": str(local_ba_path),
                "loop_closure_windows_path": (
                    None if loop_closure_path is None else str(loop_closure_path)
                ),
                "loop_closure": loop_closure_summary,
                "spherical_selfi_runtime_config": (
                    self.config.get("SphericalSelfiRuntime", {})
                    if spherical_selfi_global_enabled
                    else None
                ),
                "spherical_selfi_global_backend_config": (
                    self.config.get("SphericalSelfiGlobalBackend", {})
                    if spherical_selfi_global_enabled
                    else None
                ),
                "spherical_selfi_processed_windows": (
                    len(self.spherical_selfi_global_backend.results)
                    if spherical_selfi_global_enabled
                    else 0
                ),
                **_flatten_dense_ba_summary(dense_ba_summary),
                "wandb_run_url": logger.run_url,
                "wandb_mode": logger.wandb_mode,
                "wandb_init_error": logger.wandb_init_error,
                "visualization_dir": str(logger.visualization_dir) if logger.save_local else None,
                "keyframe_decisions_path": str(decision_path) if decision_logging_enabled else None,
                "keyframe_decision_count": int(keyframe_decision_count),
                "backend_feedback_path": str(feedback_path) if feedback_logging_enabled else None,
                "backend_feedback_decision_count": int(backend_feedback_decision_count),
                "backend_feedback_applied_count": int(backend_feedback_applied_count),
                "runtime_profile_path": str(profile_path) if profile_path is not None else None,
                "notes": self.mapper.stats.notes,
            }
            if logger.trajectory_ate_mode in {"pfgs360_official", "both"}:
                summary["final_all_frames_pfgs360_ate"] = final_all_metrics.get(
                    "pfgs360_ate"
                )
            if heldout_selector is not None and heldout_selector.enabled:
                summary["heldout_image_metrics"] = (
                    final_all_frames.get("heldout_image_metrics")
                    if isinstance(final_all_frames, dict)
                    else None
                )
            with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            if profile_file is not None and not profile_file.closed:
                profile_file.close()
            logger.finish(summary)
            return summary
        except BaseException as exc:
            if async_photometric is not None:
                async_photometric.abandon()
            if decision_file is not None and not decision_file.closed:
                decision_file.close()
            if feedback_file is not None and not feedback_file.closed:
                feedback_file.close()
            if profile_file is not None and not profile_file.closed:
                profile_file.close()
            logger.finish({"failed": True, "error": repr(exc)})
            raise
