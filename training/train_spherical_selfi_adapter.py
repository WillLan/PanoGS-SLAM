"""Train the Stage 1 spherical Selfi DPT adapter.

This is a standalone training entry point. It does not modify or call the SLAM
runtime path.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
import yaml

from data.stage1_pano_sequence_dataset import Stage1PanoSequenceDataset, stage1_collate
from geometry.gt_spherical_correspondence import (
    dense_gt_covisibility,
    generate_gt_spherical_correspondence,
    view_pairs,
)
from geometry.spherical_pseudo_correspondence import generate_spherical_pseudo_correspondence
from losses.spherical_matching_loss_v2 import SphericalMatchingLossV2, SphericalMatchingLossV2Config
from losses.spherical_selfi_alignment_loss import (
    SphericalSelfiAlignmentLoss,
    SphericalSelfiAlignmentLossConfig,
)
from models.panovggt_feature_wrapper import (
    PanoVGGTFeatureWrapper,
    build_frozen_panovggt_wrapper,
)
from models.spherical_selfi_dpt_adapter import AdapterOutput, SphericalSelfiDPTAdapter
from tools.visualize_spherical_adapter_matches import save_stage1_match_preview


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def default_config() -> dict[str, Any]:
    return {
        "image": {"height": 64, "width": 128},
        "panovggt": {
            "synthetic": True,
            "repo_path": None,
            "config_path": None,
            "checkpoint": None,
            "class_path": None,
            "model_kwargs": {},
            "stage_hooks": ["stage1", "stage2", "stage3", "stage4"],
            "feature_keys": [None, None, None, None],
            "token_hw": [None, None, None, None],
            "token_start_idx": [None, None, None, None],
            "in_channels": [8, 16, 24, 32],
            "use_no_grad": True,
            "allow_dataset_geometry_fallback": False,
            "strict_checkpoint": False,
            "skip_dinov2_pretrain": False,
        },
        "adapter": {
            "hidden_dim": 16,
            "out_dim": 24,
            "use_circular_padding": True,
            "norm_output": True,
        },
        "dataset": {
            "manifest": "data/stage1_dataset_manifest.json",
            "views_per_sample": 4,
            "domains": ["indoor", "outdoor"],
            "image_height": 64,
            "image_width": 128,
            "pair_mode": "adjacent_and_skip",
            "max_temporal_gap": 10,
        },
        "correspondence": {
            "num_query_per_pair": 128,
            "sampling": "cosine_latitude_weighted",
            "min_depth": 0.05,
            "max_depth": 100.0,
            "visibility_rel_thresh": 0.05,
        },
        "matching": {
            "mode": "global_fullres_spherical_ce",
            "loss_stride": 1,
            "local_window_radius": 16,
            "temperature": 0.07,
            "max_queries": 128,
            "soft_label_sigma_deg": 2.0,
            "ce_query_chunk_size": 32,
            "use_spherical_area_correction": True,
        },
        "loss": {
            "erp_aux_weight": 0.0,
            "spherical_match_weight": 1.0,
            "expected_geodesic_weight": 0.0,
            # Covisibility BCE of adapter.confidence_head (GT correspondences only).
            "confidence_weight": 0.0,
        },
        # Dense GT covisibility labels for adapter.confidence_head.
        "confidence": {"stride": 4, "occlusion_rel_thresh": 0.03, "min_depth": 0.05},
        "train": {
            "batch_size": 1,
            "num_workers": 0,
            "lr": 1.0e-4,
            "weight_decay": 1.0e-4,
            "amp": False,
            "max_steps": 2,
            "log_interval": 1,
            "save_interval": 1,
            "val_interval": 1000,
            "max_val_batches": 8,
            "output_dir": "outputs/stage1_spherical_selfi_adapter",
            "grad_clip": 1.0,
            "seed": 1234,
            # constant (original) | cosine (linear warm-up then cosine decay).
            "lr_schedule": "constant",
            "warmup_steps": 0,
        },
        "WeightsAndBiases": {"enabled": False, "project": "PanoGS-SLAM", "mode": "online", "log_every": 50},
        "Visualization": {"enabled": False, "interval": 1000, "save_dir": "visualizations", "max_matches": 80},
    }


def load_config(path: str | None) -> dict[str, Any]:
    config = default_config()
    if path is None:
        return config
    with open(path, "r", encoding="utf-8") as handle:
        user = yaml.safe_load(handle) or {}
    return _deep_merge(config, user)


class _SyntheticStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.stride = int(stride)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride > 1:
            x = F.avg_pool2d(x, kernel_size=self.stride, stride=self.stride)
        return self.conv(x)


class SyntheticStage1PanoVGGT(nn.Module):
    """Explicit synthetic frozen feature source for smoke tests only."""

    def __init__(self, channels: list[int]) -> None:
        super().__init__()
        self.stage1 = _SyntheticStage(3, channels[0], 1)
        self.stage2 = _SyntheticStage(channels[0], channels[1], 2)
        self.stage3 = _SyntheticStage(channels[1], channels[2], 2)
        self.stage4 = _SyntheticStage(channels[2], channels[3], 2)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        b, v, c, h, w = images.shape
        flat = images.reshape(b * v, c, h, w)
        f1 = self.stage1(flat)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        _ = self.stage4(f3)
        depth = torch.full((b, v, 1, h, w), 2.0, device=images.device, dtype=images.dtype)
        poses = torch.eye(4, device=images.device, dtype=images.dtype).view(1, 1, 4, 4).repeat(b, v, 1, 1)
        return {"depth": depth, "poses_c2w": poses}


def build_panovggt_wrapper(config: dict[str, Any], *, device: torch.device) -> PanoVGGTFeatureWrapper:
    cfg = config.get("panovggt", {})
    channels = [int(value) for value in cfg.get("in_channels", [8, 16, 24, 32])]
    if bool(cfg.get("synthetic", False)):
        model = SyntheticStage1PanoVGGT(channels)
        wrapper = PanoVGGTFeatureWrapper(
            model,
            stage_hooks=list(cfg.get("stage_hooks", [])),
            feature_keys=list(cfg.get("feature_keys", [None, None, None, None])),
            token_hw=list(cfg.get("token_hw", [None, None, None, None])),
            token_start_idx=list(cfg.get("token_start_idx", [None, None, None, None])),
            use_no_grad=bool(cfg.get("use_no_grad", True)),
        )
    else:
        wrapper = build_frozen_panovggt_wrapper(cfg, device=device)
    return wrapper.to(device)


def build_adapter(config: dict[str, Any], *, device: torch.device) -> SphericalSelfiDPTAdapter:
    pano_cfg = config.get("panovggt", {})
    adapter_cfg = config.get("adapter", {})
    image_cfg = config.get("image", {})
    adapter = SphericalSelfiDPTAdapter(
        list(pano_cfg.get("in_channels", [8, 16, 24, 32])),
        hidden_dim=int(adapter_cfg.get("hidden_dim", 128)),
        out_dim=int(adapter_cfg.get("out_dim", 24)),
        image_height=int(image_cfg.get("height", config.get("dataset", {}).get("image_height", 504))),
        image_width=int(image_cfg.get("width", config.get("dataset", {}).get("image_width", 1008))),
        use_circular_padding=bool(adapter_cfg.get("use_circular_padding", True)),
        norm_output=bool(adapter_cfg.get("norm_output", True)),
        token_hw=list(pano_cfg.get("token_hw", [None, None, None, None])),
        reassemble_sizes=adapter_cfg.get("reassemble_sizes"),
        fusion_output_size=adapter_cfg.get("fusion_output_size"),
        cross_view=adapter_cfg.get("cross_view"),
        confidence_head=bool(adapter_cfg.get("confidence_head", False)),
    )
    return adapter.to(device)


def _lr_scheduler(optimizer: torch.optim.Optimizer, train_cfg: dict[str, Any]):
    mode = str(train_cfg.get("lr_schedule", "constant")).lower()
    if mode == "constant":
        return None
    if mode != "cosine":
        raise ValueError(f"train.lr_schedule must be constant|cosine, got {mode!r}.")
    warmup = max(0, int(train_cfg.get("warmup_steps", 0)))
    total = max(1, int(train_cfg.get("max_steps", 1)))

    def multiplier(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def confidence_loss(
    config: dict[str, Any],
    batch: dict[str, Any],
    logits: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Area-weighted BCE of per-pixel covisibility logits against GT labels.

    Labels come from :func:`dense_gt_covisibility` on a ``confidence.stride``
    grid; the logits are read at the same pixel centres.
    """

    cfg = dict(config.get("confidence", {}) or {})
    stride = max(1, int(cfg.get("stride", 4)))
    depth = batch["depths"]
    label, known = dense_gt_covisibility(
        depth,
        batch["valid"],
        batch["poses_c2w"],
        stride=stride,
        min_depth=float(cfg.get("min_depth", 0.05)),
        occlusion_rel_thresh=float(cfg.get("occlusion_rel_thresh", 0.03)),
    )
    height = int(depth.shape[-2])
    rows = torch.arange(stride // 2, height, stride, device=logits.device)
    cols = torch.arange(stride // 2, int(depth.shape[-1]), stride, device=logits.device)
    sampled = logits[:, :, 0].float().index_select(-2, rows).index_select(-1, cols)
    latitude = math.pi * ((rows.float() + 0.5) / float(height) - 0.5)
    area = torch.cos(latitude).clamp_min(0.0).view(1, 1, -1, 1)
    weight = known.float() * area
    target = label.float()
    bce = F.binary_cross_entropy_with_logits(sampled, target, reduction="none")
    loss = (bce * weight).sum() / weight.sum().clamp_min(1.0e-6)
    with torch.no_grad():
        probability = torch.sigmoid(sampled)
        positive = weight * target
        negative = weight * (1.0 - target)
        metrics = {
            "confidence_bce": loss.detach(),
            "confidence_positive_rate": positive.sum() / weight.sum().clamp_min(1.0e-6),
            "confidence_prob_covisible": (probability * positive).sum() / positive.sum().clamp_min(1.0e-6),
            "confidence_prob_occluded": (probability * negative).sum() / negative.sum().clamp_min(1.0e-6),
            "confidence_accuracy": (((probability > 0.5).float() == target).float() * weight).sum()
            / weight.sum().clamp_min(1.0e-6),
        }
    return loss, metrics


def adapter_step(
    config: dict[str, Any],
    adapter: nn.Module,
    criterion: nn.Module,
    batch: dict[str, Any],
    pano_out,
    corr,
    *,
    return_matches: bool = False,
):
    """Matching loss (+ optional covisibility BCE) of one window."""

    module = adapter.module if isinstance(adapter, DistributedDataParallel) else adapter
    confidence_weight = float(config.get("loss", {}).get("confidence_weight", 0.0))
    use_confidence = bool(getattr(module, "confidence_head", False)) and confidence_weight > 0.0
    if use_confidence and str(config.get("correspondence", {}).get("source", "model")).lower() != "gt":
        raise ValueError("loss.confidence_weight > 0 needs GT geometry (correspondence.source=gt).")
    output = adapter(pano_out.stage_features, return_aux=use_confidence)
    dense = output.descriptors if isinstance(output, AdapterOutput) else output
    if return_matches:
        loss, metrics, matches = criterion(dense, corr, return_matches=True)
    else:
        loss, metrics = criterion(dense, corr)
        matches = None
    loss = float(config.get("loss", {}).get("spherical_match_weight", 1.0)) * loss
    if use_confidence:
        assert isinstance(output, AdapterOutput) and output.confidence_logits is not None
        conf_loss, conf_metrics = confidence_loss(config, batch, output.confidence_logits)
        loss = loss + confidence_weight * conf_loss
        metrics = {**metrics, **conf_metrics}
    return loss, metrics, matches


def _dataset_kind(config: dict[str, Any]) -> str:
    kind = str(config.get("dataset", {}).get("kind", "stage1_manifest")).lower()
    if kind not in {"stage1_manifest", "wid3r_pano"}:
        raise ValueError(f"Unsupported dataset.kind {kind!r} (stage1_manifest|wid3r_pano).")
    return kind


def _collate_fn(config: dict[str, Any]):
    if _dataset_kind(config) == "wid3r_pano":
        from data.wid3r_pano_window_dataset import wid3r_window_collate

        return wid3r_window_collate
    return stage1_collate


def build_dataset(config: dict[str, Any], *, split: str):
    cfg = config.get("dataset", {})
    if _dataset_kind(config) == "wid3r_pano":
        # GT windows (poses, radial depth, validity) from the Wid3R ERP loaders.
        from data.wid3r_pano_window_dataset import build_wid3r_window_dataset

        return build_wid3r_window_dataset(
            cfg,
            split=split,
            image_size=(
                int(cfg.get("image_height", config.get("image", {}).get("height", 504))),
                int(cfg.get("image_width", config.get("image", {}).get("width", 1008))),
            ),
            seed=int(config.get("train", {}).get("seed", 1234)),
        )
    return Stage1PanoSequenceDataset(
        cfg.get("manifest"),
        split=split,
        domains=list(cfg.get("domains", ["indoor", "outdoor"])),
        views_per_sample=int(cfg.get("views_per_sample", 4)),
        image_height=int(cfg.get("image_height", config.get("image", {}).get("height", 504))),
        image_width=int(cfg.get("image_width", config.get("image", {}).get("width", 1008))),
        pair_mode=str(cfg.get("pair_mode", "adjacent_and_skip")),
        max_temporal_gap=cfg.get("max_temporal_gap", 10),
        pose_convention=str(cfg.get("pose_convention", "c2w")),
    )


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def _init_wandb(config: dict[str, Any], output_dir: Path):
    wb_cfg = config.get("WeightsAndBiases", {})
    if not bool(wb_cfg.get("enabled", False)):
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("WeightsAndBiases.enabled=true requires wandb.") from exc
    mode = str(wb_cfg.get("mode", "online"))
    kwargs = {
        "project": str(wb_cfg.get("project", "PanoGS-SLAM")),
        "entity": wb_cfg.get("entity"),
        "name": wb_cfg.get("run_name"),
        "mode": mode,
        "dir": str(output_dir),
        "config": config,
        "tags": wb_cfg.get("tags"),
    }
    try:
        return wandb.init(**kwargs)
    except Exception as exc:
        if mode == "online":
            raise RuntimeError("W&B online init failed; refusing to continue an online-required training run.") from exc
        raise


def _float_metrics(metrics: dict[str, torch.Tensor | float]) -> dict[str, float]:
    return {key: float(value.detach().cpu()) if torch.is_tensor(value) else float(value) for key, value in metrics.items()}


def _prefixed(prefix: str, metrics: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}/{key}": value for key, value in metrics.items()}


def _setup_distributed() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size <= 1:
        return False, 0, 0, 1
    if not dist.is_available():
        raise RuntimeError("torch.distributed is required for multi-GPU Stage 1 adapter training.")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        backend = "nccl"
    else:
        backend = "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    return True, rank, local_rank, world_size


def _cleanup_distributed(distributed: bool) -> None:
    if distributed and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _is_main_process(rank: int) -> bool:
    return int(rank) == 0


def _mean_metrics_across_ranks(
    metrics: dict[str, float],
    *,
    device: torch.device,
    distributed: bool,
    world_size: int,
) -> dict[str, float]:
    if not distributed:
        return metrics
    keys = sorted(metrics.keys())
    values = torch.tensor([float(metrics[key]) for key in keys], device=device, dtype=torch.float64)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values /= float(world_size)
    return {key: float(value.item()) for key, value in zip(keys, values)}


def _distributed_barrier(distributed: bool) -> None:
    if distributed:
        dist.barrier()


def _assert_adapter_finite(adapter: SphericalSelfiDPTAdapter, *, context: str) -> None:
    for name, param in adapter.named_parameters():
        if not torch.isfinite(param).all():
            raise RuntimeError(f"Non-finite adapter parameter {name!r} detected {context}.")


def _assert_adapter_grads_finite(adapter: SphericalSelfiDPTAdapter, *, context: str) -> None:
    for name, param in adapter.named_parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise RuntimeError(f"Non-finite adapter gradient {name!r} detected {context}.")


def _assert_metrics_finite(metrics: dict[str, float], *, context: str) -> None:
    bad = [key for key, value in metrics.items() if not np.isfinite(float(value))]
    if bad:
        raise RuntimeError(f"Non-finite metrics {bad} detected {context}; refusing to continue.")


def _save_checkpoint(
    path: Path,
    adapter: SphericalSelfiDPTAdapter,
    config: dict[str, Any],
    step: int,
    metrics: dict[str, float],
    optimizer: torch.optim.Optimizer | None = None,
    best_val_angular_error: float | None = None,
    scheduler: Any = None,
) -> None:
    _assert_adapter_finite(adapter, context=f"before saving {path}")
    _assert_metrics_finite(metrics, context=f"before saving {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "spherical_selfi_adapter_v1",
            "adapter": adapter.state_dict(),
            "optimizer": None if optimizer is None else optimizer.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "adapter_config": adapter.adapter_config(),
            "training_config": config,
            "global_step": int(step),
            "metrics": metrics,
            "best_val_angular_error": best_val_angular_error,
        },
        path,
    )


def _load_checkpoint(
    path: str | Path,
    adapter: SphericalSelfiDPTAdapter,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    device: torch.device,
    scheduler: Any = None,
) -> tuple[int, dict[str, float], float | None]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or "adapter" not in payload:
        raise ValueError(f"Unsupported Stage 1 adapter checkpoint: {path}")
    adapter.load_state_dict(payload["adapter"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    metrics = payload.get("metrics", {})
    return int(payload.get("global_step", 0)), dict(metrics), payload.get("best_val_angular_error")


def _valid_ratio(corr) -> torch.Tensor:
    valid = corr.valid_mask.float()
    return valid.mean() if valid.numel() else torch.tensor(0.0, device=valid.device)


def _make_gt_correspondence(config: dict[str, Any], batch: dict[str, Any], images: torch.Tensor):
    cfg = dict(config.get("correspondence", {}))
    cfg.pop("source", None)
    # ``visibility_rel_thresh`` belongs to the model-geometry generator (and
    # the defaults); GT correspondences use ``occlusion_rel_thresh``.
    cfg.pop("visibility_rel_thresh", None)
    pair_mode = str(cfg.pop("pair_mode", "all_ordered"))
    seed = cfg.pop("seed", None)
    allowed = {
        "num_query_per_pair",
        "sampling",
        "min_depth",
        "max_depth",
        "occlusion_rel_thresh",
        "occlusion_abs_thresh",
        "fibonacci_oversample_factor",
    }
    unknown = sorted(set(cfg) - allowed)
    if unknown:
        raise ValueError(f"Unsupported correspondence keys for source=gt: {unknown}")
    depth = batch["depths"]
    if tuple(depth.shape[-2:]) != tuple(images.shape[-2:]):
        raise ValueError("GT depth and image resolution must match for GT correspondences.")
    generator = None if seed is None else torch.Generator().manual_seed(int(seed))
    return generate_gt_spherical_correspondence(
        depth,
        batch["valid"],
        batch["poses_c2w"],
        view_pairs(int(images.shape[1]), pair_mode, device=depth.device),
        generator=generator,
        **cfg,
    )


def _make_correspondence(config: dict[str, Any], batch: dict[str, Any], pano_out, images: torch.Tensor):
    source = str(config.get("correspondence", {}).get("source", "model")).lower()
    if source == "gt":
        return _make_gt_correspondence(config, batch, images)
    if source != "model":
        raise ValueError(f"Unsupported correspondence.source {source!r} (model|gt).")
    init_depth = pano_out.init_depth
    init_poses = pano_out.init_poses
    if init_depth is None or init_poses is None:
        if not bool(config.get("panovggt", {}).get("allow_dataset_geometry_fallback", False)):
            raise RuntimeError("PanoVGGT wrapper did not return init depth/poses for pseudo correspondence.")
        init_depth = batch.get("depths")
        init_poses = batch.get("poses_c2w")
    if init_depth is None or init_poses is None:
        raise RuntimeError("Stage 1 training requires init depth and c2w poses.")
    corr_cfg = dict(config.get("correspondence", {}))
    corr_cfg.pop("source", None)
    return generate_spherical_pseudo_correspondence(
        init_depth,
        init_poses,
        batch["pair_indices"],
        height=int(images.shape[-2]),
        width=int(images.shape[-1]),
        **corr_cfg,
    )


def build_criterion(config: dict[str, Any]) -> nn.Module:
    matching = dict(config.get("matching", {}))
    mode = str(matching.get("mode", "global_fullres_spherical_ce"))
    if mode == "v2_coarse_fine":
        return SphericalMatchingLossV2(SphericalMatchingLossV2Config.from_mapping(matching.get("v2")))
    loss_cfg = SphericalSelfiAlignmentLossConfig(
        mode=mode,
        loss_stride=int(matching.get("loss_stride", 1)),
        local_window_radius=int(matching.get("local_window_radius", 16)),
        temperature=float(matching.get("temperature", 0.07)),
        max_queries=matching.get("max_queries", 512),
        erp_aux_weight=float(config.get("loss", {}).get("erp_aux_weight", 0.01)),
        soft_label_sigma_deg=float(matching.get("soft_label_sigma_deg", 2.0)),
        expected_geodesic_weight=float(config.get("loss", {}).get("expected_geodesic_weight", 0.0)),
        ce_query_chunk_size=int(matching.get("ce_query_chunk_size", 32)),
        use_spherical_area_correction=bool(matching.get("use_spherical_area_correction", True)),
    )
    return SphericalSelfiAlignmentLoss(loss_cfg)


def _save_match_visualization(
    *,
    output_dir: Path,
    save_dir: str,
    split: str,
    step: int,
    images: torch.Tensor,
    matches: dict[str, torch.Tensor],
    max_matches: int,
) -> Path | None:
    if matches["src_uv"].numel() == 0:
        return None
    flat_images = images.detach().cpu().reshape(images.shape[0] * images.shape[1], *images.shape[2:])
    flat_src = matches["flat_src"].detach().cpu().long()
    flat_tgt = matches["flat_tgt"].detach().cpu().long()
    first_src, first_tgt = int(flat_src[0]), int(flat_tgt[0])
    same_pair = (flat_src == first_src) & (flat_tgt == first_tgt)
    src_uv = matches["src_uv"].detach().cpu()[same_pair]
    tgt_uv = matches["tgt_uv"].detach().cpu()[same_pair]
    pred_uv = matches["pred_uv"].detach().cpu()[same_pair]
    vis_dir = output_dir / str(save_dir) / split
    path = vis_dir / f"matches_step_{int(step):06d}.png"
    return save_stage1_match_preview(
        flat_images[first_src],
        flat_images[first_tgt],
        src_uv,
        tgt_uv,
        path,
        pred_tgt_uv=pred_uv,
        max_matches=int(max_matches),
    )


def train_spherical_selfi_adapter(config: dict[str, Any]) -> dict[str, Any]:
    distributed, rank, local_rank, world_size = _setup_distributed()
    is_main = _is_main_process(rank)
    try:
        train_cfg = config.get("train", {})
        torch.manual_seed(int(train_cfg.get("seed", 1234)) + rank)
        if torch.cuda.is_available():
            device = torch.device("cuda", local_rank if distributed else 0)
        else:
            device = torch.device("cpu")

        dataset = build_dataset(config, split="train")
        try:
            val_dataset = build_dataset(config, split="val")
        except ValueError:
            val_dataset = None

        train_sampler = (
            DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=False)
            if distributed
            else None
        )
        val_sampler = (
            DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
            if distributed and val_dataset is not None
            else None
        )
        loader = DataLoader(
            dataset,
            batch_size=int(train_cfg.get("batch_size", 1)),
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=int(train_cfg.get("num_workers", 0)),
            collate_fn=_collate_fn(config),
            drop_last=False,
        )
        val_loader = None if val_dataset is None else DataLoader(
            val_dataset,
            batch_size=int(train_cfg.get("batch_size", 1)),
            shuffle=False,
            sampler=val_sampler,
            num_workers=int(train_cfg.get("num_workers", 0)),
            collate_fn=_collate_fn(config),
            drop_last=False,
        )
        wrapper = build_panovggt_wrapper(config, device=device)
        adapter_module = build_adapter(config, device=device)
        adapter: nn.Module
        if distributed:
            adapter = DistributedDataParallel(
                adapter_module,
                device_ids=[local_rank] if device.type == "cuda" else None,
                output_device=local_rank if device.type == "cuda" else None,
            )
        else:
            adapter = adapter_module
        criterion = build_criterion(config)
        optimizer = torch.optim.AdamW(
            adapter.parameters(),
            lr=float(train_cfg.get("lr", 1.0e-4)),
            weight_decay=float(train_cfg.get("weight_decay", 1.0e-4)),
        )
        scheduler = _lr_scheduler(optimizer, train_cfg)
        output_dir = Path(train_cfg.get("output_dir", "outputs/stage1_spherical_selfi_adapter"))
        ckpt_dir = output_dir / "checkpoints"
        if is_main:
            output_dir.mkdir(parents=True, exist_ok=True)
        _distributed_barrier(distributed)
        wandb_run = _init_wandb(config, output_dir) if is_main else None
        max_steps = int(train_cfg.get("max_steps", 1))
        save_interval = max(1, int(train_cfg.get("save_interval", 1000)))
        log_interval = max(1, int(train_cfg.get("log_interval", 50)))
        val_interval = max(1, int(train_cfg.get("val_interval", 1000)))
        max_val_batches = max(1, int(train_cfg.get("max_val_batches", 8)))
        resume = train_cfg.get("resume")
        step = 0
        latest_metrics: dict[str, float] = {}
        best_val_angular_error: float | None = None
        if resume:
            step, latest_metrics, best_val_angular_error = _load_checkpoint(
                resume,
                adapter_module,
                optimizer,
                device=device,
                scheduler=scheduler,
            )
        start = time.time()
        amp_enabled = bool(train_cfg.get("amp", False)) and device.type == "cuda"
        vis_cfg = config.get("Visualization", {})
        vis_enabled = bool(vis_cfg.get("enabled", False))
        vis_interval = max(1, int(vis_cfg.get("interval", val_interval)))
        vis_max_matches = int(vis_cfg.get("max_matches", 80))
        vis_save_dir = str(vis_cfg.get("save_dir", "visualizations"))
        adapter.train()
        wrapper.eval()

        def run_validation(current_step: int) -> dict[str, float]:
            if val_loader is None:
                return {}
            adapter.eval()
            criterion.eval()
            sums: dict[str, float] = {}
            count = 0
            with torch.no_grad():
                for batch_idx, raw_batch in enumerate(val_loader):
                    if batch_idx >= max_val_batches:
                        break
                    batch = _to_device(raw_batch, device)
                    images = batch["images"].float()
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        pano_out = wrapper(images)
                        corr = _make_correspondence(config, batch, pano_out, images)
                        _, metrics_t, _ = adapter_step(config, adapter, criterion, batch, pano_out, corr)
                    metrics = _float_metrics(metrics_t)
                    metrics["valid_corr_ratio"] = float(_valid_ratio(corr).detach().cpu())
                    _assert_metrics_finite(metrics, context=f"during validation at step {current_step}")
                    for key, value in metrics.items():
                        sums[key] = sums.get(key, 0.0) + float(value)
                    count += 1
            adapter.train()
            criterion.train()
            if count == 0:
                return {}
            keys = sorted(sums.keys())
            values = torch.tensor(
                [float(sums[key]) for key in keys] + [float(count)],
                device=device,
                dtype=torch.float64,
            )
            if distributed:
                dist.all_reduce(values, op=dist.ReduceOp.SUM)
            total_count = float(values[-1].item())
            if total_count <= 0.0:
                return {}
            metrics = {key: float(values[idx].item() / total_count) for idx, key in enumerate(keys)}
            _assert_metrics_finite(metrics, context=f"after validation reduction at step {current_step}")
            if wandb_run is not None:
                wandb_run.log(_prefixed("val", metrics), step=current_step)
            return metrics

        epoch = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        step_start = time.perf_counter()
        while step < max_steps:
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(epoch)
            for raw_batch in loader:
                batch = _to_device(raw_batch, device)
                images = batch["images"].float()
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    with torch.no_grad():
                        pano_out = wrapper(images)
                    corr = _make_correspondence(config, batch, pano_out, images)
                    need_matches = is_main and vis_enabled and (step == 0 or (step + 1) % vis_interval == 0)
                    loss, metrics_t, matches = adapter_step(
                        config, adapter, criterion, batch, pano_out, corr, return_matches=need_matches
                    )
                if not torch.isfinite(loss).all():
                    raise RuntimeError(f"Non-finite training loss detected before backward at step {step + 1}.")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                _assert_adapter_grads_finite(adapter_module, context=f"before gradient clipping at step {step + 1}")
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    adapter_module.parameters(),
                    float(train_cfg.get("grad_clip", 1.0)),
                )
                if not torch.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite adapter gradient norm detected at step {step + 1}.")
                _assert_adapter_grads_finite(adapter_module, context=f"after gradient clipping at step {step + 1}")
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                _assert_adapter_finite(adapter_module, context=f"after optimizer step {step + 1}")
                step += 1
                local_metrics = _float_metrics({"loss": loss.detach(), **metrics_t})
                local_metrics["valid_corr_ratio"] = float(_valid_ratio(corr).detach().cpu())
                local_metrics["lr"] = float(optimizer.param_groups[0]["lr"])
                now = time.perf_counter()
                local_metrics["step_time_sec"] = float(now - step_start)
                step_start = now
                if device.type == "cuda":
                    local_metrics["peak_memory_gib"] = float(torch.cuda.max_memory_allocated(device) / 1024**3)
                _assert_metrics_finite(local_metrics, context=f"after local training step {step}")
                latest_metrics = _mean_metrics_across_ranks(
                    local_metrics,
                    device=device,
                    distributed=distributed,
                    world_size=world_size,
                )
                _assert_metrics_finite(latest_metrics, context=f"after training metric reduction at step {step}")
                if is_main and matches is not None:
                    path = _save_match_visualization(
                        output_dir=output_dir,
                        save_dir=vis_save_dir,
                        split="train",
                        step=step,
                        images=images,
                        matches=matches,
                        max_matches=vis_max_matches,
                    )
                    if path is not None and wandb_run is not None:
                        try:
                            import wandb
                            wandb_run.log({"diagnostics/stage1_matches_train": wandb.Image(str(path))}, step=step)
                        except ImportError:
                            pass
                if (
                    is_main
                    and wandb_run is not None
                    and (step == 1 or step % int(config.get("WeightsAndBiases", {}).get("log_every", 50)) == 0)
                ):
                    wandb_run.log(_prefixed("train", latest_metrics), step=step)
                if is_main and (step == 1 or step % log_interval == 0):
                    print(yaml.safe_dump({"step": step, "metrics": latest_metrics}, sort_keys=False).strip())
                if val_loader is not None and (step % val_interval == 0 or step == max_steps):
                    val_metrics = run_validation(step)
                    if is_main and val_metrics:
                        print(yaml.safe_dump({"step": step, "val_metrics": val_metrics}, sort_keys=False).strip())
                        val_angular = val_metrics.get("mean_angular_deg")
                        if val_angular is not None and (
                            best_val_angular_error is None or float(val_angular) < float(best_val_angular_error)
                        ):
                            best_val_angular_error = float(val_angular)
                            _save_checkpoint(
                                ckpt_dir / "best_val_angular_error.pt",
                                adapter_module,
                                config,
                                step,
                                {**latest_metrics, **_prefixed("val", val_metrics)},
                                optimizer,
                                best_val_angular_error,
                                scheduler,
                            )
                if is_main and (step % save_interval == 0 or step == max_steps):
                    _save_checkpoint(
                        ckpt_dir / "latest.pt",
                        adapter_module,
                        config,
                        step,
                        latest_metrics,
                        optimizer,
                        best_val_angular_error,
                        scheduler,
                    )
                    _save_checkpoint(
                        ckpt_dir / "adapter_latest.pt",
                        adapter_module,
                        config,
                        step,
                        latest_metrics,
                        optimizer,
                        best_val_angular_error,
                        scheduler,
                    )
                    if step % save_interval == 0:
                        _save_checkpoint(
                            ckpt_dir / f"step_{step:06d}.pt",
                            adapter_module,
                            config,
                            step,
                            latest_metrics,
                            optimizer,
                            best_val_angular_error,
                            scheduler,
                        )
                if step >= max_steps:
                    break
            epoch += 1
        if is_main:
            _save_checkpoint(
                ckpt_dir / "latest.pt", adapter_module, config, step, latest_metrics, optimizer, best_val_angular_error, scheduler
            )
            _save_checkpoint(
                ckpt_dir / "adapter_latest.pt",
                adapter_module,
                config,
                step,
                latest_metrics,
                optimizer,
                best_val_angular_error,
                scheduler,
            )
            if wandb_run is not None:
                wandb_run.finish()
        return {
            "steps": step,
            "last_metrics": latest_metrics,
            "checkpoint": str(ckpt_dir / "latest.pt"),
            "best_val_angular_error": best_val_angular_error,
            "elapsed_sec": time.time() - start,
            "distributed": distributed,
            "rank": rank,
            "world_size": world_size,
        }
    finally:
        _cleanup_distributed(distributed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training/adapter_initial.yaml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--max-steps", "--max_steps", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--log-interval", "--log_interval", type=int, default=None)
    parser.add_argument("--save-interval", "--save_interval", type=int, default=None)
    parser.add_argument("--val-interval", "--val_interval", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--wandb-mode", default=None, choices=["online", "offline", "disabled"])
    args = parser.parse_args()
    config = load_config(args.config)
    if args.manifest is not None:
        config.setdefault("dataset", {})["manifest"] = args.manifest
    if args.max_steps is not None:
        config.setdefault("train", {})["max_steps"] = int(args.max_steps)
    if args.output_dir is not None:
        config.setdefault("train", {})["output_dir"] = args.output_dir
    if args.log_interval is not None:
        config.setdefault("train", {})["log_interval"] = int(args.log_interval)
    if args.save_interval is not None:
        config.setdefault("train", {})["save_interval"] = int(args.save_interval)
    if args.val_interval is not None:
        config.setdefault("train", {})["val_interval"] = int(args.val_interval)
    if args.resume is not None:
        config.setdefault("train", {})["resume"] = args.resume
    if args.wandb_mode is not None:
        if args.wandb_mode == "disabled":
            config.setdefault("WeightsAndBiases", {})["enabled"] = False
        else:
            config.setdefault("WeightsAndBiases", {})["enabled"] = True
            config.setdefault("WeightsAndBiases", {})["mode"] = args.wandb_mode
    result = train_spherical_selfi_adapter(config)
    if int(os.environ.get("RANK", "0")) == 0:
        print(yaml.safe_dump(result, sort_keys=False).strip())


if __name__ == "__main__":
    main()
