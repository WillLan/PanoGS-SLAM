"""Shared spherical matches and training inputs."""

from __future__ import annotations

import hashlib
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml

from data.stage3_spherical_ba_refiner_dataset import (
    Stage3Omni360Dataset,
    SyntheticStage3Dataset,
)
from models.per_pixel_gaussian_observation import PerPixelGaussianObservation
from models.spherical_recurrent_gaussian_refiner import (
    EncodedTargetReference,
)
from models.spherical_selfi_stage3_ba import (
    BlockSparseSphericalBA,
    Stage3BAOutput,
    Stage3MatchCache,
    build_stage3_match_cache,
)
from training.train_spherical_selfi_gaussian_head import (
    _deep_merge,
)


def default_config() -> dict[str, Any]:
    return {
        "stage3": {"enabled": False},
        "image": {"height": 64, "width": 128, "head_height": 16, "head_width": 32},
        "panovggt": {
            "synthetic": True,
            "stage_hooks": ["stage1", "stage2", "stage3", "stage4"],
            "feature_keys": [None, None, None, None],
            "token_hw": [None, None, None, None],
            "token_start_idx": [None, None, None, None],
            "in_channels": [8, 16, 24, 32],
            "use_no_grad": True,
            "pose_convention": "c2w",
            "depth_convention": "euclidean_ray_depth",
        },
        "adapter_checkpoint": {"path": None, "sha256": None, "strict": True},
        "stage2_checkpoint": {"path": None, "sha256": None, "required": False},
        "synthetic_adapter": {"hidden_dim": 16},
        "head": {
            "feature_dim": 24,
            "channels": [8, 16, 24, 32],
            "mlp_hidden_dim": 16,
            "rgb_sh_degree": 2,
            "density_sh_degree": 1,
            "depth_residual_ratio": 0.25,
            "initial_opacity": 0.10,
            "min_depth": 1.0e-4,
            "min_scale": 1.0e-5,
            "max_scale_ratio": 0.25,
            "latitude_cos_min": 1.0e-3,
            "log_scale_clamp": 5.0,
            "render_prune_fraction": 0.30,
            "gradient_checkpointing": False,
        },
        "dataset": {
            "synthetic": True,
            "root": None,
            "pose_root": None,
            "scenes": ["DTW", "NYC"],
            "views_per_sample": 4,
            "stride_min": 2,
            "stride_max": 6,
            "validation_fraction": 0.1,
            "depth_format": "euclidean_range",
            "depth_scale": 1.0,
            "depth_invalid_value": 1000.0,
            "pose_coordinate_system": "ue_airsim",
            "pose_translation_scale": 0.01,
            "max_train_samples": 2,
            "max_val_samples": 1,
        },
        "matching": {
            "edge_topology": "all_directed",
            "num_queries": 2048,
            "min_depth": 0.05,
            "max_depth": 20.0,
            "temperature": 0.07,
            "query_chunk_size": 32,
            "fibonacci_oversample_factor": 8,
            "use_spherical_area_correction": True,
            "reliability_keep_fraction": 0.10,
            "distinctiveness_exclusion_deg": 0.0,
            "subpixel_refine_radius": 0,
        },
        "ba": {
            "outer_schedule": [True, False, False],
            "iterations": 3,
            "damping": 1.0e-4,
            "huber_delta_deg": 0.5,
            "pose_prior_weight": 1.0e-3,
            "depth_prior_weight": 1.0e-2,
            "max_pose_update_deg": 0.02,
            "max_translation_update": 0.001,
            "max_logdepth_update": 0.35,
            "factor_chunk_size": 2048,
            "min_factors": 256,
            "residual_worse_tolerance": 1.05,
            "min_affine_support": 64,
            "solver_mode": "standard_lm",
            "dense_depth_mode": "none",
            "gauge_mode": "initial_baseline",
            "lm_max_trials": 4,
            "lm_acceptance_eta": 1.0e-4,
            "lm_damping_min": 1.0e-8,
            "lm_damping_max": 1.0e8,
            "lm_diagonal_floor": 1.0e-6,
            "max_initial_residual_deg": None,
            "min_parallax_deg": 0.0,
            "pose_update_side": "right",
            "pose_dof_mode": "rotation_only",
            "min_initial_median_residual_deg": 0.0,
        },
        "refiner": {
            "adapter_dim": 24,
            "hidden_dim": 32,
            "use_resnet_error": False,
            "pretrained_resnet": False,
            "alpha_threshold": 0.05,
            "depth_abs_threshold": 0.10,
            "depth_rel_threshold": 0.05,
            "profile_synchronize_cuda": False,
        },
        "loss": {
            "stage_weights": [0.64, 0.80, 1.0],
            "dssim": 0.2,
            "geometry": 0.05,
            "depth_anchor": 1.0e-3,
            "update_regularization": 1.0e-4,
        },
        "renderer": {
            "backend": "synthetic",
            "extra_gsplat360_roots": [],
            "batched_targets": True,
            "include_self_source": True,
            "shared_source_opacity": True,
        },
        "train": {
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "ddp": False,
            "ddp_backend": "nccl",
            "num_workers": 0,
            "feature_device": "auto",
            "train_device": "auto",
            "lr": 2.0e-4,
            "weight_decay": 1.0e-4,
            "warmup_steps": 1,
            "max_steps": 2,
            "amp": False,
            "grad_clip": 1.0,
            "diagnostics_interval": 200,
            "log_interval": 1,
            "val_interval": 1,
            "max_val_batches": 1,
            "save_interval": 1,
            "output_dir": "outputs/stage3_spherical_ba_recurrent_refiner",
            "resume": None,
            "seed": 1234,
        },
        "WeightsAndBiases": {"enabled": False, "project": "PanoGS-SLAM", "mode": "online", "log_every": 50},
        "Visualization": {"enabled": False, "interval": 200, "save_dir": "visualizations"},
        "Training": {
            "pfgs360_packed": False,
            "pfgs360_render_mode": "RGB+ED",
            "pfgs360_near_plane": 0.01,
            "pfgs360_far_plane": 1.0e5,
            "pfgs360_rasterize_mode": "antialiased",
            "pfgs360_absgrad": True,
        },
    }


def load_config(path: str | Path | None) -> dict[str, Any]:
    config = default_config()
    if path is None:
        return config
    with Path(path).open("r", encoding="utf-8") as handle:
        return _deep_merge(config, yaml.safe_load(handle) or {})


def _resolve_device(value: str, *, local_rank: int = 0) -> torch.device:
    if str(value).lower() != "auto":
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device("cuda", min(int(local_rank), torch.cuda.device_count() - 1))
    return torch.device("cpu")


def _seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def build_dataset(config: dict[str, Any], *, split: str):
    cfg = config["dataset"]
    maximum = cfg.get("max_train_samples" if split == "train" else "max_val_samples")
    if bool(cfg.get("synthetic", False)):
        return SyntheticStage3Dataset(
            length=int(maximum or 2),
            views=int(cfg.get("views_per_sample", 4)),
            height=int(config["image"]["height"]),
            width=int(config["image"]["width"]),
        )
    return Stage3Omni360Dataset(
        cfg["root"],
        pose_root=cfg["pose_root"],
        scenes=cfg.get("scenes", ["DTW", "NYC"]),
        split=split,
        views_per_sample=int(cfg.get("views_per_sample", 4)),
        stride_min=int(cfg.get("stride_min", 2)),
        stride_max=int(cfg.get("stride_max", 6)),
        resize=(int(config["image"]["height"]), int(config["image"]["width"])),
        validation_fraction=float(cfg.get("validation_fraction", 0.1)),
        depth_format=str(cfg.get("depth_format", "euclidean_range")),
        depth_scale=float(cfg.get("depth_scale", 1.0)),
        depth_invalid_value=cfg.get("depth_invalid_value", 1000.0),
        pose_coordinate_system=str(cfg.get("pose_coordinate_system", "ue_airsim")),
        pose_translation_scale=float(cfg.get("pose_translation_scale", 0.01)),
        seed=int(config["train"].get("seed", 1234)),
        max_clips=maximum,
    )


def build_ba(config: dict[str, Any]) -> BlockSparseSphericalBA:
    kwargs = dict(config.get("ba", {}))
    kwargs.pop("outer_schedule", None)
    return BlockSparseSphericalBA(**kwargs)


def _apply_ba(
    observation: PerPixelGaussianObservation,
    ba: BlockSparseSphericalBA,
    cache: Stage3MatchCache,
) -> tuple[PerPixelGaussianObservation, Stage3BAOutput]:
    start = time.perf_counter()
    with torch.amp.autocast(device_type=observation.refined_depth.device.type, enabled=False):
        output = ba(observation.poses_c2w, observation.refined_depth, cache)
    elapsed = time.perf_counter() - start
    for diagnostic in output.diagnostics:
        diagnostic["solver_wall_sec"] = float(elapsed / max(1, len(output.diagnostics)))
    return observation.with_geometry(poses_c2w=output.poses_c2w, refined_depth=output.dense_depth), output


def _detach_reference(reference: EncodedTargetReference) -> EncodedTargetReference:
    return EncodedTargetReference(
        image=reference.image.detach(),
        features=None if reference.features is None else tuple(feature.detach() for feature in reference.features),
    )


def _sha256_file(path: str | Path | None) -> str | None:
    if path in (None, ""):
        return None
    source = Path(path)
    if not source.is_file():
        return None
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_match_cache(
    features: torch.Tensor,
    depth: torch.Tensor,
    config: dict[str, Any],
    *,
    step: int,
    static_valid_mask: torch.Tensor | None = None,
) -> Stage3MatchCache:
    cfg = config["matching"]
    generator = torch.Generator(device=features.device).manual_seed(int(config["train"].get("seed", 1234)) + int(step))
    return build_stage3_match_cache(
        features,
        depth,
        num_queries=int(cfg.get("num_queries", 2048)),
        min_depth=float(cfg.get("min_depth", 0.05)),
        max_depth=float(cfg.get("max_depth", 20.0)),
        temperature=float(cfg.get("temperature", 0.07)),
        query_chunk_size=int(cfg.get("query_chunk_size", 32)),
        fibonacci_oversample_factor=int(cfg.get("fibonacci_oversample_factor", 8)),
        use_spherical_area_correction=bool(cfg.get("use_spherical_area_correction", True)),
        forward_backward=bool(cfg.get("forward_backward", True)),
        fb_tolerance_deg=float(cfg.get("fb_tolerance_deg", 1.0)),
        min_factor_weight=float(cfg.get("min_factor_weight", 0.01)),
        reliability_keep_fraction=float(cfg.get("reliability_keep_fraction", 1.0)),
        distinctiveness_exclusion_deg=float(cfg.get("distinctiveness_exclusion_deg", 0.0)),
        subpixel_refine_radius=int(cfg.get("subpixel_refine_radius", 0)),
        edge_topology=str(cfg.get("edge_topology", "all_directed")),
        static_valid_mask=static_valid_mask,
        generator=generator,
    )
