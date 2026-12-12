"""Train the config-gated simplified Stage-3 voxel-anchor refiner."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import yaml

from backend.pano_gs.adapter import PFGS360Renderer
from data.stage3_spherical_ba_refiner_dataset import stage3_collate
from geometry.pose import relative_c2w
from losses.spherical_gaussian_render_loss import (
    resize_gt_depth_to,
    spherical_dssim,
    spherical_psnr,
    spherical_weighted_l1,
)
from losses.spherical_voxel_anchor_refinement_loss import (
    VoxelAnchorLossWeights,
    spherical_voxel_anchor_loss,
)
from models.per_pixel_gaussian_observation import SH_C0, PerPixelGaussianObservation
from models.spherical_recurrent_gaussian_refiner import EncodedTargetReference
from models.spherical_selfi_stage3_ba import BlockSparseSphericalBA, Stage3MatchCache
from models.spherical_anchor_refiner_v5 import RefinerFeedbackV5, VoxelAnchorStage3ModelV5
from models.spherical_voxel_anchor_refiner import (
    VoxelAnchorConfig,
    VoxelAnchorObservation,
    VoxelAnchorRefinerOutput,
    VoxelAnchorRenderGroup,
    VoxelAnchorStage3Model,
    render_voxel_anchor_group,
    voxelize_per_pixel_gaussians,
)
from models.spherical_selfi_gaussian_head import erp_bilinear_resize
from tools.visualize_stage3_refinement import save_stage3_snapshot_panel
from training.heldout_views import (
    HELDOUT_SELECTIONS,
    gt_depth_at,
    gt_scaled_poses,
    masked_render_terms,
    sky_at,
    split_window,
    subset_views,
    target_render_masks,
    window_depth_scale,
)
from training.voxel_anchor_augmentation import (
    ContextConfig,
    ContextLayers,
    ContextMap,
    PoseNoiseConfig,
    cap_anchors_per_batch,
    composite_with_context,
    concat_anchor_observations,
    context_to_current_sim3,
    layers_from_render,
    median_depth_ratio,
    median_valid_depth,
    perturb_window_poses,
    rendered_depth_gt_loss,
    sample_sim3_noise,
    transform_anchor_observation,
    with_render_poses,
)
from training.refinement_inputs import (
    _apply_ba,
    _build_match_cache,
    _detach_reference,
    _resolve_device,
    _seed,
    _sha256_file,
    build_ba,
    build_dataset,
    load_config as load_legacy_stage3_config,
)
from training.train_spherical_selfi_gaussian_head import (
    _deep_merge,
    _freeze,
    _init_wandb,
    _initialize_distributed,
    _scheduler,
    build_frozen_feature_stack,
    build_head,
    extract_frozen_inputs,
    head_context_kwargs,
    load_stage2_checkpoint,
)


def default_config() -> dict[str, Any]:
    config = load_legacy_stage3_config(None)
    return _deep_merge(
        config,
        {
            "stage3": {"enabled": True},
            "VoxelAnchorRefiner": {
                "enabled": True,
                "checkpoint": None,
                "iterations": 3,
                "hidden_dim": 32,
                "adapter_dim": 24,
                "depth_boundaries": [5.0, 20.0, 40.0],
                "voxel_sizes": [0.04, 0.08, 0.16, 0.32],
                "alpha_threshold": 0.05,
                "depth_abs_threshold": 0.10,
                "depth_rel_threshold": 0.05,
                "tangent_scale_floor_ratio": 1.0 / 3.0,
                "normal_scale_floor_ratio": 0.05,
                "use_resnet_error": False,
                "pretrained_resnet": False,
            },
            "dataset": {
                # omni360 = legacy Stage-3 clips; wid3r_pano = PAR/ue58/
                # Holo360D windows with GT depth/validity/poses/sky.
                "kind": "omni360",
                # wid3r_pano only: earlier windows of the same sequence for
                # train.context_mode=map_composite (0 = off).
                "context_windows": 0,
                "context_overlap": 1,
            },
            "loss": {
                "stage_weights": [0.64, 0.80, 1.0],
                "dssim": 0.0,
                "depth": 0.05,
                "alpha_hole": 0.05,
                "update_regularization": 1.0e-4,
                # Optional GT radial-depth supervision of the rendered depth
                # (wid3r_pano only; GT median-scaled to the prediction).
                "gt_depth": 0.0,
                "gt_depth_alpha_threshold": 0.5,
                # RGB L1/DSSIM pixels: all | non_sky | target_valid | gt_valid.
                # gt_valid (wid3r_pano + train.sky_mask=dataset) also removes
                # invalid-GT pixels (Holo360D rig/operator region, mesh holes,
                # depth edges) from voxelization, error pooling and the RGB /
                # feedback losses, like the Gaussian-head trainer's masked_rgb.
                "rgb_mask": "all",
            },
            "train": {
                "output_dir": "outputs/stage3_spherical_voxel_anchor_refiner",
                # stage3 = BA0 with adapter matches (legacy); none = refine
                # the head output at the backbone poses directly.
                "input_ba": "stage3",
                # none | dataset (wid3r_pano sky labels mask voxelization,
                # error pooling and the hole term like runtime sky masking).
                "sky_mask": "none",
                "pose_noise": {
                    "enabled": False,
                    "rotation_deg": 0.0,
                    "translation_ratio": 0.0,
                    "scale_log_sigma": 0.0,
                    "loss_poses": "input",
                    "apply_in_validation": False,
                },
                "context_mode": "none",
                "context": {
                    "rotation_noise_deg": 0.5,
                    "translation_noise_ratio": 0.01,
                    "scale_log_sigma": 0.02,
                    "max_anchors": 400000,
                    "refine_with_model": False,
                    "loss_target": "composite",
                    "context_view_loss_weight": 0.0,
                    "context_view_max_views": 2,
                    "min_scale_pixels": 256,
                },
            },
        },
    )


def load_config(path: str | Path | None) -> dict[str, Any]:
    config = default_config()
    if path is None:
        return config
    source = Path(path)
    raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    base = raw.pop("base_config", None)
    if base:
        base_path = Path(base)
        if not base_path.is_absolute():
            base_path = source.parent / base_path
        config = _deep_merge(config, load_legacy_stage3_config(base_path))
    return _deep_merge(config, raw)


class VoxelAnchorTrainableModel(VoxelAnchorStage3Model):
    def forward(
        self,
        observation: VoxelAnchorObservation,
        render_group: VoxelAnchorRenderGroup,
        reference: EncodedTargetReference,
        target_valid: torch.Tensor,
        *,
        iteration_index: int,
        hidden: torch.Tensor | None,
    ) -> VoxelAnchorRefinerOutput:
        return self.forward_step(
            observation,
            render_group,
            reference,
            target_valid,
            iteration_index=iteration_index,
            hidden=hidden,
        )


class VoxelAnchorTrainableModelV5(VoxelAnchorStage3ModelV5):
    """Config-gated v5 refiner (``VoxelAnchorRefiner.architecture: neighbour_attention``)."""

    def forward(
        self,
        observation: VoxelAnchorObservation,
        render_group: VoxelAnchorRenderGroup,
        reference: EncodedTargetReference,
        target_valid: torch.Tensor,
        *,
        iteration_index: int,
        hidden: torch.Tensor | None,
        gradient_feature: torch.Tensor | None = None,
        slots: torch.Tensor | None = None,
    ) -> VoxelAnchorRefinerOutput:
        return self.forward_step(
            observation,
            render_group,
            reference,
            target_valid,
            iteration_index=iteration_index,
            hidden=hidden,
            gradient_feature=gradient_feature,
            slots=slots,
        )


def build_trainable_model(anchor_config: VoxelAnchorConfig) -> nn.Module:
    if anchor_config.architecture == "neighbour_attention":
        return VoxelAnchorTrainableModelV5(anchor_config)
    return VoxelAnchorTrainableModel(anchor_config)


def refiner_stage_weights(config: dict[str, Any], iterations: int, *, legacy: bool) -> list[float]:
    """Loss weight of each iteration: the fixed three (original) or ``decay ** (K - 1 - k)``."""

    loss_cfg = dict(config.get("loss", {}) or {})
    if legacy:
        weights = [float(value) for value in loss_cfg.get("stage_weights", [0.64, 0.8, 1.0])]
        if len(weights) != 3:
            raise ValueError("loss.stage_weights must contain exactly three values")
        return weights
    decay = float(loss_cfg.get("stage_weight_decay", 0.8))
    return [decay ** (int(iterations) - 1 - index) for index in range(int(iterations))]


def refiner_stage_labels(iteration: int, iterations: int) -> list[int]:
    """Which of the three reported stages (1 = first, 2 = middle, 3 = final) an iteration stands for.

    Logs, snapshots and validation keep their three stage names for any number
    of iterations; with fewer than three iterations a stage repeats.
    """

    last = int(iterations) - 1
    middle = last // 2 if last >= 2 else last
    labels = []
    if iteration == 0:
        labels.append(1)
    if iteration == middle:
        labels.append(2)
    if iteration == last:
        labels.append(3)
    return labels


def sample_iterations(
    config: dict[str, Any], module: nn.Module, *, training: bool, generator: torch.Generator | None
) -> int:
    """Refiner iterations of one window: 3 (original); v5 = a ``train.iterations_range`` sample or the test value."""

    if not isinstance(module, VoxelAnchorStage3ModelV5):
        return 3
    bounds = dict(config.get("train", {}) or {}).get("iterations_range")
    if not training or not bounds:
        return int(module.config.iterations)
    low, high = int(bounds[0]), int(bounds[1])
    if not 1 <= low <= high <= int(module.v5.max_iterations):
        raise ValueError(
            "train.iterations_range must satisfy 1 <= low <= high <= VoxelAnchorRefiner.v5.max_iterations."
        )
    return int(torch.randint(low, high + 1, (1,), generator=generator).item())


class SyntheticVoxelAnchorRenderer:
    """Small differentiable renderer used only by synthetic unit/smoke tests."""

    def render_group(self, observation: VoxelAnchorObservation) -> VoxelAnchorRenderGroup:
        batch, views = observation.batch_size, observation.num_views
        height, width = observation.image_size
        rendered = observation.xyz.new_zeros(batch, views, 3, height, width)
        depth = observation.xyz.new_zeros(batch, views, 1, height, width)
        alpha = observation.xyz.new_zeros(batch, views, 1, height, width)
        visibility = torch.zeros(
            batch,
            views,
            observation.num_anchors,
            device=observation.xyz.device,
            dtype=torch.bool,
        )
        for batch_index in range(batch):
            indices = observation.indices_for_batch(batch_index)
            if int(indices.numel()) == 0:
                continue
            opacity = observation.opacity.index_select(0, indices)
            weight = opacity / opacity.sum().clamp_min(1.0e-6)
            dc = observation.sh_coefficients.index_select(0, indices)[:, 0]
            color = (0.5 + float(SH_C0) * (weight * dc).sum(dim=0)).clamp(0.0, 1.0)
            rendered[batch_index] = color.view(1, 3, 1, 1)
            alpha[batch_index] = opacity.mean().clamp(0.0, 1.0)
            xyz = observation.xyz.index_select(0, indices)
            for view_index in range(views):
                camera = observation.local_poses_c2w[batch_index, view_index, :3, 3].to(xyz)
                mean_depth = (weight[:, 0] * torch.linalg.norm(xyz - camera, dim=-1)).sum()
                depth[batch_index, view_index] = mean_depth
            visibility[batch_index, :, indices] = True
        return VoxelAnchorRenderGroup(
            rendered=rendered,
            depth=depth,
            alpha=alpha,
            anchor_visibility=visibility,
            profiles={"materialized_gaussians": float(observation.num_anchors) / max(1, batch)},
        )


def build_renderer(config: dict[str, Any]):
    renderer_cfg = dict(config.get("renderer", {}) or {})
    backend = str(renderer_cfg.get("backend", "gsplat360")).lower()
    if backend == "synthetic":
        if not bool(config.get("dataset", {}).get("synthetic", False)):
            raise ValueError("The synthetic renderer is forbidden for real voxel-anchor training")
        return SyntheticVoxelAnchorRenderer()
    if backend != "gsplat360":
        raise ValueError(f"Unsupported voxel-anchor renderer backend: {backend!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("Real voxel-anchor training requires CUDA gsplat360")
    return PFGS360Renderer(
        config=config,
        extra_gsplat360_roots=list(renderer_cfg.get("extra_gsplat360_roots", []) or []),
        allow_fallback=False,
    )


def render_group(renderer: Any, observation: VoxelAnchorObservation) -> VoxelAnchorRenderGroup:
    if isinstance(renderer, SyntheticVoxelAnchorRenderer):
        return renderer.render_group(observation)
    return render_voxel_anchor_group(renderer, observation)


def _unwrap(model: nn.Module) -> VoxelAnchorTrainableModel:
    module = model.module if isinstance(model, DistributedDataParallel) else model
    if not isinstance(module, (VoxelAnchorTrainableModel, VoxelAnchorTrainableModelV5)):
        raise TypeError("Expected VoxelAnchorTrainableModel")
    return module


def _loss_weights(config: dict[str, Any]) -> VoxelAnchorLossWeights:
    raw = dict(config.get("loss", {}) or {})
    return VoxelAnchorLossWeights(
        dssim=float(raw.get("dssim", 0.0)),
        depth=float(raw.get("depth", 0.05)),
        alpha_hole=float(raw.get("alpha_hole", 0.05)),
        update_regularization=float(raw.get("update_regularization", 1.0e-4)),
    )


DATASET_KINDS = ("omni360", "wid3r_pano")
RGB_MASK_MODES = ("all", "non_sky", "target_valid", "gt_valid")


def _dataset_kind(config: dict[str, Any]) -> str:
    kind = str(config.get("dataset", {}).get("kind", "omni360") or "omni360").lower()
    if kind not in DATASET_KINDS:
        raise ValueError(f"Unsupported voxel-anchor dataset.kind {kind!r}; expected one of {DATASET_KINDS}.")
    return kind


@dataclass(frozen=True)
class AugmentationSettings:
    """Parsed, validated config gates of the Wid3R-era training additions."""

    dataset_kind: str = "omni360"
    input_ba: bool = True
    sky_from_dataset: bool = False
    rgb_mask: str = "all"
    gt_depth_weight: float = 0.0
    gt_depth_alpha_threshold: float = 0.5
    pose_noise: PoseNoiseConfig = PoseNoiseConfig()
    context: ContextConfig = ContextConfig()
    context_overlap: int = 1
    # v3 recipe: held-out targets, GT poses in the backbone scale, per-iteration
    # improvement hinge.
    heldout_views: int = 0
    # random | interior (training windows only; validation uses random).
    heldout_selection: str = "random"
    pose_source: str = "predicted"
    heldout_weight: float = 1.0
    heldout_covisibility_rel_thresh: float = 0.05
    monotonic_weight: float = 0.0

    @property
    def legacy(self) -> bool:
        """True when every gate is at its default: the original code path runs."""

        return (
            self.dataset_kind == "omni360"
            and self.input_ba
            and not self.sky_from_dataset
            and self.rgb_mask == "all"
            and self.gt_depth_weight == 0.0
            and not self.pose_noise.enabled
            and not self.context.enabled
            and self.heldout_views == 0
            and self.pose_source == "predicted"
            and self.monotonic_weight == 0.0
        )


def augmentation_settings(config: dict[str, Any]) -> AugmentationSettings:
    train_cfg = dict(config.get("train", {}) or {})
    loss_cfg = dict(config.get("loss", {}) or {})
    dataset_cfg = dict(config.get("dataset", {}) or {})
    kind = _dataset_kind(config)
    input_ba = str(train_cfg.get("input_ba", "stage3")).lower()
    if input_ba not in {"stage3", "none"}:
        raise ValueError("train.input_ba must be 'stage3' or 'none'.")
    sky_mode = str(train_cfg.get("sky_mask", "none")).lower()
    if sky_mode not in {"none", "dataset"}:
        raise ValueError("train.sky_mask must be 'none' or 'dataset'.")
    rgb_mask = str(loss_cfg.get("rgb_mask", "all")).lower()
    if rgb_mask not in RGB_MASK_MODES:
        raise ValueError(f"loss.rgb_mask must be one of {RGB_MASK_MODES}.")
    gt_depth = float(loss_cfg.get("gt_depth", 0.0) or 0.0)
    if gt_depth < 0.0:
        raise ValueError("loss.gt_depth must be non-negative.")
    context = ContextConfig.from_train_config(train_cfg)
    context_windows = int(dataset_cfg.get("context_windows", 0) or 0)
    if kind != "wid3r_pano":
        if gt_depth > 0.0:
            raise ValueError("loss.gt_depth requires a GT-depth dataset (dataset.kind=wid3r_pano).")
        if sky_mode == "dataset":
            raise ValueError("train.sky_mask=dataset requires dataset.kind=wid3r_pano.")
        if context.enabled:
            raise ValueError("train.context_mode=map_composite requires dataset.kind=wid3r_pano.")
    if context.enabled and context_windows < 1:
        raise ValueError("train.context_mode=map_composite requires dataset.context_windows >= 1.")
    if not context.enabled and context_windows > 0:
        raise ValueError("dataset.context_windows > 0 is only used by train.context_mode=map_composite.")
    if rgb_mask == "non_sky" and sky_mode != "dataset":
        raise ValueError("loss.rgb_mask=non_sky requires train.sky_mask=dataset.")
    if rgb_mask == "gt_valid" and (kind != "wid3r_pano" or sky_mode != "dataset"):
        raise ValueError("loss.rgb_mask=gt_valid requires dataset.kind=wid3r_pano and train.sky_mask=dataset.")
    heldout_views = int(train_cfg.get("heldout_views", 0) or 0)
    pose_source = str(train_cfg.get("pose_source", "predicted")).lower()
    if pose_source not in {"predicted", "gt_scaled"}:
        raise ValueError("train.pose_source must be predicted|gt_scaled.")
    if (heldout_views > 0 or pose_source != "predicted") and kind != "wid3r_pano":
        raise ValueError("train.heldout_views / pose_source=gt_scaled need GT windows (dataset.kind=wid3r_pano).")
    if heldout_views > 0 and pose_source != "gt_scaled":
        raise ValueError("train.heldout_views > 0 needs train.pose_source=gt_scaled.")
    heldout_selection = str(train_cfg.get("heldout_selection", "random")).lower()
    if heldout_selection not in HELDOUT_SELECTIONS:
        raise ValueError(f"train.heldout_selection must be one of {HELDOUT_SELECTIONS}.")
    if (heldout_views > 0 or pose_source != "predicted") and input_ba == "stage3":
        raise ValueError("The v3 recipe (held-out views / GT poses) requires train.input_ba=none.")
    return AugmentationSettings(
        dataset_kind=kind,
        input_ba=input_ba == "stage3",
        sky_from_dataset=sky_mode == "dataset",
        rgb_mask=rgb_mask,
        gt_depth_weight=gt_depth,
        gt_depth_alpha_threshold=float(loss_cfg.get("gt_depth_alpha_threshold", 0.5)),
        pose_noise=PoseNoiseConfig.from_mapping(train_cfg.get("pose_noise")),
        context=context,
        context_overlap=int(dataset_cfg.get("context_overlap", 1)),
        heldout_views=heldout_views,
        heldout_selection=heldout_selection,
        pose_source=pose_source,
        heldout_weight=float(loss_cfg.get("heldout_weight", 1.0)),
        heldout_covisibility_rel_thresh=float(loss_cfg.get("heldout_covisibility_rel_thresh", 0.05)),
        monotonic_weight=float(loss_cfg.get("monotonic_weight", 0.0)),
    )


def build_refiner_dataset(config: dict[str, Any], *, split: str):
    """Legacy Stage-3 dataset, or Wid3R GT windows for ``dataset.kind=wid3r_pano``."""

    if _dataset_kind(config) == "wid3r_pano":
        from data.wid3r_pano_window_dataset import build_wid3r_window_dataset

        return build_wid3r_window_dataset(
            config["dataset"],
            split=split,
            image_size=(int(config["image"]["height"]), int(config["image"]["width"])),
            seed=int(config["train"].get("seed", 1234)),
        )
    return build_dataset(config, split=split)


def refiner_collate(config: dict[str, Any]):
    if _dataset_kind(config) == "wid3r_pano":
        from data.wid3r_pano_window_dataset import wid3r_window_collate

        return wid3r_window_collate
    return stage3_collate


@dataclass
class WindowExtras:
    """Per-window inputs of the config-gated additions (``None`` = legacy)."""

    input_ba: bool = True
    sky_mask: torch.Tensor | None = None
    rgb_mask: str = "all"
    pose_noise: PoseNoiseConfig | None = None
    generator: torch.Generator | None = None
    # Stream of the v5 iteration count.  Under DDP it is the same on every rank:
    # each iteration is one backward pass, and all ranks must run the same number.
    iteration_generator: torch.Generator | None = None
    gt_depth: torch.Tensor | None = None
    gt_valid: torch.Tensor | None = None
    gt_scale: torch.Tensor | None = None
    gt_depth_weight: float = 0.0
    gt_depth_alpha_threshold: float = 0.5
    context: ContextMap | None = None
    context_config: ContextConfig | None = None
    heldout: "HeldoutTargets | None" = None
    monotonic_weight: float = 0.0


@dataclass
class HeldoutTargets:
    """Held-out target views of the current window (v3 recipe)."""

    images: torch.Tensor  # BxTx3xHxW at the head size
    poses: torch.Tensor  # BxTx4x4 in the window frame (input view 0 = identity)
    masks: torch.Tensor  # BxTxHxW bool: valid GT, not sky, covisible with an input
    weight: float = 1.0


def frozen_window_stage2(
    images_full: torch.Tensor,
    frame_ids: torch.Tensor,
    *,
    wrapper: nn.Module,
    adapter: nn.Module,
    head: nn.Module,
    pose_source: str,
    feature_device: torch.device,
    train_device: torch.device,
    head_size: tuple[int, int],
    feature_amp: bool,
    gt: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    sky: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, PerPixelGaussianObservation, torch.Tensor | None]:
    """Frozen backbone + adapter + head on one window.

    ``pose_source=gt_scaled`` replaces the predicted poses by the GT poses
    ``gt=(depth, valid, c2w)`` (head size) in the backbone depth scale and
    returns that scale (GT units per backbone unit) as the last element.  A
    ``context_dim > 0`` head receives the adapter hidden map, a
    ``feature_source=backbone_dpt`` head the four backbone stage maps.
    """

    context_kwargs = head_context_kwargs(head)
    outputs = extract_frozen_inputs(
        wrapper,
        adapter,
        images_full,
        feature_device=feature_device,
        train_device=train_device,
        head_size=head_size,
        feature_amp=feature_amp,
        **context_kwargs,
    )
    features, images, depth, poses = outputs[:4]
    hidden = outputs[4] if context_kwargs else None
    scale = None
    if pose_source == "gt_scaled":
        if gt is None:
            raise ValueError("pose_source=gt_scaled needs GT depth, validity and poses.")
        gt_depth, gt_valid, gt_poses = gt
        usable = gt_valid if sky is None else gt_valid & ~sky
        scale = window_depth_scale(depth[:, :, 0], gt_depth, usable)
        poses = gt_scaled_poses(gt_poses.to(train_device), scale)
    stage2 = head(
        features,
        images,
        depth,
        poses,
        frame_ids=frame_ids.to(train_device),
        **({} if hidden is None else {"context_features": hidden}),
    )
    return features, images, depth, poses, stage2, scale


def build_heldout_targets(
    batch: dict[str, Any],
    inputs: list[int],
    targets: list[int],
    scale: torch.Tensor,
    settings: "AugmentationSettings",
    *,
    head_size: tuple[int, int],
    device: torch.device,
) -> HeldoutTargets:
    gt_depth, gt_valid = gt_depth_at(batch, head_size, device)
    sky = sky_at(batch, head_size, device) if settings.sky_from_dataset else None
    gt_poses = batch["poses_c2w"].to(device)
    poses = gt_scaled_poses(gt_poses, scale)[:, targets]
    masks = torch.cat(
        [
            target_render_masks(
                gt_depth[b : b + 1],
                gt_valid[b : b + 1],
                gt_poses[b : b + 1],
                targets,
                inputs,
                sky=None if sky is None else sky[b : b + 1],
                occlusion_rel_thresh=settings.heldout_covisibility_rel_thresh,
            )
            for b in range(int(gt_depth.shape[0]))
        ],
        dim=0,
    )
    full = batch["images"][:, targets].to(device).float()
    images = erp_bilinear_resize(full.reshape(-1, 3, *full.shape[-2:]), head_size).reshape(
        full.shape[0], len(targets), 3, *head_size
    )
    return HeldoutTargets(images=images, poses=poses, masks=masks, weight=settings.heldout_weight)


def prepare_v3_window(
    batch: dict[str, Any],
    settings: "AugmentationSettings",
    *,
    generator: torch.Generator | None,
    wrapper: nn.Module,
    adapter: nn.Module,
    head: nn.Module,
    feature_device: torch.device,
    train_device: torch.device,
    head_size: tuple[int, int],
    feature_amp: bool,
    heldout_selection: str = "random",
):
    """Split the window, run the frozen stack and build the held-out targets."""

    inputs, targets = split_window(
        int(batch["images"].shape[1]), settings.heldout_views, generator, selection=heldout_selection
    )
    window = subset_views(batch, inputs) if targets else batch
    gt = None
    sky = None
    if settings.pose_source == "gt_scaled":
        gt_depth, gt_valid = gt_depth_at(window, head_size, train_device)
        gt = (gt_depth, gt_valid, window["poses_c2w"])
        sky = sky_at(window, head_size, train_device) if settings.sky_from_dataset else None
    features, images, depth, poses, stage2, scale = frozen_window_stage2(
        window["images"],
        window["frame_ids"],
        wrapper=wrapper,
        adapter=adapter,
        head=head,
        pose_source=settings.pose_source,
        feature_device=feature_device,
        train_device=train_device,
        head_size=head_size,
        feature_amp=feature_amp,
        gt=gt,
        sky=sky,
    )
    heldout = None
    if targets:
        assert scale is not None
        heldout = build_heldout_targets(batch, inputs, targets, scale, settings, head_size=head_size, device=train_device)
    return window, features, images, depth, poses, stage2, heldout


def _resize_gt_window(
    depths: torch.Tensor,
    valid: torch.Tensor,
    size: tuple[int, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``BxSxHxW`` GT depth/validity -> ``BxSx1xhxw`` at the head resolution."""

    pairs = [resize_gt_depth_to(depths[index], valid[index], size) for index in range(int(depths.shape[0]))]
    depth = torch.stack([pair[0] for pair in pairs]).unsqueeze(2).to(device)
    mask = torch.stack([pair[1] for pair in pairs]).unsqueeze(2).to(device)
    return depth, mask


def _resize_mask(mask: torch.Tensor, size: tuple[int, int], device: torch.device) -> torch.Tensor:
    """Nearest resize of a ``BxSxHxW`` bool mask to ``BxSx1xhxw``."""

    batch, views = int(mask.shape[0]), int(mask.shape[1])
    value = mask.float().reshape(batch * views, 1, *mask.shape[-2:])
    if tuple(value.shape[-2:]) != tuple(size):
        value = torch.nn.functional.interpolate(value, size=tuple(int(v) for v in size), mode="nearest")
    return (value > 0.5).reshape(batch, views, 1, *value.shape[-2:]).to(device)


@torch.no_grad()
def refine_anchors_inference(
    module: VoxelAnchorTrainableModel,
    renderer: Any,
    anchors: VoxelAnchorObservation,
    images: torch.Tensor,
    target_valid: torch.Tensor,
) -> VoxelAnchorObservation:
    """The runtime refiner loop (no training graph) on a context window.

    Three iterations for the original refiner, ``VoxelAnchorRefiner.iterations``
    for the v5 refiner, whose gradient feedback is taken against ``images``
    inside ``target_valid``.
    """

    was_training = module.training
    module.eval()
    try:
        reference = module.encode_references(images)
        hidden = None
        current = anchors
        feedback_state = RefinerFeedbackV5(module, current)

        def feedback_loss(group: VoxelAnchorRenderGroup) -> torch.Tensor:
            return torch.stack(
                [
                    spherical_weighted_l1(group.rendered[b, v], images[b, v], valid_mask=target_valid[b, v])
                    for b in range(int(images.shape[0]))
                    for v in range(int(images.shape[1]))
                ]
            ).mean()

        for iteration in range(sample_iterations({}, module, training=False, generator=None)):
            feedback, extra = feedback_state.step(
                current, lambda observation: render_group(renderer, observation), feedback_loss
            )
            output = module.forward_step(
                current,
                feedback,
                reference,
                target_valid,
                iteration_index=iteration,
                hidden=hidden,
                **extra,
            )
            current, hidden = output.observation.detach_parameters(), output.hidden.detach()
        return current
    finally:
        module.train(was_training)


@torch.no_grad()
def build_context_map(
    batch: dict[str, Any],
    *,
    module: VoxelAnchorTrainableModel,
    renderer: Any,
    wrapper: nn.Module,
    adapter: nn.Module,
    head: nn.Module,
    settings: AugmentationSettings,
    current_scale: torch.Tensor,
    current_depth_scale: torch.Tensor,
    feature_device: torch.device,
    train_device: torch.device,
    head_size: tuple[int, int],
    feature_amp: bool,
    generator: torch.Generator | None,
) -> ContextMap:
    """Anchors of the earlier windows, placed into the current window frame.

    Each context window runs through the same frozen backbone + adapter +
    head + voxelizer (optionally the current refiner, no grad).  Its anchors
    are mapped by the GT relative pose and the two windows' GT/prediction
    depth scales (:func:`context_to_current_sim3`) followed by a small Sim(3)
    noise around the current origin that mimics chunk-alignment error.
    """

    cfg = settings.context
    context_images = batch["context_images"]
    windows = int(context_images.shape[1])
    anchor_sets: list[VoxelAnchorObservation] = []
    scales: list[torch.Tensor] = []
    last_images = last_sky = None
    for window in range(windows):
        sky = None
        if settings.sky_from_dataset:
            sky = _resize_mask(batch["context_sky"][:, window], head_size, train_device)
        gt = None
        if settings.pose_source == "gt_scaled":
            context_gt_depth, context_gt_valid = _resize_gt_window(
                batch["context_depths"][:, window], batch["context_valid"][:, window], head_size, train_device
            )
            gt = (context_gt_depth[:, :, 0], context_gt_valid[:, :, 0], batch["context_poses_c2w"][:, window])
        features, images, depth, poses, stage2, _ = frozen_window_stage2(
            context_images[:, window],
            batch["context_frame_ids"][:, window],
            wrapper=wrapper,
            adapter=adapter,
            head=head,
            pose_source=settings.pose_source,
            feature_device=feature_device,
            train_device=train_device,
            head_size=head_size,
            feature_amp=feature_amp,
            gt=gt,
            sky=None if sky is None else sky[:, :, 0],
        )
        valid = stage2.valid_mask.bool()
        if sky is not None:
            valid = valid & ~sky
        gt_depth, gt_valid = _resize_gt_window(
            batch["context_depths"][:, window], batch["context_valid"][:, window], head_size, train_device
        )
        if settings.rgb_mask == "gt_valid":
            valid = valid & gt_valid
        anchors = voxelize_per_pixel_gaussians(stage2, features, images, module.config, valid_mask=valid)
        if cfg.refine_with_model:
            anchors = refine_anchors_inference(module, renderer, anchors, images, valid)
        scale = median_depth_ratio(
            gt_depth, stage2.refined_depth, gt_valid & valid, min_pixels=cfg.min_scale_pixels
        )
        base = context_to_current_sim3(
            batch["context_poses_c2w"][:, window, 0].to(train_device), scale, current_scale
        )
        noise = sample_sim3_noise(
            int(base.shape[0]),
            rotation_deg=cfg.rotation_noise_deg,
            translation_std=current_depth_scale * float(cfg.translation_noise_ratio),
            scale_log_sigma=cfg.scale_log_sigma,
            generator=generator,
            device=base.device,
            dtype=base.dtype,
        )
        anchor_sets.append(transform_anchor_observation(anchors, noise @ base))
        scales.append(scale)
        if window == windows - 1:
            last_images, last_sky = images, sky
            if settings.rgb_mask == "gt_valid":
                # Context view loss pixels: valid GT and not sky.
                last_sky = ~valid
        del features, images, depth, poses, stage2, anchors
    merged = cap_anchors_per_batch(concat_anchor_observations(anchor_sets), cfg.max_anchors)
    view_poses = view_images = view_valid = None
    if cfg.context_view_loss_weight > 0.0 and last_images is not None:
        views = int(last_images.shape[1])
        candidates = list(range(0, views - int(settings.context_overlap)))
        chosen = candidates[-max(1, int(cfg.context_view_max_views)):] if candidates else []
        if chosen:
            index = torch.as_tensor(chosen, device=train_device, dtype=torch.long)
            view_poses = anchor_sets[-1].local_poses_c2w.index_select(1, index)
            view_images = last_images.index_select(1, index)
            if last_sky is None:
                view_valid = torch.ones_like(view_images[:, :, :1], dtype=torch.bool)
            else:
                view_valid = ~last_sky.index_select(1, index)
    ratio = torch.stack(scales, dim=1) / current_scale.to(scales[0]).view(-1, 1).clamp_min(1.0e-8)
    return ContextMap(
        anchors=merged,
        view_poses=view_poses,
        view_images=view_images,
        view_valid=view_valid,
        metrics={
            "context/anchors": float(merged.num_anchors),
            "context/scale_ratio_mean": float(ratio.mean().cpu()),
        },
    )


def build_window_extras(
    batch: dict[str, Any],
    stage2: PerPixelGaussianObservation,
    settings: AugmentationSettings,
    *,
    training: bool,
    head_size: tuple[int, int],
    train_device: torch.device,
    generator: torch.Generator | None,
    context_builder: Any = None,
    iteration_generator: torch.Generator | None = None,
) -> WindowExtras:
    """Collect sky / GT depth / pose-noise / context inputs for one window."""

    extras = WindowExtras(
        input_ba=settings.input_ba,
        rgb_mask=settings.rgb_mask,
        gt_depth_weight=settings.gt_depth_weight,
        gt_depth_alpha_threshold=settings.gt_depth_alpha_threshold,
        generator=generator,
        iteration_generator=iteration_generator,
        monotonic_weight=settings.monotonic_weight,
    )
    if settings.pose_noise.active and (training or settings.pose_noise.apply_in_validation):
        extras.pose_noise = settings.pose_noise
    if settings.sky_from_dataset:
        extras.sky_mask = _resize_mask(batch["sky"], head_size, train_device)
    if settings.dataset_kind == "wid3r_pano" and (
        settings.gt_depth_weight > 0.0 or settings.context.enabled or settings.rgb_mask == "gt_valid"
    ):
        gt_depth, gt_valid = _resize_gt_window(batch["depths"], batch["valid"], head_size, train_device)
        valid = stage2.valid_mask.bool() & gt_valid
        if extras.sky_mask is not None:
            valid = valid & ~extras.sky_mask
        extras.gt_depth = gt_depth
        extras.gt_valid = gt_valid
        extras.gt_scale = median_depth_ratio(
            gt_depth, stage2.refined_depth, valid, min_pixels=settings.context.min_scale_pixels
        )
    if settings.context.enabled:
        if context_builder is None:
            raise ValueError("train.context_mode=map_composite needs a context builder.")
        target_valid = stage2.valid_mask.bool()
        if extras.sky_mask is not None:
            target_valid = target_valid & ~extras.sky_mask
        if settings.rgb_mask == "gt_valid" and extras.gt_valid is not None:
            target_valid = target_valid & extras.gt_valid.bool()
        extras.context = context_builder(
            batch,
            current_scale=extras.gt_scale,
            current_depth_scale=median_valid_depth(stage2.refined_depth, target_valid),
            generator=generator,
        )
        extras.context_config = settings.context
    return extras


@dataclass
class VoxelAnchorWindowResult:
    final: VoxelAnchorObservation
    ba0_observation: PerPixelGaussianObservation
    snapshots: dict[str, VoxelAnchorObservation]
    rendered_snapshots: dict[str, torch.Tensor]
    metrics: dict[str, float]


@dataclass(frozen=True)
class ValidationVisualization:
    """Detached CPU tensors retained from one validation window for logging."""

    target: torch.Tensor
    rendered_snapshots: dict[str, torch.Tensor]


def _empty_cuda_cache(device: torch.device) -> None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    if device.index is None:
        torch.cuda.empty_cache()
        return
    with torch.cuda.device(device.index):
        torch.cuda.empty_cache()


def _detach_validation_visualization(
    result: VoxelAnchorWindowResult,
    images: torch.Tensor,
) -> ValidationVisualization:
    return ValidationVisualization(
        target=images.detach().float().cpu(),
        rendered_snapshots={
            name: rendered.detach().float().cpu()
            for name, rendered in result.rendered_snapshots.items()
        },
    )


def run_voxel_anchor_window(
    model: nn.Module,
    ba: BlockSparseSphericalBA,
    renderer: Any,
    stage2: PerPixelGaussianObservation,
    adapter_features: torch.Tensor,
    images: torch.Tensor,
    cache: Stage3MatchCache | None,
    config: dict[str, Any],
    *,
    backward: bool,
    accumulation_scale: float = 1.0,
    extras: WindowExtras | None = None,
) -> VoxelAnchorWindowResult:
    if extras is None and isinstance(_unwrap(model), VoxelAnchorStage3ModelV5):
        raise ValueError(
            "The v5 refiner (architecture=neighbour_attention) is trained with the config-gated "
            "window options (v3 recipe); the original window path only supports gru_mlp."
        )
    if extras is not None:
        return _run_voxel_anchor_window_extended(
            model,
            ba,
            renderer,
            stage2,
            adapter_features,
            images,
            cache,
            config,
            extras,
            backward=backward,
            accumulation_scale=accumulation_scale,
        )
    module = _unwrap(model)
    assert cache is not None
    ba0, ba_output = _apply_ba(stage2, ba, cache)
    target_valid = ba0.valid_mask.bool()
    current = voxelize_per_pixel_gaussians(
        ba0,
        adapter_features,
        images,
        module.config,
        valid_mask=target_valid,
    )
    reference = _detach_reference(module.encode_references(images))
    stage_weights = [float(value) for value in config["loss"].get("stage_weights", [0.64, 0.8, 1.0])]
    if len(stage_weights) != 3:
        raise ValueError("loss.stage_weights must contain exactly three values")
    weights = _loss_weights(config)
    hidden = None
    snapshots = {"voxelized": current.detach_parameters()}
    initial_render = render_group(renderer, current)
    rendered_snapshots: dict[str, torch.Tensor] = {
        "voxelized": initial_render.rendered.detach()
    }
    metrics: dict[str, float] = {
        "ba0/accepted_ratio": float(ba_output.accepted.float().mean().detach().cpu()),
        "anchors/initial": float(current.num_anchors),
        "anchors/members": float(current.member_count.sum().detach().cpu()),
    }
    for iteration in range(3):
        feedback = initial_render if iteration == 0 else render_group(renderer, current)
        output = model(
            current,
            feedback,
            reference,
            target_valid,
            iteration_index=iteration,
            hidden=hidden,
        )
        current, hidden = output.observation, output.hidden
        rendered = render_group(renderer, current)
        loss, parts = spherical_voxel_anchor_loss(
            rendered.rendered,
            images,
            rendered.depth,
            rendered.alpha,
            ba0.refined_depth,
            target_valid,
            output.normalized_update_energy,
            weights=weights,
        )
        if backward:
            scaled = loss * stage_weights[iteration] * float(accumulation_scale)
            if scaled.requires_grad:
                scaled.backward()
        name = f"refine{iteration + 1}"
        snapshots[name] = current.detach_parameters()
        rendered_snapshots[name] = rendered.rendered.detach()
        for key, value in parts.items():
            metrics[f"stage{iteration + 1}/{key}"] = float(value.detach().float().cpu())
        metrics[f"stage{iteration + 1}/coverage_hole"] = float(
            ((1.0 - rendered.alpha).clamp_min(0.0) * target_valid).sum().detach().cpu()
            / target_valid.sum().clamp_min(1).detach().cpu()
        )
        if iteration < 2:
            current = current.detach_parameters()
            hidden = hidden.detach()
    metrics["anchors/final"] = float(current.num_anchors)
    return VoxelAnchorWindowResult(current, ba0, snapshots, rendered_snapshots, metrics)


EXTENDED_SNAPSHOT_ORDER = (
    "voxelized",
    "refine1",
    "refine2",
    "refine3",
    "context",
    "composite_voxelized",
    "composite_refine3",
)


def _local_poses(poses_c2w: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """View-0-relative poses, exactly as the voxelizer builds them."""

    poses = poses_c2w.to(like)
    local = relative_c2w(poses, poses[:, :1]).to(like)
    local[:, 0] = torch.eye(4, device=poses.device, dtype=poses.dtype)
    return local


def _render_context(renderer: Any, context: ContextMap, poses: torch.Tensor) -> ContextLayers:
    with torch.no_grad():
        return layers_from_render(render_group(renderer, with_render_poses(context.anchors, poses)))


def _run_voxel_anchor_window_extended(
    model: nn.Module,
    ba: BlockSparseSphericalBA,
    renderer: Any,
    stage2: PerPixelGaussianObservation,
    adapter_features: torch.Tensor,
    images: torch.Tensor,
    cache: Stage3MatchCache | None,
    config: dict[str, Any],
    extras: WindowExtras,
    *,
    backward: bool,
    accumulation_scale: float,
) -> VoxelAnchorWindowResult:
    """Config-gated variant: optional BA0 skip, sky mask, pose noise, GT depth, map context."""

    module = _unwrap(model)
    metrics: dict[str, float] = {}
    if extras.input_ba:
        if cache is None:
            raise ValueError("train.input_ba=stage3 needs a Stage-3 match cache")
        ba0, ba_output = _apply_ba(stage2, ba, cache)
        metrics["ba0/accepted_ratio"] = float(ba_output.accepted.float().mean().detach().cpu())
    else:
        ba0 = stage2
    target_valid = ba0.valid_mask.bool()
    if extras.sky_mask is not None:
        target_valid = target_valid & ~extras.sky_mask.to(target_valid.device).bool()
    if extras.rgb_mask == "gt_valid":
        if extras.gt_valid is None:
            raise ValueError("loss.rgb_mask=gt_valid needs the window's GT validity.")
        target_valid = target_valid & extras.gt_valid.to(target_valid.device).bool()
    rgb_valid = None
    if extras.rgb_mask == "gt_valid":
        rgb_valid = target_valid
    elif extras.rgb_mask == "non_sky":
        rgb_valid = (
            torch.ones_like(target_valid) if extras.sky_mask is None else ~extras.sky_mask.to(target_valid.device).bool()
        )
    elif extras.rgb_mask == "target_valid":
        rgb_valid = target_valid

    input_observation = ba0
    loss_poses: torch.Tensor | None = None
    if extras.pose_noise is not None and extras.pose_noise.active:
        depth_scale = median_valid_depth(ba0.refined_depth, target_valid)
        noisy = perturb_window_poses(
            ba0.poses_c2w,
            extras.pose_noise,
            depth_scale=depth_scale,
            generator=extras.generator,
        )
        input_observation = ba0.with_geometry(poses_c2w=noisy)
        if extras.pose_noise.loss_poses == "clean":
            loss_poses = _local_poses(ba0.poses_c2w, ba0.refined_depth)
        with torch.no_grad():
            clean_local = _local_poses(ba0.poses_c2w, ba0.refined_depth)
            noisy_local = _local_poses(noisy, ba0.refined_depth)
            metrics["pose_noise/translation_mean"] = float(
                (noisy_local[:, 1:, :3, 3] - clean_local[:, 1:, :3, 3]).norm(dim=-1).mean().cpu()
            ) if int(noisy.shape[1]) > 1 else 0.0

    current = voxelize_per_pixel_gaussians(
        input_observation,
        adapter_features,
        images,
        module.config,
        valid_mask=target_valid,
    )

    def loss_view(observation: VoxelAnchorObservation) -> VoxelAnchorObservation:
        return observation if loss_poses is None else with_render_poses(observation, loss_poses)

    context = extras.context
    context_config = extras.context_config or ContextConfig()
    context_feedback = context_loss = context_views = None
    if context is not None:
        context_feedback = _render_context(renderer, context, current.local_poses_c2w)
        context_loss = context_feedback if loss_poses is None else _render_context(renderer, context, loss_poses)
        if context.view_poses is not None and context_config.context_view_loss_weight > 0.0:
            context_views = _render_context(renderer, context, context.view_poses)
        metrics.update(context.metrics)
    composite_loss = context_loss is not None and context_config.loss_target == "composite"

    reference = _detach_reference(module.encode_references(images))
    is_v5 = isinstance(module, VoxelAnchorStage3ModelV5)
    iterations = sample_iterations(
        config,
        module,
        training=bool(backward),
        generator=extras.iteration_generator if extras.iteration_generator is not None else extras.generator,
    )
    stage_weights = refiner_stage_weights(config, iterations, legacy=not is_v5)
    low_visibility_weight = float(config["loss"].get("low_visibility_weight", 0.0)) if is_v5 else 0.0
    weights = _loss_weights(config)
    hidden = None
    feedback_state = RefinerFeedbackV5(module, current)

    def feedback_loss(group: VoxelAnchorRenderGroup) -> torch.Tensor:
        # What the gradient feedback descends: the input-view L1 of what the
        # error encoder sees (window composited with the map when there is one).
        rgb = group.rendered if context_feedback is None else composite_with_context(group, context_feedback)
        return torch.stack(
            [
                spherical_weighted_l1(
                    rgb[b, v], images[b, v], valid_mask=None if rgb_valid is None else rgb_valid[b, v]
                )
                for b in range(int(images.shape[0]))
                for v in range(int(images.shape[1]))
            ]
        ).mean()

    snapshots = {"voxelized": current.detach_parameters()}
    initial_render = render_group(renderer, current)
    initial_loss_render = initial_render if loss_poses is None else render_group(renderer, loss_view(current))
    rendered_snapshots: dict[str, torch.Tensor] = {"voxelized": initial_loss_render.rendered.detach()}
    if context_loss is not None:
        rendered_snapshots["context"] = context_loss.rgb
        rendered_snapshots["composite_voxelized"] = composite_with_context(
            initial_loss_render, context_loss
        ).detach()
    metrics.update(
        {
            "anchors/initial": float(current.num_anchors),
            "anchors/members": float(current.member_count.sum().detach().cpu()),
        }
    )
    heldout = extras.heldout
    heldout_context = None
    if heldout is not None and context is not None:
        heldout_context = _render_context(renderer, context, heldout.poses)

    def heldout_terms(observation: VoxelAnchorObservation) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        assert heldout is not None
        group = render_group(renderer, with_render_poses(observation, heldout.poses))
        rgb = group.rendered if heldout_context is None else composite_with_context(group, heldout_context)
        terms = [
            masked_render_terms(
                rgb[b, t].float(),
                heldout.images[b, t],
                heldout.masks[b, t],
                dssim_weight=float(weights.dssim),
            )
            for b in range(int(rgb.shape[0]))
            for t in range(int(rgb.shape[1]))
        ]
        stats = {key: torch.stack([term[key] for term in terms]).mean() for key in ("l1", "psnr", "mask_coverage")}
        return torch.stack([term["loss"] for term in terms]).mean(), stats

    previous_photometric: torch.Tensor | None = None
    if heldout is not None or extras.monotonic_weight > 0.0:
        with torch.no_grad():
            initial_rgb = (
                composite_with_context(initial_loss_render, context_loss) if composite_loss else initial_loss_render.rendered
            )
            _, initial_parts = spherical_voxel_anchor_loss(
                initial_rgb,
                images,
                initial_loss_render.depth,
                initial_loss_render.alpha,
                ba0.refined_depth,
                target_valid,
                initial_loss_render.depth.sum() * 0.0,
                weights=weights,
                rgb_valid=rgb_valid,
            )
            previous_photometric = initial_parts["rgb_l1"].float()
            if heldout is not None:
                initial_heldout_loss, initial_heldout = heldout_terms(current)
                previous_photometric = previous_photometric + initial_heldout_loss.float()
                metrics["heldout/initial_psnr"] = float(initial_heldout["psnr"].cpu())
                metrics["heldout/mask_coverage"] = float(initial_heldout["mask_coverage"].cpu())
    metrics["iterations"] = float(iterations)
    for iteration in range(iterations):
        feedback, feedback_inputs = feedback_state.step(
            current,
            lambda observation: render_group(renderer, observation),
            feedback_loss,
            cached=initial_render if iteration == 0 else None,
        )
        if context_feedback is not None:
            # Runtime rule: the error encoder sees window ∪ map RGB, while the
            # per-anchor pooling keeps the window depth/alpha.
            feedback = replace(feedback, rendered=composite_with_context(feedback, context_feedback))
        output = model(
            current,
            feedback,
            reference,
            target_valid,
            iteration_index=iteration,
            hidden=hidden,
            **feedback_inputs,
        )
        current, hidden = output.observation, output.hidden
        rendered = render_group(renderer, loss_view(current))
        loss_rgb = composite_with_context(rendered, context_loss) if composite_loss else rendered.rendered
        loss, parts = spherical_voxel_anchor_loss(
            loss_rgb,
            images,
            rendered.depth,
            rendered.alpha,
            ba0.refined_depth,
            target_valid,
            output.normalized_update_energy,
            weights=weights,
            rgb_valid=rgb_valid,
        )
        if output.aux is not None:
            parts["low_visibility_energy"] = output.aux["low_visibility_energy"]
            parts["active_ratio"] = output.aux["active_ratio"]
            if low_visibility_weight > 0.0:
                loss = loss + low_visibility_weight * output.aux["low_visibility_energy"]
        if extras.gt_depth is not None and extras.gt_valid is not None and extras.gt_scale is not None:
            gt_loss, gt_absrel = rendered_depth_gt_loss(
                rendered.depth,
                rendered.alpha,
                extras.gt_depth,
                extras.gt_valid & target_valid,
                extras.gt_scale,
                alpha_threshold=extras.gt_depth_alpha_threshold,
            )
            if extras.gt_depth_weight > 0.0:
                loss = loss + float(extras.gt_depth_weight) * gt_loss
            parts["gt_depth"] = gt_loss
            parts["gt_depth_absrel"] = gt_absrel
        if context_views is not None and context is not None and context.view_images is not None:
            view_render = render_group(renderer, with_render_poses(current, context.view_poses))
            view_rgb = composite_with_context(view_render, context_views)
            terms = []
            for batch_index in range(int(view_rgb.shape[0])):
                for view_index in range(int(view_rgb.shape[1])):
                    terms.append(
                        spherical_weighted_l1(
                            view_rgb[batch_index, view_index],
                            context.view_images[batch_index, view_index].to(view_rgb),
                            valid_mask=context.view_valid[batch_index, view_index, 0]
                            if context.view_valid is not None
                            else None,
                        )
                    )
            context_view_l1 = torch.stack(terms).mean()
            loss = loss + float(context_config.context_view_loss_weight) * context_view_l1
            parts["context_view_l1"] = context_view_l1
        photometric = parts["rgb_l1"].float()
        if heldout is not None:
            heldout_loss, heldout_stats = heldout_terms(current)
            loss = loss + float(heldout.weight) * heldout_loss
            photometric = photometric + heldout_loss.float()
            parts["heldout_loss"] = heldout_loss
            parts["heldout_l1"] = heldout_stats["l1"]
            parts["heldout_psnr"] = heldout_stats["psnr"]
        if extras.monotonic_weight > 0.0 and previous_photometric is not None:
            # Learn2Splat-style stability: every iteration must not be worse
            # than the (detached) state it started from.
            hinge = torch.relu(photometric - previous_photometric.detach())
            loss = loss + float(extras.monotonic_weight) * hinge
            parts["monotonic_hinge"] = hinge
        previous_photometric = photometric.detach()
        if composite_loss:
            parts["window_rgb_l1"] = torch.stack(
                [
                    spherical_weighted_l1(
                        rendered.rendered[b, v].detach(),
                        images[b, v],
                        valid_mask=None if rgb_valid is None else rgb_valid[b, v],
                    )
                    for b in range(int(images.shape[0]))
                    for v in range(int(images.shape[1]))
                ]
            ).mean()
        parts["loss"] = loss
        if backward:
            scaled = loss * stage_weights[iteration] * float(accumulation_scale)
            if scaled.requires_grad:
                scaled.backward()
        final = iteration == iterations - 1
        # Three reported stages (first / middle / final) for any iteration count.
        labels = [iteration + 1] if not is_v5 else refiner_stage_labels(iteration, iterations)
        if labels:
            detached_state = current.detach_parameters()
            coverage_hole = float(
                ((1.0 - rendered.alpha).clamp_min(0.0) * target_valid).sum().detach().cpu()
                / target_valid.sum().clamp_min(1).detach().cpu()
            )
        for label in labels:
            snapshots[f"refine{label}"] = detached_state
            rendered_snapshots[f"refine{label}"] = rendered.rendered.detach()
            for key, value in parts.items():
                metrics[f"stage{label}/{key}"] = float(value.detach().float().cpu())
            metrics[f"stage{label}/coverage_hole"] = coverage_hole
        if composite_loss and final:
            rendered_snapshots["composite_refine3"] = loss_rgb.detach()
        elif context_loss is not None and final:
            rendered_snapshots["composite_refine3"] = composite_with_context(rendered, context_loss).detach()
        if not final:
            current = current.detach_parameters()
            hidden = hidden.detach()
    metrics["anchors/final"] = float(current.num_anchors)
    return VoxelAnchorWindowResult(current, ba0, snapshots, rendered_snapshots, metrics)


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: dict[str, Any],
    step: int,
    metrics: dict[str, float],
    adapter_sha256: str,
    stage2_checkpoint_sha256: str | None,
) -> Path:
    module = _unwrap(model)
    for name, parameter in module.named_parameters():
        if not torch.isfinite(parameter).all():
            raise RuntimeError(f"Non-finite voxel-anchor parameter {name!r}")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "spherical_voxel_anchor_refiner_v1",
            "model": module.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "training_config": config,
            "global_step": int(step),
            "metrics": dict(metrics),
            "adapter_sha256": str(adapter_sha256),
            "stage2_checkpoint_sha256": stage2_checkpoint_sha256,
            # Additive provenance key, only written for explicit backbones.
            **(
                {"backbone": str(config["panovggt"]["backbone"])}
                if "backbone" in dict(config.get("panovggt", {}) or {})
                else {}
            ),
        },
        output,
    )
    return output


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> tuple[int, dict[str, float]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != "spherical_voxel_anchor_refiner_v1":
        raise ValueError(f"Unsupported voxel-anchor checkpoint: {path}")
    _unwrap(model).load_state_dict(payload["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler"])
    return int(payload.get("global_step", 0)), dict(payload.get("metrics", {}))


@torch.no_grad()
def _render_metrics(result: VoxelAnchorWindowResult, images: torch.Tensor) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for name in ("voxelized", "refine3"):
        rendered = result.rendered_snapshots[name]
        l1_values, psnr_values, ssim_values = [], [], []
        for batch_index in range(int(images.shape[0])):
            for view_index in range(int(images.shape[1])):
                prediction = rendered[batch_index, view_index]
                target = images[batch_index, view_index]
                l1_values.append(spherical_weighted_l1(prediction, target))
                psnr_values.append(spherical_psnr(prediction, target))
                ssim_values.append(1.0 - 2.0 * spherical_dssim(prediction, target))
        prefix = "initial" if name == "voxelized" else "final"
        metrics[f"{prefix}_l1"] = float(torch.stack(l1_values).mean().cpu())
        metrics[f"{prefix}_psnr"] = float(torch.stack(psnr_values).mean().cpu())
        metrics[f"{prefix}_ssim"] = float(torch.stack(ssim_values).mean().cpu())
    metrics["psnr_delta"] = metrics["final_psnr"] - metrics["initial_psnr"]
    metrics["ssim_delta"] = metrics["final_ssim"] - metrics["initial_ssim"]
    if "composite_voxelized" in result.rendered_snapshots and "composite_refine3" in result.rendered_snapshots:
        # Map-context runs: the same metrics on window ∪ context renders.
        for name, prefix in (("composite_voxelized", "composite_initial"), ("composite_refine3", "composite_final")):
            rendered = result.rendered_snapshots[name]
            values = [
                spherical_psnr(rendered[b, v], images[b, v])
                for b in range(int(images.shape[0]))
                for v in range(int(images.shape[1]))
            ]
            metrics[f"{prefix}_psnr"] = float(torch.stack(values).mean().cpu())
        metrics["composite_psnr_delta"] = metrics["composite_final_psnr"] - metrics["composite_initial_psnr"]
    metrics["hole_rate"] = result.metrics["stage3/coverage_hole"]
    metrics["anchor_count"] = result.metrics["anchors/final"]
    return metrics


@torch.no_grad()
def _validate(
    model: VoxelAnchorTrainableModel,
    wrapper: nn.Module,
    adapter: nn.Module,
    head: nn.Module,
    ba: BlockSparseSphericalBA,
    renderer: Any,
    loader: DataLoader,
    config: dict[str, Any],
    *,
    feature_device: torch.device,
    train_device: torch.device,
    step: int,
    make_extras: Any = None,
    prepare: Any = None,
) -> tuple[dict[str, float], ValidationVisualization | None]:
    """Validation windows; ``make_extras(batch, stage2, training=False)`` enables the gated path.

    ``prepare(batch, index)`` (v3 recipe) replaces the frozen-stack call and
    returns ``(window, features, images, depth, poses, stage2, heldout)``.
    """

    was_training = model.training
    model.eval()
    aggregate: dict[str, float] = {}
    count = 0
    first_visualization: ValidationVisualization | None = None
    try:
        for batch in loader:
            heldout = None
            if prepare is not None:
                batch, features, images, initial_depth, poses, stage2, heldout = prepare(batch, count)
            else:
                features, images, initial_depth, poses = extract_frozen_inputs(
                    wrapper,
                    adapter,
                    batch["images"],
                    feature_device=feature_device,
                    train_device=train_device,
                    head_size=(int(config["image"]["head_height"]), int(config["image"]["head_width"])),
                    feature_amp=bool(config["train"].get("amp", False)),
                )
                stage2 = head(
                    features,
                    images,
                    initial_depth,
                    poses,
                    frame_ids=batch["frame_ids"].to(train_device),
                )
            extras = None if make_extras is None else make_extras(batch, stage2, training=False)
            if extras is not None:
                extras.heldout = heldout
            cache = None
            if extras is None or extras.input_ba:
                cache = _build_match_cache(
                    features,
                    stage2.refined_depth,
                    config,
                    step=step + count,
                    static_valid_mask=stage2.valid_mask,
                )
            with torch.amp.autocast(
                device_type=train_device.type,
                dtype=torch.bfloat16,
                enabled=bool(config["train"].get("amp", False)) and train_device.type == "cuda",
            ):
                if extras is None:
                    result = run_voxel_anchor_window(
                        model,
                        ba,
                        renderer,
                        stage2,
                        features,
                        images,
                        cache,
                        config,
                        backward=False,
                    )
                else:
                    result = run_voxel_anchor_window(
                        model,
                        ba,
                        renderer,
                        stage2,
                        features,
                        images,
                        cache,
                        config,
                        backward=False,
                        extras=extras,
                    )
            values = _render_metrics(result, images)
            for key in (
                "stage3/gt_depth_absrel",
                "stage3/context_view_l1",
                "context/anchors",
                "stage3/heldout_psnr",
                "heldout/initial_psnr",
                "stage3/monotonic_hinge",
            ):
                if key in result.metrics:
                    values[key.replace("/", "_")] = result.metrics[key]
            values.update(
                {
                    "stage3_rgb_l1": result.metrics["stage3/rgb_l1"],
                    "stage3_relative_ba0_depth": result.metrics["stage3/relative_ba0_depth"],
                }
            )
            for key, value in values.items():
                aggregate[key] = aggregate.get(key, 0.0) + float(value)
            if first_visualization is None:
                first_visualization = _detach_validation_visualization(result, images)
            count += 1
            del result, cache, stage2, features, images, initial_depth, poses, extras
            _empty_cuda_cache(train_device)
            if count >= int(config["train"].get("max_val_batches", 8)):
                break
    finally:
        model.train(was_training)
        _empty_cuda_cache(train_device)
    if count == 0:
        return {}, first_visualization
    return ({f"val/{key}": value / count for key, value in aggregate.items()}, first_visualization)


def train(config: dict[str, Any]) -> dict[str, Any]:
    if not bool(config.get("stage3", {}).get("enabled", False)):
        raise ValueError("Stage 3 is config-gated; set stage3.enabled=true")
    if not bool(config.get("VoxelAnchorRefiner", {}).get("enabled", False)):
        raise ValueError("Set VoxelAnchorRefiner.enabled=true for anchor-refiner training")
    if not bool(config.get("dataset", {}).get("synthetic", False)):
        if not bool(config.get("Visualization", {}).get("enabled", False)):
            raise ValueError("Real voxel-anchor training requires Visualization.enabled=true")
        if not bool(config.get("WeightsAndBiases", {}).get("enabled", False)):
            raise ValueError("Real voxel-anchor training requires WeightsAndBiases.enabled=true")
    settings = augmentation_settings(config)

    train_cfg = config["train"]
    distributed = _initialize_distributed(train_cfg)
    _seed(int(train_cfg.get("seed", 1234)) + distributed.rank)
    train_device = _resolve_device(str(train_cfg.get("train_device", "auto")), local_rank=distributed.local_rank)
    feature_device = _resolve_device(str(train_cfg.get("feature_device", "auto")), local_rank=distributed.local_rank)
    output_dir = Path(train_cfg["output_dir"])
    if distributed.is_main:
        output_dir.mkdir(parents=True, exist_ok=True)

    wrapper, adapter, adapter_sha, _ = build_frozen_feature_stack(config, device=feature_device)
    head = _freeze(build_head(config, device=train_device))
    stage2_path = config.get("stage2_checkpoint", {}).get("path")
    stage2_sha = _sha256_file(stage2_path)
    if stage2_path:
        load_stage2_checkpoint(stage2_path, head=head, expected_adapter_sha256=adapter_sha, map_location=train_device)
    elif bool(config.get("stage2_checkpoint", {}).get("required", False)):
        raise ValueError("stage2_checkpoint.path is required")

    anchor_config = VoxelAnchorConfig.from_mapping(config["VoxelAnchorRefiner"])
    trainable: nn.Module = build_trainable_model(anchor_config).to(train_device)
    if distributed.enabled:
        trainable = DistributedDataParallel(
            trainable,
            device_ids=[distributed.local_rank],
            output_device=distributed.local_rank,
        )
    parameters = [parameter for parameter in trainable.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = _scheduler(
        optimizer,
        warmup_steps=int(train_cfg["warmup_steps"]),
        max_steps=int(train_cfg["max_steps"]),
    )
    start_step = 0
    if train_cfg.get("resume"):
        start_step, _ = load_checkpoint(
            train_cfg["resume"], model=trainable, optimizer=optimizer, scheduler=scheduler
        )
    ba = build_ba(config)
    renderer = build_renderer(config)
    head_size = (int(config["image"]["head_height"]), int(config["image"]["head_width"]))
    make_extras = None
    train_generator = val_seed = None
    if not settings.legacy:
        train_generator = torch.Generator().manual_seed(int(train_cfg.get("seed", 1234)) + 7919 * distributed.rank)
        val_seed = int(train_cfg.get("seed", 1234)) + 104729
        # Not offset by the rank (see WindowExtras.iteration_generator).
        iteration_generator = torch.Generator().manual_seed(int(train_cfg.get("seed", 1234)) + 15485863)

        def context_builder(batch, *, current_scale, current_depth_scale, generator):
            return build_context_map(
                batch,
                module=_unwrap(trainable),
                renderer=renderer,
                wrapper=wrapper,
                adapter=adapter,
                head=head,
                settings=settings,
                current_scale=current_scale,
                current_depth_scale=current_depth_scale,
                feature_device=feature_device,
                train_device=train_device,
                head_size=head_size,
                feature_amp=bool(train_cfg.get("amp", False)),
                generator=generator,
            )

        val_state: dict[str, torch.Generator] = {}

        def make_extras(batch, stage2, *, training: bool) -> WindowExtras:
            if training:
                generator = train_generator
            else:
                # One fixed noise stream per validation pass (reset by
                # reset_validation_generator) so val numbers are comparable.
                generator = val_state.setdefault("generator", torch.Generator().manual_seed(int(val_seed)))
            return build_window_extras(
                batch,
                stage2,
                settings,
                training=training,
                head_size=head_size,
                train_device=train_device,
                generator=generator,
                context_builder=context_builder if settings.context.enabled else None,
                iteration_generator=iteration_generator if training else None,
            )

        def reset_validation_generator() -> None:
            val_state.pop("generator", None)

    prepare = None
    if settings.heldout_views > 0 or settings.pose_source != "predicted" or int(head.context_dim) > 0:
        if settings.legacy and int(head.context_dim) > 0:
            raise ValueError("A context_dim > 0 head needs the gated (non-legacy) refiner path.")

        def prepare(batch, val_index):
            generator = (
                train_generator
                if val_index is None
                else torch.Generator().manual_seed(int(val_seed) + 31 * int(val_index))
            )
            return prepare_v3_window(
                batch,
                settings,
                generator=generator,
                wrapper=wrapper,
                adapter=adapter,
                head=head,
                feature_device=feature_device,
                train_device=train_device,
                head_size=head_size,
                feature_amp=bool(train_cfg.get("amp", False)),
                # Training windows use the configured rule; validation keeps random.
                heldout_selection=settings.heldout_selection if val_index is None else "random",
            )

    collate_fn = refiner_collate(config)
    dataset = build_refiner_dataset(config, split="train")
    sampler = DistributedSampler(dataset, shuffle=True) if distributed.enabled else None
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg.get("batch_size", 1)),
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=collate_fn,
        pin_memory=train_device.type == "cuda",
    )
    val_loader = None
    if distributed.is_main:
        try:
            val_dataset = build_refiner_dataset(config, split="val")
        except ValueError as error:
            if settings.dataset_kind != "wid3r_pano":
                raise
            print(f"Validation disabled: {error}", flush=True)
            val_dataset = None
        if val_dataset is not None:
            val_loader = DataLoader(
                val_dataset,
                batch_size=int(train_cfg.get("batch_size", 1)),
                shuffle=False,
                num_workers=int(train_cfg.get("num_workers", 0)),
                collate_fn=collate_fn,
                pin_memory=train_device.type == "cuda",
            )
    snapshot_order = None if settings.legacy else EXTENDED_SNAPSHOT_ORDER
    wandb_run = _init_wandb(config, output_dir) if distributed.is_main else None
    accumulation = max(1, int(train_cfg.get("gradient_accumulation_steps", 1)))
    max_steps = int(train_cfg.get("max_steps", 20_000))
    step, micro, epoch = start_step, 0, 0
    best_psnr = -float("inf")
    last_metrics: dict[str, float] = {}
    optimizer.zero_grad(set_to_none=True)
    step_clock = time.perf_counter()
    while step < max_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
        for batch in loader:
            heldout = None
            if prepare is not None:
                with torch.no_grad():
                    batch, features, images, initial_depth, poses, stage2, heldout = prepare(batch, None)
            else:
                features, images, initial_depth, poses = extract_frozen_inputs(
                    wrapper,
                    adapter,
                    batch["images"],
                    feature_device=feature_device,
                    train_device=train_device,
                    head_size=(int(config["image"]["head_height"]), int(config["image"]["head_width"])),
                    feature_amp=bool(train_cfg.get("amp", False)),
                )
                with torch.no_grad():
                    stage2 = head(
                        features,
                        images,
                        initial_depth,
                        poses,
                        frame_ids=batch["frame_ids"].to(train_device),
                    )
            extras = None if make_extras is None else make_extras(batch, stage2, training=True)
            if extras is not None:
                extras.heldout = heldout
            cache = None
            if extras is None or extras.input_ba:
                cache = _build_match_cache(
                    features,
                    stage2.refined_depth,
                    config,
                    step=step + micro,
                    static_valid_mask=stage2.valid_mask,
                )
            with torch.amp.autocast(
                device_type=train_device.type,
                dtype=torch.bfloat16,
                enabled=bool(train_cfg.get("amp", False)) and train_device.type == "cuda",
            ):
                if extras is None:
                    result = run_voxel_anchor_window(
                        trainable,
                        ba,
                        renderer,
                        stage2,
                        features,
                        images,
                        cache,
                        config,
                        backward=True,
                        accumulation_scale=1.0 / accumulation,
                    )
                else:
                    result = run_voxel_anchor_window(
                        trainable,
                        ba,
                        renderer,
                        stage2,
                        features,
                        images,
                        cache,
                        config,
                        backward=True,
                        accumulation_scale=1.0 / accumulation,
                        extras=extras,
                    )
            micro += 1
            if micro % accumulation:
                continue
            torch.nn.utils.clip_grad_norm_(parameters, float(train_cfg.get("grad_clip", 1.0)))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            metrics = dict(result.metrics)
            metrics.update(_render_metrics(result, images))
            metrics.update({"train/step": float(step), "train/lr": float(optimizer.param_groups[0]["lr"])})
            if not settings.legacy:
                now = time.perf_counter()
                metrics["time/step_sec"] = float(now - step_clock)
                step_clock = now
            if train_device.type == "cuda":
                metrics["memory/max_allocated_mb"] = float(
                    torch.cuda.max_memory_allocated(train_device) / (1024.0 * 1024.0)
                )
            last_metrics = metrics
            if distributed.is_main and step % max(1, int(train_cfg.get("log_interval", 1))) == 0:
                print(yaml.safe_dump({"step": step, "metrics": metrics}, sort_keys=False).strip(), flush=True)
            if wandb_run is not None:
                wandb_run.log(metrics, step=step)
            diagnostic_interval = max(1, int(train_cfg.get("diagnostics_interval", 200)))
            if distributed.is_main and step % diagnostic_interval == 0 and bool(config.get("Visualization", {}).get("enabled", False)):
                visual_path = save_stage3_snapshot_panel(
                    output_dir / str(config["Visualization"].get("save_dir", "visualizations")) / f"step_{step:07d}.png",
                    target=images,
                    rendered_snapshots=result.rendered_snapshots,
                    order=snapshot_order,
                )
                if wandb_run is not None:
                    import wandb

                    wandb_run.log({"diagnostics/voxel_anchor_refiner": wandb.Image(str(visual_path))}, step=step)
            val_interval = max(1, int(train_cfg.get("val_interval", 1000)))
            if step % val_interval == 0:
                # Validation is a separate full-resolution workload. Drop the
                # completed training window before either rank enters the
                # barrier so its tensors cannot overlap the validation peak.
                del result, cache, stage2, features, images, initial_depth, poses, extras
                _empty_cuda_cache(train_device)
                if distributed.enabled:
                    dist.barrier()
                if distributed.is_main and val_loader is not None:
                    if make_extras is not None:
                        reset_validation_generator()
                    val_metrics, val_visualization = _validate(
                        _unwrap(trainable),
                        wrapper,
                        adapter,
                        head,
                        ba,
                        renderer,
                        val_loader,
                        config,
                        feature_device=feature_device,
                        train_device=train_device,
                        step=step,
                        make_extras=make_extras,
                        prepare=prepare,
                    )
                    metrics.update(val_metrics)
                    last_metrics = metrics
                    if val_metrics:
                        # The step record above was printed before validation ran.
                        print(yaml.safe_dump({"validation_step": step, "validation": val_metrics}, sort_keys=False).strip(), flush=True)
                    if wandb_run is not None and val_metrics:
                        wandb_run.log(val_metrics, step=step)
                    if (
                        val_visualization is not None
                        and bool(config.get("Visualization", {}).get("enabled", False))
                    ):
                        val_path = save_stage3_snapshot_panel(
                            output_dir
                            / str(config["Visualization"].get("save_dir", "visualizations"))
                            / f"val_{step:07d}.png",
                            target=val_visualization.target,
                            rendered_snapshots=val_visualization.rendered_snapshots,
                            order=snapshot_order,
                        )
                        if wandb_run is not None:
                            import wandb

                            wandb_run.log(
                                {"validation/voxel_anchor_refiner": wandb.Image(str(val_path))},
                                step=step,
                            )
                    del val_visualization
                    _empty_cuda_cache(train_device)
                    final_psnr = val_metrics.get(
                        "val/stage3_heldout_psnr" if settings.heldout_views > 0 else "val/final_psnr"
                    )
                    if final_psnr is not None and final_psnr > best_psnr:
                        best_psnr = final_psnr
                        save_checkpoint(
                            output_dir / "checkpoints" / "best_val_psnr.pt",
                            model=trainable,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            config=config,
                            step=step,
                            metrics=metrics,
                            adapter_sha256=adapter_sha,
                            stage2_checkpoint_sha256=stage2_sha,
                        )
                if distributed.enabled:
                    dist.barrier()
            if distributed.is_main and step % max(1, int(train_cfg.get("save_interval", 1000))) == 0:
                save_checkpoint(
                    output_dir / "checkpoints" / "latest.pt",
                    model=trainable,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config,
                    step=step,
                    metrics=metrics,
                    adapter_sha256=adapter_sha,
                    stage2_checkpoint_sha256=stage2_sha,
                )
            if step >= max_steps:
                break
        epoch += 1

    if distributed.is_main:
        save_checkpoint(
            output_dir / "checkpoints" / "latest.pt",
            model=trainable,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            step=step,
            metrics=last_metrics,
            adapter_sha256=adapter_sha,
            stage2_checkpoint_sha256=stage2_sha,
        )
    if wandb_run is not None:
        wandb_run.finish()
    if distributed.enabled:
        dist.barrier()
        dist.destroy_process_group()
    return {
        "step": step,
        "metrics": last_metrics,
        "checkpoint": str(output_dir / "checkpoints" / "latest.pt"),
    }


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``dotted.key=value`` overrides (values parsed as YAML)."""

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override {item!r} must look like dotted.key=value")
        key, raw = item.split("=", 1)
        parts = [part for part in key.strip().split(".") if part]
        if not parts:
            raise ValueError(f"Override {item!r} has an empty key")
        node = config
        for part in parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        node[parts[-1]] = yaml.safe_load(raw)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--override",
        nargs="*",
        default=None,
        metavar="KEY=VALUE",
        help="Dotted config overrides, e.g. train.ddp=true train.gradient_accumulation_steps=1",
    )
    args = parser.parse_args()
    train(apply_overrides(load_config(args.config), args.override))


if __name__ == "__main__":
    main()
