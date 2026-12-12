"""Config-gated streaming Stage-2 spherical-Selfi frontend."""

from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import math
from pathlib import Path
import time
from typing import Any

import torch

from backend.pano_gs.adapter import PFGS360Renderer
from backend.pano_gs.fusion_v2 import composite_render_layers
from geometry.pose import relative_c2w
from geometry.spherical_erp import sample_erp_with_wrap
from frontend.pano_droid.dataset import InvalidRegionMaskConfig, load_erp_image

from frontend.pano_droid.interfaces import FrontendOutput, PanoDROIDFrontend, PanoFrame, ensure_chw_image, identity_pose
from frontend.pano_vggt.matching_adapter import (
    extract_features_with_hook,
    load_matching_sky_checkpoint,
    run_matching_sky_head,
)
from models.spherical_selfi_stage3_ba import (
    BlockSparseSphericalBA,
    Stage3MatchCache,
    apply_selfi_dense_depth_shift,
    build_stage3_match_cache,
    evaluate_stage3_cache_residuals,
    filter_stage3_match_cache_robust,
)
from models.sphereglue_local_ba import SphereGlueLocalBAMatcher
from frontend.spherical_selfi.keyframe_gate import (
    GateFeatures,
    KeyframeScheduler,
    merge_keyframe_config,
    rotate_erp_map,
)
from models.spherical_track_ba import (
    LOCAL_BA_SOLVERS,
    SphericalTrackBA,
    merge_track_ba_v2_config,
    track_ba_result_to_stage3_output,
)
from models.spherical_voxel_anchor_refiner import (
    VoxelAnchorObservation,
    VoxelAnchorConfig,
    VoxelAnchorStage3Model,
    load_voxel_anchor_checkpoint,
    render_voxel_anchor_group,
    voxelize_per_pixel_gaussians,
)
from models.spherical_selfi_gaussian_head import erp_bilinear_resize
from models.spherical_anchor_refiner_v5 import (
    RefinerFeedbackV5,
    VoxelAnchorStage3ModelV5,
    as_normal_tensors,
    build_voxel_anchor_stage3_model,
)
from losses.spherical_gaussian_render_loss import spherical_weighted_l1
from system.runtime_stage_profile import measure_stage
from training.train_spherical_selfi_gaussian_head import (
    _canonical_depth,
    build_frozen_feature_stack,
    build_head,
    extract_frozen_inputs,
    head_context_kwargs,
    load_stage2_checkpoint,
)

from .window_packet import (
    BoundaryMatchBlock,
    LocalGaussianWindowPacket,
    LocalGaussianWindowQueue,
    LoopKeypointSet,
    chunk_stride_matches_from_cache,
)


def _device(value: str | torch.device) -> torch.device:
    requested = torch.device(value)
    if requested.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {requested} requested for spherical-Selfi runtime but CUDA is unavailable")
    return requested


def sky_probability_from_uncertainty(
    uncertainty: torch.Tensor | None,
    *,
    threshold: float = 0.5,
    softness: float = 0.15,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Wid3R uncertainty -> sky probability ``sigmoid(log(u / threshold) / softness)``.

    ``u == threshold`` maps to 0.5; Wid3R trains invalid / sky pixels towards
    ``u >= 0.5`` (its uncertainty-loss margin) and valid pixels towards the
    absolute log-depth error, so ``threshold=0.5`` separates the two.
    """

    if uncertainty is None:
        raise RuntimeError("sky.source=wid3r_uncertainty but the backbone returned no uncertainty map")
    value = uncertainty.float()
    if device is not None:
        value = value.to(device)
    value = value.clamp_min(1.0e-6)
    return torch.sigmoid(torch.log(value / float(threshold)) / float(softness))


def _finite_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    scalar = float(value.detach().cpu()) if torch.is_tensor(value) else float(value)
    return scalar if math.isfinite(scalar) else None


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_stage3_cache_for_validation(
    cache: Stage3MatchCache,
    *,
    stride: int,
) -> tuple[Stage3MatchCache, Stage3MatchCache]:
    """Deterministically hold out Fibonacci query rows from Stage-2 LM."""

    period = max(2, int(stride))
    query_index = torch.arange(
        cache.queries_per_source,
        device=cache.valid_mask.device,
    )
    validation_rows = (query_index % period) == 0
    validation_mask = validation_rows.view(1, 1, -1)
    training = cache.detached_clone()
    validation = cache.detached_clone()
    training.valid_mask &= ~validation_mask
    validation.valid_mask &= validation_mask
    training.metadata["validation_stride"] = period
    training.metadata["factor_split"] = "stage2_training"
    validation.metadata["validation_stride"] = period
    validation.metadata["factor_split"] = "stage2_validation"
    return training, validation


def _rollback_ba_output(
    result,
    *,
    poses_c2w: torch.Tensor,
    dense_depth: torch.Tensor,
    sparse_depth: torch.Tensor,
    reason: str,
    diagnostics: list[dict[str, Any]],
):
    batch, views = int(poses_c2w.shape[0]), int(poses_c2w.shape[1])
    return replace(
        result,
        poses_c2w=poses_c2w.detach().clone(),
        dense_depth=dense_depth.detach().clone(),
        sparse_depth=sparse_depth.detach().clone(),
        depth_scale=torch.ones(
            batch, views, device=dense_depth.device, dtype=dense_depth.dtype
        ),
        depth_shift=torch.zeros(
            batch, views, device=dense_depth.device, dtype=dense_depth.dtype
        ),
        depth_affine_accepted=torch.zeros(
            batch, views, device=dense_depth.device, dtype=torch.bool
        ),
        depth_affine_identity_error=torch.full(
            (batch, views),
            float("inf"),
            device=dense_depth.device,
            dtype=dense_depth.dtype,
        ),
        depth_affine_fit_error=torch.full(
            (batch, views),
            float("inf"),
            device=dense_depth.device,
            dtype=dense_depth.dtype,
        ),
        accepted=torch.zeros(batch, device=dense_depth.device, dtype=torch.bool),
        final_median_residual_deg=result.initial_median_residual_deg.detach().clone(),
        diagnostics=[{**value, "reason": reason, "published_pose_updated": False} for value in diagnostics],
    )


def _boundary_matches_from_cache(
    cache: Stage3MatchCache | None,
    image_size: tuple[int, int],
) -> BoundaryMatchBlock | None:
    """Extract first/last matches and canonicalize both directions."""

    if cache is None or cache.batch_size != 1 or cache.num_views < 2:
        return None
    last = cache.num_views - 1
    height, width = (int(value) for value in image_size)
    entropy_scale = max(math.log(max(2, height * width)), 1.0e-8)
    values: dict[str, list[torch.Tensor]] = {
        "source_uv": [],
        "target_uv": [],
        "source_bearing": [],
        "target_bearing": [],
        "top1_cosine": [],
        "top2_margin": [],
        "normalized_entropy": [],
    }
    for edge_index, pair in enumerate(cache.edges.detach().cpu().tolist()):
        source_index, target_index = int(pair[0]), int(pair[1])
        if (source_index, target_index) not in {(0, last), (last, 0)}:
            continue
        keep = cache.valid_mask[0, edge_index].bool()
        if not bool(keep.any()):
            continue
        if source_index == 0:
            source_uv = cache.source_uv[0, 0, keep]
            target_uv = cache.target_uv[0, edge_index, keep]
            source_bearing = cache.source_ray[0, 0, keep]
            target_bearing = cache.target_ray[0, edge_index, keep]
        else:
            # Reverse queries are last->first. Swap them into the canonical
            # first->last direction before publishing the private packet.
            source_uv = cache.target_uv[0, edge_index, keep]
            target_uv = cache.source_uv[0, last, keep]
            source_bearing = cache.target_ray[0, edge_index, keep]
            target_bearing = cache.source_ray[0, last, keep]
        values["source_uv"].append(source_uv)
        values["target_uv"].append(target_uv)
        values["source_bearing"].append(source_bearing)
        values["target_bearing"].append(target_bearing)
        values["top1_cosine"].append(cache.top1_cosine[0, edge_index, keep])
        values["top2_margin"].append(cache.top2_margin[0, edge_index, keep])
        values["normalized_entropy"].append(
            (cache.entropy[0, edge_index, keep] / entropy_scale).clamp(0.0, 1.0)
        )
    if not values["source_uv"]:
        return None
    with torch.inference_mode(False):
        return BoundaryMatchBlock(
            **{
                name: torch.cat(parts, dim=0).detach().clone()
                for name, parts in values.items()
            }
        )


class SphericalSelfiWindowFrontend(PanoDROIDFrontend, LocalGaussianWindowQueue):
    # Inert defaults for instances built without ``__init__``.
    stage_profiler = None
    heldout_selector = None
    invalid_mask_enabled = False
    keyframe_scheduler = None
    joint_frame_sources_enabled = False
    joint_image_cache = False

    def __init__(self, config: dict[str, Any]) -> None:
        LocalGaussianWindowQueue.__init__(self)
        self.config = config
        # Frame sources for the backend's joint PanoVGGT forward; recorded only
        # when SphericalSelfiGlobalBackend.amb3r_backend is enabled.
        amb3r_cfg = dict(
            dict(config.get("SphericalSelfiGlobalBackend", {}) or {}).get("amb3r_backend", {})
            or {}
        )
        self.joint_frame_sources_enabled = bool(amb3r_cfg.get("enabled", False))
        self.joint_image_cache = bool(amb3r_cfg.get("joint_image_cache", True))
        self._joint_frame_sources: dict[int, tuple[str | None, tuple[int, int], torch.Tensor | None]] = {}
        # ``Dataset.invalid_mask`` (default off): per-frame camera-attached
        # occluder masks carried in ``frame.meta['invalid_mask']``.
        self.invalid_mask_config = InvalidRegionMaskConfig.from_config(config)
        self.invalid_mask_enabled = bool(self.invalid_mask_config.enabled)
        runtime = dict(config.get("SphericalSelfiRuntime", {}) or {})
        if not bool(runtime.get("enabled", False)):
            raise ValueError("SphericalSelfiRuntime.enabled must be true for this frontend mode")
        window_cfg = dict(runtime.get("window", {}) or {})
        self.window_size = max(2, int(window_cfg.get("size", 4)))
        self.window_stride = max(1, min(self.window_size, int(window_cfg.get("stride", 3))))
        self.expected_overlap = int(window_cfg.get("expected_overlap_frames", self.window_size - self.window_stride))
        if bool(window_cfg.get("enforce_exact_overlap", False)) and self.window_size - self.window_stride != self.expected_overlap:
            raise ValueError(
                "SphericalSelfiRuntime.window requires size-stride == expected_overlap_frames; "
                f"got {self.window_size}-{self.window_stride}!={self.expected_overlap}."
            )
        self.verification_size = tuple(int(v) for v in window_cfg.get("verification_size", (32, 64)))
        self.latitude_bands = max(1, int(window_cfg.get("latitude_bands", 8)))
        global_cfg = dict(config.get("SphericalSelfiGlobalBackend", {}) or {})
        loop_cfg = dict(global_cfg.get("loop_closure", {}) or {})
        descriptor_cfg = dict(loop_cfg.get("descriptor", {}) or {})
        self.retrieval_descriptor_mode = str(
            descriptor_cfg.get("mode", "latitude_bands")
        ).lower()
        self.retrieval_descriptor_max_degree = max(
            0, int(descriptor_cfg.get("max_degree", 6))
        )
        self.retrieval_descriptor_num_samples = max(
            1, int(descriptor_cfg.get("num_samples", 2048))
        )
        self.retrieval_descriptor_store_fp16 = bool(
            descriptor_cfg.get(
                "store_fp16", self.retrieval_descriptor_mode == "so3_sh_gram"
            )
        )
        keyframe_cfg = dict(global_cfg.get("keyframe_selection", {}) or {})
        self.spherical_keyframe_selection_enabled = bool(
            keyframe_cfg.get("enabled", False)
        )
        self.keyframe_min_gap = max(1, int(keyframe_cfg.get("min_gap", 2)))
        self.keyframe_max_gap = max(
            self.keyframe_min_gap, int(keyframe_cfg.get("max_gap", 6))
        )
        self.keyframe_score_threshold = float(keyframe_cfg.get("score_threshold", 0.45))
        self.keyframe_descriptor_weight = float(
            keyframe_cfg.get("descriptor_weight", 0.35)
        )
        self.keyframe_coverage_weight = float(
            keyframe_cfg.get("coverage_weight", 0.20)
        )
        self.keyframe_parallax_weight = float(
            keyframe_cfg.get("parallax_weight", 0.30)
        )
        self.keyframe_residual_weight = float(
            keyframe_cfg.get("residual_weight", 0.15)
        )
        self.keyframe_translation_ratio = max(
            1.0e-6, float(keyframe_cfg.get("translation_depth_ratio", 0.05))
        )
        self.keyframe_rotation_deg = max(
            1.0e-3, float(keyframe_cfg.get("rotation_deg", 10.0))
        )
        self.feature_device = _device(runtime.get("feature_device", "cuda" if torch.cuda.is_available() else "cpu"))
        self.head_device = _device(runtime.get("head_device", str(self.feature_device)))
        self.feature_amp = bool(runtime.get("feature_amp", False))
        self.adapter_view_chunk_size = max(
            0, int(runtime.get("adapter_view_chunk_size", 0))
        )
        self.head_view_chunk_size = max(
            0, int(runtime.get("head_view_chunk_size", 0))
        )
        image_cfg = dict(config.get("image", {}) or {})
        self.head_size = (
            int(image_cfg.get("head_height", image_cfg.get("height", 504))),
            int(image_cfg.get("head_width", image_cfg.get("width", 1008))),
        )
        self.wrapper, self.adapter, self.adapter_sha, _ = build_frozen_feature_stack(
            config, device=self.feature_device
        )
        self.head = build_head(config, device=self.head_device)
        checkpoint_cfg = dict(config.get("stage2_checkpoint", {}) or {})
        checkpoint = checkpoint_cfg.get("path")
        if not checkpoint:
            raise ValueError("stage2_checkpoint.path is required for spherical-Selfi runtime")
        load_stage2_checkpoint(
            checkpoint,
            head=self.head,
            expected_adapter_sha256=self.adapter_sha,
            map_location=self.head_device,
        )
        self.wrapper.eval()
        self.adapter.eval()
        self.head.eval()

        voxel_cfg = dict(config.get("VoxelAnchorRefiner", {}) or {})
        self.voxel_anchor_enabled = bool(voxel_cfg.get("enabled", False))
        # SphericalSelfiRuntime.refiner_iterations (default: the checkpoint's
        # iterations): number of learned updates actually applied; 0 keeps
        # the voxelized anchors unrefined (w/o-refinement ablation).
        refiner_iterations = runtime.get("refiner_iterations")
        self.refiner_iterations_override = (
            None if refiner_iterations is None else max(0, int(refiner_iterations))
        )
        # VoxelAnchorStage3Model, or the config-gated v5 model
        # (VoxelAnchorRefiner.architecture=neighbour_attention).
        self.voxel_anchor_model: torch.nn.Module | None = None
        self.voxel_anchor_renderer: PFGS360Renderer | None = None
        self.voxel_anchor_config: VoxelAnchorConfig | None = None
        self.voxel_anchor_last_seconds = 0.0
        self.voxel_anchor_last_final_render = None
        # Optional shared per-window stage profiler injected by the system
        # driver (pure instrumentation; ``None`` disables it).
        self.stage_profiler = None
        # Optional held-out evaluation selector injected by the system driver.
        # Held-out views are excluded from the learned Refiner's anchor
        # voxelization so no map Gaussian is created from their pixels.
        self.heldout_selector = None
        # Full-resolution RGB/adapter tensors are kept only until the matching
        # backend window has been pose-canonicalized.  The Refiner must see
        # those canonical poses, so its learned iterations are deliberately
        # deferred across the private frontend/backend packet boundary.
        self._voxel_anchor_refiner_sidecars: dict[
            int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
        ] = {}
        if self.voxel_anchor_enabled:
            checkpoint = voxel_cfg.get("checkpoint")
            if not checkpoint:
                raise ValueError(
                    "VoxelAnchorRefiner.checkpoint is required when VoxelAnchorRefiner.enabled=true"
                )
            if not voxel_cfg.get("sha256"):
                raise ValueError(
                    "VoxelAnchorRefiner.sha256 is required for formal runtime validation"
                )
            self.voxel_anchor_config = VoxelAnchorConfig.from_mapping(voxel_cfg)
            runtime_voxel_config = replace(
                self.voxel_anchor_config,
                pretrained_resnet=False,
            )
            self.voxel_anchor_model = build_voxel_anchor_stage3_model(
                runtime_voxel_config
            ).to(self.head_device)
            stage2_sha = _sha256_file(checkpoint_cfg["path"])
            load_voxel_anchor_checkpoint(
                str(checkpoint),
                model=self.voxel_anchor_model,
                map_location=self.head_device,
                expected_sha256=voxel_cfg.get("sha256"),
                expected_adapter_sha256=self.adapter_sha,
                expected_stage2_checkpoint_sha256=stage2_sha,
                expected_config=self.voxel_anchor_config,
                allow_depth_boundary_override=bool(
                    voxel_cfg.get("allow_depth_boundary_override", False)
                ),
                allow_voxel_size_override=bool(
                    voxel_cfg.get("allow_voxel_size_override", False)
                ),
            )
            self.voxel_anchor_model.eval()
            renderer_cfg = dict(
                config.get("Renderer", config.get("renderer", {})) or {}
            )
            self.voxel_anchor_renderer = PFGS360Renderer(
                config=config,
                extra_gsplat360_roots=list(
                    renderer_cfg.get("extra_gsplat360_roots", []) or []
                ),
                allow_fallback=False,
            )

        sky_cfg = dict(runtime.get("sky", {}) or {})
        self.sky_enabled = bool(sky_cfg.get("enabled", False))
        self.sky_required = bool(sky_cfg.get("required", self.sky_enabled))
        self.sky_threshold = float(sky_cfg.get("threshold", 0.5))
        self.sky_geometry_only = bool(sky_cfg.get("geometry_only", False))
        if self.sky_geometry_only and not self.sky_enabled:
            raise ValueError(
                "SphericalSelfiRuntime.sky.geometry_only requires sky.enabled=true"
            )
        # ``full`` (default): the sky probability feeds PaGeR alignment, the
        # window packet (backend geometry) and, unless geometry_only, mapping.
        # ``local_ba``: the sky head only removes sky keypoints from the local
        # BA matching (and hence from the multi-view tracks, loop keypoints and
        # published tracks); every other consumer sees no sky, exactly as with
        # the sky head disabled.
        self.sky_scope = str(sky_cfg.get("scope", "full")).strip().lower()
        if self.sky_scope not in {"full", "local_ba"}:
            raise ValueError("SphericalSelfiRuntime.sky.scope must be 'full' or 'local_ba'")
        if self.sky_scope == "local_ba" and (not self.sky_enabled or self.sky_geometry_only):
            raise ValueError(
                "SphericalSelfiRuntime.sky.scope='local_ba' requires sky.enabled=true "
                "and geometry_only=false"
            )
        self.sky_adapter = None
        self.sky_feature_hook: str | None = None
        self.sky_feature_key: str | int | None = None
        self.sky_patch_size = int(sky_cfg.get("patch_size", 14))
        # Optional explicit token layout of the sky feature hook (Wid3R
        # decoder tokens: token_start_idx=9, token_hw=[36, 72]).  Unset keeps
        # the PanoVGGT-M3 hook normalization.
        self.sky_token_start_idx = (
            None if sky_cfg.get("token_start_idx") is None else int(sky_cfg["token_start_idx"])
        )
        self.sky_token_hw = (
            None
            if sky_cfg.get("token_hw") is None
            else tuple(int(value) for value in sky_cfg["token_hw"])
        )
        self.fibonacci_config = dict(runtime.get("fibonacci", {}) or {})
        # ``head`` (default): trained sky head on a backbone feature hook.
        # ``wid3r_uncertainty``: no checkpoint; Wid3R's uncertainty loss pushes
        # invalid (sky) pixels above its 0.5 margin, so a soft threshold on the
        # predicted uncertainty is used as sky probability.
        self.sky_source = str(sky_cfg.get("source", "head")).strip().lower()
        if self.sky_source not in {"head", "wid3r_uncertainty"}:
            raise ValueError(
                "SphericalSelfiRuntime.sky.source must be 'head' or 'wid3r_uncertainty', "
                f"got {self.sky_source!r}"
            )
        self.sky_uncertainty_threshold = float(sky_cfg.get("uncertainty_threshold", 0.5))
        self.sky_uncertainty_softness = float(sky_cfg.get("uncertainty_softness", 0.15))
        if self.sky_uncertainty_threshold <= 0.0 or self.sky_uncertainty_softness <= 0.0:
            raise ValueError("sky.uncertainty_threshold and sky.uncertainty_softness must be positive")
        self._uncertainty_sky_prob: torch.Tensor | None = None
        if self.sky_enabled and self.sky_source == "wid3r_uncertainty":
            backbone = str(dict(config.get("panovggt", {}) or {}).get("backbone", "panovggt")).lower()
            if backbone != "wid3r":
                raise ValueError("sky.source=wid3r_uncertainty requires panovggt.backbone=wid3r")
        elif self.sky_enabled:
            checkpoint = sky_cfg.get("checkpoint")
            if not checkpoint:
                raise ValueError("SphericalSelfiRuntime.sky.checkpoint is required when sky.enabled=true")
            self.sky_adapter = load_matching_sky_checkpoint(
                sky_checkpoint=checkpoint,
                device=self.head_device,
                descriptor_dim=sky_cfg.get("descriptor_dim"),
                feature_hook=sky_cfg.get("feature_hook"),
                feature_key=sky_cfg.get("feature_key"),
                strict=bool(sky_cfg.get("strict", True)),
            )
            if self.sky_required and not self.sky_adapter.has_sky:
                raise ValueError("Configured spherical-Selfi sky checkpoint does not contain a sky head")
            self.sky_feature_hook = self.sky_adapter.feature_hook
            self.sky_feature_key = self.sky_adapter.head.feature_key
            if not self.sky_feature_hook:
                raise ValueError("Sky checkpoint must provide feature_hook, or sky.feature_hook must be configured")

        local_ba = dict(runtime.get("local_ba", {}) or {})
        self.local_ba_enabled = bool(local_ba.get("enabled", False))
        self.local_ba_defer_dense_affine = bool(
            local_ba.get("defer_dense_depth_affine", False)
        )
        self.local_ba_pose_safe_two_stage = bool(
            local_ba.get("pose_safe_two_stage", False)
        )
        self.local_ba_requested_dense_depth_mode = str(
            local_ba.get("dense_depth_mode", "affine")
        ).strip().lower()
        if self.local_ba_requested_dense_depth_mode not in {"affine", "shift", "none"}:
            raise ValueError(
                "local_ba.dense_depth_mode must be 'affine', 'shift', or 'none'"
            )
        if (
            self.local_ba_requested_dense_depth_mode == "shift"
            and not self.local_ba_defer_dense_affine
        ):
            raise ValueError(
                "local_ba.dense_depth_mode='shift' requires "
                "defer_dense_depth_affine=true so the dense map is updated once"
            )
        self.local_ba_dense_depth_output_floor = float(
            local_ba.get("dense_depth_output_floor", 0.01)
        )
        self.local_ba_matching = dict(local_ba.get("matching", {}) or {})
        self.local_ba_matcher_name = str(
            self.local_ba_matching.get("type", "adapter")
        ).strip().lower()
        if self.local_ba_matcher_name not in {"adapter", "superpoint_sphereglue"}:
            raise ValueError(
                "SphericalSelfiRuntime.local_ba.matching.type must be "
                "'adapter' or 'superpoint_sphereglue'."
            )
        self.sphereglue_local_ba_matcher = None
        if self.local_ba_enabled and self.local_ba_matcher_name == "superpoint_sphereglue":
            self.sphereglue_local_ba_matcher = SphereGlueLocalBAMatcher(
                self.local_ba_matching,
                device=self.head_device,
            )
        # Config-gated export of the local-BA SuperPoint detections of each
        # window anchor frame for bag-of-words loop closure (default off).
        loop_keypoint_cfg = dict(runtime.get("loop_keypoints", {}) or {})
        self.loop_keypoints_enabled = bool(loop_keypoint_cfg.get("enabled", False))
        if self.loop_keypoints_enabled and self.sphereglue_local_ba_matcher is None:
            raise ValueError(
                "SphericalSelfiRuntime.loop_keypoints.enabled=true reuses the local-BA "
                "SuperPoint detections and therefore requires local_ba.enabled=true with "
                "local_ba.matching.type=superpoint_sphereglue."
            )
        self.local_ba = BlockSparseSphericalBA(
            iterations=int(local_ba.get("iterations", 3)),
            damping=float(local_ba.get("damping", 1.0e-4)),
            huber_delta_deg=float(local_ba.get("huber_delta_deg", 0.5)),
            pose_prior_weight=float(local_ba.get("pose_prior_weight", 1.0e-3)),
            depth_prior_weight=float(local_ba.get("depth_prior_weight", 1.0e-2)),
            max_pose_update_deg=float(local_ba.get("max_pose_update_deg", 5.0)),
            max_translation_update=float(local_ba.get("max_translation_update", 0.05)),
            max_logdepth_update=float(local_ba.get("max_logdepth_update", 0.35)),
            factor_chunk_size=int(local_ba.get("factor_chunk_size", 2048)),
            min_factors=int(local_ba.get("min_factors", 256)),
            residual_worse_tolerance=float(
                local_ba.get("residual_worse_tolerance", 1.0)
            ),
            min_affine_support=int(local_ba.get("min_affine_support", 64)),
            min_depth=float(local_ba.get("min_depth", 0.05)),
            max_depth=float(local_ba.get("max_depth", 20.0)),
            solver_mode=str(local_ba.get("solver_mode", "backtracking_gn")),
            dense_depth_mode=(
                "none"
                if self.local_ba_defer_dense_affine
                else self.local_ba_requested_dense_depth_mode
            ),
            gauge_mode=str(local_ba.get("gauge_mode", "none")),
            lm_max_trials=int(local_ba.get("lm_max_trials", 4)),
            lm_acceptance_eta=float(local_ba.get("lm_acceptance_eta", 1.0e-4)),
            lm_damping_min=float(local_ba.get("lm_damping_min", 1.0e-8)),
            lm_damping_max=float(local_ba.get("lm_damping_max", 1.0e8)),
            lm_diagonal_floor=float(local_ba.get("lm_diagonal_floor", 1.0e-6)),
            max_initial_residual_deg=local_ba.get("max_initial_residual_deg"),
            min_parallax_deg=float(local_ba.get("min_parallax_deg", 0.0)),
            pose_update_side=str(local_ba.get("pose_update_side", "left")),
            pose_dof_mode=str(local_ba.get("pose_dof_mode", "se3")),
            min_initial_median_residual_deg=float(
                local_ba.get("min_initial_median_residual_deg", 0.0)
            ),
            jacobian_mode=str(local_ba.get("jacobian_mode", "autodiff_reference")),
            validate_analytic_jacobian=bool(
                local_ba.get("validate_analytic_jacobian", False)
            ),
            analytic_jacobian_atol=float(local_ba.get("analytic_jacobian_atol", 1.0e-5)),
            analytic_jacobian_rtol=float(local_ba.get("analytic_jacobian_rtol", 1.0e-4)),
            gradient_tolerance=float(local_ba.get("gradient_tolerance", 1.0e-8)),
            step_tolerance=float(local_ba.get("step_tolerance", 1.0e-8)),
            relative_objective_tolerance=float(
                local_ba.get("relative_objective_tolerance", 1.0e-6)
            ),
            affine_min_relative_improvement=float(
                local_ba.get("affine_min_relative_improvement", 1.0e-3)
            ),
            depth_parameterization=str(
                local_ba.get("depth_parameterization", "sparse_logdepth")
            ),
            max_depth_shift_ratio=float(
                local_ba.get("max_depth_shift_ratio", 0.25)
            ),
            max_depth_shift_step_ratio=float(
                local_ba.get("max_depth_shift_step_ratio", 0.05)
            ),
            # ``erp_pixel`` is an explicit ablation; the main residual is S^2.
            residual_mode=str(local_ba.get("residual_mode", "s2_tangent")),
        )
        self.local_ba_outlier_config = dict(local_ba.get("outlier_refinement", {}) or {})
        self.local_ba_outlier_enabled = bool(
            self.local_ba_outlier_config.get("enabled", False)
        )
        if self.local_ba_pose_safe_two_stage:
            if not self.local_ba_outlier_enabled:
                raise ValueError(
                    "local_ba.pose_safe_two_stage requires outlier_refinement.enabled=true"
                )
            if not self.local_ba_defer_dense_affine:
                raise ValueError(
                    "local_ba.pose_safe_two_stage requires defer_dense_depth_affine=true"
                )
            if self.local_ba_requested_dense_depth_mode != "shift":
                raise ValueError(
                    "local_ba.pose_safe_two_stage requires dense_depth_mode='shift'"
                )
            if self.local_ba.pose_update_side != "right":
                raise ValueError(
                    "local_ba.pose_safe_two_stage requires pose_update_side='right'"
                )
        self.local_ba_second = copy.copy(self.local_ba)
        self.local_ba_second.iterations = int(
            self.local_ba_outlier_config.get("second_stage_iterations", 10)
        )
        if self.local_ba_pose_safe_two_stage:
            self.local_ba.depth_parameterization = "fixed"
            self.local_ba.dense_depth_mode = "none"
            self.local_ba.gauge_mode = "none"
            self.local_ba_second.depth_parameterization = "frame_shift"
            self.local_ba_second.dense_depth_mode = "none"
            self.local_ba_second.gauge_mode = "none"
        # Config-gated track BA v2 (upgrade plan P3).  ``legacy`` keeps the
        # BlockSparseSphericalBA path above bit-identical.
        self.local_ba_solver = str(local_ba.get("solver", "legacy")).strip().lower()
        if self.local_ba_solver not in LOCAL_BA_SOLVERS:
            raise ValueError(
                f"SphericalSelfiRuntime.local_ba.solver must be one of {LOCAL_BA_SOLVERS}"
            )
        self.local_ba_full_resolution_keypoints = bool(
            self.local_ba_matching.get("full_resolution_keypoints", False)
        )
        self.local_ba_full_resolution_max_width = max(
            0, int(self.local_ba_matching.get("full_resolution_max_width", 0) or 0)
        )
        self.local_ba_full_resolution_fallback = str(
            self.local_ba_matching.get("full_resolution_fallback", "error")
        ).strip().lower()
        if self.local_ba_full_resolution_fallback not in {"error", "low_res"}:
            raise ValueError(
                "local_ba.matching.full_resolution_fallback must be 'error' or 'low_res'"
            )
        if self.local_ba_full_resolution_keypoints and (
            self.local_ba_matcher_name != "superpoint_sphereglue"
        ):
            raise ValueError(
                "local_ba.matching.full_resolution_keypoints requires matching.type="
                "'superpoint_sphereglue'"
            )
        self._keypoint_image_cache: dict[int, torch.Tensor] = {}
        # Keyframe gating (``SphericalSelfiRuntime.keyframes``; default ``all``
        # keeps every frame in the windows).  Only keyframes enter windows;
        # non-keyframes get a pose-only pose against their host keyframe and
        # no depth (frontend/spherical_selfi/keyframe_gate.py).
        self.keyframe_gate_config = merge_keyframe_config(runtime.get("keyframes"))
        self.keyframe_scheduler: KeyframeScheduler | None = None
        if self.keyframe_gate_config["mode"] != "all":
            if (
                self.keyframe_gate_config["mode"] == "parallax"
                and self.sphereglue_local_ba_matcher is None
            ):
                raise ValueError(
                    "SphericalSelfiRuntime.keyframes.mode='parallax' requires "
                    "local_ba.enabled=true with local_ba.matching.type='superpoint_sphereglue'"
                )
            self.keyframe_scheduler = KeyframeScheduler(
                self.keyframe_gate_config,
                is_heldout=self._keyframe_gate_is_heldout,
            )
        self._gate_keypoint_images: dict[int, torch.Tensor] = {}
        self._gate_timestamps: dict[int, float] = {}
        self._gate_host_sky: dict[int, torch.Tensor] = {}
        self.keyframe_gate_decisions: list[dict[str, Any]] = []
        self.track_ba_v2: SphericalTrackBA | None = None
        if self.local_ba_solver == "track_ba_v2":
            if self.local_ba_matcher_name != "superpoint_sphereglue":
                raise ValueError(
                    "local_ba.solver='track_ba_v2' requires matching.type="
                    "'superpoint_sphereglue'"
                )
            if self.local_ba_outlier_enabled or self.local_ba_pose_safe_two_stage:
                raise ValueError(
                    "local_ba.solver='track_ba_v2' has its own outlier stage; disable "
                    "legacy outlier_refinement and pose_safe_two_stage"
                )
            if self.local_ba_defer_dense_affine:
                raise ValueError(
                    "local_ba.solver='track_ba_v2' publishes a per-frame depth scale; "
                    "defer_dense_depth_affine must be false"
                )
            self.track_ba_v2 = SphericalTrackBA(
                merge_track_ba_v2_config(
                    local_ba.get("track_ba_v2"),
                    legacy_local_ba=local_ba,
                )
            )
        self.frames: list[PanoFrame] = []
        self.frame_buffer_start = 0
        self.next_window_start = 0
        self.window_index = 0
        self.ready_outputs: list[FrontendOutput] = []
        self.pending_outputs: dict[int, FrontendOutput] = {}
        self.emitted_frame_ids: set[int] = set()
        self.sky_prob_by_frame: dict[int, torch.Tensor] = {}
        self.sky_mask_by_frame: dict[int, torch.Tensor] = {}
        self._local_ba_diagnostics: list[dict[str, Any]] = []
        self.last_processed_frame_id: int | None = None
        self.last_window_frame_ids: tuple[int, ...] | None = None
        self._keyframe_decisions: dict[int, tuple[bool, float]] = {}
        self._last_keyframe_id: int | None = None
        self._last_keyframe_descriptor: torch.Tensor | None = None
        self._last_keyframe_pose: torch.Tensor | None = None
        self._last_keyframe_coverage = 0.0

    def initialize(self, sequence_meta: dict) -> None:
        _ = sequence_meta

    def reset(self) -> None:
        self.frames.clear()
        self.frame_buffer_start = 0
        self.next_window_start = 0
        self.window_index = 0
        self.ready_outputs.clear()
        self.pending_outputs.clear()
        self.emitted_frame_ids.clear()
        self.sky_prob_by_frame.clear()
        self.sky_mask_by_frame.clear()
        self._local_ba_diagnostics.clear()
        self._keypoint_image_cache = {}
        self._local_gaussian_windows.clear()
        self._voxel_anchor_refiner_sidecars.clear()
        self.last_processed_frame_id = None
        self.last_window_frame_ids = None
        self._keyframe_decisions.clear()
        self._last_keyframe_id = None
        self._last_keyframe_descriptor = None
        self._last_keyframe_pose = None
        self._last_keyframe_coverage = 0.0
        if self.keyframe_scheduler is not None:
            self.keyframe_scheduler.reset()
        self._gate_keypoint_images = {}
        self._gate_timestamps = {}
        self._gate_host_sky = {}
        self.keyframe_gate_decisions = []

    def load_checkpoint(self, path: str) -> None:
        load_stage2_checkpoint(
            Path(path),
            head=self.head,
            expected_adapter_sha256=self.adapter_sha,
            map_location=self.head_device,
        )
        self.head.eval()

    @staticmethod
    def _pending_output(frame: PanoFrame) -> FrontendOutput:
        return FrontendOutput(
            frame_id=int(frame.frame_id),
            timestamp=float(frame.timestamp),
            pose_c2w=identity_pose(),
            relative_pose=None,
            pose_confidence=0.0,
            inverse_depth=None,
            depth_confidence=None,
            spherical_flow=None,
            keyframe_score=0.0,
            is_keyframe=False,
            ba_residual=None,
            tracking_status="pending_spherical_selfi_window",
        )

    def _run_local_ba(
        self,
        observation,
        dense_features,
        images,
        static_valid_mask=None,
        keypoint_images=None,
    ):
        if not self.local_ba_enabled:
            return observation, None, None, 0.0, 0.0
        if self.track_ba_v2 is not None:
            return self._run_local_ba_track_v2(
                observation,
                images,
                static_valid_mask=static_valid_mask,
                keypoint_images=keypoint_images,
            )
        cfg = self.local_ba_matching
        combined_valid = (
            observation.valid_mask
            if static_valid_mask is None
            else observation.valid_mask & static_valid_mask.bool()
        )
        if self.head_device.type == "cuda":
            torch.cuda.synchronize(self.head_device)
        matching_start = time.perf_counter()
        with torch.no_grad():
            if self.local_ba_matcher_name == "superpoint_sphereglue":
                if self.sphereglue_local_ba_matcher is None:
                    raise RuntimeError("SphereGlue local BA matcher was not initialized")
                cache = self.sphereglue_local_ba_matcher.build_cache(
                    images,
                    observation.refined_depth,
                    static_valid_mask=combined_valid,
                    **(
                        {}
                        if keypoint_images is None
                        else {"keypoint_images": keypoint_images}
                    ),
                )
            else:
                fibonacci_seed = int(self.fibonacci_config.get("seed", 123)) + int(
                    self.window_index
                )
                generator = torch.Generator(device=self.head_device)
                generator.manual_seed(fibonacci_seed)
                cache = build_stage3_match_cache(
                    dense_features,
                    observation.refined_depth,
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
                    factor_weight_mode=str(
                        cfg.get("factor_weight_mode", "descriptor_confidence")
                    ),
                    static_valid_mask=combined_valid,
                    generator=generator,
                )
                cache.metadata["fibonacci_seed"] = fibonacci_seed
        if self.head_device.type == "cuda":
            torch.cuda.synchronize(self.head_device)
        matching_sec = float(time.perf_counter() - matching_start)
        ba_start = time.perf_counter()
        with torch.inference_mode(False):
            ba_poses = observation.poses_c2w.detach().clone()
            ba_depth = observation.refined_depth.detach().clone()
            ba_cache = cache.detached_clone()
            ba_initial_sparse = ba_cache.source_depth.detach().clone().clamp(
                self.local_ba.min_depth,
                self.local_ba.max_depth,
            )
            if self.local_ba.jacobian_mode == "autodiff_reference":
                with torch.enable_grad():
                    stage1_result = self.local_ba(
                        ba_poses,
                        ba_depth,
                        ba_cache,
                        initial_sparse_depth=ba_initial_sparse,
                    )
            else:
                with torch.no_grad():
                    stage1_result = self.local_ba(
                        ba_poses,
                        ba_depth,
                        ba_cache,
                        initial_sparse_depth=ba_initial_sparse,
                    )
            result = stage1_result
            published_cache = cache
            affine_inlier_cache = ba_cache
            publication_filter_kwargs: dict[str, Any] | None = None
            if self.local_ba_outlier_enabled:
                filter_cfg = self.local_ba_outlier_config
                filter_kwargs = {
                    "angular_mad_scale": float(
                        filter_cfg.get("angular_mad_scale", 3.0)
                    ),
                    "angular_min_deg": float(
                        filter_cfg.get("angular_min_deg", 1.0)
                    ),
                    "angular_max_deg": float(
                        filter_cfg.get("angular_max_deg", 5.0)
                    ),
                    "sim3_irls_iterations": int(
                        filter_cfg.get("sim3_irls_iterations", 3)
                    ),
                    "sim3_mad_scale": float(filter_cfg.get("sim3_mad_scale", 3.0)),
                    "sim3_min_residual": float(
                        filter_cfg.get("sim3_min_residual", 0.01)
                    ),
                    "sim3_max_relative_depth": float(
                        filter_cfg.get("sim3_max_relative_depth", 0.05)
                    ),
                }
                publication_filter_kwargs = filter_kwargs
                stage2_filter_input = ba_cache
                validation_cache = None
                published_filter_diagnostics = None
                if self.local_ba_pose_safe_two_stage:
                    stage2_filter_input, validation_cache = (
                        _split_stage3_cache_for_validation(
                            ba_cache,
                            stride=int(filter_cfg.get("validation_stride", 5)),
                        )
                    )
                    # Graph factors may use every robust row.  This full-cache
                    # filter is publication-only and cannot affect Stage-2 LM.
                    published_cache, published_filter_diagnostics = (
                        filter_stage3_match_cache_robust(
                            ba_cache,
                            stage1_result.poses_c2w.detach(),
                            ba_depth,
                            sparse_source_depth=stage1_result.sparse_depth.detach(),
                            **filter_kwargs,
                        )
                    )
                filtered_cache, filter_diagnostics = filter_stage3_match_cache_robust(
                    stage2_filter_input,
                    stage1_result.poses_c2w.detach(),
                    ba_depth,
                    sparse_source_depth=stage1_result.sparse_depth.detach(),
                    **filter_kwargs,
                )
                if not self.local_ba_pose_safe_two_stage:
                    published_cache = filtered_cache
                affine_inlier_cache = filtered_cache
                min_inliers = max(
                    self.local_ba_second.min_factors,
                    int(filter_cfg.get("min_inliers", self.local_ba_second.min_factors)),
                )
                min_ratio = float(filter_cfg.get("min_inlier_ratio", 0.3))
                stage2_cache = filtered_cache
                stage2_supported = True
                for batch_idx in range(stage2_cache.batch_size):
                    total = int(stage2_cache.valid_mask[batch_idx].sum().detach().cpu())
                    if total < min_inliers:
                        stage2_supported = False
                        break
                    for edge_idx in range(int(stage2_cache.edges.shape[0])):
                        initial = int(
                            stage2_filter_input.valid_mask[batch_idx, edge_idx]
                            .sum()
                            .detach()
                            .cpu()
                        )
                        kept = int(
                            stage2_cache.valid_mask[batch_idx, edge_idx].sum().detach().cpu()
                        )
                        if kept < min_inliers or kept / float(max(1, initial)) < min_ratio:
                            stage2_supported = False
                            break
                    if not stage2_supported:
                        break
                if stage2_supported:
                    stage2_dense_depth = (
                        ba_depth
                        if self.local_ba_defer_dense_affine
                        else stage1_result.dense_depth.detach().clone()
                    )
                    stage2_seed_pose = torch.where(
                        stage1_result.accepted[:, None, None, None],
                        stage1_result.poses_c2w.detach(),
                        ba_poses,
                    )
                    stage2_initial_sparse = (
                        ba_initial_sparse
                        if self.local_ba_pose_safe_two_stage
                        else stage1_result.sparse_depth.detach().clone()
                    )
                    if self.local_ba_second.jacobian_mode == "autodiff_reference":
                        with torch.enable_grad():
                            stage2_result = self.local_ba_second(
                                stage2_seed_pose,
                                stage2_dense_depth,
                                stage2_cache,
                                initial_sparse_depth=stage2_initial_sparse,
                                pose_trust_region_reference=ba_poses,
                            )
                    else:
                        with torch.no_grad():
                            stage2_result = self.local_ba_second(
                                stage2_seed_pose,
                                stage2_dense_depth,
                                stage2_cache,
                                initial_sparse_depth=stage2_initial_sparse,
                                pose_trust_region_reference=ba_poses,
                            )
                    raw_stage2_accepted = stage2_result.accepted.clone()
                    stage2_result.initial_median_residual_deg = (
                        stage1_result.initial_median_residual_deg
                    )
                    validation_passed = raw_stage2_accepted.clone()
                    if not self.local_ba_pose_safe_two_stage:
                        validation_passed = (
                            stage1_result.accepted | raw_stage2_accepted
                        )
                    validation_diagnostics: list[dict[str, Any]] = [
                        {} for _ in range(stage2_cache.batch_size)
                    ]
                    if self.local_ba_pose_safe_two_stage and validation_cache is not None:
                        validation_min_inliers = int(
                            filter_cfg.get("validation_min_inliers", 32)
                        )
                        validation_min_ratio = float(
                            filter_cfg.get("validation_min_inlier_ratio", 0.10)
                        )
                        angular_tolerance = float(
                            filter_cfg.get("validation_residual_worse_tolerance", 1.0)
                        )
                        sim3_tolerance = float(
                            filter_cfg.get("validation_sim3_worse_tolerance", 1.05)
                        )
                        initial_validation = evaluate_stage3_cache_residuals(
                            validation_cache,
                            ba_poses,
                            ba_initial_sparse,
                        )
                        final_validation = evaluate_stage3_cache_residuals(
                            validation_cache,
                            stage2_result.poses_c2w,
                            stage2_result.sparse_depth,
                        )
                        shifted_validation_depth = ba_depth + stage2_result.depth_shift[
                            :, :, None, None, None
                        ].to(ba_depth)
                        _, initial_validation_filter = filter_stage3_match_cache_robust(
                            validation_cache,
                            ba_poses,
                            ba_depth,
                            sparse_source_depth=ba_initial_sparse,
                            angular_mad_scale=float(filter_cfg.get("angular_mad_scale", 3.0)),
                            angular_min_deg=float(filter_cfg.get("angular_min_deg", 1.0)),
                            angular_max_deg=float(filter_cfg.get("angular_max_deg", 5.0)),
                            sim3_irls_iterations=int(filter_cfg.get("sim3_irls_iterations", 3)),
                            sim3_mad_scale=float(filter_cfg.get("sim3_mad_scale", 3.0)),
                            sim3_min_residual=float(filter_cfg.get("sim3_min_residual", 0.01)),
                            sim3_max_relative_depth=float(filter_cfg.get("sim3_max_relative_depth", 0.05)),
                        )
                        _, final_validation_filter = filter_stage3_match_cache_robust(
                            validation_cache,
                            stage2_result.poses_c2w,
                            shifted_validation_depth,
                            sparse_source_depth=stage2_result.sparse_depth,
                            angular_mad_scale=float(filter_cfg.get("angular_mad_scale", 3.0)),
                            angular_min_deg=float(filter_cfg.get("angular_min_deg", 1.0)),
                            angular_max_deg=float(filter_cfg.get("angular_max_deg", 5.0)),
                            sim3_irls_iterations=int(filter_cfg.get("sim3_irls_iterations", 3)),
                            sim3_mad_scale=float(filter_cfg.get("sim3_mad_scale", 3.0)),
                            sim3_min_residual=float(filter_cfg.get("sim3_min_residual", 0.01)),
                            sim3_max_relative_depth=float(filter_cfg.get("sim3_max_relative_depth", 0.05)),
                        )
                        for batch_idx in range(stage2_cache.batch_size):
                            angular_edges_not_worse = True
                            sim3_edges_ok = True
                            support_ok = True
                            for initial_edge, final_edge, initial_filter_edge, final_filter_edge in zip(
                                initial_validation[batch_idx]["edges"],
                                final_validation[batch_idx]["edges"],
                                initial_validation_filter[batch_idx]["edge_filter_counts"],
                                final_validation_filter[batch_idx]["edge_filter_counts"],
                                strict=True,
                            ):
                                initial_count = int(initial_edge["count"])
                                final_inliers = int(final_filter_edge["final_inliers"])
                                support_ok &= (
                                    initial_count >= validation_min_inliers
                                    and final_inliers >= validation_min_inliers
                                    and final_inliers / float(max(1, initial_count))
                                    >= validation_min_ratio
                                )
                                angular_edges_not_worse &= (
                                    math.isfinite(float(initial_edge["median_deg"]))
                                    and math.isfinite(float(final_edge["median_deg"]))
                                    and float(final_edge["median_deg"])
                                    <= float(initial_edge["median_deg"])
                                    * max(1.0, angular_tolerance)
                                    + 1.0e-8
                                )
                                initial_sim3 = float(
                                    initial_filter_edge.get("sim3_residual_median", float("nan"))
                                )
                                final_sim3 = float(
                                    final_filter_edge.get("sim3_residual_median", float("nan"))
                                )
                                sim3_edges_ok &= (
                                    math.isfinite(initial_sim3)
                                    and math.isfinite(final_sim3)
                                    and final_sim3 <= initial_sim3 * sim3_tolerance + 1.0e-8
                                )
                            initial_angular_median = float(
                                initial_validation[batch_idx]["median_deg"]
                            )
                            final_angular_median = float(
                                final_validation[batch_idx]["median_deg"]
                            )
                            angular_improved = bool(
                                math.isfinite(initial_angular_median)
                                and math.isfinite(final_angular_median)
                                and final_angular_median
                                < initial_angular_median * angular_tolerance
                            )
                            angular_ok = angular_edges_not_worse and angular_improved
                            passed = bool(
                                raw_stage2_accepted[batch_idx]
                                and support_ok
                                and angular_ok
                                and sim3_edges_ok
                            )
                            validation_passed[batch_idx] = passed
                            validation_diagnostics[batch_idx] = {
                                "validation_passed": passed,
                                "validation_support_ok": bool(support_ok),
                                "validation_angular_ok": bool(angular_ok),
                                "validation_angular_improved": bool(
                                    angular_improved
                                ),
                                "validation_angular_edges_not_worse": bool(
                                    angular_edges_not_worse
                                ),
                                "validation_sim3_ok": bool(sim3_edges_ok),
                                "validation_initial_median_deg": initial_validation[batch_idx]["median_deg"],
                                "validation_final_median_deg": final_validation[batch_idx]["median_deg"],
                                "validation_initial_filter": initial_validation_filter[batch_idx],
                                "validation_final_filter": final_validation_filter[batch_idx],
                            }
                    for batch_idx, filter_diag in enumerate(filter_diagnostics):
                        stage1_diag = dict(stage1_result.diagnostics[batch_idx])
                        stage2_diag = dict(stage2_result.diagnostics[batch_idx])
                        raw_stage2_ok = bool(raw_stage2_accepted[batch_idx])
                        stage2_accepted = bool(validation_passed[batch_idx])
                        combined = dict(stage2_diag)
                        combined.update(filter_diag)
                        combined.update(validation_diagnostics[batch_idx])
                        if published_filter_diagnostics is not None:
                            combined["published_filter"] = dict(
                                published_filter_diagnostics[batch_idx]
                            )
                        combined.update(
                            {
                                "stage1_iterations": int(self.local_ba.iterations),
                                "stage1_accepted": bool(stage1_result.accepted[batch_idx]),
                                "stage1_reason": stage1_diag.get("reason"),
                                "stage2_attempted": True,
                                "stage2_iterations": int(self.local_ba_second.iterations),
                                "stage2_accepted": raw_stage2_ok,
                                "stage2_reason": stage2_diag.get("reason"),
                                "stage2_min_inliers": min_inliers,
                                "stage2_min_inlier_ratio": min_ratio,
                                "accepted_steps": int(stage1_diag.get("accepted_steps", 0))
                                + int(stage2_diag.get("accepted_steps", 0)),
                                "gradient_norms": list(stage1_diag.get("gradient_norms", []))
                                + list(stage2_diag.get("gradient_norms", [])),
                                "pose_step_norms": list(stage1_diag.get("pose_step_norms", []))
                                + list(stage2_diag.get("pose_step_norms", [])),
                                "depth_step_norms": list(stage1_diag.get("depth_step_norms", []))
                                + list(stage2_diag.get("depth_step_norms", [])),
                                "trial_gain_ratios": list(
                                    stage1_diag.get("trial_gain_ratios", [])
                                )
                                + list(stage2_diag.get("trial_gain_ratios", [])),
                                "published_pose_updated": bool(
                                    (
                                        stage2_accepted
                                        and stage2_diag.get("published_pose_updated", False)
                                    )
                                    or (
                                        not self.local_ba_pose_safe_two_stage
                                        and stage1_diag.get("published_pose_updated", False)
                                    )
                                ),
                            }
                        )
                        if self.local_ba_pose_safe_two_stage and stage2_accepted:
                            combined["reason"] = "accepted_pose_safe_two_stage"
                        elif self.local_ba_pose_safe_two_stage:
                            combined["reason"] = "stage2_rejected_input_retained"
                        elif raw_stage2_ok:
                            combined["reason"] = "accepted_two_stage"
                        elif bool(stage1_result.accepted[batch_idx]):
                            combined["reason"] = "stage2_rejected_stage1_retained"
                        stage2_result.diagnostics[batch_idx] = combined
                    stage2_result.accepted = validation_passed
                    if not self.local_ba_pose_safe_two_stage:
                        result = stage2_result
                    elif bool(validation_passed.all()):
                        result = stage2_result
                    else:
                        result = _rollback_ba_output(
                            stage2_result,
                            poses_c2w=ba_poses,
                            dense_depth=ba_depth,
                            sparse_depth=ba_initial_sparse,
                            reason="stage2_rejected_input_retained",
                            diagnostics=stage2_result.diagnostics,
                        )
                else:
                    rollback_diagnostics: list[dict[str, Any]] = []
                    for batch_idx, filter_diag in enumerate(filter_diagnostics):
                        stage1_diag = dict(stage1_result.diagnostics[batch_idx])
                        stage1_diag.update(filter_diag)
                        stage1_diag.update(
                            {
                                "stage1_iterations": int(self.local_ba.iterations),
                                "stage1_accepted": bool(stage1_result.accepted[batch_idx]),
                                "stage1_reason": stage1_result.diagnostics[batch_idx].get("reason"),
                                "stage2_attempted": False,
                                "stage2_iterations": int(self.local_ba_second.iterations),
                                "stage2_accepted": False,
                                "stage2_reason": "insufficient_post_filter_inliers",
                                "stage2_min_inliers": min_inliers,
                                "stage2_min_inlier_ratio": min_ratio,
                                "reason": "insufficient_post_filter_inliers_input_retained",
                                "published_pose_updated": (
                                    False
                                    if self.local_ba_pose_safe_two_stage
                                    else bool(stage1_diag.get("published_pose_updated", False))
                                ),
                            }
                        )
                        rollback_diagnostics.append(stage1_diag)
                    if self.local_ba_pose_safe_two_stage:
                        result = _rollback_ba_output(
                            stage1_result,
                            poses_c2w=ba_poses,
                            dense_depth=ba_depth,
                            sparse_depth=ba_initial_sparse,
                            reason="insufficient_post_filter_inliers_input_retained",
                            diagnostics=rollback_diagnostics,
                        )
                    else:
                        stage1_result.diagnostics = rollback_diagnostics
                        for value in stage1_result.diagnostics:
                            value["reason"] = (
                                "insufficient_post_filter_inliers_stage1_retained"
                            )
                        result = stage1_result
            if (
                self.local_ba_defer_dense_affine
                and self.local_ba_requested_dense_depth_mode in {"affine", "shift"}
                and bool(result.accepted.all())
            ):
                dense_updated_result = apply_selfi_dense_depth_shift(
                    result,
                    ba_depth,
                    ba_initial_sparse,
                    affine_inlier_cache,
                    min_support=self.local_ba.min_affine_support,
                    min_relative_improvement=self.local_ba.affine_min_relative_improvement,
                    output_depth_floor=self.local_ba_dense_depth_output_floor,
                    fit_mode=self.local_ba_requested_dense_depth_mode,
                )
                if self.local_ba_pose_safe_two_stage:
                    required_shift = result.depth_shift.abs() > 1.0e-6
                    shift_publish_failed = required_shift & ~dense_updated_result.depth_affine_accepted
                    if bool(shift_publish_failed.any()):
                        rollback_diagnostics = [
                            {
                                **value,
                                "dense_shift_publish_failed_frames": torch.nonzero(
                                    shift_publish_failed[batch_idx], as_tuple=False
                                )
                                .flatten()
                                .detach()
                                .cpu()
                                .tolist(),
                            }
                            for batch_idx, value in enumerate(
                                dense_updated_result.diagnostics
                            )
                        ]
                        result = _rollback_ba_output(
                            dense_updated_result,
                            poses_c2w=ba_poses,
                            dense_depth=ba_depth,
                            sparse_depth=ba_initial_sparse,
                            reason="dense_shift_publish_rejected_input_retained",
                            diagnostics=rollback_diagnostics,
                        )
                    else:
                        result = dense_updated_result
                else:
                    result = dense_updated_result
            if (
                self.local_ba_pose_safe_two_stage
                and publication_filter_kwargs is not None
            ):
                # Factor publication must be derived from the same final state
                # that leaves this window, including the full input rollback.
                published_cache, final_publication_diagnostics = (
                    filter_stage3_match_cache_robust(
                        ba_cache,
                        result.poses_c2w.detach(),
                        result.dense_depth.detach(),
                        sparse_source_depth=result.sparse_depth.detach(),
                        **publication_filter_kwargs,
                    )
                )
                for batch_idx, value in enumerate(result.diagnostics):
                    value["published_filter"] = dict(
                        final_publication_diagnostics[batch_idx]
                    )
                    value["published_filter_state"] = (
                        "stage2" if bool(result.accepted[batch_idx]) else "input"
                    )
        if self.head_device.type == "cuda":
            torch.cuda.synchronize(self.head_device)
        ba_sec = float(time.perf_counter() - ba_start)
        published_depth = result.dense_depth.detach()
        updated = observation.with_geometry(
            poses_c2w=result.poses_c2w.detach(),
            refined_depth=published_depth,
        )
        return updated, published_cache, result, matching_sec, ba_sec

    def _run_local_ba_track_v2(
        self,
        observation,
        images,
        static_valid_mask=None,
        keypoint_images=None,
    ):
        """SuperPoint+SphereGlue tracks -> pose/scale/inverse-depth BA (P3)."""

        assert self.track_ba_v2 is not None
        if self.sphereglue_local_ba_matcher is None:
            raise RuntimeError("SphereGlue local BA matcher was not initialized")
        combined_valid = (
            observation.valid_mask
            if static_valid_mask is None
            else observation.valid_mask & static_valid_mask.bool()
        )
        if self.head_device.type == "cuda":
            torch.cuda.synchronize(self.head_device)
        matching_start = time.perf_counter()
        with torch.no_grad():
            cache, window = self.sphereglue_local_ba_matcher.build_window(
                images,
                observation.refined_depth,
                static_valid_mask=combined_valid,
                keypoint_images=keypoint_images,
            )
        if self.head_device.type == "cuda":
            torch.cuda.synchronize(self.head_device)
        matching_sec = float(time.perf_counter() - matching_start)
        ba_start = time.perf_counter()
        with torch.inference_mode(False), torch.no_grad():
            depth = observation.refined_depth.detach().clone()
            sigma_attribute = self.track_ba_v2.config["depth_prior"].get(
                "uncertainty_attribute"
            )
            keypoint_sigma = None
            if sigma_attribute:
                uncertainty = getattr(observation, str(sigma_attribute), None)
                if uncertainty is None:
                    raise RuntimeError(
                        "track_ba_v2.depth_prior.uncertainty_attribute="
                        f"{sigma_attribute!r} is not provided by the observation"
                    )
                height, width = window.depth_hw
                keypoint_sigma = [
                    sample_erp_with_wrap(
                        uncertainty[0, view].detach().float().reshape(1, 1, height, width),
                        frame.uv.reshape(1, -1, 2),
                    )[0, :, 0]
                    for view, frame in enumerate(window.frames)
                ]
            tracks = self.track_ba_v2.build_tracks(
                [frame.bearing for frame in window.frames],
                [frame.depth for frame in window.frames],
                window.pairs,
                keypoint_prior_sigma=keypoint_sigma,
                keypoint_grid_hw=window.keypoint_hw,
            )
            ba_poses = observation.poses_c2w.detach().clone()
            track_result = self.track_ba_v2(ba_poses[0].float(), tracks)
            result = track_ba_result_to_stage3_output(
                track_result,
                ba_poses,
                depth,
                cache.source_depth.detach(),
                apply_depth_scale=self.track_ba_v2.apply_depth_scale,
            )
            result.diagnostics[0]["keypoint_counts"] = [
                int(frame.count) for frame in window.frames
            ]
            result.diagnostics[0]["camera_covariance"] = (
                None
                if track_result.camera_covariance is None
                else track_result.camera_covariance.detach().cpu().tolist()
            )
            self._last_track_ba_v2_tracks = (
                {
                    "obs_track": tracks.obs_track.detach().long().cpu(),
                    "obs_frame": tracks.obs_frame.detach().long().cpu(),
                    "obs_bearing": tracks.obs_bearing.detach().float().cpu(),
                    "obs_is_reference": tracks.obs_is_reference.detach().bool().cpu(),
                    "obs_inlier": track_result.obs_inlier.detach().bool().cpu(),
                    "track_inlier": track_result.track_inlier.detach().bool().cpu(),
                    "track_confidence": tracks.track_confidence.detach().float().cpu(),
                    # (H, W) of each observation's detection grid, for the
                    # detection-domain bearing noise model of structure BA.
                    "obs_grid_hw": (
                        None
                        if tracks.obs_grid_hw is None
                        else tracks.obs_grid_hw.detach().float().cpu()
                    ),
                }
                if bool(self.track_ba_v2.config.get("publish_tracks", False))
                else None
            )
        if self.head_device.type == "cuda":
            torch.cuda.synchronize(self.head_device)
        ba_sec = float(time.perf_counter() - ba_start)
        updated = observation.with_geometry(
            poses_c2w=result.poses_c2w.detach(),
            refined_depth=result.dense_depth.detach(),
        )
        return updated, cache, result, matching_sec, ba_sec

    def _track_ba_v2_packet_metadata(self, ba_diagnostics: dict[str, Any]) -> dict[str, Any]:
        """Packet metadata added only when the v2 solver is enabled."""

        if getattr(self, "track_ba_v2", None) is None or not self.local_ba_enabled:
            return {}
        relative = {
            str(key): torch.as_tensor(value, dtype=torch.float64)
            for key, value in dict(
                ba_diagnostics.get("relative_pose_covariance", {}) or {}
            ).items()
        }
        published_tracks = getattr(self, "_last_track_ba_v2_tracks", None)
        self._last_track_ba_v2_tracks = None
        camera_covariance = ba_diagnostics.get("camera_covariance")
        return {
            "local_ba_solver": "track_ba_v2",
            "local_ba_v2_accepted": bool(ba_diagnostics.get("accepted", False)),
            "local_ba_v2_per_frame_scale": tuple(
                float(value) for value in ba_diagnostics.get("per_frame_scale", ())
            ),
            "local_ba_v2_num_tracks": int(ba_diagnostics.get("num_tracks", 0)),
            "local_ba_v2_num_inlier_tracks": int(
                ba_diagnostics.get("num_inlier_tracks", 0)
            ),
            # Right-perturbation [rho, omega] covariance of T_i^-1 T_j, keyed
            # "i-j" by window index; future information matrices for P5.
            "local_ba_v2_relative_pose_covariance": relative,
            "local_ba_v2_camera_covariance": (
                None
                if camera_covariance is None
                else torch.as_tensor(camera_covariance, dtype=torch.float64)
            ),
            "local_ba_v2_variance_factor": _finite_optional_float(
                ba_diagnostics.get("variance_factor")
            ),
            **(
                {"local_ba_v2_tracks": published_tracks}
                if published_tracks is not None
                else {}
            ),
        }

    def _load_keypoint_image(self, frame: PanoFrame) -> torch.Tensor:
        """Full-resolution source ERP image of one frame for SuperPoint."""

        path = None if frame.meta is None else frame.meta.get("path")
        if path:
            image = load_erp_image(str(path), resize=None)
            max_width = self.local_ba_full_resolution_max_width
            if max_width and int(image.shape[-1]) > max_width:
                target = (max_width // 2, max_width)
                image = erp_bilinear_resize(image.unsqueeze(0), target)[0]
            return image
        if self.local_ba_full_resolution_fallback == "low_res":
            return ensure_chw_image(frame.image).float()
        raise RuntimeError(
            "local_ba.matching.full_resolution_keypoints requires "
            "frame.meta['path'] to the source ERP image; set "
            "full_resolution_fallback='low_res' to use the resized frame"
        )

    def _keypoint_images_for_window(self, frames: list[PanoFrame]) -> list[torch.Tensor]:
        """Full-resolution source ERP images for SuperPoint (config-gated)."""

        images: list[torch.Tensor] = []
        cache: dict[int, torch.Tensor] = {}
        for frame in frames:
            frame_id = int(frame.frame_id)
            cached = self._keypoint_image_cache.get(frame_id)
            if cached is None:
                cached = self._gate_keypoint_images.pop(frame_id, None)
            if cached is None:
                cached = self._load_keypoint_image(frame)
            cache[frame_id] = cached
            images.append(cached)
        # Keep only the current window (overlap frames are reused by the next one).
        self._keypoint_image_cache = cache
        return images

    def _prepare_voxel_anchor_inputs(
        self,
        observation,
        adapter_features: torch.Tensor,
        images: torch.Tensor,
        sky_prob: torch.Tensor | None,
        invalid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.voxel_anchor_config is not None
        target_images = images.to(self.head_device)
        if tuple(target_images.shape[-2:]) != tuple(observation.image_size):
            batch, views = int(target_images.shape[0]), int(target_images.shape[1])
            target_images = erp_bilinear_resize(
                target_images.reshape(batch * views, 3, *target_images.shape[-2:]),
                observation.image_size,
            ).reshape(batch, views, 3, *observation.image_size)
        target_valid = observation.valid_mask.bool()
        if sky_prob is not None and not self.sky_geometry_only:
            resized_sky = sky_prob.to(target_valid.device)
            if tuple(resized_sky.shape[-2:]) != tuple(observation.image_size):
                batch, views = int(resized_sky.shape[0]), int(resized_sky.shape[1])
                resized_sky = erp_bilinear_resize(
                    resized_sky.reshape(batch * views, 1, *resized_sky.shape[-2:]),
                    observation.image_size,
                ).reshape(batch, views, 1, *observation.image_size)
            target_valid = target_valid & (resized_sky < self.sky_threshold)
        if invalid_mask is not None:
            # Camera-attached occluders never become anchors, independent of
            # the sky geometry-only switch.
            target_valid = target_valid & ~self._resize_invalid_mask(
                invalid_mask, tuple(observation.image_size)
            ).to(target_valid.device)
        return target_images, target_valid

    @staticmethod
    def _anchor_source_view_mask(
        observation: VoxelAnchorObservation,
    ) -> torch.Tensor:
        """Return one compact bit mask describing each anchor's source views."""

        result = torch.zeros(
            observation.num_anchors,
            device=observation.xyz.device,
            dtype=torch.long,
        )
        membership = observation.membership
        if int(membership.anchor_index.numel()) == 0:
            return result
        for view_index in range(observation.num_views):
            selected = membership.anchor_index[
                membership.source_view_index == int(view_index)
            ]
            if int(selected.numel()) > 0:
                result[selected.unique()] |= 1 << int(view_index)
        return result

    def _voxelize_provisional_anchors(
        self,
        observation,
        adapter_features: torch.Tensor,
        images: torch.Tensor,
        sky_prob: torch.Tensor | None,
        invalid_mask: torch.Tensor | None = None,
    ) -> VoxelAnchorObservation | None:
        """Build the whole-chunk map used by the known-pose bridge only."""

        if not self.voxel_anchor_enabled:
            return None
        assert self.voxel_anchor_config is not None
        target_images, target_valid = self._prepare_voxel_anchor_inputs(
            observation,
            adapter_features,
            images,
            sky_prob,
            **({} if invalid_mask is None else {"invalid_mask": invalid_mask}),
        )
        with torch.inference_mode():
            return voxelize_per_pixel_gaussians(
                observation,
                adapter_features.to(self.head_device),
                target_images,
                self.voxel_anchor_config,
                valid_mask=target_valid,
            ).detach_parameters()

    @staticmethod
    def _voxel_anchor_context_layers(
        render_context: dict[str, torch.Tensor],
        *,
        image_size: tuple[int, int],
        views: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Validate / resize a backend global-map context to 1xSxCxHxW."""

        layers = []
        for name, channels, mode in (
            ("rgb", 3, "bilinear"),
            ("depth", 1, "nearest"),
            ("alpha", 1, "nearest"),
        ):
            value = render_context.get(name)
            if not torch.is_tensor(value):
                raise ValueError(f"Refiner render_context is missing {name!r}")
            value = value.to(device=device, dtype=dtype)
            value = value.reshape(-1, channels, *value.shape[-2:])
            if int(value.shape[0]) != int(views):
                raise ValueError(
                    f"Refiner render_context {name!r} has {value.shape[0]} views, "
                    f"expected {views}"
                )
            if tuple(value.shape[-2:]) != tuple(image_size):
                value = torch.nn.functional.interpolate(
                    value,
                    size=tuple(int(item) for item in image_size),
                    mode=mode,
                    **({"align_corners": False} if mode == "bilinear" else {}),
                )
            layers.append(value.unsqueeze(0))
        return layers[0], layers[1], layers[2]

    def _run_voxel_anchor_refiner(
        self,
        observation,
        adapter_features: torch.Tensor,
        images: torch.Tensor,
        sky_prob: torch.Tensor | None,
        *,
        render_context: dict[str, torch.Tensor] | None = None,
        return_refined_render: bool = False,
        excluded_views: tuple[int, ...] = (),
        invalid_mask: torch.Tensor | None = None,
    ) -> tuple[VoxelAnchorObservation | None, torch.Tensor | None]:
        self.voxel_anchor_last_final_render = None
        if not self.voxel_anchor_enabled:
            return None, None
        assert self.voxel_anchor_config is not None
        assert self.voxel_anchor_model is not None
        assert self.voxel_anchor_renderer is not None
        if self.head_device.type == "cuda":
            torch.cuda.synchronize(self.head_device)
        refiner_start = time.perf_counter()

        target_images, target_valid = self._prepare_voxel_anchor_inputs(
            observation,
            adapter_features,
            images,
            sky_prob,
            **({} if invalid_mask is None else {"invalid_mask": invalid_mask}),
        )
        if excluded_views:
            # Held-out evaluation views: none of their pixels may be
            # voxelized into anchors, and their error maps are excluded from
            # the per-anchor Refiner statistics (``target_valid`` gating).
            target_valid = target_valid.clone()
            for view_index in excluded_views:
                target_valid[:, int(view_index)] = False

        if isinstance(self.voxel_anchor_model, VoxelAnchorStage3ModelV5):
            current = self._refine_voxel_anchors_v5(
                observation,
                adapter_features,
                target_images,
                target_valid,
                render_context=render_context,
                return_refined_render=return_refined_render,
            )
            return self._finish_voxel_anchor_refiner(current, refiner_start)

        with torch.inference_mode():
            current = voxelize_per_pixel_gaussians(
                observation,
                adapter_features.to(self.head_device),
                target_images,
                self.voxel_anchor_config,
                valid_mask=target_valid,
            )
            reference = self.voxel_anchor_model.encode_references(target_images)
            context_layers = None
            if render_context is not None:
                # fusion_v2: the error encoder sees the window anchors composited
                # over the existing global map (inference-time only; the
                # checkpoint was trained without map context).
                context_layers = self._voxel_anchor_context_layers(
                    render_context,
                    image_size=tuple(current.image_size),
                    views=int(current.num_views),
                    device=current.xyz.device,
                    dtype=current.xyz.dtype,
                )
            hidden = None
            override = getattr(self, "refiner_iterations_override", None)
            iterations = (
                self.voxel_anchor_config.iterations
                if override is None
                else min(override, self.voxel_anchor_config.iterations)
            )
            for iteration in range(iterations):
                feedback = render_voxel_anchor_group(self.voxel_anchor_renderer, current)
                if context_layers is not None:
                    feedback = replace(
                        feedback,
                        rendered=composite_render_layers(
                            feedback.rendered,
                            feedback.depth,
                            feedback.alpha,
                            context_layers[0].to(feedback.rendered),
                            context_layers[1].to(feedback.rendered),
                            context_layers[2].to(feedback.rendered),
                        ),
                    )
                output = self.voxel_anchor_model.forward_step(
                    current,
                    feedback,
                    reference,
                    target_valid,
                    iteration_index=iteration,
                    hidden=hidden,
                )
                current, hidden = output.observation, output.hidden
                if iteration < iterations - 1:
                    current = current.detach_parameters()
                    hidden = hidden.detach()
            if return_refined_render:
                final = render_voxel_anchor_group(self.voxel_anchor_renderer, current)
                self.voxel_anchor_last_final_render = (
                    final.depth.detach(),
                    final.alpha.detach(),
                )
        return self._finish_voxel_anchor_refiner(current, refiner_start)

    def _finish_voxel_anchor_refiner(
        self,
        current: VoxelAnchorObservation,
        refiner_start: float,
    ) -> tuple[VoxelAnchorObservation, torch.Tensor]:
        source_view_mask = self._anchor_source_view_mask(current).detach()
        result = current.detach_for_backend()
        if self.head_device.type == "cuda":
            torch.cuda.synchronize(self.head_device)
        self.voxel_anchor_last_seconds = float(time.perf_counter() - refiner_start)
        return result, source_view_mask

    def _refine_voxel_anchors_v5(
        self,
        observation,
        adapter_features: torch.Tensor,
        target_images: torch.Tensor,
        target_valid: torch.Tensor,
        *,
        render_context: dict[str, torch.Tensor] | None,
        return_refined_render: bool,
    ) -> VoxelAnchorObservation:
        """Refiner loop of the v5 model (``architecture=neighbour_attention``).

        Same data flow as the original loop, with ``VoxelAnchorRefiner.iterations``
        learned updates and the model's own feedback inputs.  Its gradient
        feedback differentiates the input-view L1 of the render with autograd
        (detached, no training graph), so this path runs outside inference
        mode on normal-tensor copies of its inputs.
        """

        assert self.voxel_anchor_config is not None
        assert self.voxel_anchor_model is not None
        assert self.voxel_anchor_renderer is not None
        model = self.voxel_anchor_model
        renderer = self.voxel_anchor_renderer
        with torch.inference_mode(False), torch.no_grad():
            observation = as_normal_tensors(observation)
            adapter_features = as_normal_tensors(adapter_features.to(self.head_device))
            target_images = as_normal_tensors(target_images)
            target_valid = as_normal_tensors(target_valid)
            current = voxelize_per_pixel_gaussians(
                observation,
                adapter_features,
                target_images,
                self.voxel_anchor_config,
                valid_mask=target_valid,
            )
            reference = model.encode_references(target_images)
            context_layers = None
            if render_context is not None:
                context_layers = as_normal_tensors(
                    self._voxel_anchor_context_layers(
                        render_context,
                        image_size=tuple(current.image_size),
                        views=int(current.num_views),
                        device=current.xyz.device,
                        dtype=current.xyz.dtype,
                    )
                )

            def composite(group):
                if context_layers is None:
                    return group.rendered
                return composite_render_layers(
                    group.rendered,
                    group.depth,
                    group.alpha,
                    context_layers[0].to(group.rendered),
                    context_layers[1].to(group.rendered),
                    context_layers[2].to(group.rendered),
                )

            def feedback_loss(group) -> torch.Tensor:
                # Same objective as in training: the input-view L1 of what the
                # error encoder sees (window composited with the map).
                rendered = composite(group)
                return torch.stack(
                    [
                        spherical_weighted_l1(
                            rendered[batch_index, view_index],
                            target_images[batch_index, view_index],
                            valid_mask=target_valid[batch_index, view_index],
                        )
                        for batch_index in range(int(target_images.shape[0]))
                        for view_index in range(int(target_images.shape[1]))
                    ]
                ).mean()

            override = getattr(self, "refiner_iterations_override", None)
            iterations = (
                self.voxel_anchor_config.iterations
                if override is None
                else min(override, self.voxel_anchor_config.iterations)
            )
            feedback_state = RefinerFeedbackV5(model, current)
            hidden = None
            for iteration in range(iterations):
                feedback, feedback_inputs = feedback_state.step(
                    current,
                    lambda anchors: render_voxel_anchor_group(renderer, anchors),
                    feedback_loss,
                )
                if context_layers is not None:
                    feedback = replace(feedback, rendered=composite(feedback))
                output = model.forward_step(
                    current,
                    feedback,
                    reference,
                    target_valid,
                    iteration_index=iteration,
                    hidden=hidden,
                    **feedback_inputs,
                )
                current = output.observation.detach_parameters()
                hidden = output.hidden.detach()
            if return_refined_render:
                final = render_voxel_anchor_group(renderer, current)
                self.voxel_anchor_last_final_render = (
                    final.depth.detach(),
                    final.alpha.detach(),
                )
        return current

    def refine_pose_canonicalized_packet(
        self,
        packet: LocalGaussianWindowPacket,
        *,
        render_context: dict[str, torch.Tensor] | None = None,
        return_refined_render: bool = False,
    ) -> LocalGaussianWindowPacket:
        """Run the learned Refiner only after backend bridge canonicalization.

        ``render_context`` (fusion v2, optional) holds the global map rendered
        at the window views in the packet's local depth units; it is
        composited under the window anchors for the error encoder only.
        ``return_refined_render`` attaches the final refined-anchor depth and
        alpha (``voxel_anchor_refined_render_*``) for the two-stage Sim(3).
        """

        if not self.voxel_anchor_enabled:
            return packet
        sidecar = self._voxel_anchor_refiner_sidecars.get(int(packet.window_id))
        if sidecar is None:
            raise RuntimeError(
                f"Missing deferred Refiner inputs for window {packet.window_id}"
            )
        adapter_features, images, sky_prob = sidecar
        selector = self.heldout_selector
        excluded_views: tuple[int, ...] = ()
        if selector is not None and bool(getattr(selector, "enabled", False)):
            excluded_views = tuple(
                index
                for index, frame_id in enumerate(packet.frame_ids)
                if selector.is_heldout(int(frame_id))
            )
        refiner_kwargs: dict[str, Any] = {}
        if getattr(self, "invalid_mask_enabled", False):
            # The packet static mask is exactly ~invalid at observation size.
            refiner_kwargs["invalid_mask"] = ~packet.static_mask.bool()
        anchors, source_view_mask = self._run_voxel_anchor_refiner(
            packet.observation,
            adapter_features,
            images,
            sky_prob,
            render_context=render_context,
            return_refined_render=bool(return_refined_render),
            excluded_views=excluded_views,
            **refiner_kwargs,
        )
        if anchors is None or source_view_mask is None:
            raise RuntimeError("Deferred VoxelAnchorRefiner returned no anchors")
        if self.stage_profiler is not None:
            self.stage_profiler.add(
                int(packet.window_id),
                "voxel_refiner",
                self.voxel_anchor_last_seconds,
            )
        metadata = dict(packet.metadata)
        metadata.update(
            {
                "voxel_anchor_refiner_requested": True,
                "voxel_anchor_refiner_pending": False,
                "voxel_anchor_refiner_enabled": True,
                "voxel_anchor_refiner_stage": "post_bridge_final",
                "voxel_anchor_count": anchors.num_anchors,
                "voxel_anchor_refiner_seconds": self.voxel_anchor_last_seconds,
                "voxel_anchor_source_view_mask": source_view_mask,
            }
        )
        if render_context is not None:
            metadata["voxel_anchor_refiner_global_context"] = True
        final_render = getattr(self, "voxel_anchor_last_final_render", None)
        if return_refined_render and final_render is not None:
            metadata["voxel_anchor_refined_render_depth"] = final_render[0]
            metadata["voxel_anchor_refined_render_alpha"] = final_render[1]
        self.voxel_anchor_last_final_render = None
        if excluded_views:
            metadata["heldout_excluded_view_indices"] = excluded_views
        return replace(packet, anchor_observation=anchors, metadata=metadata)

    def release_pose_canonicalized_refiner_inputs(self, window_id: int) -> None:
        self._voxel_anchor_refiner_sidecars.pop(int(window_id), None)

    def _export_loop_keypoints(self, image_size: tuple[int, int]) -> LoopKeypointSet | None:
        """Detached CPU copy of the anchor-frame local-BA SuperPoint detections."""

        if not self.loop_keypoints_enabled:
            return None
        matcher = self.sphereglue_local_ba_matcher
        frames = [] if matcher is None else list(getattr(matcher, "last_frame_features", []))
        if not frames:
            raise RuntimeError(
                "Loop keypoint export found no SphereGlue local-BA detections for this window"
            )
        anchor = frames[0]
        # ``keypoints_xy`` are pixels of the image SuperPoint ran on (usually
        # the full-resolution panorama), not of the packet observation grid;
        # BoW lifting and loop re-matching convert them with ``image_size``.
        keypoint_hw = getattr(anchor, "keypoint_hw", None)
        size = tuple(int(value) for value in (keypoint_hw or image_size))
        return LoopKeypointSet(
            frame_index=0,
            keypoints_xy=anchor.keypoints_xy,
            descriptors=anchor.descriptors,
            scores=anchor.scores,
            image_size=(size[0], size[1]),
        ).detached_cpu()

    def joint_geometry_forward(
        self, frame_ids: list[int], size: tuple[int, int]
    ) -> dict[str, torch.Tensor]:
        """One joint PanoVGGT forward over arbitrary past frames (backend side channel).

        Used by ``SphericalSelfiGlobalBackend.amb3r_backend`` for long-context
        and loop measurements.  Frames are reloaded from their recorded source
        (path, or the CPU image for in-memory/synthetic frames).  Returns
        ``poses_c2w`` (Sx4x4, the joint frame) and Euclidean ray ``depth``
        (SxHxW) explicitly resized to ``size``.
        """

        images = []
        for frame_id in frame_ids:
            source = self._joint_frame_sources.get(int(frame_id))
            if source is None:
                raise KeyError(f"joint_geometry_forward: frame {frame_id} was never tracked")
            path, hw, image = source
            if image is None:
                image = load_erp_image(path, resize=hw)
            elif image.dtype == torch.uint8:
                image = image.float() / 255.0
            images.append(ensure_chw_image(image).float())
        batch = torch.stack(images, dim=0).unsqueeze(0).to(self.feature_device)
        with torch.inference_mode(), torch.amp.autocast(
            device_type=self.feature_device.type,
            dtype=torch.bfloat16,
            enabled=bool(self.feature_amp) and self.feature_device.type == "cuda",
        ):
            output = self.wrapper(batch)
        if output.init_depth is None or output.init_poses is None:
            raise RuntimeError("PanoVGGT must provide depth and poses for the joint forward")
        if output.pose_convention != "c2w" or output.depth_convention != "euclidean_ray_depth":
            raise ValueError(
                "joint_geometry_forward requires c2w poses and Euclidean ERP ray depth; got "
                f"{output.pose_convention!r}/{output.depth_convention!r}"
            )
        views = len(frame_ids)
        depth = _canonical_depth(output.init_depth.float(), batch=1, views=views)[0]
        height, width = (int(value) for value in size)
        if tuple(depth.shape[-2:]) != (height, width):
            depth = erp_bilinear_resize(depth, (height, width))
        return {
            "poses_c2w": output.init_poses.float().reshape(views, 4, 4).detach().cpu(),
            "depth": depth[:, 0].detach().cpu(),
        }

    def match_loop_keypoints(
        self,
        source: LoopKeypointSet,
        target: LoopKeypointSet,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """SphereGlue matching of two stored loop keypoint sets (backend side channel)."""

        if self.sphereglue_local_ba_matcher is None:
            raise RuntimeError(
                "match_loop_keypoints requires the SuperPoint+SphereGlue local-BA matcher"
            )
        if tuple(source.image_size) != tuple(target.image_size):
            raise ValueError("SphereGlue loop matching requires equal ERP image sizes")
        height, width = source.image_size
        source_index, target_index, confidence = (
            self.sphereglue_local_ba_matcher.match_sparse_keypoints(
                source.keypoints_xy,
                source.descriptors,
                source.scores,
                target.keypoints_xy,
                target.descriptors,
                target.scores,
                height=int(height),
                width=int(width),
            )
        )
        return source_index.cpu(), target_index.cpu(), confidence.cpu()

    def _spherical_keyframe_decision(
        self,
        *,
        frame_id: int,
        descriptor: torch.Tensor,
        pose_c2w: torch.Tensor,
        valid_mask: torch.Tensor,
        sky_mask: torch.Tensor,
        confidence: torch.Tensor,
        depth: torch.Tensor,
        ba_residual_deg: float | None,
    ) -> tuple[bool, float]:
        """Config-gated Adapter/coverage/parallax/residual keyframe policy."""

        frame = int(frame_id)
        cached = self._keyframe_decisions.get(frame)
        if cached is not None:
            return cached
        if not self.spherical_keyframe_selection_enabled:
            decision = (True, float(1.0 - confidence.float().mean().item()))
            self._keyframe_decisions[frame] = decision
            return decision

        descriptor_cpu = descriptor.detach().cpu().float().flatten()
        descriptor_cpu = descriptor_cpu / descriptor_cpu.norm().clamp_min(1.0e-8)
        pose_cpu = pose_c2w.detach().cpu().float()
        valid_map = valid_mask.detach().cpu().bool()
        sky_map = sky_mask.detach().cpu().bool()
        depth_map = depth.detach().cpu().float()
        while valid_map.ndim > 2 and int(valid_map.shape[0]) == 1:
            valid_map = valid_map[0]
        while sky_map.ndim > 2 and int(sky_map.shape[0]) == 1:
            sky_map = sky_map[0]
        while depth_map.ndim > 2 and int(depth_map.shape[0]) == 1:
            depth_map = depth_map[0]
        if valid_map.ndim != 2 or sky_map.ndim != 2 or depth_map.ndim != 2:
            raise ValueError(
                "Keyframe depth, validity, and sky inputs must reduce to HxW"
            )
        if not (
            tuple(valid_map.shape) == tuple(sky_map.shape) == tuple(depth_map.shape)
        ):
            raise ValueError(
                "Keyframe depth, validity, and sky maps must share HxW"
            )
        static_valid = valid_map & ~sky_map
        coverage = float(static_valid.float().mean().item())
        valid_depth = depth_map[static_valid]
        median_depth = (
            float(valid_depth.median().item()) if int(valid_depth.numel()) > 0 else 1.0
        )

        descriptor_novelty = 1.0
        parallax = 1.0
        coverage_increment = coverage
        gap = self.keyframe_max_gap
        if self._last_keyframe_id is not None:
            gap = max(0, frame - self._last_keyframe_id)
            if self._last_keyframe_descriptor is not None:
                descriptor_novelty = float(
                    (1.0 - torch.dot(self._last_keyframe_descriptor, descriptor_cpu))
                    .clamp(0.0, 1.0)
                    .item()
                )
            coverage_increment = max(0.0, coverage - self._last_keyframe_coverage)
            coverage_increment += 0.25 * abs(coverage - self._last_keyframe_coverage)
            if self._last_keyframe_pose is not None:
                relative_rotation = (
                    self._last_keyframe_pose[:3, :3].transpose(0, 1)
                    @ pose_cpu[:3, :3]
                )
                cosine = ((torch.trace(relative_rotation) - 1.0) * 0.5).clamp(-1.0, 1.0)
                rotation_score = math.degrees(float(torch.acos(cosine))) / self.keyframe_rotation_deg
                translation_score = float(
                    torch.linalg.norm(
                        pose_cpu[:3, 3] - self._last_keyframe_pose[:3, 3]
                    ).item()
                ) / max(median_depth * self.keyframe_translation_ratio, 1.0e-6)
                parallax = min(1.0, max(rotation_score, translation_score))

        residual_score = (
            min(1.0, max(0.0, float(ba_residual_deg) / 5.0))
            if ba_residual_deg is not None and math.isfinite(float(ba_residual_deg))
            else min(1.0, max(0.0, 1.0 - float(confidence.float().mean().item())))
        )
        weights = (
            self.keyframe_descriptor_weight
            + self.keyframe_coverage_weight
            + self.keyframe_parallax_weight
            + self.keyframe_residual_weight
        )
        score = (
            self.keyframe_descriptor_weight * descriptor_novelty
            + self.keyframe_coverage_weight * min(1.0, coverage_increment)
            + self.keyframe_parallax_weight * parallax
            + self.keyframe_residual_weight * residual_score
        ) / max(weights, 1.0e-8)
        selected = (
            self._last_keyframe_id is None
            or gap >= self.keyframe_max_gap
            or (gap >= self.keyframe_min_gap and score >= self.keyframe_score_threshold)
        )
        if selected:
            self._last_keyframe_id = frame
            self._last_keyframe_descriptor = descriptor_cpu
            self._last_keyframe_pose = pose_cpu
            self._last_keyframe_coverage = coverage
        decision = (bool(selected), float(score))
        self._keyframe_decisions[frame] = decision
        return decision

    def _sky_from_uncertainty(self, uncertainty: torch.Tensor | None) -> torch.Tensor:
        """Soft sky probability ``sigmoid(log(u / thr) / softness)``, BxSx1xHxW."""

        return sky_probability_from_uncertainty(
            uncertainty,
            threshold=self.sky_uncertainty_threshold,
            softness=self.sky_uncertainty_softness,
            device=self.head_device,
        )

    def _predict_sky_probability(
        self,
        captured_feature: torch.Tensor | None,
        *,
        views: int,
        image_size: tuple[int, int],
    ) -> torch.Tensor | None:
        prob = getattr(self, "_uncertainty_sky_prob", None)
        if prob is not None:
            if tuple(prob.shape[-2:]) != tuple(image_size):
                prob = erp_bilinear_resize(
                    prob.reshape(-1, 1, *prob.shape[-2:]), image_size
                ).reshape(1, views, 1, *image_size)
            return prob
        if self.sky_adapter is None:
            return None
        if captured_feature is None:
            raise RuntimeError("Sky feature hook did not capture a feature tensor.")
        sky_output = run_matching_sky_head(
            self.sky_adapter,
            captured_feature.to(self.sky_adapter.device),
        )
        if "sky_prob" not in sky_output:
            if self.sky_required:
                raise RuntimeError("Sky head did not return sky_prob")
            return None
        feature_sky = sky_output["sky_prob"]
        if not torch.is_tensor(feature_sky):
            raise TypeError("Sky head sky_prob must be a tensor")
        if int(feature_sky.shape[0]) != int(views):
            raise ValueError(
                "Sky head view count does not match the spherical-Selfi window."
            )
        return erp_bilinear_resize(
            feature_sky.to(self.head_device),
            image_size,
        ).reshape(1, views, 1, *image_size)

    @staticmethod
    def _resize_invalid_mask(
        invalid_mask: torch.Tensor,
        image_size: tuple[int, int],
    ) -> torch.Tensor:
        """Nearest-resize a ``BxSx1xHxW`` invalid mask (no-op at equal size)."""

        mask = invalid_mask.bool()
        size = tuple(int(value) for value in image_size)
        if tuple(mask.shape[-2:]) == size:
            return mask
        batch, views = int(mask.shape[0]), int(mask.shape[1])
        resized = torch.nn.functional.interpolate(
            mask.float().reshape(batch * views, 1, *mask.shape[-2:]),
            size=size,
            mode="nearest",
        )
        return (resized >= 0.5).reshape(batch, views, 1, *size)

    def _window_invalid_mask(
        self,
        frames: list[PanoFrame],
        image_size: tuple[int, int],
    ) -> torch.Tensor | None:
        """Stack ``frame.meta['invalid_mask']`` into ``1xSx1xHxW`` (True=invalid).

        Returns ``None`` when ``Dataset.invalid_mask`` is disabled.
        """

        if not getattr(self, "invalid_mask_enabled", False):
            return None
        size = tuple(int(value) for value in image_size)
        masks: list[torch.Tensor] = []
        for frame in frames:
            meta = frame.meta or {}
            value = meta.get("invalid_mask")
            if value is None:
                if "invalid_mask_path" not in meta:
                    raise RuntimeError(
                        f"Dataset.invalid_mask is enabled but frame {int(frame.frame_id)} "
                        "carries no meta['invalid_mask'] (frames must come from the "
                        "configured sequence loader)"
                    )
                # Optional mask (required=false) whose file is missing: all valid.
                masks.append(torch.zeros(size, dtype=torch.bool))
                continue
            mask = torch.as_tensor(value).detach().cpu().bool()
            while mask.ndim > 2:
                mask = mask[0]
            if mask.ndim != 2:
                raise ValueError("frame.meta['invalid_mask'] must be an HxW mask")
            if tuple(mask.shape) != size:
                mask = (
                    torch.nn.functional.interpolate(
                        mask.float().view(1, 1, *mask.shape), size=size, mode="nearest"
                    )[0, 0]
                    >= 0.5
                )
            masks.append(mask)
        return torch.stack(masks, dim=0).view(1, len(masks), 1, *size).to(self.head_device)

    def _run_window(self, frames: list[PanoFrame]) -> None:
        window_id = int(self.window_index)
        profiler = self.stage_profiler
        if profiler is not None:
            profiler.set_window_frames(
                window_id, [int(frame.frame_id) for frame in frames]
            )
        with measure_stage(profiler, window_id, "frontend_window_total"):
            self._run_window_impl(frames)

    def _run_window_impl(self, frames: list[PanoFrame]) -> None:
        window_id = int(self.window_index)
        profiler = self.stage_profiler
        images = torch.stack([ensure_chw_image(frame.image).float() for frame in frames], dim=0).unsqueeze(0)
        frame_ids = torch.tensor([[int(frame.frame_id) for frame in frames]], device=self.head_device)
        use_uncertainty_sky = bool(self.sky_enabled) and (
            getattr(self, "sky_source", "head") == "wid3r_uncertainty"
        )
        self._uncertainty_sky_prob = None
        # A v3 head (head.context_dim > 0) also consumes the adapter's
        # full-resolution hidden map, a v5 head with its own DPT branch
        # (head.feature_source=backbone_dpt) the four backbone stage maps;
        # the default head requests neither.
        head_context: dict[str, Any] = {}
        head_context_request = head_context_kwargs(self.head)
        use_head_context = bool(head_context_request)
        with torch.inference_mode():
            def frozen_forward():
                outputs = extract_frozen_inputs(
                    self.wrapper,
                    self.adapter,
                    images,
                    feature_device=self.feature_device,
                    train_device=self.head_device,
                    head_size=self.head_size,
                    feature_amp=self.feature_amp,
                    adapter_view_chunk_size=(
                        self.adapter_view_chunk_size or None
                    ),
                    **({"return_uncertainty": True} if use_uncertainty_sky else {}),
                    **head_context_request,
                )
                if use_head_context:
                    head_context["context_features"] = outputs[-1]
                    outputs = outputs[:-1]
                if not use_uncertainty_sky:
                    return outputs
                *inputs, uncertainty = outputs
                self._uncertainty_sky_prob = self._sky_from_uncertainty(uncertainty)
                return tuple(inputs)

            captured_feature = None
            with measure_stage(profiler, window_id, "panovggt_forward"):
                if self.sky_adapter is not None:
                    frozen_inputs, captured_feature = extract_features_with_hook(
                        self.wrapper.model,
                        str(self.sky_feature_hook),
                        frozen_forward,
                        patch_size=self.sky_patch_size,
                        feature_key=self.sky_feature_key,
                        token_start_idx=getattr(self, "sky_token_start_idx", None),
                        token_hw=getattr(self, "sky_token_hw", None),
                    )
                    dense, rgb, depth, poses = frozen_inputs
                else:
                    dense, rgb, depth, poses = frozen_forward()
            views = int(depth.shape[1])
            # Dataset.invalid_mask (None when disabled): camera-attached
            # occluders, 1xSx1xHxW at the backbone depth resolution.
            invalid_mask = self._window_invalid_mask(
                frames, tuple(int(value) for value in depth.shape[-2:])
            )
            sky_prob = None
            pager_depth_diagnostics: dict[str, Any] = {"enabled": False}
            with measure_stage(profiler, window_id, "gaussian_head"):
                observation = self.head(
                    dense,
                    rgb,
                    depth,
                    poses,
                    frame_ids=frame_ids,
                    flat_batch_chunk_size=(self.head_view_chunk_size or None),
                    **head_context,
                )
            # Keep the disabled path's original head-before-sky execution
            # order and data flow.
            sky_prob = self._predict_sky_probability(
                captured_feature,
                views=views,
                image_size=observation.image_size,
            )
        initial_poses_c2w = observation.poses_c2w.detach().cpu().float().clone()
        pre_depth_shift_depth = observation.refined_depth.detach().clone()
        ba_valid = None if sky_prob is None else sky_prob < self.sky_threshold
        if self.sky_scope == "local_ba":
            # Sky gates only the local-BA keypoints; downstream sees no sky.
            sky_prob = None
        invalid_fraction: tuple[float, ...] = ()
        if invalid_mask is not None:
            invalid_mask = self._resize_invalid_mask(
                invalid_mask, tuple(observation.image_size)
            )
            static_valid = ~invalid_mask
            # Masked pixels yield no SuperPoint keypoints, SphereGlue matches,
            # BA tracks or loop keypoints (all gated by this static mask).
            ba_valid = (
                static_valid
                if ba_valid is None
                else ba_valid.to(static_valid.device) & static_valid
            )
            invalid_fraction = tuple(
                float(value)
                for value in invalid_mask[0].float().flatten(1).mean(dim=1).cpu()
            )
        local_ba_extra: dict[str, Any] = {}
        if self.local_ba_enabled and self.local_ba_full_resolution_keypoints:
            local_ba_extra["keypoint_images"] = self._keypoint_images_for_window(frames)
        observation, match_cache, ba_result, matching_sec, ba_sec = self._run_local_ba(
            observation,
            dense,
            images,
            static_valid_mask=ba_valid,
            **local_ba_extra,
        )
        if profiler is not None:
            profiler.add(window_id, "sphereglue_matching", matching_sec)
            profiler.add(window_id, "local_ba", ba_sec)
        # Only voxelize here.  The learned Refiner runs after the backend has
        # used the two overlap poses to canonicalize this packet's trajectory.
        anchor_observation = self._voxelize_provisional_anchors(
            observation,
            dense,
            images,
            sky_prob,
            **({} if invalid_mask is None else {"invalid_mask": invalid_mask}),
        )
        if self.voxel_anchor_enabled:
            self._voxel_anchor_refiner_sidecars[int(self.window_index)] = (
                dense.detach(),
                images.detach(),
                None if sky_prob is None else sky_prob.detach(),
            )
        depth_shift_applied = bool(
            ba_result is not None
            and getattr(ba_result, "depth_affine_accepted", None) is not None
            and bool(ba_result.depth_affine_accepted.any().detach().cpu())
        )

        gt_values = [
            None
            if frame.meta is None or frame.meta.get("gt_c2w") is None
            else torch.as_tensor(frame.meta["gt_c2w"]).detach().cpu().float()
            for frame in frames
        ]
        gt_poses_c2w = (
            torch.stack([value for value in gt_values if value is not None], dim=0)
            if all(value is not None for value in gt_values)
            else None
        )
        self._local_ba_diagnostics.append(
            {
                "window_id": int(self.window_index),
                "frame_ids": tuple(int(frame.frame_id) for frame in frames),
                "matcher": (
                    self.local_ba_matcher_name if self.local_ba_enabled else "none"
                ),
                "initial_poses_c2w": initial_poses_c2w[0],
                "refined_poses_c2w": observation.poses_c2w[0].detach().cpu().float(),
                "gt_poses_c2w": gt_poses_c2w,
                "accepted": False if ba_result is None else bool(ba_result.accepted[0]),
                "initial_median_residual_deg": (
                    None
                    if ba_result is None
                    else _finite_optional_float(ba_result.initial_median_residual_deg[0])
                ),
                "final_median_residual_deg": (
                    None
                    if ba_result is None
                    else _finite_optional_float(ba_result.final_median_residual_deg[0])
                ),
                "num_factors": 0 if match_cache is None else int(match_cache.num_factors),
                "matching_sec": float(matching_sec),
                "ba_sec": float(ba_sec),
                "ba_diagnostics": None if ba_result is None else dict(ba_result.diagnostics[0]),
                "matching_metadata": None if match_cache is None else dict(match_cache.metadata),
                "pager_depth": pager_depth_diagnostics,
                **(
                    {"invalid_mask_fraction": invalid_fraction}
                    if invalid_mask is not None
                    else {}
                ),
            }
        )

        match_quality = {}
        ba_diagnostics = {} if ba_result is None else dict(ba_result.diagnostics[0])
        published_translation_updates = tuple(
            float(value)
            for value in ba_diagnostics.get(
                "published_translation_update_norms", ()
            )
        )
        published_rotation_updates = tuple(
            float(value)
            for value in ba_diagnostics.get(
                "published_rotation_update_deg", ()
            )
        )
        local_ba_trust_region_touched = bool(
            ba_result is not None
            and (
                not bool(
                    ba_diagnostics.get("cumulative_pose_acceptable", True)
                )
                or max(published_translation_updates, default=0.0)
                >= 0.999 * float(self.local_ba.max_translation_update)
                or max(published_rotation_updates, default=0.0)
                >= 0.999 * math.degrees(float(self.local_ba.max_pose_update))
            )
        )
        if match_cache is not None:
            match_quality = {
                "top1_cosine": match_cache.top1_cosine.detach(),
                "top2_margin": match_cache.top2_margin.detach(),
                "entropy": match_cache.entropy.detach(),
                "factor_weight": match_cache.factor_weight.detach() if match_cache.factor_weight is not None else torch.ones_like(match_cache.entropy),
            }
        packet = LocalGaussianWindowPacket.from_observation(
            window_id=self.window_index,
            observation=observation,
            adapter_features=dense,
            frame_ids=[int(frame.frame_id) for frame in frames],
            verification_size=self.verification_size,
            latitude_bands=self.latitude_bands,
            retrieval_descriptor_mode=self.retrieval_descriptor_mode,
            retrieval_descriptor_max_degree=self.retrieval_descriptor_max_degree,
            retrieval_descriptor_num_samples=self.retrieval_descriptor_num_samples,
            retrieval_descriptor_store_fp16=self.retrieval_descriptor_store_fp16,
            sky_prob=sky_prob,
            sky_threshold=self.sky_threshold,
            static_mask=None if invalid_mask is None else ~invalid_mask,
            pre_depth_shift_depth=(
                pre_depth_shift_depth if depth_shift_applied else None
            ),
            anchor_observation=anchor_observation,
            boundary_matches=_boundary_matches_from_cache(
                match_cache, observation.image_size
            ),
            chunk_stride_matches=chunk_stride_matches_from_cache(
                match_cache,
                observation.image_size,
                stride=self.window_stride,
            ),
            match_quality=match_quality,
            loop_keypoints=self._export_loop_keypoints(observation.image_size),
            metadata={
                "local_ba_enabled": self.local_ba_enabled,
                "local_ba_matcher": self.local_ba_matcher_name,
                "local_ba_accepted": None if ba_result is None else bool(ba_result.accepted[0]),
                "local_ba_pose_safe_two_stage": self.local_ba_pose_safe_two_stage,
                "local_ba_stage1_accepted": ba_diagnostics.get("stage1_accepted"),
                "local_ba_stage2_accepted": ba_diagnostics.get("stage2_accepted"),
                "local_ba_validation_passed": ba_diagnostics.get(
                    "validation_passed"
                ),
                "local_ba_final_median_residual_deg": (
                    None
                    if ba_result is None
                    else _finite_optional_float(
                        ba_result.final_median_residual_deg[0]
                    )
                ),
                "local_ba_trust_region_touched": (
                    local_ba_trust_region_touched
                ),
                "local_ba_published_pose_updated": ba_diagnostics.get(
                    "published_pose_updated", False
                ),
                "dense_depth_shift_applied": depth_shift_applied,
                "dense_depth_shift_deferred": self.local_ba_defer_dense_affine,
                "input_anchor_pose_c2w": poses[0, 0].detach().cpu(),
                "pager_depth_enabled": False,
                "pager_depth_scales": tuple(
                    float(value)
                    for value in pager_depth_diagnostics.get("scales", ())
                ),
                "pager_depth_log_mad": tuple(
                    float(value)
                    for value in pager_depth_diagnostics.get("log_mad", ())
                ),
                "pager_depth_valid_ratios": tuple(
                    float(value)
                    for value in pager_depth_diagnostics.get("valid_ratios", ())
                ),
                "fibonacci": dict(self.fibonacci_config),
                "voxel_anchor_refiner_requested": self.voxel_anchor_enabled,
                "voxel_anchor_refiner_pending": self.voxel_anchor_enabled,
                "voxel_anchor_refiner_enabled": False,
                "voxel_anchor_refiner_stage": (
                    "post_ba_provisional" if self.voxel_anchor_enabled else "disabled"
                ),
                "voxel_anchor_count": (
                    0 if anchor_observation is None else anchor_observation.num_anchors
                ),
                "voxel_anchor_refiner_seconds": self.voxel_anchor_last_seconds,
                **self._track_ba_v2_packet_metadata(ba_diagnostics),
                **(
                    {
                        "invalid_mask_enabled": True,
                        "invalid_mask_fraction": invalid_fraction,
                        "invalid_mask_window_fraction": (
                            float(sum(invalid_fraction) / len(invalid_fraction))
                            if invalid_fraction
                            else 0.0
                        ),
                    }
                    if invalid_mask is not None
                    else {}
                ),
            },
        )
        self.enqueue_local_gaussian_window(packet)
        for index, frame in enumerate(frames):
            if int(frame.frame_id) not in self.emitted_frame_ids:
                self.sky_prob_by_frame[int(frame.frame_id)] = packet.sky_prob[0, index].detach().cpu().float()
                self.sky_mask_by_frame[int(frame.frame_id)] = packet.sky_mask[0, index].detach().cpu().bool()
        world_points = observation.centers_world()[0]
        for index, frame in enumerate(frames):
            pose = observation.poses_c2w[0, index].detach().cpu().float()
            inverse_depth = observation.refined_depth[0, index].detach().cpu().float().clamp_min(1.0e-6).reciprocal()
            confidence = observation.confidence[0, index].detach().cpu().float()
            valid = packet.finite_gaussian_mask[0, index].detach().cpu().bool()
            previous_pose = None
            if index > 0:
                previous_pose = relative_c2w(
                    observation.poses_c2w[0, index - 1],
                    observation.poses_c2w[0, index],
                )
                previous_pose = previous_pose.detach().cpu().float()
            residual = None
            if ba_result is not None:
                residual = float(ba_result.final_median_residual_deg[0].detach().cpu())
            if self.keyframe_scheduler is not None:
                # Every window frame is a gated keyframe.
                gate_decision = self.keyframe_scheduler.decisions.get(int(frame.frame_id))
                is_keyframe = True
                keyframe_score = 1.0 if gate_decision is None else float(gate_decision.score)
            else:
                is_keyframe, keyframe_score = self._spherical_keyframe_decision(
                    frame_id=int(frame.frame_id),
                    descriptor=packet.retrieval_descriptors[index],
                    pose_c2w=pose,
                    valid_mask=valid,
                    sky_mask=packet.sky_mask[0, index],
                    confidence=confidence,
                    depth=observation.refined_depth[0, index],
                    ba_residual_deg=residual,
                )
            self.pending_outputs[int(frame.frame_id)] = FrontendOutput(
                frame_id=int(frame.frame_id),
                timestamp=float(frame.timestamp),
                pose_c2w=pose,
                relative_pose=previous_pose,
                pose_confidence=float(confidence.mean()),
                inverse_depth=inverse_depth,
                depth_confidence=confidence,
                spherical_flow=None,
                keyframe_score=keyframe_score,
                is_keyframe=is_keyframe,
                ba_residual=residual,
                tracking_status=(
                    "tracked_spherical_selfi_stage2_ba"
                    if self.local_ba_enabled and ba_result is not None and bool(ba_result.accepted[0])
                    else "tracked_spherical_selfi_stage2"
                ),
                world_points=world_points[index].detach().cpu().float(),
                world_points_confidence=confidence,
                valid_world_points_mask=valid,
            )
        if self.keyframe_scheduler is not None:
            self._keyframe_gate_register_window(frames, packet)
        self.window_index += 1
        self.last_processed_frame_id = int(frames[-1].frame_id)
        self.last_window_frame_ids = tuple(int(frame.frame_id) for frame in frames)

    def _emit_oldest(self, count: int) -> None:
        candidates = sorted(
            (frame_id for frame_id in self.pending_outputs if frame_id not in self.emitted_frame_ids)
        )
        for frame_id in candidates[: max(0, int(count))]:
            self.ready_outputs.append(self.pending_outputs.pop(frame_id))
            self.emitted_frame_ids.add(frame_id)
        for frame_id in [value for value in self.pending_outputs if value in self.emitted_frame_ids]:
            self.pending_outputs.pop(frame_id, None)

    # ------------------------------------------------------------------
    # Keyframe gating (SphericalSelfiRuntime.keyframes, default off)
    # ------------------------------------------------------------------

    def _keyframe_gate_is_heldout(self, frame_id: int) -> bool:
        selector = self.heldout_selector
        return bool(selector is not None and selector.is_heldout(int(frame_id)))

    def _keyframe_gate_features(self, frame: PanoFrame) -> GateFeatures | None:
        """Depth-free SuperPoint keypoints on the local-BA detector image."""

        matcher = self.sphereglue_local_ba_matcher
        if matcher is None:
            return None
        image = (
            self._load_keypoint_image(frame)
            if self.local_ba_full_resolution_keypoints
            else ensure_chw_image(frame.image).float()
        )
        invalid = None
        if self.invalid_mask_enabled:
            mask = self._window_invalid_mask([frame], tuple(int(v) for v in image.shape[-2:]))
            invalid = None if mask is None else mask[0, 0, 0]
        with torch.inference_mode():
            sparse = matcher.extract_keypoints(image, invalid_mask=invalid)
        if self.local_ba_full_resolution_keypoints:
            # Reused by the window if this frame becomes a keyframe.
            self._gate_keypoint_images[int(frame.frame_id)] = image
        return GateFeatures(
            keypoints_xy=sparse.keypoints_xy.detach(),
            descriptors=sparse.descriptors.detach(),
            scores=sparse.scores.detach(),
            bearing=sparse.bearing.detach().cpu(),
            keypoint_hw=tuple(int(v) for v in sparse.keypoint_hw),
        )

    def _keyframe_gate_match(
        self, first: GateFeatures, second: GateFeatures
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if tuple(first.keypoint_hw) != tuple(second.keypoint_hw):
            raise ValueError("Keyframe gating requires one keypoint detection resolution")
        height, width = first.keypoint_hw
        assert self.sphereglue_local_ba_matcher is not None
        with torch.inference_mode():
            source, target, confidence = self.sphereglue_local_ba_matcher.match_sparse_keypoints(
                first.keypoints_xy,
                first.descriptors,
                first.scores,
                second.keypoints_xy,
                second.descriptors,
                second.scores,
                height=int(height),
                width=int(width),
            )
        return source.cpu(), target.cpu(), confidence.cpu()

    def _keyframe_gate_register_window(self, frames: list[PanoFrame], packet) -> None:
        """Give the window's new keyframes their keypoint depth and local pose."""

        scheduler = self.keyframe_scheduler
        assert scheduler is not None
        height, width = (int(value) for value in packet.observation.image_size)
        for index, frame in enumerate(frames):
            host = scheduler.host_awaiting_window(int(frame.frame_id))
            if host is None:
                continue
            features = host.features
            if features is None:
                scheduler.register_host(
                    int(frame.frame_id),
                    window_id=int(packet.window_id),
                    local_pose_c2w=packet.local_poses_c2w[index],
                    keypoint_depth=None,
                )
                continue
            key_h, key_w = features.keypoint_hw
            device = packet.observation.refined_depth.device
            uv = (features.keypoints_xy.float().to(device) + 0.5) * torch.tensor(
                [float(width) / float(key_w), float(height) / float(key_h)], device=device
            )
            uv = uv.reshape(1, -1, 2)

            def sample(value: torch.Tensor) -> torch.Tensor:
                return sample_erp_with_wrap(value.float(), uv)[0, :, 0]

            depth = sample(packet.observation.refined_depth[0, index])
            valid = (
                (sample(packet.finite_gaussian_mask[0, index]) >= 0.5)
                & (sample(packet.static_mask[0, index]) >= 0.5)
                & (sample(packet.sky_prob[0, index]) < float(self.sky_threshold))
                & torch.isfinite(depth)
                & (depth > 0.0)
            )
            scheduler.register_host(
                int(frame.frame_id),
                window_id=int(packet.window_id),
                local_pose_c2w=packet.local_poses_c2w[index],
                keypoint_depth=torch.where(valid, depth, torch.full_like(depth, float("nan"))),
            )
        for index, frame in enumerate(frames):
            # Hosts keep their sky probability for their non-keyframes (the
            # per-frame copy is consumed when the keyframe's output is used).
            self._gate_host_sky[int(frame.frame_id)] = (
                packet.sky_prob[0, index].detach().cpu().float()
            )
        while len(self._gate_host_sky) > 32:
            self._gate_host_sky.pop(next(iter(self._gate_host_sky)))
        self._keyframe_gate_track_ready(force=False)
        scheduler.prune_hosts()

    def _keyframe_gate_track_ready(self, *, force: bool) -> None:
        """Pose-only tracking of queued non-keyframes whose host is registered."""

        scheduler = self.keyframe_scheduler
        assert scheduler is not None
        for item, host in scheduler.ready_nonkeyframes(force=force):
            if host is None or host.window_id is None:
                # The host keyframe never ran in a window (sequence tail): as
                # for unprocessed frames without gating, emit no output.
                scheduler.dropped_frame_ids.append(int(item.frame_id))
                self._gate_timestamps.pop(int(item.frame_id), None)
                continue
            record = scheduler.track_nonkeyframe(item, host)
            pose = scheduler.local_pose(record)
            if pose is None:
                # Interpolated later from the final keyframe poses; until then
                # report the host's window-local pose.
                pose = (
                    host.local_pose_c2w
                    if host is not None and host.local_pose_c2w is not None
                    else torch.eye(4, dtype=torch.float64)
                )
            frame_id = int(item.frame_id)
            self.pending_outputs[frame_id] = FrontendOutput(
                frame_id=frame_id,
                timestamp=float(self._gate_timestamps.pop(frame_id, 0.0)),
                pose_c2w=pose.detach().cpu().float(),
                relative_pose=None,
                pose_confidence=1.0 if record.mode == "pose_only" else 0.0,
                inverse_depth=None,
                depth_confidence=None,
                spherical_flow=None,
                keyframe_score=float(item.decision.score),
                is_keyframe=False,
                ba_residual=record.diagnostics.get("pose_only_median_residual_deg"),
                tracking_status=f"spherical_selfi_nonkeyframe_{record.mode}",
            )
            self._keyframe_gate_nonkeyframe_sky(frame_id, host, pose)

    def _keyframe_gate_nonkeyframe_sky(self, frame_id: int, host, pose: torch.Tensor) -> None:
        """Sky probability / mask of a non-keyframe: its host's, rotated into its camera."""

        probability = self._gate_host_sky.get(int(host.frame_id))
        if probability is None or host.local_pose_c2w is None:
            return
        host_rotation = host.local_pose_c2w[:3, :3].detach().cpu().double()
        frame_rotation = pose[:3, :3].detach().cpu().double()
        rotation = host_rotation.transpose(0, 1) @ frame_rotation
        rotated = rotate_erp_map(probability, rotation).clamp(0.0, 1.0)
        self.sky_prob_by_frame[int(frame_id)] = rotated
        self.sky_mask_by_frame[int(frame_id)] = rotated >= float(self.sky_threshold)

    def nonkeyframe_records(self) -> dict[int, Any]:
        """Non-keyframe pose records (empty unless keyframe gating is on)."""

        if self.keyframe_scheduler is None:
            return {}
        return dict(self.keyframe_scheduler.records)

    def keyframe_gate_summary(self) -> dict[str, Any] | None:
        scheduler = self.keyframe_scheduler
        if scheduler is None:
            return None
        records = list(scheduler.records.values())
        decided = len(scheduler.decisions)
        return {
            "mode": scheduler.mode,
            "frames": decided,
            "keyframes": len(scheduler.keyframe_ids),
            "keyframe_ratio": (len(scheduler.keyframe_ids) / decided) if decided else 0.0,
            "nonkeyframes_pose_only": sum(1 for r in records if r.mode == "pose_only"),
            "nonkeyframes_interpolated": sum(1 for r in records if r.mode == "interpolate"),
            "nonkeyframes_dropped": list(scheduler.dropped_frame_ids),
            "decisions": list(self.keyframe_gate_decisions),
            "nonkeyframe_diagnostics": [
                {"frame_id": int(r.frame_id), "host_frame_id": int(r.host_frame_id), "mode": r.mode, **r.diagnostics}
                for r in records
            ],
        }

    def track(self, frame: PanoFrame) -> FrontendOutput:
        if self.keyframe_scheduler is None:
            return self._track_window_frame(frame)
        frame_id = int(frame.frame_id)
        self._gate_timestamps[frame_id] = float(frame.timestamp)
        features = self._keyframe_gate_features(frame)
        decision = self.keyframe_scheduler.decide(
            frame_id,
            features,
            None if features is None else self._keyframe_gate_match,
        )
        self.keyframe_gate_decisions.append(decision.diagnostics())
        if decision.is_keyframe:
            self._gate_timestamps.pop(frame_id, None)
            return self._track_window_frame(frame)
        self._gate_keypoint_images.pop(frame_id, None)
        self._keyframe_gate_track_ready(force=False)
        self._emit_oldest(len(self.pending_outputs))
        pending = self.pending_outputs.get(frame_id)
        if pending is not None:
            return pending
        for output in reversed(self.ready_outputs):
            if int(output.frame_id) == frame_id:
                return output
        return self._pending_output(frame)

    def _track_window_frame(self, frame: PanoFrame) -> FrontendOutput:
        if self.joint_frame_sources_enabled:
            path = (frame.meta or {}).get("path")
            hw = (int(frame.image.shape[-2]), int(frame.image.shape[-1]))
            # amb3r_backend.joint_image_cache: keep the already-decoded
            # keyframe as uint8 on CPU (1.5 MB at 504x1008) instead of
            # re-decoding the file for every joint forward.  Quantisation is
            # exact for 8-bit sources (load_erp_image divides by 255).
            cached = None
            if path is None:
                cached = frame.image.detach().cpu().clone()
            elif self.joint_image_cache:
                cached = (
                    (ensure_chw_image(frame.image).detach().float().cpu().clamp(0.0, 1.0) * 255.0)
                    .round()
                    .to(torch.uint8)
                )
            self._joint_frame_sources[int(frame.frame_id)] = (
                None if path is None else str(path), hw, cached
            )
        self.frames.append(frame)
        while self.frame_buffer_start + len(self.frames) >= self.next_window_start + self.window_size:
            local_start = self.next_window_start - self.frame_buffer_start
            stop = local_start + self.window_size
            first_window = self.window_index == 0
            self._run_window(self.frames[local_start:stop])
            self.next_window_start += self.window_stride
            # The first window publishes every frame. Later windows publish
            # exactly ``stride`` unseen frames; overlap outputs remain owned by
            # the earlier window and are not emitted twice.  With keyframe
            # gating, non-keyframes tracked at the window end are published
            # too (every pending output is final once its window ran).
            self._emit_oldest(
                len(self.pending_outputs)
                if self.keyframe_scheduler is not None
                else (self.window_size if first_window else self.window_stride)
            )
            prune = self.next_window_start - self.frame_buffer_start
            if prune > 0:
                del self.frames[:prune]
                self.frame_buffer_start = self.next_window_start
        pending = self.pending_outputs.get(int(frame.frame_id))
        if pending is not None:
            return pending
        for output in reversed(self.ready_outputs):
            if int(output.frame_id) == int(frame.frame_id):
                return output
        return self._pending_output(frame)

    def pop_ready_outputs(self) -> list[FrontendOutput]:
        outputs = list(self.ready_outputs)
        self.ready_outputs.clear()
        return outputs

    def consume_local_ba_diagnostics(self) -> list[dict[str, Any]]:
        diagnostics = list(self._local_ba_diagnostics)
        self._local_ba_diagnostics.clear()
        return diagnostics

    def sky_mask_for_frame(
        self,
        frame_id: int,
        image_size: tuple[int, int] | None = None,
    ) -> torch.Tensor | None:
        if self.sky_geometry_only:
            self.sky_mask_by_frame.pop(int(frame_id), None)
            self.sky_prob_by_frame.pop(int(frame_id), None)
            return None
        mask = self.sky_mask_by_frame.pop(int(frame_id), None)
        if mask is None:
            return None
        self.sky_prob_by_frame.pop(int(frame_id), None)
        output = mask.detach().cpu().bool()
        if image_size is not None and tuple(output.shape[-2:]) != tuple(int(v) for v in image_size):
            output = erp_bilinear_resize(
                output.float().unsqueeze(0), tuple(int(v) for v in image_size)
            )[0] >= 0.5
        return output

    def sky_probability_for_frame(
        self,
        frame_id: int,
        image_size: tuple[int, int] | None = None,
    ) -> torch.Tensor | None:
        if self.sky_geometry_only:
            return None
        probability = self.sky_prob_by_frame.get(int(frame_id))
        if probability is None:
            return None
        output = probability.detach().cpu().float()
        if image_size is not None and tuple(output.shape[-2:]) != tuple(int(v) for v in image_size):
            output = erp_bilinear_resize(
                output.unsqueeze(0), tuple(int(v) for v in image_size)
            )[0]
        return output.clamp(0.0, 1.0)

    def flush(self) -> list[FrontendOutput]:
        absolute_end = self.frame_buffer_start + len(self.frames)
        remaining = absolute_end - self.next_window_start
        minimum_partial = (
            2
            if self.window_index == 0
            else max(2, self.expected_overlap + 1)
        )
        if remaining >= minimum_partial:
            local_start = self.next_window_start - self.frame_buffer_start
            partial = self.frames[local_start:]
            if self.window_index > 0:
                if self.last_window_frame_ids is None:
                    raise RuntimeError(
                        "Partial-window validation requires the previous window"
                    )
                expected = (
                    ()
                    if self.expected_overlap == 0
                    else self.last_window_frame_ids[-self.expected_overlap :]
                )
                actual = tuple(
                    int(frame.frame_id)
                    for frame in partial[: self.expected_overlap]
                )
                if actual != expected:
                    raise RuntimeError(
                        "Partial spherical window does not preserve the configured "
                        f"{self.expected_overlap}-frame overlap: "
                        f"expected {expected}, got {actual}"
                    )
            self._run_window(partial)
            self.next_window_start = absolute_end
            self.frames.clear()
            self.frame_buffer_start = absolute_end
        if self.keyframe_scheduler is not None:
            # Remaining non-keyframes: hosts that never ran fall back to
            # interpolation between the final keyframe poses.
            self._keyframe_gate_track_ready(force=True)
        self._emit_oldest(len(self.pending_outputs))
        return self.pop_ready_outputs()


def build_spherical_selfi_frontend_from_config(config: dict[str, Any]) -> SphericalSelfiWindowFrontend:
    return SphericalSelfiWindowFrontend(config)
