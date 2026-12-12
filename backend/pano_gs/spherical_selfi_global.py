"""Coordinator for window Sim(3), panorama loops, and the single explicit map."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
import math
import time
from typing import Any, Callable
import warnings

import torch

from system.runtime_stage_profile import measure_stage

from frontend.pano_droid.spherical_camera import bearing_to_erp_pixel
from frontend.pano_vggt.alignment import SubmapAligner
from frontend.spherical_selfi.bow_place_recognition import (
    BowVerificationConfig,
    BowVocabulary,
    PanoramaBowPlaceRecognizer,
)
from frontend.spherical_selfi.panorama_loop import PanoramaLoopDetector
from frontend.spherical_selfi.window_packet import (
    BoundaryMatchBlock,
    ChunkStrideMatchBlock,
    LocalGaussianWindowPacket,
    chunk_stride_matches_from_cache,
)
from geometry.pose import invert_c2w
from geometry.panorama_loop_contracts import (
    DenseSphericalLoopMeasurement,
    LoopPoseMeasurement,
    PanoramaLoopVerification,
)
from geometry.spherical_pseudo_correspondence import sample_joint_valid_fibonacci_uv
from geometry.spherical_erp import erp_pixel_to_unit_ray, sample_erp_with_wrap
from geometry.sim3 import (
    apply_sim3,
    apply_sim3_to_c2w,
    canonicalize_c2w,
    canonicalize_sim3,
    project_rotation_to_so3,
    rebase_c2w_to_sim3_anchor,
    sim3_components,
    sim3_exp,
    sim3_from_components,
    sim3_identity,
    sim3_inverse,
    sim3_log,
    weighted_umeyama,
)
from backend.pano_gs.pose_param import so3_log
from frontend.pano_droid.spherical_ba import so3_exp
from models.spherical_selfi_stage3_ba import build_stage3_match_cache
from models.spherical_voxel_anchor_refiner import voxelize_per_pixel_gaussians

from .adapter import PanoRenderCamera, PFGS360Renderer
from . import fusion_v2 as fusion_v2_ops
from .fusion_v2 import (
    FusionV2Config,
    MultiViewConsistencyConfig,
    WorldVoxelFusionConfig,
)
from .mapper import PanoGaussianMap, PanoGaussianMapper
from .sky_sphere import SkySphereCameraBoundaryError
from .sim3_graph import (
    CoincidentPanoramaFactor,
    DenseSphericalFactorBlock,
    GlobalSim3FactorGraph,
    Sim3GraphEdge,
    Sim3GraphOptimizeResult,
    s2_log_tangent_coordinates,
)
from . import innovation_gate as innovation_ops
from . import amb3r_backend as amb3r_ops
from .amb3r_backend import amb3r_backend_config
from .factor_whitening import (
    FactorWhitener,
    WhiteningConfig,
    compressed_summary_sqrt_information,
    fuse_log_scales,
    psd_sqrt_information,
    sim3_adjoint,
    sim3_fit_covariance,
    whitened_point_statistics,
)
from . import structure_ba as structure_ba_ops
from .structure_ba import (
    KeyframeGraphConfig,
    KeyframeWindowSpec,
    SharedFrameLink,
    StructureBAConfig,
    StructureBASolver,
    StructureProblem,
    StructureTrackBlock,
)
from .stage2_global_fusion import (
    ExistingAnchorEvidenceUpdate,
    PreparedPacketFusion,
    Stage2GlobalMapFusion,
)


@dataclass
class GlobalWindowBackendResult:
    window_id: int
    aligned: bool
    loop_accepted: int
    graph: Sim3GraphOptimizeResult | None
    fusion: dict[str, int | float]
    correction: dict[str, int]
    map_optimization: dict[str, float]
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FrameGeometryUpdate:
    """Private global-geometry update for one frontend frame."""

    frame_id: int
    pose_c2w: torch.Tensor
    depth_scale: float
    owner_window_id: int
    depth_owner_window_id: int
    pose_owner_node_id: int | None = None
    depth_scales_by_window: dict[int, float] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class FrameGeometryUpdateBatch:
    """Atomic private snapshot of every admitted frame geometry."""

    revision: int
    complete_snapshot: bool
    updates: dict[int, FrameGeometryUpdate]
    affected_node_ids: tuple[int, ...] = ()
    reason: str = "geometry_refresh"


@dataclass(frozen=True)
class PoseStateCandidate:
    """One fully materialized canonical pose state awaiting transaction commit."""

    revision: int
    reason: str
    affected_node_ids: tuple[int, ...]
    affected_frame_ids: tuple[int, ...]
    affected_window_ids: tuple[int, ...]
    affected_submap_ids: tuple[int, ...]
    frame_global_poses: dict[int, torch.Tensor]
    window_transforms: dict[int, torch.Tensor]
    packet_variant_count: int


@dataclass(frozen=True)
class PoseStateConsistencyReport:
    """Hard consistency check across canonical state and all derived caches."""

    candidate_revision: int
    committed_revision: int
    accepted: bool
    frame_count: int
    packet_variant_count: int
    submap_transform_count: int
    lazy_owner_count: int
    mapper_pose_count: int
    max_matrix_error: float
    max_rotation_error_deg: float
    max_center_error: float
    max_submap_matrix_error: float
    max_lazy_owner_matrix_error: float
    max_mapper_matrix_error: float
    non_finite_count: int
    revision_mismatch_count: int
    reason: str

    def as_diagnostics(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "mode": "canonical_pose_state_consistency",
            "accepted": bool(self.accepted),
            "candidate_revision": int(self.candidate_revision),
            "committed_revision": int(self.committed_revision),
            "frame_count": int(self.frame_count),
            "packet_variant_count": int(self.packet_variant_count),
            "submap_transform_count": int(self.submap_transform_count),
            "lazy_owner_count": int(self.lazy_owner_count),
            "mapper_pose_count": int(self.mapper_pose_count),
            "max_matrix_error": float(self.max_matrix_error),
            "max_rotation_error_deg": float(self.max_rotation_error_deg),
            "max_center_error": float(self.max_center_error),
            "max_submap_matrix_error": float(self.max_submap_matrix_error),
            "max_lazy_owner_matrix_error": float(
                self.max_lazy_owner_matrix_error
            ),
            "max_mapper_matrix_error": float(
                self.max_mapper_matrix_error
            ),
            "non_finite_count": int(self.non_finite_count),
            "revision_mismatch_count": int(
                self.revision_mismatch_count
            ),
            "reason": str(self.reason),
        }


@dataclass(frozen=True)
class ChunkStrideHoldout:
    source: int
    target: int
    edge_type: str
    source_bearing: torch.Tensor
    target_bearing: torch.Tensor
    source_depth: torch.Tensor
    target_depth: torch.Tensor
    initial_angular_median_deg: float
    initial_relative_depth_median: float


FULL_SIM3_BACKEND_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    # Map registration as a Sim3/SE3 edge from the previous chain node
    # ("previous") instead of an absolute root edge ("root"): absolute edges
    # pin every node to the (drifted) map it was registered against and
    # fight later loop corrections.
    "map_anchor_reference": "previous",
    # Keep the keyframe-level structure BA's per-frame poses (written back to
    # the frames' owner-local poses) instead of averaging them away.
    "persist_keyframe_poses": True,
    # BoW loop Sim(3) scale is checked against the graph-predicted relative
    # window scale s_t / s_s (window-local units differ by up to ~10x).
    "loop_relative_scale_gate": True,
    "loop_max_relative_scale_change": 1.5,
    # Innovation-gate chain links get the calibrated Sim(3) systematic floor
    # of the unified whitening (the loop measurement already has it).
    "link_systematic_floor": True,
    # Global LM over every window node after a committed loop and at
    # finalize; frozen submaps enter through their whitened summaries, which
    # re-optimizes the submap seams with whitened information.
    "global_optimize_after_loop": True,
    "global_optimize_at_finalize": True,
    "global_iterations": 20,
    "global_pcg_iterations": 256,
    # Redundant Span-2 dense edges (window k-2 -> window k).
    "span2_edges": True,
}


def _full_sim3_backend_config(config: Any) -> dict[str, Any]:
    payload = dict(config or {})
    unknown = sorted(set(payload) - set(FULL_SIM3_BACKEND_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown full_sim3_backend keys: {unknown}")
    merged = {**FULL_SIM3_BACKEND_DEFAULTS, **payload}
    merged["enabled"] = bool(merged["enabled"])
    if str(merged["map_anchor_reference"]) not in {"previous", "root"}:
        raise ValueError("full_sim3_backend.map_anchor_reference must be 'previous' or 'root'")
    if not float(merged["loop_max_relative_scale_change"]) >= 1.0:
        raise ValueError("full_sim3_backend.loop_max_relative_scale_change must be >= 1")
    for key in ("global_iterations", "global_pcg_iterations"):
        if int(merged[key]) < 1:
            raise ValueError(f"full_sim3_backend.{key} must be >= 1")
    return merged


def _json_safe(value: Any) -> Any:
    """Plain JSON types for diagnostics (tensors become lists / floats)."""

    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def chi_square_quantile(probability: float, dof: int) -> float:
    """Wilson-Hilferty approximation of the chi-square quantile.

    Accurate to ~0.3% for dof >= 3 at p in [0.9, 0.999]; avoids a SciPy
    dependency so the commit gate is identical across environments.
    """

    from statistics import NormalDist

    p = min(max(float(probability), 1.0e-6), 1.0 - 1.0e-9)
    k = max(1, int(dof))
    z = NormalDist().inv_cdf(p)
    term = 1.0 - 2.0 / (9.0 * k) + z * math.sqrt(2.0 / (9.0 * k))
    return float(k * max(term, 0.0) ** 3)


@dataclass
class HierarchicalSubmapRecord:
    """One bounded local graph represented by a global Sim(3) node."""

    submap_id: int
    anchor_node_id: int
    window_ids: list[int] = field(default_factory=list)
    boundary_node_ids: list[int] = field(default_factory=list)
    local_window_transforms: dict[int, torch.Tensor] = field(default_factory=dict)
    local_boundary_transforms: dict[int, torch.Tensor] = field(default_factory=dict)
    frozen: bool = False
    compressed_dense_factors: int = 0


@dataclass(frozen=True)
class RenderedSharedFrame:
    depth: torch.Tensor
    alpha: torch.Tensor
    anchor_visibility: torch.Tensor
    render_seconds: float


@dataclass(frozen=True)
class OverlapFrameGeometry:
    """Same-frame geometry expressed in the previous/current chunk anchors."""

    frame_id: int
    previous_index: int
    current_index: int
    bearing: torch.Tensor
    uv: torch.Tensor
    previous_depth: torch.Tensor
    current_depth: torch.Tensor
    previous_points: torch.Tensor
    current_points: torch.Tensor
    previous_pose: torch.Tensor
    current_pose: torch.Tensor
    holdout_mask: torch.Tensor
    previous_render: RenderedSharedFrame | None = None
    current_render: RenderedSharedFrame | None = None
    previous_valid_image: torch.Tensor | None = None
    current_valid_image: torch.Tensor | None = None
    sky_union_image: torch.Tensor | None = None


@dataclass(frozen=True)
class KnownPoseBridgeFrame:
    """One overlap frame linking a local whole-chunk map to the global map."""

    frame_id: int
    previous_index: int
    current_index: int
    bearing: torch.Tensor
    uv: torch.Tensor
    global_depth: torch.Tensor
    current_depth: torch.Tensor
    source_depth_previous_owner: torch.Tensor
    previous_local_pose: torch.Tensor
    current_local_pose: torch.Tensor
    known_global_pose: torch.Tensor
    holdout_mask: torch.Tensor
    inlier_mask: torch.Tensor
    global_render: RenderedSharedFrame
    previous_render: RenderedSharedFrame
    current_render: RenderedSharedFrame
    global_valid_image: torch.Tensor
    current_valid_image: torch.Tensor
    global_previous_consistency_image: torch.Tensor
    sky_union_image: torch.Tensor
    global_previous_consistency_ratio: float


@dataclass(frozen=True)
class KnownPoseBridgeSolution:
    packet: LocalGaussianWindowPacket
    owner_transform: torch.Tensor
    relative_measurement: torch.Tensor
    diagnostics: dict[str, Any]


class SphericalSelfiGlobalBackend:
    # Class-level defaults keep instrumentation/evaluation hooks inert for
    # instances built without ``__init__`` (e.g. focused unit tests).
    stage_profiler = None
    heldout_selector = None
    _MAP_TRANSACTION_METADATA = (
        "_anchor_level",
        "_anchor_voxel_size",
        "_anchor_grid_coord",
        "_anchor_obs_count",
        "_anchor_conf_accum",
        "_anchor_birth_frame",
        "_anchor_last_seen_kf",
        "_anchor_last_update_kf_ord",
        "_anchor_source_window_id",
        "_anchor_source_frame_start",
        "_anchor_source_frame_end",
        "_anchor_inlier_obs",
        "_anchor_outlier_obs",
        "_anchor_owner_window_id",
        "_anchor_quality",
        "_anchor_visibility_count",
        "_anchor_render_error_ema",
        "_anchor_depth_selected_levels",
    )

    def __init__(
        self,
        gaussian_map: PanoGaussianMap,
        *,
        mapper: PanoGaussianMapper | None = None,
        renderer: PFGS360Renderer | None = None,
        pose_canonicalized_packet_refiner: (
            Callable[[LocalGaussianWindowPacket], LocalGaussianWindowPacket]
            | None
        ) = None,
        packet_refiner_release: Callable[[int], None] | None = None,
        config: dict[str, Any] | None = None,
        loop_keypoint_matcher: Callable[..., Any] | None = None,
        joint_geometry_forward: Callable[..., Any] | None = None,
    ) -> None:
        self.map = gaussian_map
        self.mapper = mapper
        self.renderer = renderer if renderer is not None else getattr(mapper, "renderer", None)
        self.pose_canonicalized_packet_refiner = (
            pose_canonicalized_packet_refiner
        )
        self.packet_refiner_release = packet_refiner_release
        self.config = dict(config or {})
        # Optional instrumentation / evaluation hooks injected by the system
        # driver.  ``None`` keeps the legacy behavior exactly.
        self.stage_profiler = None
        self.heldout_selector = None
        graph_cfg = dict(self.config.get("global_graph", {}) or {})
        self.global_graph_optimization_enabled = bool(
            graph_cfg.get("optimization_enabled", True)
        )
        loop_cfg = dict(self.config.get("loop_closure", {}) or {})
        # loop_closure.enabled (default true): false skips loop retrieval and
        # verification entirely (w/o-loop-closure ablation); periodic
        # cross-window optimization is unaffected.
        self.loop_closure_enabled = bool(loop_cfg.get("enabled", True))
        descriptor_cfg = dict(loop_cfg.get("descriptor", {}) or {})
        retrieval_cfg = dict(loop_cfg.get("retrieval", {}) or {})
        verification_cfg = dict(loop_cfg.get("verification", {}) or {})
        robust_loop_cfg = dict(self.config.get("robust_loop", {}) or {})
        hierarchical_cfg = dict(self.config.get("hierarchical_submaps", {}) or {})
        fusion_cfg = dict(self.config.get("voxel_fusion", {}) or {})
        optimize_cfg = dict(self.config.get("map_optimization", {}) or {})
        lazy_map_cfg = dict(optimize_cfg.get("lazy_submap_transforms", {}) or {})
        validation_cfg = dict(self.config.get("geometry_validation", {}) or {})
        seam_check_cfg = dict(
            self.config.get("post_optimization_seam_check", {}) or {}
        )
        rendered_alignment_cfg = dict(
            self.config.get("rendered_overlap_alignment", {}) or {}
        )
        insertion_dedup_cfg = dict(self.config.get("insertion_dedup", {}) or {})
        insertion_depth_gate_cfg = dict(
            self.config.get("insertion_depth_gate", {}) or {}
        )
        error_prune_cfg = dict(
            self.config.get("error_gaussian_prune", {}) or {}
        )
        self.enabled = bool(self.config.get("enabled", False))
        self.voxel_anchor_refiner_enabled = bool(
            self.config.get("_voxel_anchor_refiner_enabled", False)
        )
        self.rendered_overlap_alignment_enabled = bool(
            rendered_alignment_cfg.get("enabled", False)
        )
        self.rendered_overlap_alignment_mode = str(
            rendered_alignment_cfg.get("mode", "shared_frame_scale_only")
        ).strip().lower()
        if (
            self.rendered_overlap_alignment_enabled
            and self.rendered_overlap_alignment_mode
            not in {
                "shared_frame_scale_only",
                "two_frame_scale_pose",
                "two_frame_full_sim3",
                "two_frame_pointmap_full_sim3",
                "two_frame_global_map_full_sim3",
                "two_frame_bridge_depth_scale",
                "two_frame_bridge_pose_scale",
            }
        ):
            raise ValueError(
                "rendered_overlap_alignment.mode must be "
                "'shared_frame_scale_only', 'two_frame_scale_pose', "
                "'two_frame_full_sim3', 'two_frame_pointmap_full_sim3', "
                "'two_frame_global_map_full_sim3', "
                "'two_frame_bridge_depth_scale', or 'two_frame_bridge_pose_scale'"
            )
        self.two_frame_known_pose_bridge_enabled = (
            self.rendered_overlap_alignment_enabled
            and self.rendered_overlap_alignment_mode
            in {
                "two_frame_bridge_depth_scale",
                "two_frame_bridge_pose_scale",
            }
        )
        self.two_frame_bridge_depth_scale_enabled = (
            self.rendered_overlap_alignment_mode
            == "two_frame_bridge_depth_scale"
        )
        self.two_frame_bridge_pose_scale_enabled = (
            self.rendered_overlap_alignment_mode
            == "two_frame_bridge_pose_scale"
        )
        self.two_frame_overlap_enabled = (
            self.rendered_overlap_alignment_enabled
            and self.rendered_overlap_alignment_mode
            in {
                "two_frame_scale_pose",
                "two_frame_full_sim3",
                "two_frame_pointmap_full_sim3",
                "two_frame_global_map_full_sim3",
                "two_frame_bridge_depth_scale",
                "two_frame_bridge_pose_scale",
            }
        )
        self.two_frame_full_sim3_enabled = (
            self.two_frame_overlap_enabled
            and self.rendered_overlap_alignment_mode == "two_frame_full_sim3"
        )
        self.two_frame_pointmap_full_sim3_enabled = (
            self.two_frame_overlap_enabled
            and self.rendered_overlap_alignment_mode
            == "two_frame_pointmap_full_sim3"
        )
        self.two_frame_global_map_full_sim3_enabled = (
            self.two_frame_overlap_enabled
            and self.rendered_overlap_alignment_mode
            == "two_frame_global_map_full_sim3"
        )
        self.two_frame_chunk_full_sim3_enabled = (
            self.two_frame_pointmap_full_sim3_enabled
            or self.two_frame_global_map_full_sim3_enabled
        )
        self.two_frame_scale_pose_enabled = (
            self.two_frame_overlap_enabled
            and self.rendered_overlap_alignment_mode == "two_frame_scale_pose"
        )
        self.rendered_alignment_acceptance_policy = str(
            rendered_alignment_cfg.get("acceptance_policy", "strict")
        ).strip().lower()
        allowed_acceptance_policies = (
            {"strict", "diagnostics_only"}
            if self.two_frame_chunk_full_sim3_enabled
            else {"strict"}
        )
        if (
            self.rendered_overlap_alignment_enabled
            and self.rendered_alignment_acceptance_policy
            not in allowed_acceptance_policies
        ):
            raise ValueError(
                "Unsupported rendered_overlap_alignment.acceptance_policy "
                f"{self.rendered_alignment_acceptance_policy!r} for mode "
                f"{self.rendered_overlap_alignment_mode!r}"
            )
        self.rendered_alignment_min_points = max(
            3, int(rendered_alignment_cfg.get("min_points", 256))
        )
        self.rendered_alignment_max_points = max(
            self.rendered_alignment_min_points,
            int(rendered_alignment_cfg.get("max_points", 4096)),
        )
        self.rendered_alignment_min_points_per_frame = max(
            3,
            int(
                rendered_alignment_cfg.get(
                    "min_points_per_frame",
                    self.rendered_alignment_min_points,
                )
            ),
        )
        self.rendered_alignment_max_points_per_frame = max(
            self.rendered_alignment_min_points_per_frame,
            int(
                rendered_alignment_cfg.get(
                    "max_points_per_frame",
                    max(1, self.rendered_alignment_max_points // 2),
                )
            ),
        )
        self.rendered_alignment_alpha_threshold = float(
            rendered_alignment_cfg.get("alpha_threshold", 0.05)
        )
        self.rendered_alignment_min_confidence = float(
            rendered_alignment_cfg.get("min_confidence", 0.05)
        )
        self.rendered_alignment_min_inlier_ratio = float(
            rendered_alignment_cfg.get("min_inlier_ratio", 0.35)
        )
        self.rendered_alignment_max_median_relative_error = float(
            rendered_alignment_cfg.get("max_median_relative_error", 0.10)
        )
        self.rendered_alignment_max_scale_change = float(
            rendered_alignment_cfg.get("max_scale_change", 2.5)
        )
        self.rendered_alignment_irls_iterations = max(
            1, int(rendered_alignment_cfg.get("irls_iterations", 5))
        )
        self.rendered_alignment_holdout_stride = max(
            2, int(rendered_alignment_cfg.get("holdout_stride", 5))
        )
        self.rendered_alignment_covariance_min_ratio = float(
            rendered_alignment_cfg.get("covariance_min_ratio", 1.0e-4)
        )
        self.rendered_alignment_max_rotation_correction_deg = float(
            rendered_alignment_cfg.get("max_rotation_correction_deg", 10.0)
        )
        self.rendered_alignment_max_translation_correction = float(
            rendered_alignment_cfg.get("max_translation_correction", 1.0)
        )
        self.rendered_alignment_max_shared_rotation_error_deg = float(
            rendered_alignment_cfg.get("max_shared_rotation_error_deg", 2.0)
        )
        self.rendered_alignment_max_shared_center_error = float(
            rendered_alignment_cfg.get("max_shared_center_error", 0.15)
        )
        self.rendered_alignment_global_map_consistency_error = float(
            rendered_alignment_cfg.get(
                "global_map_consistency_max_relative_error", 0.15
            )
        )
        self.rendered_alignment_global_map_min_consistency_ratio = float(
            rendered_alignment_cfg.get("global_map_min_consistency_ratio", 0.35)
        )
        self.rendered_alignment_pose_baseline_min = float(
            rendered_alignment_cfg.get("pose_baseline_min", 1.0e-3)
        )
        # Optional guard for two_frame_global_map_full_sim3: reject the
        # global-map scale anchor when its absolute scale disagrees with the
        # chained overlap point-map Sim(3) by more than this |log| ratio and
        # use the existing point-map fallback instead.  ``None`` (default)
        # keeps the unguarded behaviour.
        raw_scale_guard = rendered_alignment_cfg.get(
            "global_map_max_pointmap_log_scale_difference", None
        )
        self.global_map_max_pointmap_log_scale_difference: float | None = (
            None if raw_scale_guard is None else float(raw_scale_guard)
        )
        if self.global_map_max_pointmap_log_scale_difference is not None and not (
            math.isfinite(self.global_map_max_pointmap_log_scale_difference)
            and self.global_map_max_pointmap_log_scale_difference > 0.0
        ):
            raise ValueError(
                "rendered_overlap_alignment."
                "global_map_max_pointmap_log_scale_difference must be positive or null"
            )
        # Cross-window scale source for two_frame_global_map_full_sim3.
        # ``map`` (default): the rendered global map fits the full Sim(3) and
        # pins each window's scale.  ``pointmap_chain``: the scale comes only
        # from the overlap point-map chain (robust median of per-sample log
        # depth ratios between the two windows' predictions of the shared
        # frames); the rendered map fits SE(3) with that scale fixed and its
        # graph anchor constrains SE(3) only.  The map, a function of earlier
        # estimates, then never feeds back into scale, so the multiplicative
        # collapse of biased render depth cannot occur by construction.
        self.cross_window_scale_source = str(
            rendered_alignment_cfg.get("scale_source", "map")
        ).strip().lower()
        if self.cross_window_scale_source not in {"map", "pointmap_chain"}:
            raise ValueError(
                "rendered_overlap_alignment.scale_source must be 'map' or "
                "'pointmap_chain'"
            )
        self.pointmap_chain_scale = self.cross_window_scale_source == "pointmap_chain"
        if self.pointmap_chain_scale and not self.two_frame_global_map_full_sim3_enabled:
            raise ValueError(
                "rendered_overlap_alignment.scale_source=pointmap_chain requires "
                "mode=two_frame_global_map_full_sim3"
            )
        if (
            self.pointmap_chain_scale
            and self.global_map_max_pointmap_log_scale_difference is not None
        ):
            raise ValueError(
                "scale_source=pointmap_chain never lets the map set scale; "
                "global_map_max_pointmap_log_scale_difference must be null"
            )
        # SE(3) information of the map anchor, keyed by target window.
        self._chain_scale_anchor_information: dict[int, torch.Tensor] = {}
        self.post_refiner_scale_recheck_enabled = bool(
            rendered_alignment_cfg.get("post_refiner_scale_recheck", True)
        )
        self.post_refiner_scale_rerun_threshold = float(
            rendered_alignment_cfg.get("post_refiner_scale_rerun_threshold", 0.02)
        )
        self.post_refiner_scale_max_relative_change = float(
            rendered_alignment_cfg.get("post_refiner_scale_max_relative_change", 0.10)
        )
        if self.two_frame_chunk_full_sim3_enabled:
            per_frame_capacity = min(
                self.rendered_alignment_max_points_per_frame,
                self.rendered_alignment_max_points // 2,
            )
            if per_frame_capacity < self.rendered_alignment_min_points_per_frame:
                raise ValueError(
                    "two_frame_pointmap_full_sim3 point limits cannot satisfy "
                    "min_points_per_frame for both overlap frames"
                )
            if 2 * per_frame_capacity < self.rendered_alignment_min_points:
                raise ValueError(
                    "two_frame_pointmap_full_sim3 point limits cannot satisfy "
                    "the total min_points threshold"
                )
        if not 0.0 <= self.rendered_alignment_alpha_threshold <= 1.0:
            raise ValueError(
                "rendered_overlap_alignment.alpha_threshold must be in [0, 1]"
            )
        if not 0.0 <= self.rendered_alignment_min_confidence <= 1.0:
            raise ValueError(
                "rendered_overlap_alignment.min_confidence must be in [0, 1]"
            )
        if not 0.0 <= self.rendered_alignment_min_inlier_ratio <= 1.0:
            raise ValueError(
                "rendered_overlap_alignment.min_inlier_ratio must be in [0, 1]"
            )
        if (
            not math.isfinite(
                self.rendered_alignment_max_median_relative_error
            )
            or self.rendered_alignment_max_median_relative_error < 0.0
        ):
            raise ValueError(
                "rendered_overlap_alignment.max_median_relative_error must be non-negative"
            )
        if (
            not math.isfinite(self.rendered_alignment_max_scale_change)
            or self.rendered_alignment_max_scale_change < 1.0
        ):
            raise ValueError(
                "rendered_overlap_alignment.max_scale_change must be at least 1"
            )
        if (
            not math.isfinite(self.rendered_alignment_covariance_min_ratio)
            or self.rendered_alignment_covariance_min_ratio < 0.0
        ):
            raise ValueError(
                "rendered_overlap_alignment.covariance_min_ratio must be non-negative"
            )
        if (
            not math.isfinite(
                self.rendered_alignment_max_rotation_correction_deg
            )
            or self.rendered_alignment_max_rotation_correction_deg < 0.0
        ):
            raise ValueError(
                "rendered_overlap_alignment.max_rotation_correction_deg "
                "must be non-negative"
            )
        if (
            not math.isfinite(
                self.rendered_alignment_max_translation_correction
            )
            or self.rendered_alignment_max_translation_correction < 0.0
        ):
            raise ValueError(
                "rendered_overlap_alignment.max_translation_correction "
                "must be non-negative"
            )
        if (
            not math.isfinite(
                self.rendered_alignment_max_shared_rotation_error_deg
            )
            or self.rendered_alignment_max_shared_rotation_error_deg < 0.0
        ):
            raise ValueError(
                "rendered_overlap_alignment.max_shared_rotation_error_deg "
                "must be non-negative"
            )
        if (
            not math.isfinite(self.rendered_alignment_max_shared_center_error)
            or self.rendered_alignment_max_shared_center_error < 0.0
        ):
            raise ValueError(
                "rendered_overlap_alignment.max_shared_center_error "
                "must be non-negative"
            )
        if not (
            math.isfinite(self.rendered_alignment_global_map_consistency_error)
            and self.rendered_alignment_global_map_consistency_error >= 0.0
        ):
            raise ValueError(
                "rendered_overlap_alignment."
                "global_map_consistency_max_relative_error must be non-negative"
            )
        if not 0.0 <= self.rendered_alignment_global_map_min_consistency_ratio <= 1.0:
            raise ValueError(
                "rendered_overlap_alignment.global_map_min_consistency_ratio "
                "must be in [0, 1]"
            )
        if not (
            math.isfinite(self.rendered_alignment_pose_baseline_min)
            and self.rendered_alignment_pose_baseline_min > 0.0
        ):
            raise ValueError(
                "rendered_overlap_alignment.pose_baseline_min must be positive"
            )
        if not (
            0.0 <= self.post_refiner_scale_rerun_threshold
            <= self.post_refiner_scale_max_relative_change
        ):
            raise ValueError(
                "post-refiner scale thresholds must satisfy "
                "0 <= rerun_threshold <= max_relative_change"
            )
        self.rendered_alignment_failure_policy = str(
            rendered_alignment_cfg.get("failure_policy", "error")
        ).strip().lower()
        allowed_failure_policies = (
            {"error"}
            if self.two_frame_chunk_full_sim3_enabled
            else (
                {"error", "scale_pose_then_error"}
                if self.two_frame_overlap_enabled
                else {"error"}
            )
        )
        if self.rendered_overlap_alignment_enabled and (
            self.rendered_alignment_failure_policy
            not in allowed_failure_policies
        ):
            raise ValueError(
                "Unsupported rendered_overlap_alignment.failure_policy for "
                f"mode {self.rendered_overlap_alignment_mode!r}"
            )
        self.insertion_dedup_enabled = bool(
            insertion_dedup_cfg.get("enabled", False)
        )
        self.insertion_dedup_visible_only = bool(
            insertion_dedup_cfg.get("visible_only", True)
        )
        self.insertion_dedup_same_level_only = bool(
            insertion_dedup_cfg.get("same_level_only", True)
        )
        self.insertion_dedup_radius_voxels = float(
            insertion_dedup_cfg.get("radius_voxels", 1.0)
        )
        if self.insertion_dedup_enabled and (
            not math.isfinite(self.insertion_dedup_radius_voxels)
            or self.insertion_dedup_radius_voxels <= 0.0
        ):
            raise ValueError("insertion_dedup.radius_voxels must be positive")
        self.insertion_dedup_compare_existing_only = bool(
            insertion_dedup_cfg.get("compare_existing_only", True)
        )
        self.insertion_dedup_permanent_drop = bool(
            insertion_dedup_cfg.get("permanent_drop", True)
        )
        self.insertion_dedup_update_existing_statistics = bool(
            insertion_dedup_cfg.get("update_existing_statistics", True)
        )
        self.insertion_dedup_require_new_frame_support = bool(
            insertion_dedup_cfg.get("require_new_frame_support", False)
        )
        self.insertion_dedup_max_new_gaussians_per_chunk = max(
            0,
            int(insertion_dedup_cfg.get("max_new_gaussians_per_chunk", 0)),
        )
        self.insertion_dedup_coverage_coarse_cell_size = float(
            insertion_dedup_cfg.get("coverage_coarse_cell_size", 0.64)
        )
        self.insertion_dedup_log_posthash_coverage = bool(
            insertion_dedup_cfg.get("log_posthash_coverage", False)
        )
        self.insertion_depth_gate_enabled = bool(
            insertion_depth_gate_cfg.get("enabled", False)
        )
        self.insertion_depth_gate_relative_threshold = float(
            insertion_depth_gate_cfg.get("relative_threshold", 0.15)
        )
        self.insertion_depth_gate_alpha_threshold = float(
            insertion_depth_gate_cfg.get("alpha_threshold", 0.05)
        )
        if self.insertion_depth_gate_enabled:
            if not self.insertion_dedup_enabled:
                raise ValueError(
                    "insertion_depth_gate requires insertion_dedup.enabled=true"
                )
            if not self.insertion_dedup_require_new_frame_support:
                raise ValueError(
                    "insertion_depth_gate requires "
                    "insertion_dedup.require_new_frame_support=true"
                )
            if (
                not math.isfinite(self.insertion_depth_gate_relative_threshold)
                or self.insertion_depth_gate_relative_threshold <= 0.0
            ):
                raise ValueError(
                    "insertion_depth_gate.relative_threshold must be positive"
                )
            if (
                not math.isfinite(self.insertion_depth_gate_alpha_threshold)
                or not 0.0 <= self.insertion_depth_gate_alpha_threshold <= 1.0
            ):
                raise ValueError(
                    "insertion_depth_gate.alpha_threshold must be in [0, 1]"
                )
        self.error_gaussian_prune_enabled = bool(
            error_prune_cfg.get("enabled", False)
        )
        self.error_gaussian_prune_relative_threshold = float(
            error_prune_cfg.get("relative_depth_threshold", 0.15)
        )
        self.error_gaussian_prune_alpha_threshold = float(
            error_prune_cfg.get("alpha_threshold", 0.05)
        )
        self.error_gaussian_prune_min_depth_confidence = float(
            error_prune_cfg.get("min_depth_confidence", 0.05)
        )
        self.error_gaussian_prune_responsibility_threshold = float(
            error_prune_cfg.get("responsibility_threshold", 0.8)
        )
        self.error_gaussian_prune_min_replacement_hits = max(
            1, int(error_prune_cfg.get("min_replacement_hits", 2))
        )
        self.error_gaussian_prune_require_query = bool(
            error_prune_cfg.get("require_query_attribution", True)
        )
        if self.error_gaussian_prune_enabled:
            if not self.insertion_depth_gate_enabled:
                raise ValueError(
                    "error_gaussian_prune requires insertion_depth_gate.enabled=true"
                )
            if self.renderer is None:
                raise ValueError("error_gaussian_prune requires a renderer")
            if not self.error_gaussian_prune_require_query:
                raise ValueError(
                    "error_gaussian_prune requires query attribution; center-projection fallback is unsupported"
                )
            for name, value in (
                ("relative_depth_threshold", self.error_gaussian_prune_relative_threshold),
                ("alpha_threshold", self.error_gaussian_prune_alpha_threshold),
                ("min_depth_confidence", self.error_gaussian_prune_min_depth_confidence),
                ("responsibility_threshold", self.error_gaussian_prune_responsibility_threshold),
            ):
                if not math.isfinite(value) or value < 0.0 or (
                    name != "relative_depth_threshold" and value > 1.0
                ):
                    raise ValueError(f"error_gaussian_prune.{name} is invalid")
            if self.error_gaussian_prune_relative_threshold <= 0.0:
                raise ValueError(
                    "error_gaussian_prune.relative_depth_threshold must be positive"
                )
        if self.insertion_dedup_max_new_gaussians_per_chunk > 0 and (
            not math.isfinite(self.insertion_dedup_coverage_coarse_cell_size)
            or self.insertion_dedup_coverage_coarse_cell_size <= 0.0
        ):
            raise ValueError(
                "insertion_dedup.coverage_coarse_cell_size must be positive"
            )
        if self.insertion_dedup_enabled and not all(
            (
                self.insertion_dedup_visible_only,
                self.insertion_dedup_same_level_only,
                self.insertion_dedup_compare_existing_only,
                self.insertion_dedup_permanent_drop,
            )
        ):
            raise ValueError(
                "The supported insertion_dedup mode requires visible_only, "
                "same_level_only, compare_existing_only, and permanent_drop"
            )
        self.node_mode = str(graph_cfg.get("node_mode", "window_anchor")).lower()
        if self.node_mode not in {
            "window_anchor",
            "boundary_frame",
            "chunk_first_stride",
            "keyframe_sim3",
        }:
            raise ValueError(
                "global_graph.node_mode must be 'window_anchor', "
                "'boundary_frame', 'chunk_first_stride', or 'keyframe_sim3'"
            )
        # P5b: ``keyframe_sim3`` keeps every chunk-first-stride window node,
        # owner and propagation path and additionally optimizes a transient
        # keyframe-level Sim(3) graph whose result is projected back onto the
        # window nodes (see backend/pano_gs/structure_ba.py).
        self.keyframe_sim3_graph = self.node_mode == "keyframe_sim3"
        if self.keyframe_sim3_graph and not self.two_frame_chunk_full_sim3_enabled:
            raise ValueError(
                "global_graph.node_mode=keyframe_sim3 requires independent chunk "
                "nodes (rendered_overlap_alignment.mode="
                "two_frame_global_map_full_sim3 or two_frame_pointmap_full_sim3)"
            )
        self.chunk_first_stride_graph = self.node_mode in {
            "chunk_first_stride",
            "keyframe_sim3",
        }
        if (
            self.chunk_first_stride_graph
            and self.rendered_overlap_alignment_enabled
            and self.rendered_overlap_alignment_mode
            not in {
                "two_frame_bridge_depth_scale",
                "two_frame_pointmap_full_sim3",
                "two_frame_global_map_full_sim3",
            }
        ):
            raise ValueError(
                "chunk_first_stride requires "
                "rendered_overlap_alignment.mode=two_frame_bridge_depth_scale "
                "or two_frame_pointmap_full_sim3; "
                "pose-baseline bridge ablations must use node_mode=boundary_frame"
            )
        if self.two_frame_chunk_full_sim3_enabled and not self.chunk_first_stride_graph:
            raise ValueError(
                "two_frame_*_full_sim3 requires "
                "global_graph.node_mode=chunk_first_stride"
            )
        self.boundary_frame_graph = self.node_mode in {
            "boundary_frame",
            "chunk_first_stride",
            "keyframe_sim3",
        }
        self.hierarchical_submaps_enabled = bool(hierarchical_cfg.get("enabled", False))
        if self.hierarchical_submaps_enabled and not self.boundary_frame_graph:
            raise ValueError("hierarchical_submaps currently requires global_graph.node_mode=boundary_frame")
        self.windows_per_submap = max(1, int(hierarchical_cfg.get("windows_per_submap", 5)))
        self.shared_submap_boundary_nodes = max(
            0, int(hierarchical_cfg.get("shared_boundary_nodes", 1))
        )
        self.compress_frozen_dense_factors = bool(
            hierarchical_cfg.get("compress_frozen_dense_factors", True)
        )
        self.local_camera_model = str(
            hierarchical_cfg.get(
                "local_camera_model",
                "se3_shared_scale" if self.hierarchical_submaps_enabled else "sim3_per_node",
            )
        ).lower()
        if self.local_camera_model not in {"se3_shared_scale", "sim3_per_node"}:
            raise ValueError(
                "hierarchical_submaps.local_camera_model must be "
                "'se3_shared_scale' or 'sim3_per_node'"
            )
        self.allow_unaligned_fallback = bool(graph_cfg.get("allow_unaligned_fallback", False))
        if (
            self.two_frame_chunk_full_sim3_enabled
            and self.allow_unaligned_fallback
        ):
            raise ValueError(
                "two_frame_*_full_sim3 forbids "
                "global_graph.allow_unaligned_fallback=true"
            )
        self.allow_boundary_matching_fallback = bool(
            graph_cfg.get("allow_boundary_matching_fallback", False)
        )
        self.expected_overlap_frames = int(graph_cfg.get("expected_overlap_frames", 1))
        self.enforce_exact_overlap = bool(graph_cfg.get("enforce_exact_overlap", True))
        stride_cfg = dict(graph_cfg.get("chunk_stride", {}) or {})
        self.chunk_stride_target_index = max(
            1, int(stride_cfg.get("target_index", 2))
        )
        self.chunk_stride_holdout_stride = max(
            2, int(stride_cfg.get("holdout_stride", 5))
        )
        self.chunk_stride_irls_iterations = max(
            1, int(stride_cfg.get("irls_iterations", 5))
        )
        # ``full_sim3_backend`` (default off): a relative full-Sim(3) window /
        # keyframe graph.  The point-map chain owns relative scale, the map
        # registers each window relative to its predecessor instead of the
        # root, loops are gated on their scale change relative to the graph
        # prediction, committed loops and the end of the run trigger a global
        # optimization of every window node, and Span-2 edges add redundancy.
        self.full_sim3 = _full_sim3_backend_config(
            self.config.get("full_sim3_backend", {})
        )
        skip_cfg = dict(graph_cfg.get("skip_edge", {}) or {})
        self.chunk_skip_enabled = bool(skip_cfg.get("enabled", False))
        # Span-2 in two-frame full-Sim(3) mode links window k-2 to window k
        # (both already graph nodes); the legacy skip edge would target a
        # frame of window k that becomes a node only with window k+1.
        self.full_sim3_span2 = bool(self.full_sim3["enabled"] and self.full_sim3["span2_edges"])
        # Loops are admitted on the window-level graph (dense loop factor
        # re-keyed to window nodes) and optimized over every window node;
        # the submap graph is then synchronized instead of driving the loop.
        self.full_sim3_boundary_loops = bool(
            self.full_sim3["enabled"] and self.full_sim3["global_optimize_after_loop"]
        )
        if self.full_sim3_span2:
            self.chunk_skip_enabled = True
        if (
            self.two_frame_chunk_full_sim3_enabled
            and self.chunk_skip_enabled
            and not self.full_sim3_span2
        ):
            raise ValueError(
                "two_frame_*_full_sim3 supports only adjacent chunk-first "
                "factors; global_graph.skip_edge.enabled must be false"
            )
        self.chunk_skip_num_queries = max(
            3,
            int(skip_cfg.get("num_queries", 2048)),
        )
        self.chunk_skip_temperature = float(skip_cfg.get("temperature", 0.07))
        self.chunk_skip_query_chunk_size = max(
            1, int(skip_cfg.get("query_chunk_size", 32))
        )
        self.chunk_skip_oversample_factor = max(
            1, int(skip_cfg.get("fibonacci_oversample_factor", 8))
        )
        self.chunk_skip_area_correction = bool(
            skip_cfg.get("use_spherical_area_correction", True)
        )
        self.chunk_skip_forward_backward = bool(
            skip_cfg.get("forward_backward", True)
        )
        self.chunk_skip_fb_tolerance_deg = float(
            skip_cfg.get("fb_tolerance_deg", 1.0)
        )
        self.chunk_skip_min_factor_weight = float(
            skip_cfg.get("min_factor_weight", 0.01)
        )
        self.chunk_skip_subpixel_refine_radius = max(
            0, min(4, int(skip_cfg.get("subpixel_refine_radius", 1)))
        )
        self.graph_optimization_trigger = str(
            graph_cfg.get("optimization_trigger", "periodic_and_loop")
        ).strip().lower()
        if self.graph_optimization_trigger not in {
            "periodic_and_loop",
            "loop_only",
        }:
            raise ValueError(
                "global_graph.optimization_trigger must be "
                "'periodic_and_loop' or 'loop_only'"
            )
        if self.chunk_first_stride_graph:
            if self.expected_overlap_frames != 2:
                raise ValueError(
                    "chunk_first_stride requires expected_overlap_frames=2"
                )
            if self.chunk_stride_target_index != 2:
                raise ValueError(
                    "The supported size=4/stride=2 graph requires "
                    "global_graph.chunk_stride.target_index=2"
                )
        if self.two_frame_overlap_enabled:
            if not self.boundary_frame_graph:
                raise ValueError(
                    "Two-frame rendered alignment requires "
                    "global_graph.node_mode=boundary_frame"
                )
            if self.expected_overlap_frames != 2:
                raise ValueError(
                    "Two-frame rendered alignment requires "
                    "expected_overlap_frames=2"
                )
        self.fibonacci_seed = int(graph_cfg.get("fibonacci_seed", 123))
        self.fibonacci_oversample_factor = max(1, int(graph_cfg.get("fibonacci_oversample_factor", 8)))
        self.fibonacci_min_depth = float(graph_cfg.get("min_depth", 0.05))
        self.fibonacci_max_depth = float(graph_cfg.get("max_depth", 20.0))
        self.sky_threshold = float(graph_cfg.get("sky_threshold", 0.5))
        self.depth_factor_weight = float(graph_cfg.get("depth_factor_weight", 0.1))
        self.s2_huber_delta_deg = float(graph_cfg.get("s2_huber_delta_deg", 1.0))
        self.min_match_cosine = float(graph_cfg.get("min_match_cosine", 0.45))
        self.max_match_entropy = float(graph_cfg.get("max_match_entropy", 0.95))
        self.min_dense_factors = max(3, int(graph_cfg.get("min_dense_factors", 32)))
        self.normalize_dense_information_by_count = bool(
            graph_cfg.get("normalize_dense_information_by_count", False)
        )
        self.dense_information_reference_count = max(
            1.0, float(graph_cfg.get("dense_information_reference_count", 64.0))
        )
        self.recent_optimization_windows = max(2, int(graph_cfg.get("recent_windows", 32)))
        self.global_ba_start_nodes = max(2, int(graph_cfg.get("optimization_start_nodes", 6)))
        self.global_ba_interval_edges = max(1, int(graph_cfg.get("optimization_interval_edges", 3)))
        self.global_ba_active_nodes = max(2, int(graph_cfg.get("active_nodes", 6)))
        self.max_overlap_residual = float(
            graph_cfg.get("max_overlap_residual", 0.35)
        )
        self.min_overlap_inlier_ratio = float(
            graph_cfg.get("min_overlap_inlier_ratio", 0.35)
        )
        self.max_overlap_scale_change = float(
            graph_cfg.get("max_scale_change", 2.5)
        )
        self.map_steps_per_window = max(0, int(optimize_cfg.get("steps_per_window", 0)))
        self.map_optimize_recent_windows = max(
            1,
            int(optimize_cfg.get("recent_window_count", 1)),
        )
        self.map_optimize_gaussian_owner_windows = max(
            1,
            int(
                optimize_cfg.get(
                    "gaussian_owner_window_count",
                    self.map_optimize_recent_windows,
                )
            ),
        )
        self.map_optimize_photometric_only = bool(
            optimize_cfg.get("photometric_only", False)
        )
        self.map_optimize_skybox = bool(
            optimize_cfg.get("optimize_skybox", True)
        )
        self.map_optimization_strategy = str(
            optimize_cfg.get("strategy", "legacy")
        ).strip().lower()
        if self.map_optimization_strategy not in {
            "legacy",
            "gaussian_only_staged",
            "gaussian_only_joint_3dgs",
            "pfgs360_full_50_50",
            "pfgs360_official_chunkwise",
        }:
            raise ValueError(
                "map_optimization.strategy must be 'legacy', "
                "'gaussian_only_staged', 'gaussian_only_joint_3dgs', "
                "'pfgs360_full_50_50', or "
                "'pfgs360_official_chunkwise'"
            )
        if (
            self.map_optimization_strategy in {
                "gaussian_only_joint_3dgs",
                "pfgs360_full_50_50",
                "pfgs360_official_chunkwise",
            }
            and getattr(self.map, "gaussian_parameterization", "legacy")
            != "traditional_3dgs"
        ):
            raise ValueError(
                f"{self.map_optimization_strategy} requires "
                "MapRepresentation.gaussian_parameterization=traditional_3dgs"
            )
        if self.map_optimization_strategy in {
            "pfgs360_full_50_50",
            "pfgs360_official_chunkwise",
        }:
            if not (
                self.two_frame_pointmap_full_sim3_enabled
                or self.two_frame_global_map_full_sim3_enabled
            ):
                raise ValueError(
                    f"{self.map_optimization_strategy} requires the PointMap-Sim3 or "
                    "Global-Map-Sim3 mainline"
                )
            if self.insertion_depth_gate_enabled or self.error_gaussian_prune_enabled:
                raise ValueError(
                    f"{self.map_optimization_strategy} must bypass the legacy depth gate and persistent prune"
                )
            pfgs_cfg = dict(optimize_cfg.get("pfgs360", {}) or {})
            refined_growth = str(
                pfgs_cfg.get("growth_source", "raw_depth")
            ).strip().lower() == "refined_anchor"
            if refined_growth:
                if not self.voxel_anchor_refiner_enabled:
                    raise ValueError(
                        "Refined-anchor PFGS360 growth requires VoxelAnchorRefiner"
                    )
                if not self.insertion_dedup_enabled:
                    raise ValueError(
                        "Refined-anchor PFGS360 growth requires insertion_dedup"
                    )
                if abs(self.insertion_dedup_radius_voxels - 1.0) > 1.0e-8:
                    raise ValueError(
                        "Refined-anchor PFGS360 Hash radius must be exactly 1.0 voxel"
                    )
                if str(pfgs_cfg.get("bootstrap_source", "")).strip().lower() != "refined_anchor_all_views":
                    raise ValueError(
                        "Refined-anchor PFGS360 bootstrap_source must be refined_anchor_all_views"
                    )
                if str(pfgs_cfg.get("growth_frame_policy", "")).strip().lower() != "chunk_new_frames":
                    raise ValueError(
                        "Refined-anchor PFGS360 growth_frame_policy must be chunk_new_frames"
                    )
                validity_gate = str(
                    pfgs_cfg.get("validity_gate", "")
                ).strip().lower()
                if validity_gate not in {
                    "pfgs360_official_sky_only",
                    "pfgs360_official_no_semantic_gate",
                }:
                    raise ValueError(
                        "Refined-anchor PFGS360 validity_gate must be "
                        "pfgs360_official_sky_only or "
                        "pfgs360_official_no_semantic_gate"
                    )
                if (
                    self.map_optimization_strategy
                    == "pfgs360_full_50_50"
                    and bool(pfgs_cfg.get("topology_refine_enabled", True))
                ):
                    raise ValueError(
                        "Refined-anchor PFGS360 must disable conventional topology refinement"
                    )
            if (
                self.map_optimization_strategy
                == "pfgs360_official_chunkwise"
            ):
                required_steps = {
                    "initial_steps": 1000,
                    "camera_steps": 500,
                    "joint_steps": 500,
                    "final_finetune_steps": 10000,
                }
                for key, expected in required_steps.items():
                    if int(optimize_cfg.get(key, -1)) != expected:
                        raise ValueError(
                            "pfgs360_official_chunkwise requires "
                            f"{key}={expected}"
                        )
                if (
                    str(pfgs_cfg.get("frame_scope", "")).strip().lower()
                    != "all_visited"
                ):
                    raise ValueError(
                        "pfgs360_official_chunkwise requires frame_scope=all_visited"
                    )
                if (
                    str(
                        pfgs_cfg.get("sampling_policy", "")
                    ).strip().lower()
                    != "pfgs360_latter_half_biased"
                ):
                    raise ValueError(
                        "pfgs360_official_chunkwise requires the official "
                        "latter-half-biased sampler"
                    )
                if (
                    str(
                        pfgs_cfg.get("gaussian_update_scope", "")
                    ).strip().lower()
                    != "official_full_tensor"
                ):
                    raise ValueError(
                        "pfgs360_official_chunkwise requires "
                        "gaussian_update_scope=official_full_tensor"
                    )
                if (
                    str(
                        pfgs_cfg.get("rollback_policy", "")
                    ).strip().lower()
                    != "none"
                ):
                    raise ValueError(
                        "pfgs360_official_chunkwise requires rollback_policy=none"
                    )
                if not bool(
                    pfgs_cfg.get("topology_refine_enabled", False)
                ):
                    raise ValueError(
                        "pfgs360_official_chunkwise requires topology refinement"
                    )
        self.map_steps_on_loop = max(
            0,
            int(optimize_cfg.get("extra_steps_on_loop", optimize_cfg.get("steps_on_loop", 0))),
        )
        self.loop_neighborhood_refinement_enabled = bool(
            optimize_cfg.get("loop_neighborhood_refinement", False)
        )
        self.loop_neighborhood_submap_radius = max(
            0, int(optimize_cfg.get("loop_neighborhood_submap_radius", 1))
        )
        self.loop_seam_dedup_enabled = bool(
            optimize_cfg.get("loop_seam_deduplication", False)
        )
        self.final_map_steps = max(0, int(optimize_cfg.get("final_steps", 0)))
        self.map_optimize_config = optimize_cfg
        # fusion_v2.align_refined_anchors: window id -> gated refined-anchor
        # render depth used by the global-map alignment of that window.
        self._refined_alignment_depth: dict[int, torch.Tensor] = {}
        # map_optimization.pfgs360.nonkeyframe_views (default off): keyframe-
        # gated non-keyframes as frozen-pose JOINT views.  ``online`` adds the
        # non-keyframes hosted by a transaction's keyframes to its JOINT pool;
        # ``final`` adds every non-keyframe to the sequence-end refinement
        # (``final_steps``); ``final_freeze_poses`` freezes the keyframe poses
        # of that refinement too.  Held-out frames never enter.
        nonkeyframe_cfg = dict(
            dict(optimize_cfg.get("pfgs360", {}) or {}).get("nonkeyframe_views", {}) or {}
        )
        unknown = sorted(set(nonkeyframe_cfg) - {"online", "final", "final_freeze_poses"})
        if unknown:
            raise ValueError(f"Unknown map_optimization.pfgs360.nonkeyframe_views keys: {unknown}")
        self.nonkeyframe_views_online = bool(nonkeyframe_cfg.get("online", False))
        self.nonkeyframe_views_final = bool(nonkeyframe_cfg.get("final", False))
        self.final_freeze_poses = bool(nonkeyframe_cfg.get("final_freeze_poses", False))
        if (
            self.nonkeyframe_views_online or self.nonkeyframe_views_final or self.final_freeze_poses
        ) and str(optimize_cfg.get("strategy", "")).strip().lower() != "pfgs360_full_50_50":
            raise ValueError("pfgs360.nonkeyframe_views requires map_optimization.strategy=pfgs360_full_50_50")
        if (self.nonkeyframe_views_final or self.final_freeze_poses) and self.final_map_steps <= 0:
            raise ValueError("pfgs360.nonkeyframe_views.final / final_freeze_poses require final_steps > 0")
        # Injected by the system driver: frame id -> NonKeyframeRecord.
        self.nonkeyframe_records_provider: Callable[[], dict[int, Any]] | None = None
        self.fusion_v2_config = FusionV2Config.from_settings(
            dict(optimize_cfg.get("pfgs360", {}) or {})
        )
        if (
            self.fusion_v2_config.enabled
            and self.fusion_v2_config.refiner_post_alignment
            and not self.two_frame_global_map_full_sim3_enabled
        ):
            raise ValueError(
                "fusion_v2.refiner_post_alignment requires "
                "rendered_overlap_alignment.mode=two_frame_global_map_full_sim3"
            )
        self.lazy_submap_transforms_enabled = bool(lazy_map_cfg.get("enabled", False))
        if self.lazy_submap_transforms_enabled and not self.hierarchical_submaps_enabled:
            raise ValueError(
                "map_optimization.lazy_submap_transforms requires hierarchical_submaps.enabled"
            )
        if (
            self.voxel_anchor_refiner_enabled
            and self.map_optimization_strategy
            not in {
                "pfgs360_full_50_50",
                "pfgs360_official_chunkwise",
            }
        ):
            if not self.boundary_frame_graph:
                raise ValueError(
                    "VoxelAnchorRefiner requires global_graph.node_mode=boundary_frame"
                )
            if not self.rendered_overlap_alignment_enabled:
                raise ValueError(
                    "VoxelAnchorRefiner requires rendered_overlap_alignment.enabled=true"
                )
            if not self.insertion_dedup_enabled:
                raise ValueError(
                    "VoxelAnchorRefiner requires insertion_dedup.enabled=true"
                )
            if self.renderer is None:
                raise ValueError(
                    "VoxelAnchorRefiner rendered alignment requires a PFGS360 renderer"
                )
            if not self.lazy_submap_transforms_enabled:
                raise ValueError(
                    "VoxelAnchorRefiner requires "
                    "map_optimization.lazy_submap_transforms.enabled=true"
                )
        self.geometry_validation_enabled = bool(validation_cfg.get("enabled", True))
        self.geometry_tolerance = float(validation_cfg.get("tolerance", 1.0e-5))
        self.geometry_rollback_on_failure = bool(validation_cfg.get("rollback_on_failure", True))
        self.post_optimization_seam_check_enabled = bool(
            seam_check_cfg.get("enabled", False)
        )
        self.robust_loop_mode = str(robust_loop_cfg.get("mode", "off")).lower()
        if self.robust_loop_mode not in {"off", "dcs"}:
            raise ValueError("robust_loop.mode must be 'off' or 'dcs'")
        self.loop_transaction_enabled = bool(
            robust_loop_cfg.get("transactional", self.robust_loop_mode != "off")
        )
        self.loop_dcs_phi = (
            float(robust_loop_cfg.get("dcs_phi", 25.0))
            if self.robust_loop_mode == "dcs"
            else None
        )
        self.loop_min_dcs_scale = float(robust_loop_cfg.get("min_commit_dcs_scale", 0.05))
        self.loop_max_nonloop_objective_ratio = max(
            1.0, float(robust_loop_cfg.get("max_nonloop_objective_ratio", 1.05))
        )
        self.loop_nonloop_objective_tolerance = max(
            0.0, float(robust_loop_cfg.get("nonloop_objective_tolerance", 1.0e-6))
        )
        self.loop_path_max_rotation = math.radians(
            float(robust_loop_cfg.get("path_max_rotation_deg", 45.0))
        )
        self.loop_path_max_translation = float(
            robust_loop_cfg.get("path_max_translation", 5.0)
        )
        self.loop_path_max_log_scale = float(
            robust_loop_cfg.get("path_max_log_scale", math.log(3.0))
        )
        # Commit gate v2 (config-gated; ``legacy`` keeps the historical gate).
        self.loop_commit_gate = str(
            robust_loop_cfg.get("commit_gate", "legacy")
        ).strip().lower()
        if self.loop_commit_gate not in {"legacy", "chi2", "innovation"}:
            raise ValueError(
                "robust_loop.commit_gate must be 'legacy', 'chi2' or 'innovation'"
            )
        # ``innovation``: pre-fit chi-square of the loop innovation against
        # Sigma_meas + Sigma_pred (odometry-chain propagation); replaces both
        # the path pre-gate and the post-fit chi2 gate.  Requires
        # global_graph.whitening.enabled (validated after graph construction).
        self.loop_innovation_config = innovation_ops.merge_innovation_config(
            robust_loop_cfg.get("innovation", {}) or {}
        )
        chi2_cfg = dict(robust_loop_cfg.get("chi2", {}) or {})
        self.loop_chi2_probability = float(chi2_cfg.get("probability", 0.99))
        if not 0.0 < self.loop_chi2_probability < 1.0:
            raise ValueError("robust_loop.chi2.probability must be in (0, 1)")
        self.loop_chi2_rotation_sigma = math.radians(
            float(chi2_cfg.get("rotation_sigma_deg", 2.0))
        )
        self.loop_chi2_translation_sigma_ratio = float(
            chi2_cfg.get("translation_sigma_depth_ratio", 0.05)
        )
        self.loop_chi2_log_scale_sigma = float(chi2_cfg.get("log_scale_sigma", 0.05))
        if (
            self.loop_chi2_rotation_sigma <= 0.0
            or self.loop_chi2_translation_sigma_ratio <= 0.0
            or self.loop_chi2_log_scale_sigma <= 0.0
        ):
            raise ValueError("robust_loop.chi2 sigmas must be positive")
        self.loop_chi2_max_dense_median_residual_deg = float(
            chi2_cfg.get("max_dense_median_residual_deg", 3.0)
        )
        self.loop_chi2_min_dcs_scale = float(chi2_cfg.get("min_dcs_scale", 0.0))
        self.loop_chi2_rotation_budget_deg = float(
            chi2_cfg.get("max_rotation_correction_deg_per_sqrt_window", 20.0)
        )
        self.loop_chi2_path_translation_ratio = float(
            chi2_cfg.get("path_max_translation_depth_ratio", 2.0)
        )
        self.loop_allow_intra_submap = bool(
            robust_loop_cfg.get("allow_intra_submap_loops", False)
        )
        self.insert_loop_pose_factor = bool(
            loop_cfg.get("insert_pose_factor", False)
        )
        # P5a: AMB3R-style baseline whitening of Sim(3) relative-pose
        # translation residuals (dense S^2 bearing factors are unaffected).
        self.translation_whitening = str(
            graph_cfg.get("translation_whitening", "none") or "none"
        ).strip().lower()
        if self.translation_whitening not in {"none", "baseline"}:
            raise ValueError(
                "global_graph.translation_whitening must be 'none' or 'baseline'"
            )
        self.translation_whitening_min_baseline = float(
            graph_cfg.get("translation_whitening_min_baseline", 0.05)
        )
        if not (
            math.isfinite(self.translation_whitening_min_baseline)
            and self.translation_whitening_min_baseline > 0.0
        ):
            raise ValueError(
                "global_graph.translation_whitening_min_baseline must be positive"
            )
        self.graph = GlobalSim3FactorGraph(
            damping=float(graph_cfg.get("damping", 1.0e-4)),
            max_iterations=int(graph_cfg.get("iterations", 8)),
            pcg_iterations=int(graph_cfg.get("pcg_iterations", 64)),
            pcg_tolerance=float(graph_cfg.get("pcg_tolerance", 1.0e-6)),
            lm_max_trials=int(graph_cfg.get("lm_max_trials", 6)),
            lm_acceptance_eta=float(graph_cfg.get("lm_acceptance_eta", 1.0e-4)),
            lm_damping_min=float(graph_cfg.get("lm_damping_min", 1.0e-8)),
            lm_damping_max=float(graph_cfg.get("lm_damping_max", 1.0e8)),
            lm_diagonal_floor=float(graph_cfg.get("lm_diagonal_floor", 1.0e-6)),
            dense_linearization_chunk_size=int(
                graph_cfg.get("dense_linearization_chunk_size", 512)
            ),
            lock_scale_updates=(
                self.hierarchical_submaps_enabled
                and self.local_camera_model == "se3_shared_scale"
            ),
            analytic_dense_linearization=bool(
                graph_cfg.get("analytic_dense_linearization", False)
            ),
            restrict_objective_to_active_factors=bool(
                graph_cfg.get("restrict_objective_to_active_factors", False)
            ),
            optimization_enabled=self.global_graph_optimization_enabled,
            translation_whitening=self.translation_whitening,
            translation_whitening_min_baseline=(
                self.translation_whitening_min_baseline
            ),
        )
        self.submap_graph = (
            GlobalSim3FactorGraph(
                damping=float(hierarchical_cfg.get("damping", graph_cfg.get("damping", 1.0e-4))),
                max_iterations=int(
                    hierarchical_cfg.get("iterations", graph_cfg.get("iterations", 8))
                ),
                pcg_iterations=int(
                    hierarchical_cfg.get("pcg_iterations", graph_cfg.get("pcg_iterations", 64))
                ),
                pcg_tolerance=float(
                    hierarchical_cfg.get("pcg_tolerance", graph_cfg.get("pcg_tolerance", 1.0e-6))
                ),
                lm_max_trials=int(graph_cfg.get("lm_max_trials", 6)),
                lm_acceptance_eta=float(graph_cfg.get("lm_acceptance_eta", 1.0e-4)),
                lm_damping_min=float(graph_cfg.get("lm_damping_min", 1.0e-8)),
                lm_damping_max=float(graph_cfg.get("lm_damping_max", 1.0e8)),
                lm_diagonal_floor=float(graph_cfg.get("lm_diagonal_floor", 1.0e-6)),
                dense_linearization_chunk_size=int(
                    hierarchical_cfg.get(
                        "dense_linearization_chunk_size",
                        graph_cfg.get("dense_linearization_chunk_size", 512),
                    )
                ),
                analytic_dense_linearization=bool(
                    hierarchical_cfg.get(
                        "analytic_dense_linearization",
                        graph_cfg.get("analytic_dense_linearization", False),
                    )
                ),
                restrict_objective_to_active_factors=bool(
                    hierarchical_cfg.get(
                        "restrict_objective_to_active_factors",
                        graph_cfg.get("restrict_objective_to_active_factors", False),
                    )
                ),
                optimization_enabled=self.global_graph_optimization_enabled,
                translation_whitening=self.translation_whitening,
                translation_whitening_min_baseline=(
                    self.translation_whitening_min_baseline
                ),
            )
            if self.hierarchical_submaps_enabled
            else None
        )
        # Unified whitening of global factors (config-gated, default off; see
        # backend/pano_gs/factor_whitening.py).  Dense blocks are whitened in
        # GlobalSim3FactorGraph.add_edge through a deep-copyable hook.
        self.whitening_config = WhiteningConfig.from_config(
            graph_cfg.get("whitening", {}) or {}
        )
        self.whitening_enabled = bool(self.whitening_config.enabled)
        self.factor_whitener: FactorWhitener | None = (
            FactorWhitener(self.whitening_config) if self.whitening_enabled else None
        )
        if self.factor_whitener is not None:
            self.graph.factor_hook = self.factor_whitener
            if self.submap_graph is not None:
                self.submap_graph.factor_hook = self.factor_whitener
        if self.pointmap_chain_scale and bool(
            self.whitening_enabled and self.whitening_config.map_scale_fusion
        ):
            raise ValueError(
                "scale_source=pointmap_chain supersedes "
                "global_graph.whitening.map_scale_fusion; enable only one"
            )
        if self.full_sim3["enabled"]:
            # Scale may be owned by the point-map chain or (as in the default
            # map mode) by the rendered map; the loop/global/Span-2 parts work
            # with either.
            requirements = {
                "global_graph.whitening.enabled": self.whitening_enabled,
                "two_frame_*_full_sim3 alignment": self.two_frame_chunk_full_sim3_enabled,
                "chunk_first_stride / keyframe_sim3 nodes": self.chunk_first_stride_graph,
            }
            missing = [name for name, ok in requirements.items() if not ok]
            if missing:
                raise ValueError(f"full_sim3_backend requires {missing}")
            if (
                self.full_sim3["link_systematic_floor"]
                and self.loop_innovation_config.get("link_systematic") is None
            ):
                self.loop_innovation_config["link_systematic"] = {
                    "translation_depth_ratio": float(
                        self.whitening_config.translation_depth_ratio
                    ),
                    "rotation_deg": math.degrees(float(self.whitening_config.rotation_sigma)),
                    "log_scale": float(self.whitening_config.log_scale_sigma),
                }
        # robust_loop.loop_scale: "sim3" (default, loops may change node
        # scale), "se3" (loops correct rotation/translation only; scale stays
        # with its owner) or "auto" (se3 when the rendered map owns window
        # scale, i.e. neither the point-map chain nor soft map/chain fusion).
        loop_scale = str(
            dict(self.config.get("robust_loop", {}) or {}).get("loop_scale", "sim3")
        ).strip().lower()
        if loop_scale not in {"sim3", "se3", "auto"}:
            raise ValueError("robust_loop.loop_scale must be 'sim3', 'se3' or 'auto'")
        map_owns_scale = not self.pointmap_chain_scale and not bool(
            self.whitening_enabled and self.whitening_config.map_scale_fusion
        )
        self.loop_se3_only = loop_scale == "se3" or (loop_scale == "auto" and map_owns_scale)
        # Keyframe-level per-frame poses staged by the structure BA; applied
        # when the window's pose state is committed, dropped on graph restore.
        self._pending_keyframe_frame_locals: dict[int, tuple[int, torch.Tensor]] = {}
        # Per-window scratch: loop measurement covariances keyed by id(result).
        self._loop_measurement_covariances: dict[int, torch.Tensor] = {}
        if self.loop_commit_gate == "innovation" and not self.whitening_enabled:
            raise ValueError(
                "robust_loop.commit_gate='innovation' requires "
                "global_graph.whitening.enabled=true: the innovation covariance "
                "is only meaningful with calibrated factor information"
            )
        self.overlap_aligner = SubmapAligner(
            align_mode="sim3",
            max_residual=self.max_overlap_residual,
            min_inlier_ratio=self.min_overlap_inlier_ratio,
            max_scale_change=self.max_overlap_scale_change,
            min_points=int(graph_cfg.get("min_overlap_points", 32)),
            return_rejected_transform=True,
            irls_iterations=int(graph_cfg.get("umeyama_irls_iterations", 3)),
            huber_delta=graph_cfg.get("umeyama_huber_delta"),
        )
        self.pointmap_overlap_aligner = SubmapAligner(
            align_mode="sim3",
            max_residual=self.max_overlap_residual,
            min_inlier_ratio=self.rendered_alignment_min_inlier_ratio,
            max_scale_change=self.rendered_alignment_max_scale_change,
            min_points=int(graph_cfg.get("min_overlap_points", 32)),
            return_rejected_transform=True,
            irls_iterations=self.rendered_alignment_irls_iterations,
            huber_delta=graph_cfg.get("umeyama_huber_delta"),
        )
        self.max_overlap_points = max(
            32,
            int(graph_cfg.get("overlap_num_queries", graph_cfg.get("max_overlap_points", 4096))),
        )
        self.loop_retrieval_method = str(
            retrieval_cfg.get("method", "descriptor")
        ).strip().lower()
        bow_cfg = dict(loop_cfg.get("bow", {}) or {})
        bow_recognizer = None
        if self.loop_retrieval_method in {"bow", "hybrid"}:
            vocabulary_path = bow_cfg.get("vocabulary_path")
            if not vocabulary_path:
                raise ValueError(
                    "loop_closure.retrieval.method="
                    f"{self.loop_retrieval_method!r} requires loop_closure.bow.vocabulary_path"
                )
            yaw_cfg = dict(bow_cfg.get("yaw_check", {}) or {})
            bow_recognizer = PanoramaBowPlaceRecognizer(
                BowVocabulary.load(str(vocabulary_path)),
                min_normalized_score=float(bow_cfg.get("min_normalized_score", 0.3)),
                min_raw_score=float(bow_cfg.get("min_raw_score", 0.01)),
                min_reference_score=float(bow_cfg.get("min_reference_score", 0.05)),
                eta_normalization=bool(bow_cfg.get("eta_normalization", True)),
                island_max_gap=int(bow_cfg.get("island_max_gap", 3)),
                temporal_consistency=int(bow_cfg.get("temporal_consistency", 1)),
                solid_angle_tf=bool(bow_cfg.get("solid_angle_tf", True)),
                max_keypoints=int(bow_cfg.get("max_keypoints", 1024)),
                yaw_check=bool(yaw_cfg.get("enabled", False)),
                yaw_bins=int(yaw_cfg.get("bins", 36)),
                yaw_min_peak_fraction=float(yaw_cfg.get("min_peak_fraction", 0.2)),
            )
        bow_verification_cfg = {
            "min_depth": self.fibonacci_min_depth,
            "max_depth": self.fibonacci_max_depth,
            "seed": self.fibonacci_seed,
            **dict(loop_cfg.get("bow_verification", {}) or {}),
        }
        self.loop_detector = PanoramaLoopDetector(
            top_k=int(retrieval_cfg.get("top_k", loop_cfg.get("top_k", 5))),
            exclude_recent_windows=int(loop_cfg.get("exclude_recent_windows", 3)),
            min_retrieval_score=float(loop_cfg.get("min_retrieval_score", 0.35)),
            min_match_cosine=float(loop_cfg.get("min_match_cosine", 0.45)),
            min_matches=int(loop_cfg.get("min_matches", 32)),
            max_matches=int(loop_cfg.get("max_matches", 512)),
            min_inlier_ratio=float(loop_cfg.get("min_inlier_ratio", 0.30)),
            max_alignment_residual=float(loop_cfg.get("max_alignment_residual", 0.35)),
            max_scale_change=float(loop_cfg.get("max_scale_change", 2.5)),
            coincident_translation_threshold=float(loop_cfg.get("coincident_translation_threshold", 0.15)),
            coincident_rotation_residual_deg=float(loop_cfg.get("coincident_rotation_residual_deg", 2.0)),
            rotation_ransac_iterations=int(loop_cfg.get("rotation_ransac_iterations", 128)),
            factor_queries_per_direction=int(graph_cfg.get("factor_queries_per_direction", 2048)),
            fibonacci_oversample_factor=self.fibonacci_oversample_factor,
            fibonacci_seed=self.fibonacci_seed,
            min_depth=self.fibonacci_min_depth,
            max_depth=self.fibonacci_max_depth,
            sky_threshold=self.sky_threshold,
            max_match_entropy=float(graph_cfg.get("max_match_entropy", 0.95)),
            forward_backward=bool(graph_cfg.get("forward_backward", True)),
            fb_tolerance_deg=float(graph_cfg.get("fb_tolerance_deg", 1.0)),
            min_factor_weight=float(graph_cfg.get("min_factor_weight", 0.01)),
            target_area_correction=bool(graph_cfg.get("target_area_correction", True)),
            depth_factor_weight=self.depth_factor_weight,
            s2_huber_delta_deg=self.s2_huber_delta_deg,
            descriptor_mode=str(descriptor_cfg.get("mode", "latitude_bands")),
            candidate_nms_radius=int(retrieval_cfg.get("candidate_nms_radius", 2)),
            max_verified_candidates=int(retrieval_cfg.get("max_verified_candidates", 3)),
            max_accepted_loops=int(retrieval_cfg.get("max_accepted_loops", 1)),
            verification_mode=str(verification_cfg.get("mode", "legacy")),
            rotation_inlier_threshold_deg=float(
                verification_cfg.get("rotation_inlier_threshold_deg", 2.0)
            ),
            min_rotation_inlier_ratio=verification_cfg.get("min_rotation_inlier_ratio"),
            min_spherical_coverage_bins=int(
                verification_cfg.get("min_spherical_coverage_bins", 6)
            ),
            coverage_latitude_bins=int(verification_cfg.get("coverage_latitude_bins", 3)),
            coverage_longitude_bins=int(verification_cfg.get("coverage_longitude_bins", 4)),
            max_rotation_consistency_deg=float(
                verification_cfg.get("max_rotation_consistency_deg", 3.0)
            ),
            max_normalized_alignment_residual=float(
                verification_cfg.get("max_normalized_alignment_residual", 0.10)
            ),
            loop_dcs_phi=self.loop_dcs_phi,
            retrieval_method=self.loop_retrieval_method,
            bow_recognizer=bow_recognizer,
            bow_verification=BowVerificationConfig.from_config(bow_verification_cfg),
            keypoint_matcher=loop_keypoint_matcher,
        )
        if self.full_sim3["enabled"] and self.full_sim3["loop_relative_scale_gate"]:
            self.loop_detector.relative_scale_predictor = self.predicted_relative_window_scale
            self.loop_detector.max_relative_scale_change = float(
                self.full_sim3["loop_max_relative_scale_change"]
            )
        # AMB3R-style hierarchical submap pose graph (default off; see
        # backend/pano_gs/amb3r_backend.py).
        self.amb3r = amb3r_backend_config(self.config.get("amb3r_backend", {}))
        self.amb3r_enabled = bool(self.amb3r["enabled"])
        self.joint_geometry_forward = joint_geometry_forward
        if self.amb3r_enabled:
            if not self.hierarchical_submaps_enabled:
                raise ValueError("amb3r_backend requires hierarchical_submaps.enabled=true")
            if self.full_sim3["enabled"]:
                raise ValueError("amb3r_backend is incompatible with full_sim3_backend")
            if joint_geometry_forward is None and (
                bool(self.amb3r["long_context"]["enabled"]) or self.loop_closure_enabled
            ):
                raise ValueError(
                    "amb3r_backend long-context / loop edges require a joint PanoVGGT "
                    "forward (joint_geometry_forward); none was provided"
                )
        self._amb3r_keypoint_matcher = loop_keypoint_matcher
        self._amb3r_lc_next = 0
        self._amb3r_lc_seen: set[tuple[int, int]] = set()
        self._amb3r_loop_seen: set[tuple[int, int]] = set()
        self._amb3r_covis_cache: dict[tuple[int, int], float] = {}
        self._amb3r_stats: dict[str, Any] = {
            "joint_forwards": 0,
            "joint_views": 0,
            "joint_forward_sec": 0.0,
            "long_context_windows": 0,
            "long_context_edges": 0,
            "span_edges": 0,
            "loop_edges": 0,
            "optimizations": 0,
            "optimize_sec": 0.0,
            "rejections": {},
        }
        # Redundant non-adjacent window edges.  Candidates are predicted from
        # the current graph poses and admitted only after independent
        # correspondence verification plus a graph-pose consistency check.
        covis_cfg = dict(graph_cfg.get("covisibility_edges", {}) or {})
        self.covisibility_enabled = bool(covis_cfg.get("enabled", False))
        self.covisibility_min_window_gap = max(
            2, int(covis_cfg.get("min_window_gap", 2))
        )
        self.covisibility_max_window_gap = max(
            self.covisibility_min_window_gap,
            int(
                covis_cfg.get(
                    "max_window_gap",
                    max(
                        self.covisibility_min_window_gap,
                        int(loop_cfg.get("exclude_recent_windows", 3)),
                    ),
                )
            ),
        )
        self.covisibility_max_center_distance_ratio = float(
            covis_cfg.get("max_center_distance_ratio", 0.75)
        )
        self.covisibility_max_edges_per_window = max(
            0, int(covis_cfg.get("max_edges_per_window", 2))
        )
        self.covisibility_max_verified_candidates = max(
            self.covisibility_max_edges_per_window,
            int(covis_cfg.get("max_verified_candidates", 4)),
        )
        self.covisibility_use_depth = bool(covis_cfg.get("use_depth", True))
        self.covisibility_depth_factor_weight = float(
            covis_cfg.get("depth_factor_weight", self.depth_factor_weight)
        )
        self.covisibility_max_rotation_disagreement_deg = float(
            covis_cfg.get("max_rotation_disagreement_deg", 5.0)
        )
        self.covisibility_max_translation_disagreement_ratio = float(
            covis_cfg.get("max_translation_disagreement_ratio", 0.25)
        )
        self.covisibility_max_log_scale_disagreement = abs(
            math.log(max(float(covis_cfg.get("max_scale_disagreement", 1.25)), 1.0 + 1.0e-6))
        )
        # thresholds: fixed rotation/translation/scale disagreement limits;
        # innovation: the loop gate's chi-square test against the predicted
        # chain covariance (requires unified whitening).
        self.covisibility_consistency_gate = str(
            covis_cfg.get("consistency_gate", "thresholds")
        ).strip().lower()
        if self.covisibility_consistency_gate not in {"thresholds", "innovation"}:
            raise ValueError(
                "covisibility_edges.consistency_gate must be 'thresholds' or 'innovation'"
            )
        if self.covisibility_consistency_gate == "innovation" and not self.whitening_enabled:
            raise ValueError(
                "covisibility_edges.consistency_gate='innovation' requires "
                "global_graph.whitening.enabled=true"
            )
        covis_verification_cfg = dict(covis_cfg.get("verification", {}) or {})
        self.covisibility_verifier = (
            PanoramaLoopDetector(
                top_k=1,
                exclude_recent_windows=0,
                min_match_cosine=float(
                    covis_verification_cfg.get(
                        "min_match_cosine", loop_cfg.get("min_match_cosine", 0.45)
                    )
                ),
                min_matches=int(
                    covis_verification_cfg.get(
                        "min_matches", loop_cfg.get("min_matches", 32)
                    )
                ),
                max_matches=int(
                    covis_verification_cfg.get(
                        "max_matches", loop_cfg.get("max_matches", 512)
                    )
                ),
                min_inlier_ratio=float(
                    covis_verification_cfg.get("min_inlier_ratio", 0.30)
                ),
                max_alignment_residual=float(
                    covis_verification_cfg.get("max_alignment_residual", 0.35)
                ),
                max_scale_change=float(
                    covis_verification_cfg.get("max_scale_change", 2.5)
                ),
                coincident_translation_threshold=float(
                    covis_verification_cfg.get(
                        "coincident_translation_threshold",
                        loop_cfg.get("coincident_translation_threshold", 0.15),
                    )
                ),
                coincident_rotation_residual_deg=float(
                    covis_verification_cfg.get(
                        "coincident_rotation_residual_deg",
                        loop_cfg.get("coincident_rotation_residual_deg", 2.0),
                    )
                ),
                rotation_ransac_iterations=int(
                    loop_cfg.get("rotation_ransac_iterations", 128)
                ),
                factor_queries_per_direction=int(
                    covis_verification_cfg.get(
                        "factor_queries_per_direction",
                        graph_cfg.get("factor_queries_per_direction", 2048),
                    )
                ),
                fibonacci_oversample_factor=self.fibonacci_oversample_factor,
                fibonacci_seed=self.fibonacci_seed,
                min_depth=self.fibonacci_min_depth,
                max_depth=self.fibonacci_max_depth,
                sky_threshold=self.sky_threshold,
                max_match_entropy=float(graph_cfg.get("max_match_entropy", 0.95)),
                forward_backward=bool(graph_cfg.get("forward_backward", True)),
                fb_tolerance_deg=float(graph_cfg.get("fb_tolerance_deg", 1.0)),
                min_factor_weight=float(graph_cfg.get("min_factor_weight", 0.01)),
                target_area_correction=bool(
                    graph_cfg.get("target_area_correction", True)
                ),
                depth_factor_weight=self.covisibility_depth_factor_weight,
                s2_huber_delta_deg=self.s2_huber_delta_deg,
                # Nearby windows have real parallax; the rotation-only SO(3)
                # loop gates are therefore opt-in here, not inherited.
                verification_mode=str(
                    covis_verification_cfg.get("mode", "legacy")
                ),
                rotation_inlier_threshold_deg=float(
                    covis_verification_cfg.get("rotation_inlier_threshold_deg", 2.0)
                ),
                min_rotation_inlier_ratio=covis_verification_cfg.get(
                    "min_rotation_inlier_ratio"
                ),
                min_spherical_coverage_bins=int(
                    covis_verification_cfg.get("min_spherical_coverage_bins", 6)
                ),
                coverage_latitude_bins=int(
                    covis_verification_cfg.get("coverage_latitude_bins", 3)
                ),
                coverage_longitude_bins=int(
                    covis_verification_cfg.get("coverage_longitude_bins", 4)
                ),
                max_rotation_consistency_deg=float(
                    covis_verification_cfg.get("max_rotation_consistency_deg", 3.0)
                ),
                max_normalized_alignment_residual=float(
                    covis_verification_cfg.get(
                        "max_normalized_alignment_residual", 0.10
                    )
                ),
                loop_dcs_phi=None,
            )
            if self.covisibility_enabled
            else None
        )
        periodic_scale_mode = str(
            graph_cfg.get("periodic_scale_mode", "locked")
        ).strip().lower()
        if periodic_scale_mode not in {"locked", "free"}:
            raise ValueError(
                "global_graph.periodic_scale_mode must be 'locked' or 'free'"
            )
        self.periodic_scale_mode = periodic_scale_mode
        # Hierarchical submaps: interpret periodic pose-only results as
        # boundary-graph node ids (not submap ids) so corrections reach window
        # transforms / owner Sim(3).  False keeps the historical behaviour.
        self.periodic_submap_node_fix = bool(
            graph_cfg.get("periodic_submap_node_fix", False)
        )
        # P5b sparse structure BA / keyframe graph (default off).
        self.structure_ba_config = StructureBAConfig.from_mapping(
            graph_cfg.get("structure_ba")
        )
        self.structure_ba_enabled = bool(self.structure_ba_config.enabled)
        self.keyframe_graph_config = KeyframeGraphConfig.from_mapping(
            graph_cfg.get("keyframe_graph")
        )
        self.structure_graph_enabled = bool(
            self.structure_ba_enabled or self.keyframe_sim3_graph
        )
        if self.structure_graph_enabled:
            if not self.chunk_first_stride_graph:
                raise ValueError(
                    "global_graph.structure_ba requires node_mode="
                    "chunk_first_stride or keyframe_sim3"
                )
        self.structure_ba_solver = (
            StructureBASolver(self.structure_ba_config)
            if self.structure_graph_enabled
            else None
        )
        self._structure_blocks: list[StructureTrackBlock] = []
        self._structure_window_views: dict[int, dict[str, Any]] = {}
        self._structure_links: list[SharedFrameLink] = []
        self._structure_stats: list[dict[str, Any]] = []
        self.global_map_anchor_scale_information_scale = max(
            0.0,
            float(graph_cfg.get("global_map_anchor_scale_information_scale", 1.0)),
        )
        self.fusion = Stage2GlobalMapFusion(
            gaussian_map,
            voxel_sizes=tuple(fusion_cfg.get("voxel_sizes", (0.04, 0.08, 0.16, 0.32))),
            min_confidence=float(fusion_cfg.get("min_confidence", 0.05)),
            min_opacity=float(fusion_cfg.get("min_opacity", 0.02)),
            max_total_gaussians=int(fusion_cfg.get("max_total_gaussians", 0)),
            coverage_aware_budget=bool(
                fusion_cfg.get("coverage_aware_budget", False)
            ),
            coverage_coarse_cell_size=float(
                fusion_cfg.get("coverage_coarse_cell_size", 0.64)
            ),
            lazy_owner_transforms=self.lazy_submap_transforms_enabled,
        )
        self.packets: dict[int, LocalGaussianWindowPacket] = {}
        self.accepted_loop_pairs: set[tuple[int, int]] = set()
        self.submaps: dict[int, HierarchicalSubmapRecord] = {}
        self.window_to_submap: dict[int, int] = {}
        self._active_submap_id: int | None = None
        self._last_full_packet: LocalGaussianWindowPacket | None = None
        # Full packet of window k-2 (Span-2 matching needs its view-0 features).
        self._penultimate_full_packet: LocalGaussianWindowPacket | None = None
        self.window_order: list[int] = []
        self._pointmap_sim3_window_transforms: dict[int, torch.Tensor] = {}
        self._pointmap_sim3_pose_by_frame: dict[int, torch.Tensor] = {}
        self.frame_owner_window: dict[int, int] = {}
        self.frame_depth_owner_window: dict[int, int] = {}
        self.frame_windows: dict[int, set[int]] = {}
        self.frame_pose_owner_node: dict[int, int] = {}
        self.frame_local_pose_in_owner: dict[int, torch.Tensor] = {}
        self.window_anchor_nodes: dict[int, int] = {}
        self.window_end_nodes: dict[int, int] = {}
        self.boundary_node_order: list[int] = []
        self._chunk_stride_holdouts: dict[
            tuple[int, int, str], ChunkStrideHoldout
        ] = {}
        self._chunk_node_initial_scale: dict[int, float] = {}
        self._sequential_edges_since_optimization = 0
        self._has_run_global_ba = False
        self._geometry_updates: dict[int, FrameGeometryUpdate] = {}
        self._geometry_revision = 0
        self._pose_state_revision = 0
        self._window_pose_revision: dict[int, int] = {}
        self._mapper_pose_revision_by_frame: dict[int, int] = {}
        self._last_pose_state_diagnostic: dict[str, Any] | None = None
        self._last_mapper_committed_state_diagnostic: dict[str, Any] | None = None
        self._pending_geometry_batch: FrameGeometryUpdateBatch | None = None
        self._pending_map_optimization: list[tuple[int, tuple[int, ...], int]] = []
        self._optimization_packets: dict[int, LocalGaussianWindowPacket] = {}
        self._pending_seam_owner_windows: set[int] = set()
        self._last_rendered_overlap_diagnostic: dict[str, torch.Tensor] | None = None
        self._last_overlap_alignment_failure: dict[str, Any] | None = None
        self.results: list[GlobalWindowBackendResult] = []

    @staticmethod
    def _snapshot_graph_state(graph: GlobalSim3FactorGraph | None) -> dict[str, Any] | None:
        if graph is None:
            return None
        return {
            "nodes": {
                int(node): transform.clone()
                for node, transform in graph.nodes.items()
            },
            "edges": list(graph.edges),
            "edge_metadata": [
                copy.deepcopy(getattr(edge, "metadata", None))
                for edge in graph.edges
            ],
            "fixed_node_id": graph.fixed_node_id,
            "damping": float(graph.damping),
            "last_pcg_iterations": int(graph._last_pcg_iterations),
            "last_pcg_relative_residual": float(
                graph._last_pcg_relative_residual
            ),
            "last_normal_condition_estimate": float(
                graph._last_normal_condition_estimate
            ),
        }

    @staticmethod
    def _restore_graph_state(
        graph: GlobalSim3FactorGraph | None,
        state: dict[str, Any] | None,
    ) -> None:
        if graph is None or state is None:
            return
        graph.nodes = state["nodes"]
        graph.edges = state["edges"]
        for edge, metadata in zip(graph.edges, state["edge_metadata"]):
            if metadata is not None and hasattr(edge, "metadata"):
                edge.metadata.clear()
                edge.metadata.update(metadata)
        graph.fixed_node_id = state["fixed_node_id"]
        graph.damping = state["damping"]
        graph._last_pcg_iterations = state["last_pcg_iterations"]
        graph._last_pcg_relative_residual = state[
            "last_pcg_relative_residual"
        ]
        graph._last_normal_condition_estimate = state[
            "last_normal_condition_estimate"
        ]

    def _snapshot_boundary_transaction(
        self,
        *,
        extra_packets: tuple[LocalGaussianWindowPacket, ...] = (),
    ) -> dict[str, Any]:
        loop_database = getattr(self.loop_detector, "_descriptor_database", None)
        packet_variants: list[
            tuple[
                LocalGaussianWindowPacket,
                torch.Tensor,
                Any,
                Any,
                dict[str, Any],
            ]
        ] = []
        for candidate in (
            list(self.packets.values())
            + list(self._optimization_packets.values())
            + ([self._last_full_packet] if self._last_full_packet is not None else [])
            + list(extra_packets)
        ):
            if all(id(candidate) != id(item[0]) for item in packet_variants):
                packet_variants.append(
                    (
                        candidate,
                        candidate.local_poses_c2w.detach().clone(),
                        candidate.observation,
                        candidate.anchor_observation,
                        dict(candidate.metadata),
                    )
                )
        return {
            "structure_state": self._snapshot_structure_state(),
            "graph": self._snapshot_graph_state(self.graph),
            "submap_graph": self._snapshot_graph_state(self.submap_graph),
            "packets": dict(self.packets),
            "accepted_loop_pairs": set(self.accepted_loop_pairs),
            "submaps": copy.deepcopy(self.submaps),
            "window_to_submap": dict(self.window_to_submap),
            "active_submap_id": self._active_submap_id,
            "last_full_packet": self._last_full_packet,
            "penultimate_full_packet": self._penultimate_full_packet,
            "window_order": list(self.window_order),
            "pointmap_sim3_window_transforms": {
                int(window): transform.clone()
                for window, transform in self._pointmap_sim3_window_transforms.items()
            },
            "pointmap_sim3_pose_by_frame": {
                int(frame): pose.clone()
                for frame, pose in self._pointmap_sim3_pose_by_frame.items()
            },
            "frame_owner_window": dict(self.frame_owner_window),
            "frame_depth_owner_window": dict(self.frame_depth_owner_window),
            "frame_windows": {
                int(frame): set(windows)
                for frame, windows in self.frame_windows.items()
            },
            "frame_pose_owner_node": dict(self.frame_pose_owner_node),
            "frame_local_pose_in_owner": {
                int(frame): pose.clone()
                for frame, pose in self.frame_local_pose_in_owner.items()
            },
            "window_anchor_nodes": dict(self.window_anchor_nodes),
            "window_end_nodes": dict(self.window_end_nodes),
            "boundary_node_order": list(self.boundary_node_order),
            "chunk_stride_holdouts": dict(self._chunk_stride_holdouts),
            "chunk_node_initial_scale": dict(self._chunk_node_initial_scale),
            "sequential_edges": self._sequential_edges_since_optimization,
            "has_run_global_ba": self._has_run_global_ba,
            "geometry_updates": dict(self._geometry_updates),
            "geometry_revision": int(self._geometry_revision),
            "amb3r_state": (
                int(self._amb3r_lc_next),
                set(self._amb3r_lc_seen),
                set(self._amb3r_loop_seen),
            ),
            "pose_state_revision": int(self._pose_state_revision),
            "window_pose_revision": dict(self._window_pose_revision),
            "mapper_pose_revision_by_frame": dict(
                self._mapper_pose_revision_by_frame
            ),
            "last_pose_state_diagnostic": copy.deepcopy(
                self._last_pose_state_diagnostic
            ),
            "last_mapper_committed_state_diagnostic": copy.deepcopy(
                self._last_mapper_committed_state_diagnostic
            ),
            "pending_geometry_batch": self._pending_geometry_batch,
            "pending_map_optimization": list(self._pending_map_optimization),
            "optimization_packets": dict(self._optimization_packets),
            "packet_geometry_variants": packet_variants,
            "pending_seam_owner_windows": set(
                self._pending_seam_owner_windows
            ),
            "results": list(self.results),
            "rendered_overlap_diagnostic": self._last_rendered_overlap_diagnostic,
            "overlap_alignment_failure": self._last_overlap_alignment_failure,
            "fusion_depth_selected_mode": self.fusion._depth_selected_mode,
            "fusion_last_pre_cap_count": self.fusion.last_pre_cap_count,
            "fusion_last_saturated": self.fusion.last_saturated,
            "map_parameters": dict(self.map._parameters),
            "map_metadata": {
                name: getattr(self.map, name)
                for name in self._MAP_TRANSACTION_METADATA
            },
            "map_lazy_reference": {
                int(owner): value.clone()
                for owner, value in self.map._lazy_owner_reference_transforms.items()
            },
            "map_lazy_current": {
                int(owner): value.clone()
                for owner, value in self.map._lazy_owner_current_transforms.items()
            },
            "map_lazy_sh_cache": dict(self.map._lazy_sh_rotation_cache),
            "map_sky_sphere_state": {
                name: value.detach().clone()
                for name, value in self.map.sky_sphere.state_dict().items()
            },
            "mapper_sky_sphere_diagnostic": (
                None
                if self.mapper is None
                else copy.deepcopy(
                    getattr(
                        self.mapper,
                        "_pending_sky_sphere_diagnostic",
                        None,
                    )
                )
            ),
            "loop_memory": list(self.loop_detector.memory),
            "loop_descriptor_offsets": list(
                getattr(self.loop_detector, "_descriptor_offsets", [])
            ),
            "loop_descriptor_rows": int(
                getattr(self.loop_detector, "_descriptor_rows", 0)
            ),
            "loop_descriptor_database": loop_database,
            "loop_bow_state": self.loop_detector.bow_state(),
            "mapper_optimizer": (
                None if self.mapper is None else self.mapper.optimizer
            ),
            "mapper_geometry_state": (
                None
                if self.mapper is None
                or not callable(
                    getattr(
                        self.mapper,
                        "snapshot_frontend_geometry_state",
                        None,
                    )
                )
                else self.mapper.snapshot_frontend_geometry_state()
            ),
            "mapper_anchor_count": (
                None
                if self.mapper is None
                else int(self.mapper.stats.n_anchors)
            ),
        }

    def _snapshot_structure_state(self) -> dict[str, Any] | None:
        if not getattr(self, "structure_graph_enabled", False):
            return None
        return {
            "blocks": [
                (block, block.log_inv_depth.clone())
                for block in self._structure_blocks
            ],
            "views": dict(self._structure_window_views),
            "links": list(self._structure_links),
            "stats": list(self._structure_stats),
        }

    def _restore_structure_state(self, state: dict[str, Any] | None) -> None:
        if state is None:
            return
        self._structure_blocks = []
        for block, depth in state["blocks"]:
            block.log_inv_depth = depth
            self._structure_blocks.append(block)
        self._structure_window_views = state["views"]
        self._structure_links = state["links"]
        self._structure_stats = state["stats"]

    def _restore_boundary_transaction(self, state: dict[str, Any]) -> None:
        self._restore_structure_state(state.get("structure_state"))
        self._restore_graph_state(self.graph, state["graph"])
        self._restore_graph_state(self.submap_graph, state["submap_graph"])
        self._pending_keyframe_frame_locals = {}
        self.packets = state["packets"]
        self.accepted_loop_pairs = state["accepted_loop_pairs"]
        self.submaps = state["submaps"]
        self.window_to_submap = state["window_to_submap"]
        self._active_submap_id = state["active_submap_id"]
        self._last_full_packet = state["last_full_packet"]
        self._penultimate_full_packet = state.get("penultimate_full_packet")
        self.window_order = state["window_order"]
        self._pointmap_sim3_window_transforms = state[
            "pointmap_sim3_window_transforms"
        ]
        self._pointmap_sim3_pose_by_frame = state[
            "pointmap_sim3_pose_by_frame"
        ]
        self.frame_owner_window = state["frame_owner_window"]
        self.frame_depth_owner_window = state["frame_depth_owner_window"]
        self.frame_windows = state["frame_windows"]
        self.frame_pose_owner_node = state["frame_pose_owner_node"]
        self.frame_local_pose_in_owner = state[
            "frame_local_pose_in_owner"
        ]
        self.window_anchor_nodes = state["window_anchor_nodes"]
        self.window_end_nodes = state["window_end_nodes"]
        self.boundary_node_order = state["boundary_node_order"]
        self._chunk_stride_holdouts = state["chunk_stride_holdouts"]
        self._chunk_node_initial_scale = state["chunk_node_initial_scale"]
        if "amb3r_state" in state:
            (
                self._amb3r_lc_next,
                self._amb3r_lc_seen,
                self._amb3r_loop_seen,
            ) = state["amb3r_state"]
        self._sequential_edges_since_optimization = state["sequential_edges"]
        self._has_run_global_ba = state["has_run_global_ba"]
        self._geometry_updates = state["geometry_updates"]
        self._geometry_revision = state["geometry_revision"]
        self._pose_state_revision = state["pose_state_revision"]
        self._window_pose_revision = state["window_pose_revision"]
        self._mapper_pose_revision_by_frame = state[
            "mapper_pose_revision_by_frame"
        ]
        self._last_pose_state_diagnostic = state[
            "last_pose_state_diagnostic"
        ]
        self._last_mapper_committed_state_diagnostic = state[
            "last_mapper_committed_state_diagnostic"
        ]
        self._pending_geometry_batch = state["pending_geometry_batch"]
        self._pending_map_optimization = state["pending_map_optimization"]
        self._optimization_packets = state["optimization_packets"]
        for (
            variant,
            local_poses,
            observation,
            anchor_observation,
            metadata,
        ) in state.get(
            "packet_geometry_variants", ()
        ):
            variant.local_poses_c2w = local_poses
            variant.observation = observation
            variant.anchor_observation = anchor_observation
            variant.metadata.clear()
            variant.metadata.update(metadata)
        self._pending_seam_owner_windows = state[
            "pending_seam_owner_windows"
        ]
        self.results = state["results"]
        self._last_rendered_overlap_diagnostic = state[
            "rendered_overlap_diagnostic"
        ]
        self._last_overlap_alignment_failure = state[
            "overlap_alignment_failure"
        ]
        self.fusion._depth_selected_mode = state["fusion_depth_selected_mode"]
        self.fusion.last_pre_cap_count = state["fusion_last_pre_cap_count"]
        self.fusion.last_saturated = state["fusion_last_saturated"]
        self.map._parameters.clear()
        self.map._parameters.update(state["map_parameters"])
        for name, value in state["map_metadata"].items():
            setattr(self.map, name, value)
        self.map._lazy_owner_reference_transforms = state[
            "map_lazy_reference"
        ]
        self.map._lazy_owner_current_transforms = state["map_lazy_current"]
        self.map._lazy_sh_rotation_cache = state["map_lazy_sh_cache"]
        self.map.sky_sphere.load_state_dict(
            state["map_sky_sphere_state"],
            strict=True,
        )
        self.loop_detector.memory = state["loop_memory"]
        self.loop_detector._descriptor_offsets = state[
            "loop_descriptor_offsets"
        ]
        self.loop_detector._descriptor_rows = state["loop_descriptor_rows"]
        self.loop_detector._descriptor_database = state[
            "loop_descriptor_database"
        ]
        self.loop_detector.restore_bow_state(state.get("loop_bow_state"))
        if self.mapper is not None:
            mapper_geometry_state = state.get("mapper_geometry_state")
            if mapper_geometry_state is not None and callable(
                getattr(
                    self.mapper,
                    "restore_frontend_geometry_state",
                    None,
                )
            ):
                self.mapper.restore_frontend_geometry_state(
                    mapper_geometry_state
                )
            if hasattr(self.mapper, "optimizer"):
                self.mapper.optimizer = state["mapper_optimizer"]
            if hasattr(self.mapper, "stats"):
                self.mapper.stats.n_anchors = state["mapper_anchor_count"]
            self.mapper._pending_sky_sphere_diagnostic = state[
                "mapper_sky_sphere_diagnostic"
            ]

    def _dense_factor_information_options(self) -> dict[str, bool | float]:
        return {
            "normalize_information_by_count": self.normalize_dense_information_by_count,
            "information_reference_count": self.dense_information_reference_count,
        }

    @staticmethod
    def _node_from_local_pose(
        anchor_to_global: torch.Tensor,
        local_pose_c2w: torch.Tensor,
    ) -> torch.Tensor:
        global_pose = apply_sim3_to_c2w(
            anchor_to_global.to(local_pose_c2w), local_pose_c2w
        )
        scale, _, _ = sim3_components(anchor_to_global)
        return sim3_from_components(
            scale,
            global_pose[:3, :3],
            global_pose[:3, 3],
        )

    def _window_anchor_transforms(self) -> dict[int, torch.Tensor]:
        if self.hierarchical_submaps_enabled:
            assert self.submap_graph is not None
            transforms: dict[int, torch.Tensor] = {}
            for window_id, submap_id in self.window_to_submap.items():
                record = self.submaps[int(submap_id)]
                local = record.local_window_transforms.get(int(window_id))
                if local is None or int(submap_id) not in self.submap_graph.nodes:
                    continue
                transforms[int(window_id)] = (
                    self.submap_graph.transform(int(submap_id)).to(local) @ local
                ).clone()
            return transforms
        if not self.boundary_frame_graph:
            return {
                int(window_id): self.graph.transform(int(window_id)).clone()
                for window_id in self.window_order
                if int(window_id) in self.graph.nodes
            }
        return {
            int(window_id): self.graph.transform(int(anchor_node)).clone()
            for window_id, anchor_node in self.window_anchor_nodes.items()
            if int(anchor_node) in self.graph.nodes
        }

    def window_global_scale(self, window_id: int) -> float | None:
        """Local-to-global scale of a window's anchor Sim(3) (None if unknown).

        Used to express keyframe-gated non-keyframe translations, measured in
        their host window's local units, in global units.
        """

        transform = self._window_anchor_transforms().get(int(window_id))
        if transform is None:
            return None
        scale = float(sim3_components(transform)[0].detach().cpu())
        return scale if math.isfinite(scale) and scale > 0.0 else None

    def predicted_relative_window_scale(
        self, source_window_id: int, target_window_id: int
    ) -> float | None:
        """Graph prediction ``s_target / s_source`` of a target->source window Sim(3).

        A loop measurement maps target-window coordinates into the source
        window (``M = T_s^-1 T_t``), so its scale predicted by the current
        graph is the ratio of the windows' local-to-global scales.
        """

        source = self.window_global_scale(int(source_window_id))
        target = self.window_global_scale(int(target_window_id))
        if source is None or target is None:
            return None
        return float(target / source)

    def _full_sim3_global_optimize(self, *, sync_submaps: bool = True) -> Sim3GraphOptimizeResult:
        """LM over every window node of the boundary graph (root fixed).

        Frozen submaps enter through their whitened compressed summaries, so
        this also re-optimizes the submap seams with whitened information.
        The submap graph is synchronized from the result afterwards.
        """

        graph = self.graph
        saved = (graph.max_iterations, graph.pcg_iterations, graph.lock_scale_updates)
        try:
            graph.max_iterations = max(
                int(graph.max_iterations), int(self.full_sim3["global_iterations"])
            )
            graph.pcg_iterations = max(
                int(graph.pcg_iterations), int(self.full_sim3["global_pcg_iterations"])
            )
            graph.lock_scale_updates = bool(self.loop_se3_only)
            result = graph.optimize()
        finally:
            graph.max_iterations, graph.pcg_iterations, graph.lock_scale_updates = saved
        if result.accepted and sync_submaps:
            self._sync_submap_graph_from_boundary_graph()
        return result

    def _sync_submap_graph_from_boundary_graph(self) -> int:
        """Rebuild submap transforms/local geometry from the boundary graph.

        Each submap keeps its anchor node's local transform; the submap Sim(3)
        follows the anchor node and every local window/boundary transform is
        re-expressed in it.  Sequential submap edges are re-measured so the
        submap graph stays consistent with the window-level solution.
        """

        if not self.hierarchical_submaps_enabled or self.submap_graph is None:
            return 0
        synced = 0
        for submap_id in sorted(self.submaps):
            record = self.submaps[int(submap_id)]
            anchor = int(record.anchor_node_id)
            local_anchor = record.local_boundary_transforms.get(anchor)
            if (
                local_anchor is None
                or anchor not in self.graph.nodes
                or int(submap_id) not in self.submap_graph.nodes
            ):
                continue
            anchor_transform = self.graph.transform(anchor)
            self.submap_graph.nodes[int(submap_id)] = canonicalize_sim3(
                anchor_transform @ sim3_inverse(local_anchor.to(anchor_transform))
            ).detach()
            self._update_submap_local_geometry(int(submap_id))
            synced += 1
        edges = []
        for edge in self.submap_graph.edges:
            kind = getattr(edge, "edge_type", "")
            # amb3r_adjacent edges follow the window-level solution only while
            # their target submap is active; a frozen submap's chain alignment
            # stays fixed (AMB3R measures it once).
            remeasure = kind == "submap_sequential" or (
                kind == "amb3r_adjacent"
                and int(edge.target) in self.submaps
                and not self.submaps[int(edge.target)].frozen
            )
            if (
                remeasure
                and int(edge.source) in self.submap_graph.nodes
                and int(edge.target) in self.submap_graph.nodes
            ):
                source = self.submap_graph.transform(int(edge.source))
                target = self.submap_graph.transform(int(edge.target))
                edge = replace(
                    edge,
                    measurement_target_to_source=(
                        sim3_inverse(source) @ target.to(source)
                    ).detach(),
                )
            edges.append(edge)
        self.submap_graph.edges = edges
        return synced

    def _stage_keyframe_frame_locals(
        self,
        build: "structure_ba_ops.KeyframeGraphBuild",
        projected: dict[int, torch.Tensor],
    ) -> int:
        """Stage each keyframe's own pose relative to its (re-projected) owner.

        The keyframe graph optimizes one Sim(3) per keyframe view; the window
        node is their Karcher mean.  Instead of discarding the per-view
        refinement, the camera pose of every view whose frame is owned by
        that window is re-expressed in the new window node and committed with
        the next canonical pose state.
        """

        staged = 0
        for spec in build.windows.values():
            if not spec.trainable or int(spec.node_id) not in projected:
                continue
            owner = projected[int(spec.node_id)].double()
            for view, frame_id in enumerate(spec.frame_ids):
                if view == 0:
                    # View 0 defines the window node (its owner-local pose is
                    # the identity by construction of the keyframe graph).
                    continue
                node = build.keyframe_node.get((int(spec.window_id), int(view)))
                if node is None or self.frame_pose_owner_node.get(int(frame_id)) != int(spec.node_id):
                    continue
                keyframe = build.graph.nodes[int(node)].double()
                scale = sim3_components(keyframe)[0]
                camera = keyframe.clone()
                camera[:3, :3] = keyframe[:3, :3] / scale
                local = canonicalize_c2w(rebase_c2w_to_sim3_anchor(owner, camera))
                if not bool(torch.isfinite(local).all()):
                    continue
                reference = self.frame_local_pose_in_owner.get(int(frame_id))
                if reference is None:
                    continue
                self._pending_keyframe_frame_locals[int(frame_id)] = (
                    int(spec.node_id),
                    local.to(reference),
                )
                staged += 1
        return staged

    def _world_voxel_owner_mask(
        self,
        owner_window_id: int,
        config: WorldVoxelFusionConfig,
    ) -> torch.Tensor | None:
        """Map rows world-voxel fusion may touch (None: every row)."""

        gap = int(config.max_owner_window_gap)
        if gap <= 0 or int(self.map._anchor_owner_window_id.numel()) != self.map.anchor_count():
            return None
        allowed = fusion_v2_ops.allowed_owner_windows(
            int(owner_window_id), gap, self.accepted_loop_pairs
        )
        return fusion_v2_ops.owner_window_mask(self.map._anchor_owner_window_id, allowed)

    def _photometric_history_frame_ids(self, window_id: int) -> tuple[int, ...]:
        """Keyframes of the K older windows nearest to ``window_id`` (history sampling).

        Windows of the current transaction (``recent_window_count``) and the
        ``min_window_gap`` windows before it are excluded; distance is between
        the windows' anchor camera centres in the current graph.  Held-out
        frames never enter.
        """

        settings = dict(
            dict(self.map_optimize_config.get("pfgs360", {}) or {}).get("history_sampling", {}) or {}
        )
        if not bool(settings.get("enabled", False)):
            return ()
        count = max(0, int(settings.get("candidate_windows", 6)))
        gap = max(0, int(settings.get("min_window_gap", 0)))
        if count == 0:
            return ()
        recent = set(self._map_optimization_window_ids(int(window_id)))
        try:
            position = self.window_order.index(int(window_id))
        except ValueError:
            return ()
        older = [
            int(value)
            for value in self.window_order[: max(0, position - len(recent) - gap + 1)]
            if int(value) not in recent
        ]
        if not older:
            return ()
        transforms = self._window_anchor_transforms()
        if int(window_id) not in transforms:
            return ()
        center = transforms[int(window_id)][:3, 3]
        distances = sorted(
            (float((transforms[value][:3, 3].to(center) - center).norm()), value)
            for value in older
            if value in transforms
        )
        frames: list[int] = []
        heldout = self._heldout_eval_enabled()
        for _, value in distances[:count]:
            packet = self.packets.get(int(value))
            if packet is None:
                continue
            for frame_id in packet.frame_ids:
                frame = int(frame_id)
                if heldout and self.heldout_selector.is_heldout(frame):
                    continue
                if frame not in frames:
                    frames.append(frame)
        return tuple(frames)

    def _apply_pending_keyframe_frame_locals(self) -> int:
        """Commit staged keyframe-level per-frame poses (owner-local c2w)."""

        applied = 0
        for frame_id, (owner_node, local_pose) in list(
            self._pending_keyframe_frame_locals.items()
        ):
            if self.frame_pose_owner_node.get(int(frame_id)) != int(owner_node):
                continue
            if int(frame_id) not in self.frame_local_pose_in_owner:
                continue
            self.frame_local_pose_in_owner[int(frame_id)] = local_pose.clone()
            applied += 1
        self._pending_keyframe_frame_locals.clear()
        return applied

    def _recent_boundary_window_nodes(
        self,
        *,
        include_window_id: int | None = None,
    ) -> list[int]:
        """Return the configured recent graph nodes for local optimization."""

        if self.chunk_first_stride_graph:
            # In chunk-first mode every boundary entry is already one canonical
            # chunk node.  Selecting by windows would include the target node of
            # the newest window as an extra seventh node when active_nodes=6.
            return [
                int(node)
                for node in self.boundary_node_order
                if int(node) in self.graph.nodes
            ][-self.global_ba_active_nodes :]

        ordered_windows = list(self.window_order)
        if (
            include_window_id is not None
            and int(include_window_id) not in ordered_windows
        ):
            ordered_windows.append(int(include_window_id))
        selected = ordered_windows[-self.global_ba_active_nodes :]
        nodes: list[int] = []
        for window_id in selected:
            next_node = self.window_end_nodes.get(int(window_id))
            for node in (
                self.window_anchor_nodes.get(int(window_id)),
                next_node,
            ):
                if (
                    node is not None
                    and int(node) in self.graph.nodes
                    and int(node) not in nodes
                ):
                    nodes.append(int(node))
        return nodes

    def _overlap_seam_diagnostics(
        self,
        *,
        affected_window_ids: set[int] | None = None,
    ) -> dict[str, Any]:
        if self.chunk_first_stride_graph:
            del affected_window_ids
            return dict(
                self._last_pose_state_diagnostic
                or {
                    "enabled": True,
                    "mode": "canonical_pose_state_consistency",
                    "accepted": True,
                    "candidate_revision": int(self._pose_state_revision),
                    "committed_revision": int(self._pose_state_revision),
                    "reason": "no_pose_candidate",
                }
            )
        rotation_errors: list[float] = []
        center_errors: list[float] = []
        factor_count = 0
        for factor in self.graph.edges:
            if not isinstance(factor, CoincidentPanoramaFactor):
                continue
            if factor.edge_type not in {
                "overlap_shared_pose_consistency",
                "overlap_known_pose_bridge_pose_consistency",
            }:
                continue
            if factor.source not in self.graph.nodes or factor.target not in self.graph.nodes:
                continue
            source_pose = apply_sim3_to_c2w(
                self.graph.transform(factor.source).to(factor.source_local_pose),
                factor.source_local_pose,
            )
            target_pose = apply_sim3_to_c2w(
                self.graph.transform(factor.target).to(factor.target_local_pose),
                factor.target_local_pose,
            )
            rotation_errors.append(
                self._rotation_error_deg(
                    source_pose[:3, :3], target_pose[:3, :3]
                )
            )
            center_errors.append(
                float(
                    torch.linalg.norm(
                        source_pose[:3, 3] - target_pose[:3, 3]
                    )
                    .detach()
                    .cpu()
                )
            )
            factor_count += 1
        max_rotation = max(rotation_errors, default=0.0)
        max_center = max(center_errors, default=0.0)
        return {
            "enabled": self.post_optimization_seam_check_enabled,
            "quality_gating_enabled": False,
            "factor_count": factor_count,
            "max_rotation_error_deg": max_rotation,
            "max_center_error": max_center,
            "rotation_errors_deg": rotation_errors,
            "center_errors": center_errors,
            "accepted": True,
        }

    @staticmethod
    def _owner_transforms_changed(
        old: dict[int, torch.Tensor],
        new: dict[int, torch.Tensor],
        *,
        tolerance: float = 1.0e-8,
    ) -> bool:
        for owner in set(old) & set(new):
            if not torch.allclose(
                old[owner].to(new[owner]),
                new[owner],
                atol=float(tolerance),
                rtol=float(tolerance),
            ):
                return True
        return False

    def _register_hierarchical_window(
        self,
        window_id: int,
        start_node: int,
        end_node: int,
    ) -> None:
        if not self.hierarchical_submaps_enabled:
            return
        assert self.submap_graph is not None
        active = (
            None
            if self._active_submap_id is None
            else self.submaps[self._active_submap_id]
        )
        if active is None or active.frozen or len(active.window_ids) >= self.windows_per_submap:
            submap_id = len(self.submaps)
            anchor_transform = self.graph.transform(int(start_node)).clone()
            record = HierarchicalSubmapRecord(
                submap_id=submap_id,
                anchor_node_id=int(start_node),
            )
            self.submaps[submap_id] = record
            self._active_submap_id = submap_id
            self.submap_graph.add_node(submap_id, anchor_transform)
            if submap_id > 0:
                previous_id = submap_id - 1
                previous = self.submap_graph.transform(previous_id)
                measurement = sim3_inverse(previous) @ anchor_transform.to(previous)
                information = previous.new_tensor([10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 5.0])
                if self.amb3r_enabled:
                    # AMB3R adjacent edge: the chain alignment, weight 1.
                    self.submap_graph.add_edge(
                        amb3r_ops.amb3r_edge(
                            previous_id,
                            submap_id,
                            measurement,
                            weight=self.amb3r["adjacent_weight"],
                            config=self.amb3r,
                            edge_type="amb3r_adjacent",
                            metadata={"submap_anchor_node": int(start_node)},
                        )
                    )
                else:
                    self.submap_graph.add_edge(
                        Sim3GraphEdge(
                            source=previous_id,
                            target=submap_id,
                            measurement_target_to_source=measurement,
                            information_diag=information,
                            edge_type="submap_sequential",
                            metadata={
                                "submap_anchor_node": int(start_node),
                                "independent_chunk_anchor": bool(
                                    self.two_frame_overlap_enabled
                                ),
                                "windows_per_submap": self.windows_per_submap,
                            },
                        )
                    )
            active = record
        active.window_ids.append(int(window_id))
        for node in (int(start_node), int(end_node)):
            if node not in active.boundary_node_ids:
                active.boundary_node_ids.append(node)
        self.window_to_submap[int(window_id)] = int(active.submap_id)
        self._update_submap_local_geometry(active.submap_id)

    def _update_submap_local_geometry(self, submap_id: int) -> None:
        if not self.hierarchical_submaps_enabled:
            return
        assert self.submap_graph is not None
        record = self.submaps[int(submap_id)]
        submap_transform = self.submap_graph.transform(int(submap_id))
        inverse = sim3_inverse(submap_transform)
        for node in record.boundary_node_ids:
            if int(node) in self.graph.nodes:
                record.local_boundary_transforms[int(node)] = (
                    inverse @ self.graph.transform(int(node)).to(inverse)
                ).detach()
        for window_id in record.window_ids:
            anchor_node = self.window_anchor_nodes[int(window_id)]
            record.local_window_transforms[int(window_id)] = (
                inverse @ self.graph.transform(int(anchor_node)).to(inverse)
            ).detach()

    def _freeze_active_submap_if_ready(self) -> bool:
        if not self.hierarchical_submaps_enabled or self._active_submap_id is None:
            return False
        record = self.submaps[self._active_submap_id]
        if len(record.window_ids) < self.windows_per_submap:
            return False
        self._update_submap_local_geometry(record.submap_id)
        if self.compress_frozen_dense_factors:
            record.compressed_dense_factors = self._compress_frozen_submap_factors(record)
        record.frozen = True
        self._active_submap_id = None
        return True

    def _compress_frozen_submap_factors(
        self,
        record: HierarchicalSubmapRecord,
    ) -> int:
        """Replace frozen local dense factors with compact relative Sim(3) summaries."""

        boundary_nodes = {int(node) for node in record.boundary_node_ids}
        if not boundary_nodes:
            return 0
        frozen_predecessor_nodes = {
            int(node)
            for submap_id, candidate in self.submaps.items()
            if int(submap_id) != int(record.submap_id) and candidate.frozen
            for node in candidate.boundary_node_ids
        }
        retained: list[
            DenseSphericalFactorBlock | Sim3GraphEdge | CoincidentPanoramaFactor
        ] = []
        internal_holdouts_to_release: list[tuple[int, int, str]] = []
        compressed = 0
        for factor in self.graph.edges:
            source = int(factor.source)
            target = int(factor.target)
            within_record = (
                source in boundary_nodes and target in boundary_nodes
            )
            cross_frozen_boundary = (
                isinstance(factor, DenseSphericalFactorBlock)
                and factor.edge_type
                in {
                    "overlap_dense_spherical",
                }
                and (
                    (
                        source in frozen_predecessor_nodes
                        and target in boundary_nodes
                    )
                    or (
                        target in frozen_predecessor_nodes
                        and source in boundary_nodes
                    )
                )
            )
            should_compress = (
                isinstance(factor, DenseSphericalFactorBlock)
                and (
                    (
                        factor.edge_type
                        in {
                            "chunk_stride_dense_spherical",
                            "chunk_skip_dense_spherical",
                            "covisibility_dense_spherical",
                        }
                        and within_record
                    )
                    or (
                        factor.edge_type
                        in {
                            "boundary_dense_spherical",
                            "overlap_dense_spherical",
                        }
                        and (within_record or cross_frozen_boundary)
                    )
                )
            )
            if not should_compress:
                retained.append(factor)
                continue
            source_transform = self.graph.transform(int(factor.source))
            target_transform = self.graph.transform(int(factor.target)).to(source_transform)
            count = max(1, int(factor.source_depth.numel()))
            # Confidence is deliberately sub-linear and capped: more matches
            # improve certainty without allowing a single dense block to
            # dominate the complete graph solely because it is larger.
            confidence = min(8.0, max(1.0, math.sqrt(float(count) / 64.0)))
            s2_information_scale = max(
                0.0, float(factor.s2_information_scale)
            )
            depth_information_scale = max(
                0.0, float(factor.depth_information_scale)
            )
            information = source_transform.new_tensor(
                [
                    depth_information_scale,
                    depth_information_scale,
                    depth_information_scale,
                    2.0 * s2_information_scale,
                    2.0 * s2_information_scale,
                    2.0 * s2_information_scale,
                    0.5 * depth_information_scale,
                ]
            ) * confidence
            summary_metadata: dict[str, Any] = {
                "submap_id": int(record.submap_id),
                "source_edge_type": factor.edge_type,
                "source_correspondence_count": count,
                "information_confidence": confidence,
                "s2_information_scale": s2_information_scale,
                "depth_information_scale": depth_information_scale,
            }
            summary_sqrt_information = None
            if (
                self.factor_whitener is not None
                and self.whitening_config.compress_with_information
                and factor.whitened
            ):
                # Linear-Gaussian marginalization: the summary keeps the dense
                # block's Gauss-Newton information on the relative pose.
                summary_sqrt_information = compressed_summary_sqrt_information(
                    self.graph, factor
                ).detach()
                summary_metadata["unified_whitening"] = True
            retained.append(
                Sim3GraphEdge(
                    source=int(factor.source),
                    target=int(factor.target),
                    measurement_target_to_source=(
                        sim3_inverse(source_transform) @ target_transform
                    ).detach(),
                    information_diag=information,
                    edge_type="compressed_dense_summary",
                    metadata=summary_metadata,
                    sqrt_information=summary_sqrt_information,
                )
            )
            if within_record and factor.edge_type in {
                "chunk_stride_dense_spherical",
                "chunk_skip_dense_spherical",
            }:
                internal_holdouts_to_release.append(
                    (source, target, str(factor.edge_type))
                )
            compressed += 1
        self.graph.edges = retained
        for key in internal_holdouts_to_release:
            self._chunk_stride_holdouts.pop(key, None)
        return compressed

    def _apply_submap_graph_to_boundary_graph(self) -> None:
        if not self.hierarchical_submaps_enabled:
            return
        assert self.submap_graph is not None
        # Overlap-2 submaps use independent chunk-anchor nodes. Legacy
        # overlap-1 records may still share a boundary node, in which case the
        # later submap intentionally writes that node last.
        for submap_id in sorted(self.submaps):
            record = self.submaps[submap_id]
            transform = self.submap_graph.transform(submap_id)
            for node, local in record.local_boundary_transforms.items():
                self.graph.nodes[int(node)] = (transform.to(local) @ local).detach()

    @staticmethod
    def _rescale_packet_geometry(
        packet: LocalGaussianWindowPacket,
        scale: float,
    ) -> None:
        value = float(scale)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"Invalid chunk scale normalization: {value}")
        if abs(value - 1.0) <= 1.0e-8:
            return
        poses = packet.local_poses_c2w.detach().clone()
        poses[:, :3, 3] *= value
        depth = packet.observation.refined_depth.detach().clone() * value
        packet.local_poses_c2w = poses
        packet.observation = packet.observation.with_geometry(
            poses_c2w=poses.unsqueeze(0).to(packet.observation.poses_c2w),
            refined_depth=depth.to(packet.observation.refined_depth),
        )
        if packet.pre_depth_shift_depth is not None:
            packet.pre_depth_shift_depth = packet.pre_depth_shift_depth * value
        if packet.anchor_observation is not None:
            packet.anchor_observation = packet.anchor_observation.rescale_geometry(value)
        packet.metadata["global_alignment_local_scale"] = value

    @staticmethod
    def _rescaled_packet_copy(
        packet: LocalGaussianWindowPacket,
        scale: float,
    ) -> LocalGaussianWindowPacket:
        """Return an isolated packet whose complete geometry uses ``scale``."""

        value = float(scale)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"Invalid chunk scale normalization: {value}")
        poses = packet.local_poses_c2w.detach().clone()
        poses[:, :3, 3] *= value
        poses[0] = torch.eye(4, device=poses.device, dtype=poses.dtype)
        depth = packet.observation.refined_depth.detach().clone() * value
        initial_depth = packet.observation.initial_depth.detach().clone() * value
        geometry = packet.observation.with_geometry(
            poses_c2w=poses.unsqueeze(0).to(packet.observation.poses_c2w),
            refined_depth=depth.to(packet.observation.refined_depth),
        )
        observation = replace(
            geometry,
            initial_depth=initial_depth.to(geometry.initial_depth),
            depth_residual=(
                depth.to(geometry.refined_depth)
                - initial_depth.to(geometry.refined_depth)
            ),
        )
        metadata = dict(packet.metadata)
        metadata["global_alignment_local_scale"] = value
        return replace(
            packet,
            local_poses_c2w=poses,
            observation=observation,
            pre_depth_shift_depth=(
                None
                if packet.pre_depth_shift_depth is None
                else packet.pre_depth_shift_depth.detach().clone() * value
            ),
            anchor_observation=(
                None
                if packet.anchor_observation is None
                else packet.anchor_observation.rescale_geometry(value)
            ),
            metadata=metadata,
        )

    @staticmethod
    def _packet_uses_voxel_refiner(packet: LocalGaussianWindowPacket) -> bool:
        return bool(
            packet.metadata.get("voxel_anchor_refiner_requested", False)
            or packet.metadata.get("voxel_anchor_refiner_enabled", False)
        )

    def _validate_refined_packet(self, packet: LocalGaussianWindowPacket) -> bool:
        refined = self._packet_uses_voxel_refiner(packet)
        if self.voxel_anchor_refiner_enabled and not refined:
            raise RuntimeError(
                "VoxelAnchorRefiner is enabled but the frontend packet is not marked refined"
            )
        if not refined:
            return False
        if packet.anchor_observation is None:
            raise RuntimeError(
                "A Refiner-routed packet must contain provisional or final anchors"
            )
        pending = bool(packet.metadata.get("voxel_anchor_refiner_pending", False))
        if pending and self.pose_canonicalized_packet_refiner is None:
            raise RuntimeError(
                "A deferred Refiner packet requires a pose-canonicalized "
                "packet refiner callback"
            )
        if pending and not (
            self.two_frame_known_pose_bridge_enabled
            or self.two_frame_chunk_full_sim3_enabled
        ):
            raise RuntimeError(
                "Deferred Refiner packets require a two_frame_bridge_* or "
                "two_frame_pointmap_full_sim3 alignment mode"
            )
        if not self.rendered_overlap_alignment_enabled:
            raise RuntimeError(
                "Refined packets require rendered_overlap_alignment.enabled=true"
            )
        if (
            self.map_optimization_strategy
            not in {
                "pfgs360_full_50_50",
                "pfgs360_official_chunkwise",
            }
            and not self.insertion_dedup_enabled
        ):
            raise RuntimeError(
                "Refined packets require insertion_dedup.enabled=true"
            )
        if self.renderer is None:
            raise RuntimeError("Rendered refined-anchor alignment requires a renderer")
        return True

    def _finalize_pose_canonicalized_refiner_packet(
        self,
        packet: LocalGaussianWindowPacket,
    ) -> LocalGaussianWindowPacket:
        if not bool(packet.metadata.get("voxel_anchor_refiner_pending", False)):
            if not bool(packet.metadata.get("voxel_anchor_refiner_enabled", False)):
                raise RuntimeError(
                    "Refiner-routed packet is neither pending nor finalized"
                )
            return packet
        callback = self.pose_canonicalized_packet_refiner
        if callback is None:
            raise RuntimeError("Deferred Refiner callback is unavailable")
        align_refined = bool(
            self.fusion_v2_config.enabled and self.fusion_v2_config.align_refined_anchors
        )
        refined = callback(packet, return_refined_render=True) if align_refined else callback(packet)
        if refined.anchor_observation is None or not bool(
            refined.metadata.get("voxel_anchor_refiner_enabled", False)
        ):
            raise RuntimeError(
                "Pose-canonicalized Refiner callback did not return final anchors"
            )
        if bool(refined.metadata.get("voxel_anchor_refiner_pending", False)):
            raise RuntimeError("Pose-canonicalized Refiner packet is still pending")
        if align_refined:
            metadata = dict(refined.metadata)
            depth = metadata.pop("voxel_anchor_refined_render_depth", None)
            alpha = metadata.pop("voxel_anchor_refined_render_alpha", None)
            if not (torch.is_tensor(depth) and torch.is_tensor(alpha)):
                raise RuntimeError(
                    "fusion_v2.align_refined_anchors: the Refiner returned no refined render"
                )
            self._refined_alignment_depth[int(refined.window_id)] = self._gated_refined_depth(
                refined.observation.refined_depth, depth, alpha
            )
            refined = replace(refined, metadata=metadata)
        return refined

    def _gated_refined_depth(
        self,
        reference: torch.Tensor,
        depth: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        """Refined-anchor render depth on the ``reference`` grid; 0 where alpha is low."""

        depth = depth.to(reference).reshape(-1, *depth.shape[-2:])
        alpha = alpha.to(reference).reshape(-1, *alpha.shape[-2:])
        if tuple(depth.shape[-2:]) != tuple(reference.shape[-2:]):
            depth = torch.nn.functional.interpolate(
                depth.unsqueeze(1), size=tuple(reference.shape[-2:]), mode="nearest"
            ).squeeze(1)
            alpha = torch.nn.functional.interpolate(
                alpha.unsqueeze(1), size=tuple(reference.shape[-2:]), mode="nearest"
            ).squeeze(1)
        return torch.where(
            torch.isfinite(alpha)
            & (alpha >= float(self.fusion_v2_config.two_stage_alpha_threshold))
            & torch.isfinite(depth),
            depth,
            torch.zeros_like(depth),
        ).reshape(reference.shape)

    @staticmethod
    def _single_camera_render_tensor(
        package: dict[str, Any],
        name: str,
    ) -> torch.Tensor:
        value = package.get(name)
        if not torch.is_tensor(value):
            raise RuntimeError(f"Renderer package is missing tensor {name!r}")
        if value.ndim == 4:
            if int(value.shape[0]) != 1:
                raise RuntimeError(f"Single-camera {name} must have a leading size of one")
            value = value[0]
        if value.ndim == 2:
            value = value.unsqueeze(0)
        if value.ndim != 3 or int(value.shape[0]) != 1:
            raise RuntimeError(
                f"Single-camera {name} must have shape 1xHxW, got {tuple(value.shape)}"
            )
        return value

    @staticmethod
    def _single_camera_visibility(
        package: dict[str, Any],
        *,
        expected_count: int,
        require_accumulated: bool = False,
    ) -> torch.Tensor:
        accumulated = package.get("accum_visible")
        if require_accumulated and not torch.is_tensor(accumulated):
            raise RuntimeError(
                "Rendered alignment/hash requires gsplat360 accum_visible"
            )
        value = (
            accumulated
            if torch.is_tensor(accumulated)
            else package.get("visibility_filter")
        )
        if not torch.is_tensor(value):
            raise RuntimeError("Renderer package is missing visibility_filter")
        if value.ndim == 2:
            if int(value.shape[0]) != 1:
                raise RuntimeError(
                    "Single-camera visibility_filter must have a leading size of one"
                )
            value = value[0]
        value = value.bool().reshape(-1)
        if int(value.numel()) != int(expected_count):
            raise RuntimeError(
                "Renderer visibility_filter does not match the Gaussian count: "
                f"{int(value.numel())} != {int(expected_count)}"
            )
        return value

    def _render_refined_anchor_frame(
        self,
        packet: LocalGaussianWindowPacket,
        frame_id: int,
        *,
        exclude_target_only_anchors: bool = False,
    ) -> RenderedSharedFrame:
        if self.renderer is None or packet.anchor_observation is None:
            raise RuntimeError("Refined-anchor rendering requires anchors and a renderer")
        anchor = packet.anchor_observation
        height, width = anchor.image_size
        frame_index = packet.frame_index(int(frame_id))
        camera_pose = anchor.local_poses_c2w[0, frame_index].to(
            device=anchor.xyz.device,
            dtype=anchor.xyz.dtype,
        )
        camera = PanoRenderCamera(height, width, camera_pose)
        selected_indices = None
        if exclude_target_only_anchors:
            membership = anchor.membership
            if int(membership.anchor_index.numel()) == 0:
                raise RuntimeError(
                    "Non-self overlap rendering requires provisional anchor membership"
                )
            supported_elsewhere = torch.zeros(
                anchor.num_anchors,
                device=anchor.xyz.device,
                dtype=torch.bool,
            )
            other = membership.source_view_index != int(frame_index)
            if bool(other.any()):
                supported_elsewhere[
                    membership.anchor_index[other].to(supported_elsewhere.device)
                ] = True
            selected_indices = torch.nonzero(
                supported_elsewhere
                & (anchor.batch_index == 0),
                as_tuple=False,
            ).flatten()
            if int(selected_indices.numel()) == 0:
                raise RuntimeError(
                    f"Frame {frame_id} has no non-self-supported provisional anchors"
                )
        explicit = anchor.materialize_batch(
            [camera],
            batch_index=0,
            anchor_indices=selected_indices,
        )
        if anchor.xyz.device.type == "cuda":
            torch.cuda.synchronize(anchor.xyz.device)
        start = time.perf_counter()
        with torch.inference_mode():
            package = self.renderer.render_cameras([camera], explicit)
        if anchor.xyz.device.type == "cuda":
            torch.cuda.synchronize(anchor.xyz.device)
        elapsed = float(time.perf_counter() - start)
        explicit_visibility = self._single_camera_visibility(
            package,
            expected_count=int(explicit.anchor_indices.numel()),
            require_accumulated=isinstance(self.renderer, PFGS360Renderer),
        )
        visibility = torch.zeros(
            anchor.num_anchors,
            device=anchor.xyz.device,
            dtype=torch.bool,
        )
        visibility[explicit.anchor_indices] = explicit_visibility.to(visibility.device)
        return RenderedSharedFrame(
            depth=self._single_camera_render_tensor(package, "depth"),
            alpha=self._single_camera_render_tensor(package, "alpha"),
            anchor_visibility=visibility,
            render_seconds=elapsed,
        )

    def _render_refined_anchor_shared_frame(
        self,
        packet: LocalGaussianWindowPacket,
    ) -> RenderedSharedFrame:
        """Legacy first-frame renderer used by scale-only alignment."""

        return self._render_refined_anchor_frame(packet, int(packet.frame_ids[0]))

    def _render_global_pose_frame(
        self,
        pose_c2w: torch.Tensor,
        *,
        image_size: tuple[int, int],
    ) -> RenderedSharedFrame:
        if self.renderer is None:
            raise RuntimeError("Global shared-frame rendering requires a renderer")
        height, width = (int(value) for value in image_size)
        device, dtype = self.map.xyz.device, self.map.xyz.dtype
        c2w = pose_c2w.to(device=device, dtype=dtype)
        if tuple(c2w.shape) != (4, 4):
            raise ValueError("Global render pose must have shape 4x4")
        camera = PanoRenderCamera(height, width, c2w)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode():
            package = self.renderer.render_cameras([camera], self.map)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = float(time.perf_counter() - start)
        return RenderedSharedFrame(
            depth=self._single_camera_render_tensor(package, "depth"),
            alpha=self._single_camera_render_tensor(package, "alpha"),
            anchor_visibility=self._single_camera_visibility(
                package,
                expected_count=self.map.anchor_count(),
                require_accumulated=isinstance(self.renderer, PFGS360Renderer),
            ),
            render_seconds=elapsed,
        )

    def _render_two_new_frame_global_views(
        self,
        packet: LocalGaussianWindowPacket,
        window_transform: torch.Tensor,
        *,
        new_frame_indices: tuple[int, int],
    ) -> tuple[torch.Tensor, dict[int, RenderedSharedFrame], float]:
        if packet.anchor_observation is None:
            raise RuntimeError("Two-frame global rendering requires anchor geometry")
        if len(new_frame_indices) != 2:
            raise RuntimeError("Exactly two non-overlap frames are required")
        global_poses = packet.global_poses(window_transform)
        rendered: dict[int, RenderedSharedFrame] = {}
        seconds = 0.0
        for frame_index in new_frame_indices:
            frame = self._render_global_pose_frame(
                global_poses[int(frame_index)],
                image_size=packet.anchor_observation.image_size,
            )
            rendered[int(frame_index)] = frame
            seconds += float(frame.render_seconds)
        return global_poses, rendered, seconds

    def _query_global_pose_frame(
        self,
        pose_c2w: torch.Tensor,
        query_values: torch.Tensor,
        *,
        image_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        if self.renderer is None:
            raise RuntimeError("Gaussian query attribution requires a renderer")
        height, width = (int(value) for value in image_size)
        device, dtype = self.map.xyz.device, self.map.xyz.dtype
        camera = PanoRenderCamera(
            height,
            width,
            pose_c2w.to(device=device, dtype=dtype),
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode():
            package = self.renderer.render(
                camera,
                self.map,
                query_values=query_values.to(device=device, dtype=torch.float32),
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = float(time.perf_counter() - start)
        answers = package.get("query_answers")
        accumulated = package.get("accum_visible")
        if not torch.is_tensor(answers) or not torch.is_tensor(accumulated):
            raise RuntimeError(
                "error_gaussian_prune requires gsplat360 query_answers and accum_visible"
            )
        if answers.ndim == 3 and int(answers.shape[0]) == 1:
            answers = answers[0]
        if accumulated.ndim == 2 and int(accumulated.shape[0]) == 1:
            accumulated = accumulated[0]
        answers = answers.to(device=device, dtype=dtype)
        accumulated = accumulated.to(device=device, dtype=dtype).reshape(-1)
        expected = self.map.anchor_count()
        if tuple(answers.shape) != (expected, int(query_values.shape[-1])):
            raise RuntimeError(
                "query_answers must have shape NxK matching the current map"
            )
        if int(accumulated.numel()) != expected:
            raise RuntimeError("accum_visible must have one value per Gaussian")
        if not bool(torch.isfinite(answers).all()) or not bool(
            torch.isfinite(accumulated).all()
        ):
            raise RuntimeError("Gaussian query attribution returned non-finite values")
        visible = self._single_camera_visibility(
            package,
            expected_count=expected,
            require_accumulated=True,
        ).to(device=device)
        return answers, accumulated, visible, elapsed

    @torch.no_grad()
    def _accumulate_and_prune_error_gaussians(
        self,
        packet: LocalGaussianWindowPacket,
        window_transform: torch.Tensor,
        *,
        new_frame_indices: tuple[int, int],
        global_poses: torch.Tensor,
        rendered_views: dict[int, RenderedSharedFrame],
    ) -> tuple[dict[str, int | float], int, float]:
        """Delete old foreground Gaussians supported by two query-attributed hits."""

        if len(new_frame_indices) != 2:
            raise RuntimeError("Error-Gaussian pruning requires exactly two new frames")
        count_before = self.map.anchor_count()
        if count_before <= 0:
            return {"error_prune_applied": 0, "error_pruned": 0}, 0, 0.0
        if int(self.map._anchor_inlier_obs.numel()) != count_before or int(
            self.map._anchor_outlier_obs.numel()
        ) != count_before:
            raise RuntimeError("Error-prune evidence does not match the Gaussian map")

        scale = sim3_components(
            window_transform.to(device=self.map.xyz.device, dtype=self.map.xyz.dtype)
        )[0]
        threshold = float(self.error_gaussian_prune_relative_threshold)
        stats: dict[str, int | float] = {
            "error_prune_enabled": 1,
            "error_prune_applied": 1,
            "error_prune_query_views": 0,
            "error_prune_rerender_views": 0,
            "error_prune_evidence_carryover": int(
                (self.map._anchor_inlier_obs > 0).sum().item()
            ),
        }
        query_seconds = 0.0
        query_visible_total = 0
        new_replacement_hits = 0
        new_inconsistency_hits = 0
        replacement_increment = torch.zeros(count_before, dtype=torch.int32)
        inconsistency_increment = torch.zeros(count_before, dtype=torch.int32)
        for frame_index in new_frame_indices:
            frame_index = int(frame_index)
            frame_id = int(packet.frame_ids[frame_index])
            rendered = rendered_views.get(frame_index)
            if rendered is None:
                raise RuntimeError(f"Missing global render for frame index {frame_index}")
            new_depth = (
                packet.observation.refined_depth[0, frame_index]
                .to(device=self.map.xyz.device, dtype=self.map.xyz.dtype)
                * scale
            )
            confidence = packet.observation.confidence[0, frame_index].to(
                device=new_depth.device, dtype=new_depth.dtype
            )
            trusted = (
                packet.finite_gaussian_mask[0, frame_index].to(new_depth.device)
                & packet.static_mask[0, frame_index].to(new_depth.device)
                & packet.geometry_consistency[0, frame_index].to(new_depth.device)
                & ~packet.sky_mask[0, frame_index].to(new_depth.device)
                & torch.isfinite(new_depth)
                & (new_depth > 0.0)
                & torch.isfinite(confidence)
                & (confidence >= self.error_gaussian_prune_min_depth_confidence)
            )
            global_depth = rendered.depth.to(new_depth)
            global_alpha = rendered.alpha.to(new_depth)
            global_valid = (
                torch.isfinite(global_depth)
                & (global_depth > 0.0)
                & torch.isfinite(global_alpha)
                & (global_alpha >= self.error_gaussian_prune_alpha_threshold)
            )
            comparable = trusted & global_valid
            old_front = comparable & (
                global_depth < (1.0 - threshold) * new_depth
            )
            new_front = comparable & (
                new_depth < (1.0 - threshold) * global_depth
            )
            consistent = comparable & ~(old_front | new_front)
            inconsistency = old_front | new_front
            query_values = torch.stack(
                [inconsistency[0].float(), old_front[0].float()], dim=-1
            )
            answers, accumulated, visible, elapsed = self._query_global_pose_frame(
                global_poses[frame_index],
                query_values,
                image_size=packet.anchor_observation.image_size,
            )
            query_seconds += elapsed
            stats["error_prune_query_views"] = int(
                stats["error_prune_query_views"]
            ) + 1
            valid_responsibility = visible & (accumulated > 0.0)
            responsibility = torch.zeros_like(answers)
            responsibility[valid_responsibility] = (
                answers[valid_responsibility]
                / accumulated[valid_responsibility, None].clamp_min(1.0e-12)
            )
            inconsistency_hit = valid_responsibility & (
                responsibility[:, 0]
                >= self.error_gaussian_prune_responsibility_threshold
            )
            replacement_hit = valid_responsibility & (
                responsibility[:, 1]
                >= self.error_gaussian_prune_responsibility_threshold
            )
            inconsistency_rows = torch.nonzero(
                inconsistency_hit, as_tuple=False
            ).flatten().cpu()
            replacement_rows = torch.nonzero(
                replacement_hit, as_tuple=False
            ).flatten().cpu()
            inconsistency_increment[inconsistency_rows] += 1
            replacement_increment[replacement_rows] += 1
            view_visible = int(valid_responsibility.sum().detach().cpu())
            view_inconsistency_hits = int(inconsistency_rows.numel())
            view_replacement_hits = int(replacement_rows.numel())
            query_visible_total += view_visible
            new_inconsistency_hits += view_inconsistency_hits
            new_replacement_hits += view_replacement_hits
            stats.update(
                {
                    f"error_prune_view_{frame_id}_reliable_pixels": int(
                        trusted.sum().detach().cpu()
                    ),
                    f"error_prune_view_{frame_id}_old_front_pixels": int(
                        old_front.sum().detach().cpu()
                    ),
                    f"error_prune_view_{frame_id}_new_front_pixels": int(
                        new_front.sum().detach().cpu()
                    ),
                    f"error_prune_view_{frame_id}_consistent_pixels": int(
                        consistent.sum().detach().cpu()
                    ),
                    f"error_prune_view_{frame_id}_no_valid_pixels": int(
                        (~comparable).sum().detach().cpu()
                    ),
                    f"error_prune_view_{frame_id}_query_visible": view_visible,
                    f"error_prune_view_{frame_id}_inconsistency_hits": view_inconsistency_hits,
                    f"error_prune_view_{frame_id}_replacement_hits": view_replacement_hits,
                    f"error_prune_view_{frame_id}_mean_replacement_responsibility": float(
                        responsibility[valid_responsibility, 1].mean().detach().cpu()
                    )
                    if bool(valid_responsibility.any())
                    else 0.0,
                }
            )

        self.map._anchor_outlier_obs += inconsistency_increment
        self.map._anchor_inlier_obs += replacement_increment
        eligible_cpu = (
            self.map._anchor_inlier_obs
            >= int(self.error_gaussian_prune_min_replacement_hits)
        )
        eligible = int(eligible_cpu.sum().item())
        deleted = 0
        if eligible > 0:
            deleted = int(
                self.map.prune_anchors(
                    eligible_cpu.to(device=self.map.xyz.device, dtype=torch.bool)
                )
            )
        stats.update(
            {
                "error_prune_query_visible": query_visible_total,
                "error_prune_new_inconsistency_hits": new_inconsistency_hits,
                "error_prune_new_replacement_hits": new_replacement_hits,
                "error_prune_eligible": eligible,
                "error_pruned": deleted,
                "error_prune_anchor_count_before": count_before,
                "error_prune_anchor_count_after": self.map.anchor_count(),
                "error_prune_deleted_fraction": float(deleted / max(1, count_before)),
                "error_prune_query_seconds": query_seconds,
            }
        )
        return stats, deleted, query_seconds

    @staticmethod
    def _classify_incoming_anchor_depths(
        incoming_depth: torch.Tensor,
        global_depth: torch.Tensor,
        global_alpha: torch.Tensor,
        source_support: torch.Tensor,
        *,
        relative_threshold: float = 0.15,
        alpha_threshold: float = 0.05,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int | float]]:
        """Classify analytically projected anchors against rendered global depth.

        Class ids are exclusive: 0=hole, 1=front, 2=consistent, 3=behind,
        and 4=no-valid projection.  Hole/front/no-valid anchors are retained;
        consistent/behind anchors are suppressed before spatial hashing.
        """

        if not (
            incoming_depth.shape
            == global_depth.shape
            == global_alpha.shape
            == source_support.shape
        ):
            raise ValueError("Depth-gate tensors must have matching NxV shapes")
        if incoming_depth.ndim != 2:
            raise ValueError("Depth-gate tensors must have shape NxV")
        threshold = float(relative_threshold)
        alpha_min = float(alpha_threshold)
        projected = (
            source_support.bool()
            & torch.isfinite(incoming_depth)
            & (incoming_depth > 0.0)
        )
        valid_global = (
            projected
            & torch.isfinite(global_depth)
            & (global_depth > 0.0)
            & torch.isfinite(global_alpha)
            & (global_alpha >= alpha_min)
        )
        ratio = incoming_depth / global_depth.clamp_min(1.0e-8)
        ratio = torch.where(
            valid_global,
            ratio,
            torch.full_like(ratio, torch.inf),
        )
        valid_count = valid_global.sum(dim=1)
        projected_count = projected.sum(dim=1)
        sorted_ratio = ratio.sort(dim=1).values
        rows = torch.arange(
            int(ratio.shape[0]), device=ratio.device, dtype=torch.long
        )
        lower_index = ((valid_count - 1).clamp_min(0) // 2).long()
        upper_index = (valid_count.clamp_min(1) // 2).long()
        lower = sorted_ratio[rows, lower_index]
        upper = sorted_ratio[rows, upper_index]
        median_ratio = 0.5 * (lower + upper)

        class_id = torch.full(
            (int(ratio.shape[0]),), 4, device=ratio.device, dtype=torch.long
        )
        hole = (projected_count > 0) & (valid_count == 0)
        class_id[hole] = 0
        has_global = valid_count > 0
        front = has_global & (median_ratio < 1.0 - threshold)
        consistent = has_global & (median_ratio >= 1.0 - threshold) & (
            median_ratio <= 1.0 + threshold
        )
        behind = has_global & (median_ratio > 1.0 + threshold)
        class_id[front] = 1
        class_id[consistent] = 2
        class_id[behind] = 3
        keep = (class_id == 0) | (class_id == 1) | (class_id == 4)

        per_view_class = torch.full_like(ratio, -1, dtype=torch.long)
        per_view_class[valid_global & (ratio < 1.0 - threshold)] = 1
        per_view_class[
            valid_global
            & (ratio >= 1.0 - threshold)
            & (ratio <= 1.0 + threshold)
        ] = 2
        per_view_class[valid_global & (ratio > 1.0 + threshold)] = 3
        two_view = valid_count == 2
        if int(ratio.shape[1]) == 2:
            agreement = two_view & (
                per_view_class[:, 0] == per_view_class[:, 1]
            )
        else:
            comparable = torch.where(
                valid_global,
                per_view_class,
                torch.full_like(per_view_class, 4),
            )
            agreement = two_view & (
                comparable.min(dim=1).values == comparable.max(dim=1).values
            )
        comparable_count = int(two_view.sum().detach().cpu())
        agreement_count = int(agreement.sum().detach().cpu())
        count = int(class_id.numel())
        kept = int(keep.sum().detach().cpu())
        stats: dict[str, int | float] = {
            "depth_gate_requested": count,
            "depth_gate_kept": kept,
            "depth_gate_dropped": count - kept,
            "depth_gate_keep_rate": float(kept / max(1, count)),
            "depth_gate_hole": int((class_id == 0).sum().detach().cpu()),
            "depth_gate_front": int((class_id == 1).sum().detach().cpu()),
            "depth_gate_consistent": int((class_id == 2).sum().detach().cpu()),
            "depth_gate_behind": int((class_id == 3).sum().detach().cpu()),
            "depth_gate_no_valid": int((class_id == 4).sum().detach().cpu()),
            "depth_gate_two_view_comparable": comparable_count,
            "depth_gate_two_view_agreement": agreement_count,
            "depth_gate_two_view_agreement_rate": float(
                agreement_count / max(1, comparable_count)
            ),
        }
        return keep, class_id, stats

    @torch.no_grad()
    def _apply_two_new_frame_depth_gate(
        self,
        packet: LocalGaussianWindowPacket,
        prepared,
        window_transform: torch.Tensor,
        *,
        new_frame_indices: tuple[int, int],
        rendered_views: dict[int, RenderedSharedFrame] | None = None,
        global_poses: torch.Tensor | None = None,
    ) -> tuple[
        Any,
        torch.Tensor,
        torch.Tensor,
        dict[str, int | float],
        float,
        torch.Tensor,
    ]:
        """Use two global renders and zero incoming renders to gate new anchors."""

        if packet.anchor_observation is None:
            raise RuntimeError("Insertion depth gate requires an anchor observation")
        if prepared.source_anchor_indices is None:
            raise RuntimeError("Insertion depth gate requires source anchor indices")
        if len(new_frame_indices) != 2:
            raise RuntimeError(
                "Insertion depth gate requires exactly two non-overlap frames"
            )
        source_view_mask = packet.metadata.get("voxel_anchor_source_view_mask")
        if not torch.is_tensor(source_view_mask):
            raise RuntimeError("Insertion depth gate requires source-view support")

        if (rendered_views is None) != (global_poses is None):
            raise ValueError(
                "rendered_views and global_poses must be provided together"
            )
        if rendered_views is None or global_poses is None:
            global_poses, rendered_views, render_seconds = (
                self._render_two_new_frame_global_views(
                    packet,
                    window_transform,
                    new_frame_indices=new_frame_indices,
                )
            )
        else:
            render_seconds = 0.0
        xyz = prepared.batch.xyz
        source_rows = prepared.source_anchor_indices.to(
            device=source_view_mask.device, dtype=torch.long
        )
        anchor_support = source_view_mask.to(dtype=torch.long).index_select(
            0, source_rows
        )
        existing_visibility = torch.zeros(
            self.map.anchor_count(), device=self.map.xyz.device, dtype=torch.bool
        )
        incoming_depths: list[torch.Tensor] = []
        global_depths: list[torch.Tensor] = []
        global_alphas: list[torch.Tensor] = []
        source_supports: list[torch.Tensor] = []
        stats: dict[str, int | float] = {
            "depth_gate_views": 2,
            "depth_gate_incoming_render_views": 0,
            "depth_gate_global_render_views": 2,
        }
        height, width = (
            int(value) for value in packet.anchor_observation.image_size
        )
        for frame_index in new_frame_indices:
            frame_id = int(packet.frame_ids[int(frame_index)])
            rendered = rendered_views.get(int(frame_index))
            if rendered is None:
                raise RuntimeError(
                    f"Missing pre-rendered global view for frame index {frame_index}"
                )
            existing_visibility |= rendered.anchor_visibility.to(
                existing_visibility.device
            )
            pose = global_poses[int(frame_index)].to(device=xyz.device, dtype=xyz.dtype)
            camera_xyz = (xyz - pose[:3, 3]) @ pose[:3, :3]
            ray_depth = torch.linalg.norm(camera_xyz, dim=-1)
            bearing = camera_xyz / ray_depth.unsqueeze(-1).clamp_min(1.0e-8)
            if int(xyz.shape[0]) == 0:
                sampled_depth = ray_depth.clone()
                sampled_alpha = ray_depth.clone()
            else:
                pixel = bearing_to_erp_pixel(
                    bearing, height, width, wrap=True
                )
                sampled_depth = sample_erp_with_wrap(
                    rendered.depth.to(device=xyz.device, dtype=xyz.dtype), pixel
                ).reshape(-1)
                sampled_alpha = sample_erp_with_wrap(
                    rendered.alpha.to(device=xyz.device, dtype=xyz.dtype), pixel
                ).reshape(-1)
            source_supported = (
                anchor_support.to(device=xyz.device) & (1 << int(frame_index))
            ) != 0
            incoming_depths.append(ray_depth)
            global_depths.append(sampled_depth)
            global_alphas.append(sampled_alpha)
            source_supports.append(source_supported)
            depth_valid = torch.isfinite(rendered.depth) & (rendered.depth > 0.0)
            alpha_valid = torch.isfinite(rendered.alpha) & (
                rendered.alpha >= self.insertion_depth_gate_alpha_threshold
            )
            stats[f"depth_gate_view_{frame_id}_global_depth_coverage"] = float(
                depth_valid.float().mean().detach().cpu()
            )
            stats[f"depth_gate_view_{frame_id}_global_alpha_coverage"] = float(
                alpha_valid.float().mean().detach().cpu()
            )
            stats[f"prehash_view_{frame_id}_existing_valid_coverage"] = float(
                (depth_valid & alpha_valid).float().mean().detach().cpu()
            )

        keep, _, classification_stats = self._classify_incoming_anchor_depths(
            torch.stack(incoming_depths, dim=1),
            torch.stack(global_depths, dim=1),
            torch.stack(global_alphas, dim=1),
            torch.stack(source_supports, dim=1),
            relative_threshold=self.insertion_depth_gate_relative_threshold,
            alpha_threshold=self.insertion_depth_gate_alpha_threshold,
        )
        selected = torch.nonzero(keep, as_tuple=False).flatten().to(
            prepared.batch.xyz.device
        )
        prepared = prepared.index(selected)
        incoming_visibility = torch.ones(
            packet.anchor_observation.num_anchors,
            device=packet.anchor_observation.xyz.device,
            dtype=torch.bool,
        )
        stats.update(classification_stats)
        stats["hash_candidates"] = len(prepared.batch)
        stats["hash_visible_incoming"] = len(prepared.batch)
        stats["hash_visible_existing"] = int(
            existing_visibility.sum().detach().cpu()
        )
        return (
            prepared,
            incoming_visibility,
            existing_visibility,
            stats,
            render_seconds,
            global_poses,
        )

    def _render_global_shared_frame(
        self,
        shared_transform: torch.Tensor,
        *,
        image_size: tuple[int, int],
    ) -> RenderedSharedFrame:
        if self.renderer is None:
            raise RuntimeError("Global shared-frame rendering requires a renderer")
        height, width = (int(value) for value in image_size)
        device, dtype = self.map.xyz.device, self.map.xyz.dtype
        _, rotation, translation = sim3_components(
            shared_transform.to(device=device, dtype=dtype)
        )
        c2w = torch.eye(4, device=device, dtype=dtype)
        c2w[:3, :3] = rotation
        c2w[:3, 3] = translation
        return self._render_global_pose_frame(
            c2w,
            image_size=(height, width),
        )

    def _estimate_rendered_depth_scale(
        self,
        local_depth: torch.Tensor,
        global_depth: torch.Tensor,
        *,
        local_valid: torch.Tensor,
        global_valid: torch.Tensor,
        local_sky_probability: torch.Tensor | None,
        global_sky_probability: torch.Tensor | None,
        shared_scale: float,
        seed: int,
    ) -> tuple[float | None, dict[str, Any], torch.Tensor, torch.Tensor]:
        """Estimate the absolute local-to-world scale from shared-frame depth."""

        shared = float(shared_scale)
        if not math.isfinite(shared) or shared <= 0.0:
            raise ValueError("The shared graph-node scale must be positive and finite")
        solve_start = time.perf_counter()
        samples = sample_joint_valid_fibonacci_uv(
            local_depth,
            global_depth,
            count=self.rendered_alignment_max_points,
            oversample_factor=self.fibonacci_oversample_factor,
            min_depth=self.fibonacci_min_depth,
            max_depth=self.fibonacci_max_depth,
            source_valid=local_valid,
            target_valid=global_valid,
            source_sky_probability=local_sky_probability,
            target_sky_probability=global_sky_probability,
            sky_threshold=self.sky_threshold,
            seed=int(seed),
        )
        count = int(samples.source_depth.numel())
        diagnostics: dict[str, Any] = {
            "mode": "shared_frame_scale_only",
            "shared_scale": shared,
            "s_shared": shared,
            "valid_points": count,
            "fibonacci_seed": int(samples.seed),
            "fibonacci_longitude_phase": float(samples.longitude_phase),
        }
        empty_inliers = torch.zeros(count, device=samples.source_depth.device, dtype=torch.bool)
        if count < self.rendered_alignment_min_points:
            diagnostics.update(
                {
                    "reason": "insufficient_rendered_overlap_support",
                    "accepted": False,
                    "scale_solve_seconds": float(time.perf_counter() - solve_start),
                }
            )
            return None, diagnostics, samples.uv, empty_inliers

        log_ratio = (
            samples.target_depth.clamp_min(1.0e-8).log()
            - samples.source_depth.clamp_min(1.0e-8).log()
        )
        estimate = log_ratio.median()
        for _ in range(3):
            residual = log_ratio - estimate
            centered = residual - residual.median()
            mad = centered.abs().median()
            robust_sigma = (1.4826 * mad).clamp_min(1.0e-6)
            huber_delta = (1.345 * robust_sigma).clamp_min(1.0e-4)
            weights = torch.where(
                residual.abs() <= huber_delta,
                torch.ones_like(residual),
                huber_delta / residual.abs().clamp_min(1.0e-8),
            )
            estimate = (weights * log_ratio).sum() / weights.sum().clamp_min(1.0e-8)

        absolute_scale_tensor = estimate.exp()
        absolute_scale = float(absolute_scale_tensor.detach().cpu())
        correction = absolute_scale / shared
        aligned_local = samples.source_depth * absolute_scale_tensor
        relative_error = (
            (aligned_local - samples.target_depth).abs()
            / samples.target_depth.abs().clamp_min(1.0e-6)
        )
        inliers = (
            relative_error <= self.rendered_alignment_max_median_relative_error
        )
        inlier_ratio = float(inliers.float().mean().detach().cpu())
        median_error = float(relative_error.median().detach().cpu())
        p90_error = float(
            torch.quantile(relative_error.float(), 0.90).detach().cpu()
        )
        scale_ok = (
            math.isfinite(correction)
            and 1.0 / self.rendered_alignment_max_scale_change
            <= correction
            <= self.rendered_alignment_max_scale_change
        )
        accepted = (
            scale_ok
            and inlier_ratio >= self.rendered_alignment_min_inlier_ratio
            and median_error <= self.rendered_alignment_max_median_relative_error
        )
        diagnostics.update(
            {
                "absolute_scale": absolute_scale,
                "s_absolute": absolute_scale,
                "chunk_scale_normalization": correction,
                "c": correction,
                "inlier_points": int(inliers.sum().item()),
                "inlier_ratio": inlier_ratio,
                "median_relative_error": median_error,
                "p90_relative_error": p90_error,
                "accepted": bool(accepted),
                "reason": "accepted" if accepted else "rendered_scale_gate_rejected",
                "scale_solve_seconds": float(time.perf_counter() - solve_start),
            }
        )
        return (
            correction if accepted else None,
            diagnostics,
            samples.uv,
            inliers,
        )

    def _rendered_shared_frame_alignment(
        self,
        previous: LocalGaussianWindowPacket,
        target: LocalGaussianWindowPacket,
        shared_transform: torch.Tensor,
    ) -> tuple[float | None, dict[str, Any]]:
        if target.anchor_observation is None:
            raise RuntimeError("Rendered overlap alignment requires refined anchors")
        frame_id = int(target.frame_ids[0])
        if int(previous.frame_ids[-1]) != frame_id:
            raise RuntimeError(
                "Rendered overlap alignment requires previous last == current first"
            )
        previous_index = previous.frame_index(frame_id)
        target_index = target.frame_index(frame_id)
        local_render = self._render_refined_anchor_shared_frame(target)
        global_render = self._render_global_shared_frame(
            shared_transform,
            image_size=target.anchor_observation.image_size,
        )
        global_depth = global_render.depth.to(local_render.depth)
        global_alpha = global_render.alpha.to(local_render.alpha)
        local_semantic_valid = (
            target.finite_gaussian_mask[0, target_index]
            & target.static_mask[0, target_index]
            & target.geometry_consistency[0, target_index]
            & ~target.sky_mask[0, target_index]
        ).to(local_render.depth.device)
        global_semantic_valid = (
            previous.finite_gaussian_mask[0, previous_index]
            & previous.static_mask[0, previous_index]
            & previous.geometry_consistency[0, previous_index]
            & ~previous.sky_mask[0, previous_index]
        ).to(local_render.depth.device)
        local_valid = (
            local_semantic_valid
            & torch.isfinite(local_render.depth)
            & (local_render.depth > 0.0)
            & torch.isfinite(local_render.alpha)
            & (local_render.alpha >= self.rendered_alignment_alpha_threshold)
        )
        global_valid = (
            global_semantic_valid
            & torch.isfinite(global_depth)
            & (global_depth > 0.0)
            & torch.isfinite(global_alpha)
            & (global_alpha >= self.rendered_alignment_alpha_threshold)
        )
        shared_scale, _, _ = sim3_components(shared_transform)
        seed = (
            self.fibonacci_seed
            + 1_000_003 * int(previous.window_id)
            + 10_007 * int(target.window_id)
            + 101 * frame_id
        ) & 0x7FFFFFFF
        correction, diagnostics, sampled_uv, inliers = (
            self._estimate_rendered_depth_scale(
                local_render.depth,
                global_depth,
                local_valid=local_valid,
                global_valid=global_valid,
                local_sky_probability=target.sky_prob[0, target_index].to(
                    local_render.depth
                ),
                global_sky_probability=previous.sky_prob[0, previous_index].to(
                    local_render.depth
                ),
                shared_scale=float(shared_scale.detach().cpu()),
                seed=seed,
            )
        )
        diagnostics.update(
            {
                "source_window_id": int(previous.window_id),
                "target_window_id": int(target.window_id),
                "shared_frame_id": frame_id,
                "local_render_seconds": local_render.render_seconds,
                "global_render_seconds": global_render.render_seconds,
                "render_seconds": (
                    local_render.render_seconds + global_render.render_seconds
                ),
                "canonical_rotation_mismatch_deg": 0.0,
                "canonical_translation_mismatch": 0.0,
            }
        )
        inlier_map = torch.zeros_like(local_render.depth, dtype=torch.bool)
        if int(sampled_uv.numel()) > 0 and bool(inliers.any()):
            uv = sampled_uv[inliers]
            columns = torch.floor(uv[:, 0]).long().clamp(
                0, int(inlier_map.shape[-1]) - 1
            )
            rows = torch.floor(uv[:, 1]).long().clamp(
                0, int(inlier_map.shape[-2]) - 1
            )
            inlier_map[0, rows, columns] = True
        sky_union = (
            target.sky_mask[0, target_index]
            | previous.sky_mask[0, previous_index].to(target.sky_mask.device)
        )
        absolute_scale = float(diagnostics.get("absolute_scale", 1.0))
        aligned_local_depth = local_render.depth * absolute_scale
        relative_error = (
            (aligned_local_depth - global_depth).abs()
            / global_depth.abs().clamp_min(1.0e-6)
        )
        self._last_rendered_overlap_diagnostic = {
            "local_depth": local_render.depth.detach().cpu().float(),
            "aligned_local_depth": aligned_local_depth.detach().cpu().float(),
            "global_depth": global_depth.detach().cpu().float(),
            "relative_error": relative_error.detach().cpu().float(),
            "local_alpha": local_render.alpha.detach().cpu().float(),
            "global_alpha": global_alpha.detach().cpu().float(),
            "sky_mask": sky_union.detach().cpu().bool(),
            "valid_mask": (local_valid & global_valid).detach().cpu().bool(),
            "inlier_mask": inlier_map.detach().cpu().bool(),
        }
        return correction, diagnostics

    @staticmethod
    def _rotation_error_deg(
        reference: torch.Tensor,
        estimate: torch.Tensor,
    ) -> float:
        relative = reference.transpose(-1, -2) @ estimate
        cosine = ((relative.diagonal().sum() - 1.0) * 0.5).clamp(-1.0, 1.0)
        return float(torch.rad2deg(torch.acos(cosine)).detach().cpu())

    @staticmethod
    def _pose_state_rotation_error_deg(
        reference: torch.Tensor,
        estimate: torch.Tensor,
    ) -> float:
        """Stable near-zero SO(3) error for strict cache consistency checks."""

        relative = (
            reference.detach().double().transpose(-1, -2)
            @ estimate.detach().double()
        )
        skew = torch.stack(
            [
                relative[2, 1] - relative[1, 2],
                relative[0, 2] - relative[2, 0],
                relative[1, 0] - relative[0, 1],
            ]
        )
        sine = 0.5 * torch.linalg.norm(skew)
        cosine = 0.5 * (torch.trace(relative) - 1.0)
        return float(
            torch.rad2deg(torch.atan2(sine, cosine)).detach().cpu()
        )

    @staticmethod
    def _average_rotations(rotations: list[torch.Tensor]) -> torch.Tensor:
        if not rotations:
            raise ValueError("At least one rotation is required")
        matrix = torch.stack(rotations, dim=0).mean(dim=0)
        u, _, vh = torch.linalg.svd(matrix)
        correction = torch.eye(3, device=matrix.device, dtype=matrix.dtype)
        correction[-1, -1] = torch.where(
            torch.linalg.det(u @ vh) < 0.0,
            matrix.new_tensor(-1.0),
            matrix.new_tensor(1.0),
        )
        return u @ correction @ vh

    @staticmethod
    def _weighted_point_singular_values(
        points: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        normalized = weights / weights.sum().clamp_min(1.0e-8)
        mean = (normalized[:, None] * points).sum(dim=0)
        centered = points - mean
        covariance = (normalized[:, None] * centered).T @ centered
        return torch.linalg.svdvals(covariance)

    def _overlap_frame_ids(
        self,
        previous: LocalGaussianWindowPacket,
        current: LocalGaussianWindowPacket,
    ) -> tuple[int, ...]:
        overlap = tuple(sorted(set(previous.frame_ids) & set(current.frame_ids)))
        if self.enforce_exact_overlap and len(overlap) != self.expected_overlap_frames:
            raise RuntimeError(
                "Unexpected overlap count: "
                f"expected {self.expected_overlap_frames}, got {len(overlap)} "
                f"for windows {previous.window_id}->{current.window_id}"
            )
        return overlap

    @staticmethod
    def _weighted_median_1d(
        values: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Return a deterministic weighted median for finite one-dimensional data."""

        value = values.reshape(-1)
        weight = weights.to(value).reshape(-1).clamp_min(0.0)
        if int(value.numel()) == 0 or int(weight.numel()) != int(value.numel()):
            raise ValueError("Weighted median requires equally sized non-empty inputs")
        valid = torch.isfinite(value) & torch.isfinite(weight) & (weight > 0.0)
        if not bool(valid.any()):
            raise ValueError("Weighted median requires positive finite support")
        value = value[valid]
        weight = weight[valid]
        order = torch.argsort(value, stable=True)
        sorted_value = value.index_select(0, order)
        sorted_weight = weight.index_select(0, order)
        threshold = 0.5 * sorted_weight.sum()
        index = int(
            torch.searchsorted(
                sorted_weight.cumsum(dim=0),
                threshold,
                right=False,
            )
            .clamp_max(int(sorted_value.numel()) - 1)
            .item()
        )
        return sorted_value[index]

    def _estimate_canonical_ba_overlap_scale(
        self,
        previous: LocalGaussianWindowPacket,
        current: LocalGaussianWindowPacket,
    ) -> tuple[float | None, dict[str, Any]]:
        """Estimate packet normalization using BA depths only, never map renders."""

        overlap = self._overlap_frame_ids(previous, current)
        if len(overlap) != 2:
            return None, {
                "reason": "two_ba_overlap_frames_required",
                "overlap_frame_ids": list(overlap),
                "accepted": False,
            }
        log_ratio_parts: list[torch.Tensor] = []
        frame_ids: list[int] = []
        frame_counts: list[int] = []
        frame_confidence_support: list[int] = []
        frame_confidence_rejected: list[int] = []
        frame_index_parts: list[torch.Tensor] = []
        seeds: list[int] = []
        for frame_slot, frame_id in enumerate(overlap):
            previous_index = previous.frame_index(frame_id)
            current_index = current.frame_index(frame_id)
            previous_depth = previous.observation.refined_depth[
                0, previous_index
            ].detach()
            current_depth = current.observation.refined_depth[
                0, current_index
            ].detach().to(previous_depth)
            previous_semantic_valid = (
                previous.finite_gaussian_mask[0, previous_index]
                & previous.static_mask[0, previous_index]
                & previous.geometry_consistency[0, previous_index]
                & ~previous.sky_mask[0, previous_index]
            ).detach()
            current_semantic_valid = (
                current.finite_gaussian_mask[0, current_index]
                & current.static_mask[0, current_index]
                & current.geometry_consistency[0, current_index]
                & ~current.sky_mask[0, current_index]
            ).detach().to(previous_semantic_valid.device)
            previous_confidence = previous.observation.confidence[
                0, previous_index
            ].detach().to(previous_depth)
            current_confidence = current.observation.confidence[
                0, current_index
            ].detach().to(previous_depth)
            previous_confident = (
                torch.isfinite(previous_confidence)
                & (
                    previous_confidence
                    >= self.rendered_alignment_min_confidence
                )
            )
            current_confident = (
                torch.isfinite(current_confidence)
                & (
                    current_confidence
                    >= self.rendered_alignment_min_confidence
                )
            )
            semantic_joint = (
                previous_semantic_valid & current_semantic_valid
            )
            confident_joint = previous_confident & current_confident
            previous_valid = previous_semantic_valid & previous_confident
            current_valid = current_semantic_valid & current_confident
            frame_confidence_support.append(
                int((semantic_joint & confident_joint).sum().detach().cpu())
            )
            frame_confidence_rejected.append(
                int((semantic_joint & ~confident_joint).sum().detach().cpu())
            )
            seed = (
                self.fibonacci_seed
                + 1_000_003 * int(previous.window_id)
                + 10_007 * int(current.window_id)
                + 101 * int(frame_id)
            ) & 0x7FFFFFFF
            samples = sample_joint_valid_fibonacci_uv(
                current_depth,
                previous_depth,
                count=self.rendered_alignment_max_points_per_frame,
                oversample_factor=self.fibonacci_oversample_factor,
                min_depth=self.fibonacci_min_depth,
                max_depth=self.fibonacci_max_depth,
                source_valid=current_valid,
                target_valid=previous_valid,
                source_sky_probability=current.sky_prob[
                    0, current_index
                ].detach().to(previous_depth),
                target_sky_probability=previous.sky_prob[
                    0, previous_index
                ].detach(),
                sky_threshold=self.sky_threshold,
                seed=seed,
            )
            count = int(samples.source_depth.numel())
            if count < self.rendered_alignment_min_points_per_frame:
                return None, {
                    "reason": "insufficient_ba_overlap_depth_support",
                    "failed_frame_id": int(frame_id),
                    "valid_points": count,
                    "accepted": False,
                    "global_render_used_for_scale": False,
                }
            log_ratio_parts.append(
                samples.target_depth.clamp_min(1.0e-8).log()
                - samples.source_depth.clamp_min(1.0e-8).log()
            )
            frame_index_parts.append(
                torch.full(
                    (count,),
                    frame_slot,
                    device=samples.source_depth.device,
                    dtype=torch.long,
                )
            )
            frame_ids.append(int(frame_id))
            frame_counts.append(count)
            seeds.append(int(samples.seed))

        log_ratio = torch.cat(log_ratio_parts, dim=0)
        frame_index = torch.cat(frame_index_parts, dim=0)
        base_weight = torch.zeros_like(log_ratio)
        for frame_slot in range(2):
            rows = frame_index == frame_slot
            base_weight[rows] = 0.5 / float(rows.sum().item())
        estimate = self._weighted_median_1d(log_ratio, base_weight)
        robust_weight = base_weight
        mad = log_ratio.new_tensor(0.0)
        for _ in range(5):
            residual = log_ratio - estimate
            centered = residual - self._weighted_median_1d(
                residual, base_weight
            )
            mad = self._weighted_median_1d(centered.abs(), base_weight)
            sigma = (1.4826 * mad).clamp_min(1.0e-6)
            delta = (1.345 * sigma).clamp_min(1.0e-4)
            huber = torch.minimum(
                torch.ones_like(residual),
                delta / residual.abs().clamp_min(1.0e-8),
            )
            robust_weight = base_weight * huber
            estimate = (
                robust_weight * log_ratio
            ).sum() / robust_weight.sum().clamp_min(1.0e-8)
        scale = float(estimate.exp().detach().cpu())
        relative_error = (log_ratio - estimate).exp().sub(1.0).abs()
        inliers = relative_error <= self.rendered_alignment_max_median_relative_error
        inlier_ratio = float(
            (base_weight * inliers.to(base_weight)).sum().detach().cpu()
        )
        median_error = sum(
            float(relative_error[frame_index == slot].median().detach().cpu())
            for slot in range(2)
        ) / 2.0
        per_frame_inlier = [
            float(inliers[frame_index == slot].float().mean().detach().cpu())
            for slot in range(2)
        ]
        accepted = (
            math.isfinite(scale)
            and 1.0 / self.rendered_alignment_max_scale_change
            <= scale
            <= self.rendered_alignment_max_scale_change
            and inlier_ratio >= self.rendered_alignment_min_inlier_ratio
            and median_error
            <= self.rendered_alignment_max_median_relative_error
        )
        diagnostics = {
            "mode": "canonical_ba_overlap_depth_only",
            "source_window_id": int(previous.window_id),
            "target_window_id": int(current.window_id),
            "overlap_frame_ids": frame_ids,
            "per_frame_valid_points": frame_counts,
            "min_confidence": self.rendered_alignment_min_confidence,
            "per_frame_confidence_support_pixels": frame_confidence_support,
            "per_frame_confidence_rejected_pixels": frame_confidence_rejected,
            "valid_points": int(log_ratio.numel()),
            "per_frame_inlier_ratio": per_frame_inlier,
            "inlier_ratio": inlier_ratio,
            "median_relative_error": median_error,
            "log_ratio_mad": float(mad.detach().cpu()),
            "chunk_scale_normalization": scale,
            "c": scale,
            "irls_iterations": 5,
            "frame_weight": 0.5,
            "fibonacci_seeds": seeds,
            "global_render_used_for_scale": False,
            "post_refiner_scale_recheck": False,
            "accepted": bool(accepted),
            "reason": "accepted" if accepted else "ba_overlap_scale_gate_rejected",
        }
        return (scale if accepted else None), diagnostics

    def _known_overlap_global_pose(
        self,
        previous: LocalGaussianWindowPacket,
        frame_id: int,
        previous_owner_transform: torch.Tensor,
    ) -> torch.Tensor:
        """Return the already-admitted global SE(3) pose of an overlap frame."""

        frame = int(frame_id)
        if self.chunk_first_stride_graph and frame in self.frame_pose_owner_node:
            owner_node = int(self.frame_pose_owner_node[frame])
            local_pose = self.frame_local_pose_in_owner[frame]
            if owner_node not in self.graph.nodes:
                raise RuntimeError(
                    f"Canonical pose owner node {owner_node} for frame {frame} is missing"
                )
            return apply_sim3_to_c2w(
                self.graph.transform(owner_node).to(local_pose), local_pose
            )
        if frame in self.graph.nodes:
            node = self.graph.transform(frame)
            _, rotation, translation = sim3_components(node)
            pose = torch.eye(4, device=node.device, dtype=node.dtype)
            pose[:3, :3] = rotation
            pose[:3, 3] = translation
            return pose
        index = previous.frame_index(frame)
        return apply_sim3_to_c2w(
            previous_owner_transform.to(previous.local_poses_c2w),
            previous.local_poses_c2w[index],
        )

    @staticmethod
    def _bridge_owner_from_first_pose(
        scale: float,
        local_first_pose: torch.Tensor,
        known_global_first_pose: torch.Tensor,
    ) -> torch.Tensor:
        value = float(scale)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("Known-pose bridge scale must be positive and finite")
        local = local_first_pose.to(known_global_first_pose)
        rotation = (
            known_global_first_pose[:3, :3]
            @ local[:3, :3].transpose(0, 1)
        )
        translation = (
            known_global_first_pose[:3, 3]
            - value * (rotation @ local[:3, 3])
        )
        return sim3_from_components(value, rotation, translation)

    @staticmethod
    def _canonicalize_packet_from_two_known_poses(
        packet: LocalGaussianWindowPacket,
        owner_transform: torch.Tensor,
        known_global_poses: tuple[torch.Tensor, torch.Tensor],
    ) -> LocalGaussianWindowPacket:
        """Pin both overlap poses and preserve the second-to-tail local motion."""

        if len(packet.frame_ids) < 2:
            raise ValueError("Known-pose bridge requires at least two packet frames")
        original = packet.local_poses_c2w.detach().clone()
        corrected = original.clone()
        corrected[0] = rebase_c2w_to_sim3_anchor(
            owner_transform.to(known_global_poses[0]),
            known_global_poses[0],
        ).to(corrected)
        corrected[0] = torch.eye(
            4, device=corrected.device, dtype=corrected.dtype
        )
        corrected[1] = rebase_c2w_to_sim3_anchor(
            owner_transform.to(known_global_poses[1]),
            known_global_poses[1],
        ).to(corrected)
        tail_from_second = invert_c2w(original[1])
        for index in range(2, len(packet.frame_ids)):
            corrected[index] = corrected[1] @ tail_from_second @ original[index]
        observation = packet.observation.with_geometry(
            poses_c2w=corrected.unsqueeze(0).to(packet.observation.poses_c2w)
        )
        metadata = dict(packet.metadata)
        metadata["known_pose_bridge_canonicalized"] = True
        metadata["known_pose_bridge_tail_reference_index"] = 1
        # Provisional anchors use the pre-canonical trajectory and are never
        # allowed to reach fusion.  The deferred callback re-voxelizes from
        # ``observation`` before running the learned Refiner.
        return replace(
            packet,
            local_poses_c2w=corrected,
            observation=observation,
            anchor_observation=None,
            metadata=metadata,
        )

    def _collect_known_pose_bridge_frame(
        self,
        previous: LocalGaussianWindowPacket,
        current: LocalGaussianWindowPacket,
        frame_id: int,
        *,
        previous_owner_transform: torch.Tensor,
        exclude_current_target_only: bool,
    ) -> KnownPoseBridgeFrame:
        if previous.anchor_observation is None or current.anchor_observation is None:
            raise RuntimeError(
                "Known-pose bridge requires previous final and current whole-chunk anchors"
            )
        previous_index = previous.frame_index(frame_id)
        current_index = current.frame_index(frame_id)
        known_global_pose = self._known_overlap_global_pose(
            previous,
            frame_id,
            previous_owner_transform,
        )
        global_render = self._render_global_pose_frame(
            known_global_pose,
            image_size=current.anchor_observation.image_size,
        )
        previous_render = self._render_refined_anchor_frame(previous, frame_id)
        current_render = self._render_refined_anchor_frame(
            current,
            frame_id,
            exclude_target_only_anchors=exclude_current_target_only,
        )
        device_depth = current_render.depth
        global_depth = global_render.depth.to(device_depth)
        previous_depth = previous_render.depth.to(device_depth)
        current_depth = current_render.depth
        global_alpha = global_render.alpha.to(device_depth)
        previous_alpha = previous_render.alpha.to(device_depth)
        current_alpha = current_render.alpha
        previous_semantic = (
            previous.finite_gaussian_mask[0, previous_index]
            & previous.static_mask[0, previous_index]
            & previous.geometry_consistency[0, previous_index]
            & ~previous.sky_mask[0, previous_index]
        ).to(device_depth.device)
        current_semantic = (
            current.finite_gaussian_mask[0, current_index]
            & current.static_mask[0, current_index]
            & current.geometry_consistency[0, current_index]
            & ~current.sky_mask[0, current_index]
        ).to(device_depth.device)

        def render_valid(
            depth: torch.Tensor,
            alpha: torch.Tensor,
            semantic: torch.Tensor,
        ) -> torch.Tensor:
            return (
                semantic
                & torch.isfinite(depth)
                & (depth > 0.0)
                & torch.isfinite(alpha)
                & (alpha >= self.rendered_alignment_alpha_threshold)
            )

        global_valid_base = render_valid(
            global_depth, global_alpha, previous_semantic
        )
        previous_valid = render_valid(
            previous_depth, previous_alpha, previous_semantic
        )
        current_valid = render_valid(
            current_depth, current_alpha, current_semantic
        )
        previous_scale, _, _ = sim3_components(previous_owner_transform)
        previous_world_depth = previous_depth * previous_scale.to(previous_depth)
        consistency_error = (
            (previous_world_depth - global_depth).abs()
            / global_depth.abs().clamp_min(1.0e-6)
        )
        consistency_support = global_valid_base & previous_valid
        consistency = (
            consistency_support
            & (
                consistency_error
                <= self.rendered_alignment_global_map_consistency_error
            )
        )
        support_count = int(consistency_support.sum().item())
        consistency_ratio = (
            0.0
            if support_count == 0
            else float(consistency.sum().float().item() / support_count)
        )
        global_valid = global_valid_base & consistency
        seed = (
            self.fibonacci_seed
            + 1_000_003 * int(previous.window_id)
            + 10_007 * int(current.window_id)
            + 101 * int(frame_id)
        ) & 0x7FFFFFFF
        samples = sample_joint_valid_fibonacci_uv(
            global_depth,
            current_depth,
            count=self.rendered_alignment_max_points_per_frame,
            oversample_factor=self.fibonacci_oversample_factor,
            min_depth=self.fibonacci_min_depth,
            max_depth=self.fibonacci_max_depth,
            source_valid=global_valid,
            target_valid=current_valid,
            source_sky_probability=previous.sky_prob[
                0, previous_index
            ].detach().to(device_depth),
            target_sky_probability=current.sky_prob[
                0, current_index
            ].detach().to(device_depth),
            sky_threshold=self.sky_threshold,
            seed=seed,
        )
        count = int(samples.source_depth.numel())
        if count < self.rendered_alignment_min_points_per_frame:
            raise RuntimeError(
                f"Frame {frame_id} has only {count} valid known-pose bridge points; "
                f"{self.rendered_alignment_min_points_per_frame} required"
            )
        row = torch.arange(count, device=samples.bearing.device, dtype=torch.long)
        hashed = (row * 1_103_515_245 + int(seed) * 12_345) & 0x7FFFFFFF
        holdout = (hashed % self.rendered_alignment_holdout_stride) == 0
        if not bool(holdout.any()):
            holdout[-1] = True
        if bool(holdout.all()):
            holdout[0] = False
        previous_local_pose = rebase_c2w_to_sim3_anchor(
            previous_owner_transform.to(known_global_pose),
            known_global_pose,
        ).to(samples.bearing)
        return KnownPoseBridgeFrame(
            frame_id=int(frame_id),
            previous_index=previous_index,
            current_index=current_index,
            bearing=samples.bearing.detach(),
            uv=samples.uv.detach(),
            global_depth=samples.source_depth.detach(),
            current_depth=samples.target_depth.detach(),
            source_depth_previous_owner=(
                samples.source_depth / previous_scale.to(samples.source_depth)
            ).detach(),
            previous_local_pose=previous_local_pose.detach(),
            current_local_pose=current.local_poses_c2w[current_index]
            .to(samples.bearing)
            .detach(),
            known_global_pose=known_global_pose.to(samples.bearing).detach(),
            holdout_mask=holdout,
            inlier_mask=torch.ones(count, device=samples.bearing.device, dtype=torch.bool),
            global_render=global_render,
            previous_render=previous_render,
            current_render=current_render,
            global_valid_image=global_valid.detach(),
            current_valid_image=current_valid.detach(),
            global_previous_consistency_image=consistency.detach(),
            sky_union_image=(
                previous.sky_mask[0, previous_index]
                | current.sky_mask[0, current_index].to(previous.sky_mask.device)
            ).detach().to(device_depth.device),
            global_previous_consistency_ratio=consistency_ratio,
        )

    def _collect_known_pose_bridge_frames(
        self,
        previous: LocalGaussianWindowPacket,
        current: LocalGaussianWindowPacket,
        previous_owner_transform: torch.Tensor,
        *,
        exclude_current_target_only: bool,
    ) -> list[KnownPoseBridgeFrame]:
        overlap = self._overlap_frame_ids(previous, current)
        if len(overlap) != 2:
            raise RuntimeError("Known-pose bridge requires exactly two overlap frames")
        frames = [
            self._collect_known_pose_bridge_frame(
                previous,
                current,
                frame_id,
                previous_owner_transform=previous_owner_transform,
                exclude_current_target_only=exclude_current_target_only,
            )
            for frame_id in overlap
        ]
        ratios = [
            float(frame.global_previous_consistency_ratio) for frame in frames
        ]
        balanced_ratio = sum(ratios) / float(len(ratios))
        if (
            balanced_ratio
            < self.rendered_alignment_global_map_min_consistency_ratio
        ):
            formatted = ", ".join(f"{value:.3f}" for value in ratios)
            raise RuntimeError(
                "Two-frame balanced global/previous map consistency ratio "
                f"{balanced_ratio:.3f} is below "
                f"{self.rendered_alignment_global_map_min_consistency_ratio:.3f} "
                f"(per-frame: [{formatted}])"
            )
        return frames

    @staticmethod
    def _bridge_balanced_weights(
        frames: list[KnownPoseBridgeFrame],
        masks: list[torch.Tensor],
        robust_parts: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if len(frames) != len(masks) or not frames:
            raise ValueError("Bridge weights require one mask per frame")
        pieces: list[torch.Tensor] = []
        frame_weight = 1.0 / float(len(frames))
        for index, (frame, mask) in enumerate(zip(frames, masks)):
            count = int(mask.sum().item())
            if count <= 0:
                raise ValueError(
                    f"Bridge frame {frame.frame_id} has no selected samples"
                )
            values = (
                torch.ones(
                    count,
                    device=frame.current_depth.device,
                    dtype=frame.current_depth.dtype,
                )
                if robust_parts is None
                else robust_parts[index].to(frame.current_depth)[mask]
            ).clamp_min(0.0)
            if not bool((values > 0.0).any()):
                raise ValueError(
                    f"Bridge frame {frame.frame_id} has no positive weights"
                )
            pieces.append(
                frame_weight * values / values.sum().clamp_min(1.0e-8)
            )
        return torch.cat(pieces, dim=0)

    def _estimate_known_pose_bridge_scale(
        self,
        frames: list[KnownPoseBridgeFrame],
        previous_owner_transform: torch.Tensor,
        *,
        mode: str,
    ) -> tuple[float | None, list[torch.Tensor], dict[str, Any]]:
        if len(frames) != 2:
            raise ValueError("Known-pose bridge scale requires two frames")
        train_masks = [~frame.holdout_mask for frame in frames]
        previous_scale = float(
            sim3_components(previous_owner_transform)[0].detach().cpu()
        )
        per_frame_depth_scales = [
            float(
                (
                    frame.global_depth[mask].clamp_min(1.0e-8).log()
                    - frame.current_depth[mask].clamp_min(1.0e-8).log()
                )
                .median()
                .exp()
                .detach()
                .cpu()
            )
            for frame, mask in zip(frames, train_masks)
        ]
        diagnostics: dict[str, Any] = {
            "bridge_scale_mode": str(mode),
            "bridge_previous_owner_scale": previous_scale,
            "bridge_per_frame_depth_scale": per_frame_depth_scales,
            "bridge_global_previous_consistency_ratio": [
                frame.global_previous_consistency_ratio for frame in frames
            ],
            "bridge_global_previous_consistency_balanced_ratio": sum(
                float(frame.global_previous_consistency_ratio)
                for frame in frames
            )
            / float(len(frames)),
        }
        if mode == "depth":
            log_ratio = torch.cat(
                [
                    frame.global_depth[mask].clamp_min(1.0e-8).log()
                    - frame.current_depth[mask].clamp_min(1.0e-8).log()
                    for frame, mask in zip(frames, train_masks)
                ],
                dim=0,
            )
            weights = self._bridge_balanced_weights(frames, train_masks)
            estimate = (weights * log_ratio).sum() / weights.sum().clamp_min(
                1.0e-8
            )
            for _ in range(self.rendered_alignment_irls_iterations):
                residual = log_ratio - estimate
                centered = residual - residual.median()
                mad = centered.abs().median()
                delta = (1.345 * 1.4826 * mad).clamp_min(1.0e-4)
                huber = torch.minimum(
                    torch.ones_like(residual),
                    delta / residual.abs().clamp_min(1.0e-8),
                )
                robust_parts: list[torch.Tensor] = []
                offset = 0
                for frame, mask in zip(frames, train_masks):
                    count = int(mask.sum().item())
                    full = torch.zeros_like(frame.current_depth)
                    full[mask] = huber[offset : offset + count]
                    robust_parts.append(full)
                    offset += count
                weights = self._bridge_balanced_weights(
                    frames, train_masks, robust_parts
                )
                estimate = (
                    weights * log_ratio
                ).sum() / weights.sum().clamp_min(1.0e-8)
            absolute_scale = float(estimate.exp().detach().cpu())
            frame_scale_disagreement = (
                max(per_frame_depth_scales) / max(min(per_frame_depth_scales), 1.0e-8)
                - 1.0
            )
            diagnostics["bridge_frame_scale_disagreement"] = float(
                frame_scale_disagreement
            )
        elif mode == "pose_baseline":
            global_baseline = float(
                torch.linalg.norm(
                    frames[1].known_global_pose[:3, 3]
                    - frames[0].known_global_pose[:3, 3]
                )
                .detach()
                .cpu()
            )
            local_baseline = float(
                torch.linalg.norm(
                    frames[1].current_local_pose[:3, 3]
                    - frames[0].current_local_pose[:3, 3]
                )
                .detach()
                .cpu()
            )
            diagnostics.update(
                {
                    "bridge_global_pose_baseline": global_baseline,
                    "bridge_local_pose_baseline": local_baseline,
                }
            )
            if (
                global_baseline < self.rendered_alignment_pose_baseline_min
                or local_baseline < self.rendered_alignment_pose_baseline_min
            ):
                diagnostics.update(
                    {
                        "accepted": False,
                        "reason": "pose_baseline_degenerate",
                    }
                )
                return None, [
                    torch.zeros_like(frame.current_depth, dtype=torch.bool)
                    for frame in frames
                ], diagnostics
            absolute_scale = global_baseline / local_baseline
        else:
            raise ValueError(f"Unsupported known-pose bridge scale mode {mode!r}")

        relative_owner_scale = absolute_scale / max(previous_scale, 1.0e-8)
        strict_error_threshold = self.rendered_alignment_max_median_relative_error
        consensus_error_threshold = max(
            0.20,
            min(0.30, 1.5 * strict_error_threshold),
        )
        inlier_masks: list[torch.Tensor] = []
        consensus_inlier_masks: list[torch.Tensor] = []
        train_errors: list[torch.Tensor] = []
        holdout_errors: list[torch.Tensor] = []
        per_frame_ratios: list[float] = []
        per_frame_medians: list[float] = []
        for frame in frames:
            error = (
                (absolute_scale * frame.current_depth - frame.global_depth).abs()
                / frame.global_depth.abs().clamp_min(1.0e-6)
            )
            inliers = (
                error <= strict_error_threshold
            )
            inlier_masks.append(inliers)
            consensus_inlier_masks.append(error <= consensus_error_threshold)
            train_errors.append(error[~frame.holdout_mask])
            holdout_errors.append(error[frame.holdout_mask])
            per_frame_ratios.append(float(inliers.float().mean().detach().cpu()))
            per_frame_medians.append(float(error.median().detach().cpu()))
        train_ratio = sum(
            float(
                (error <= self.rendered_alignment_max_median_relative_error)
                .float()
                .mean()
                .detach()
                .cpu()
            )
            for error in train_errors
        ) / float(len(train_errors))
        holdout_ratio = sum(
            float(
                (error <= self.rendered_alignment_max_median_relative_error)
                .float()
                .mean()
                .detach()
                .cpu()
            )
            for error in holdout_errors
        ) / float(len(holdout_errors))
        train_median = sum(
            float(error.median().detach().cpu()) for error in train_errors
        ) / float(len(train_errors))
        holdout_median = sum(
            float(error.median().detach().cpu()) for error in holdout_errors
        ) / float(len(holdout_errors))
        scale_ok = (
            math.isfinite(absolute_scale)
            and 1.0 / self.rendered_alignment_max_scale_change
            <= relative_owner_scale
            <= self.rendered_alignment_max_scale_change
        )
        depth_gate = (
            train_ratio >= self.rendered_alignment_min_inlier_ratio
            and holdout_ratio >= self.rendered_alignment_min_inlier_ratio
            and train_median
            <= self.rendered_alignment_max_median_relative_error
            and holdout_median
            <= self.rendered_alignment_max_median_relative_error
        )
        consensus_train_ratio = sum(
            float(
                (error <= consensus_error_threshold)
                .float()
                .mean()
                .detach()
                .cpu()
            )
            for error in train_errors
        ) / float(len(train_errors))
        consensus_holdout_ratio = sum(
            float(
                (error <= consensus_error_threshold)
                .float()
                .mean()
                .detach()
                .cpu()
            )
            for error in holdout_errors
        ) / float(len(holdout_errors))
        depth_consensus_gate = bool(
            mode == "depth"
            and frame_scale_disagreement <= 0.10
            and 0.80 <= relative_owner_scale <= 1.25
            and train_median <= consensus_error_threshold
            and holdout_median <= consensus_error_threshold
            and consensus_train_ratio >= self.rendered_alignment_min_inlier_ratio
            and consensus_holdout_ratio >= self.rendered_alignment_min_inlier_ratio
        )
        # Pose-baseline is an intentional ablation: rendered depth remains a
        # diagnostic/factor selector but cannot change or veto its scale.
        accepted = scale_ok and (
            (depth_gate or depth_consensus_gate) if mode == "depth" else True
        )
        reason = (
            "accepted"
            if accepted
            else ("scale_gate_rejected" if not scale_ok else "depth_gate_rejected")
        )
        diagnostics.update(
            {
                "absolute_scale": absolute_scale,
                "s_absolute": absolute_scale,
                "measurement_scale": relative_owner_scale,
                "bridge_relative_owner_scale": relative_owner_scale,
                "bridge_train_inlier_ratio": train_ratio,
                "bridge_holdout_inlier_ratio": holdout_ratio,
                "bridge_train_median_relative_error": train_median,
                "bridge_holdout_median_relative_error": holdout_median,
                "bridge_per_frame_inlier_ratio": per_frame_ratios,
                "bridge_per_frame_median_relative_error": per_frame_medians,
                "bridge_depth_gate_passed": bool(depth_gate),
                "bridge_depth_consensus_gate_passed": depth_consensus_gate,
                "bridge_depth_consensus_fallback_used": bool(
                    depth_consensus_gate and not depth_gate
                ),
                "bridge_depth_consensus_error_threshold": float(
                    consensus_error_threshold
                ),
                "bridge_depth_consensus_train_inlier_ratio": (
                    consensus_train_ratio
                ),
                "bridge_depth_consensus_holdout_inlier_ratio": (
                    consensus_holdout_ratio
                ),
                "bridge_factor_relative_error_threshold": float(
                    consensus_error_threshold
                    if depth_consensus_gate and not depth_gate
                    else strict_error_threshold
                ),
                "accepted": bool(accepted),
                "reason": reason,
            }
        )
        return (
            absolute_scale if accepted else None,
            (
                consensus_inlier_masks
                if depth_consensus_gate and not depth_gate
                else inlier_masks
            ),
            diagnostics,
        )

    def _solve_known_pose_bridge(
        self,
        previous: LocalGaussianWindowPacket,
        current: LocalGaussianWindowPacket,
        previous_owner_transform: torch.Tensor,
    ) -> KnownPoseBridgeSolution:
        started = time.perf_counter()
        frames = self._collect_known_pose_bridge_frames(
            previous,
            current,
            previous_owner_transform,
            exclude_current_target_only=True,
        )
        mode = (
            "depth"
            if self.two_frame_bridge_depth_scale_enabled
            else "pose_baseline"
        )
        scale, inlier_masks, diagnostics = self._estimate_known_pose_bridge_scale(
            frames,
            previous_owner_transform,
            mode=mode,
        )
        if scale is None:
            diagnostics["alignment_seconds"] = float(
                time.perf_counter() - started
            )
            diagnostics.update(
                {
                    "mode": self.rendered_overlap_alignment_mode,
                    "alignment_method": f"known_pose_bridge_{mode}",
                    "source_window_id": int(previous.window_id),
                    "target_window_id": int(current.window_id),
                    "overlap_frame_ids": [frame.frame_id for frame in frames],
                    "per_frame_valid_points": [
                        int(frame.current_depth.numel()) for frame in frames
                    ],
                    "valid_points": sum(
                        int(frame.current_depth.numel()) for frame in frames
                    ),
                    "accepted": False,
                }
            )
            candidate_scale = diagnostics.get("absolute_scale")
            if isinstance(candidate_scale, (int, float)) and math.isfinite(
                float(candidate_scale)
            ):
                self._set_known_pose_bridge_diagnostic(
                    frames,
                    float(candidate_scale),
                    inlier_masks,
                )
            self._last_overlap_alignment_failure = copy.deepcopy(diagnostics)
            raise RuntimeError(
                "Known-pose bridge scale failed: "
                f"{diagnostics.get('reason', 'unknown')}"
            )
        known_global_poses = (
            frames[0].known_global_pose,
            frames[1].known_global_pose,
        )
        owner = self._bridge_owner_from_first_pose(
            scale,
            current.local_poses_c2w[0],
            known_global_poses[0],
        )
        corrected = self._canonicalize_packet_from_two_known_poses(
            current,
            owner,
            known_global_poses,
        )
        relative_measurement = (
            sim3_inverse(previous_owner_transform.to(owner)) @ owner
        )
        predicted = corrected.global_poses(owner.to(corrected.local_poses_c2w))
        rotation_errors = [
            self._rotation_error_deg(expected[:3, :3], actual[:3, :3])
            for expected, actual in zip(known_global_poses, predicted[:2])
        ]
        center_errors = [
            float(
                torch.linalg.norm(expected[:3, 3] - actual[:3, 3])
                .detach()
                .cpu()
            )
            for expected, actual in zip(known_global_poses, predicted[:2])
        ]
        diagnostics.update(
            {
                "mode": self.rendered_overlap_alignment_mode,
                "alignment_method": f"known_pose_bridge_{mode}",
                "source_window_id": int(previous.window_id),
                "target_window_id": int(current.window_id),
                "overlap_frame_ids": [frame.frame_id for frame in frames],
                "per_frame_valid_points": [
                    int(frame.current_depth.numel()) for frame in frames
                ],
                "valid_points": sum(
                    int(frame.current_depth.numel()) for frame in frames
                ),
                "bridge_shared_rotation_errors_deg": rotation_errors,
                "bridge_shared_center_errors": center_errors,
                "chunk_scale_normalization": 1.0,
                "canonical_rotation_mismatch_deg": max(rotation_errors),
                "canonical_translation_mismatch": max(center_errors),
                "accepted": True,
                "reason": "accepted",
                "alignment_seconds": float(time.perf_counter() - started),
                "render_seconds": sum(
                    frame.global_render.render_seconds
                    + frame.previous_render.render_seconds
                    + frame.current_render.render_seconds
                    for frame in frames
                ),
            }
        )
        return KnownPoseBridgeSolution(
            packet=corrected,
            owner_transform=owner.detach(),
            relative_measurement=relative_measurement.detach(),
            diagnostics=diagnostics,
        )

    def _set_known_pose_bridge_diagnostic(
        self,
        frames: list[KnownPoseBridgeFrame],
        absolute_scale: float,
        inlier_masks: list[torch.Tensor],
    ) -> None:
        panels: dict[str, list[torch.Tensor]] = {
            "local_depth": [],
            "aligned_local_depth": [],
            "global_depth": [],
            "relative_error": [],
            "local_alpha": [],
            "global_alpha": [],
            "sky_mask": [],
            "valid_mask": [],
            "inlier_mask": [],
        }
        frame_ids: list[int] = []
        for frame, inliers in zip(frames, inlier_masks):
            local = frame.current_render.depth
            global_depth = frame.global_render.depth.to(local)
            aligned = local * float(absolute_scale)
            relative_error = (
                (aligned - global_depth).abs()
                / global_depth.abs().clamp_min(1.0e-6)
            )
            inlier_image = torch.zeros_like(local, dtype=torch.bool)
            if int(frame.uv.numel()) > 0 and bool(inliers.any()):
                uv = frame.uv[inliers]
                columns = torch.floor(uv[:, 0]).long().clamp(
                    0, int(local.shape[-1]) - 1
                )
                rows = torch.floor(uv[:, 1]).long().clamp(
                    0, int(local.shape[-2]) - 1
                )
                inlier_image[0, rows, columns] = True
            panels["local_depth"].append(local.detach().cpu().float())
            panels["aligned_local_depth"].append(
                aligned.detach().cpu().float()
            )
            panels["global_depth"].append(
                global_depth.detach().cpu().float()
            )
            panels["relative_error"].append(
                relative_error.detach().cpu().float()
            )
            panels["local_alpha"].append(
                frame.current_render.alpha.detach().cpu().float()
            )
            panels["global_alpha"].append(
                frame.global_render.alpha.detach().cpu().float()
            )
            panels["sky_mask"].append(frame.sky_union_image.detach().cpu())
            panels["valid_mask"].append(
                (
                    frame.global_valid_image
                    & frame.current_valid_image
                )
                .detach()
                .cpu()
            )
            panels["inlier_mask"].append(inlier_image.detach().cpu())
            frame_ids.append(frame.frame_id)
        self._last_rendered_overlap_diagnostic = {
            name: torch.stack(values, dim=0)
            for name, values in panels.items()
        }
        self._last_rendered_overlap_diagnostic["frame_ids"] = torch.tensor(
            frame_ids, dtype=torch.long
        )

    def _known_pose_bridge_constraints(
        self,
        previous: LocalGaussianWindowPacket,
        current: LocalGaussianWindowPacket,
        *,
        previous_anchor_node: int,
        current_anchor_node: int,
        previous_owner_transform: torch.Tensor,
        current_owner_transform: torch.Tensor,
        alignment_diagnostics: dict[str, Any],
    ) -> tuple[
        Sim3GraphEdge,
        tuple[DenseSphericalFactorBlock, ...],
        tuple[CoincidentPanoramaFactor, ...],
        dict[str, Any],
    ]:
        frames = self._collect_known_pose_bridge_frames(
            previous,
            current,
            previous_owner_transform,
            exclude_current_target_only=False,
        )
        absolute_scale = float(
            sim3_components(current_owner_transform)[0].detach().cpu()
        )
        factor_error_threshold = float(
            alignment_diagnostics.get(
                "bridge_factor_relative_error_threshold",
                self.rendered_alignment_max_median_relative_error,
            )
        )
        inlier_masks: list[torch.Tensor] = []
        per_frame_ratio: list[float] = []
        per_frame_median: list[float] = []
        for frame in frames:
            error = (
                (absolute_scale * frame.current_depth - frame.global_depth).abs()
                / frame.global_depth.abs().clamp_min(1.0e-6)
            )
            mask = error <= factor_error_threshold
            inlier_masks.append(mask)
            per_frame_ratio.append(float(mask.float().mean().detach().cpu()))
            per_frame_median.append(float(error.median().detach().cpu()))
        self._set_known_pose_bridge_diagnostic(
            frames, absolute_scale, inlier_masks
        )
        measurement = (
            sim3_inverse(previous_owner_transform.to(current_owner_transform))
            @ current_owner_transform
        )
        total_inliers = sum(int(mask.sum().item()) for mask in inlier_masks)
        confidence = min(
            8.0,
            max(1.0, math.sqrt(float(max(1, total_inliers)) / 64.0)),
        )
        information = measurement.new_tensor(
            [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.75]
        ) * confidence
        diagnostics = dict(alignment_diagnostics)
        diagnostics.update(
            {
                "post_refiner_per_frame_inlier_ratio": per_frame_ratio,
                "post_refiner_per_frame_median_relative_error": per_frame_median,
                "post_refiner_valid_points": sum(
                    int(frame.current_depth.numel()) for frame in frames
                ),
                "post_refiner_factor_relative_error_threshold": (
                    factor_error_threshold
                ),
                "post_refiner_depth_gate_passed": bool(
                    min(per_frame_ratio, default=0.0)
                    >= self.rendered_alignment_min_inlier_ratio
                    and max(per_frame_median, default=float("inf"))
                    <= self.rendered_alignment_max_median_relative_error
                ),
            }
        )
        edge = Sim3GraphEdge(
            source=int(previous_anchor_node),
            target=int(current_anchor_node),
            measurement_target_to_source=measurement.detach(),
            information_diag=information.detach(),
            edge_type="overlap_known_pose_bridge_sim3",
            metadata=dict(diagnostics),
        )
        dense_factors: list[DenseSphericalFactorBlock] = []
        pose_factors: list[CoincidentPanoramaFactor] = []
        for frame, strict_inliers in zip(frames, inlier_masks):
            keep = strict_inliers
            relaxed = False
            if int(keep.sum().item()) < self.min_dense_factors:
                # The owner measurement and the two coincident-pose factors
                # already carry the accepted bridge. Refiner surface changes
                # must not disconnect the graph merely because fewer than the
                # preferred number of rendered-depth samples remain. Keep the
                # geometrically valid samples and let the factor's robust
                # residual downweight disagreement.
                keep = torch.ones_like(strict_inliers)
                relaxed = True
            frame_diagnostics = {
                "source_window_id": int(previous.window_id),
                "target_window_id": int(current.window_id),
                "source_frame_id": int(frame.frame_id),
                "target_frame_id": int(frame.frame_id),
                "overlap_frame_id": int(frame.frame_id),
                "num_matches": int(keep.sum().item()),
                "alignment_method": diagnostics.get("alignment_method"),
                "weight_mode": "equal_solid_angle_per_frame",
                "pose_baseline_relaxed_depth_selection": relaxed,
                "post_refiner_relaxed_depth_selection": relaxed,
            }
            dense_factors.append(
                DenseSphericalFactorBlock(
                    source=int(previous_anchor_node),
                    target=int(current_anchor_node),
                    source_local_pose=frame.previous_local_pose.detach(),
                    target_local_pose=frame.current_local_pose.detach(),
                    source_bearing=frame.bearing[keep].detach(),
                    target_bearing=frame.bearing[keep].detach(),
                    source_depth=frame.source_depth_previous_owner[keep].detach(),
                    target_depth=frame.current_depth[keep].detach(),
                    factor_weight=torch.ones(
                        int(keep.sum().item()),
                        device=frame.bearing.device,
                        dtype=frame.bearing.dtype,
                    ),
                    depth_factor_weight=self.depth_factor_weight,
                    s2_huber_delta_deg=self.s2_huber_delta_deg,
                    use_depth=True,
                    edge_type="overlap_known_pose_bridge_dense",
                    **self._dense_factor_information_options(),
                    metadata=frame_diagnostics,
                )
            )
            pose_factors.append(
                CoincidentPanoramaFactor(
                    source=int(previous_anchor_node),
                    target=int(current_anchor_node),
                    source_local_pose=frame.previous_local_pose.detach(),
                    target_local_pose=frame.current_local_pose.detach(),
                    measured_source_to_target_rotation=torch.eye(
                        3,
                        device=frame.bearing.device,
                        dtype=frame.bearing.dtype,
                    ),
                    center_weight=confidence,
                    rotation_weight=confidence,
                    edge_type="overlap_known_pose_bridge_pose_consistency",
                    metadata=frame_diagnostics,
                )
            )
        if len(dense_factors) != 2 or len(pose_factors) != 2:
            raise RuntimeError("Known-pose bridge must create two overlap factors")
        return edge, tuple(dense_factors), tuple(pose_factors), diagnostics

    def _collect_overlap_frame_geometry(
        self,
        previous: LocalGaussianWindowPacket,
        current: LocalGaussianWindowPacket,
        frame_id: int,
        *,
        use_rendered_anchors: bool,
    ) -> OverlapFrameGeometry:
        previous_index = previous.frame_index(frame_id)
        current_index = current.frame_index(frame_id)
        previous_render = None
        current_render = None
        if use_rendered_anchors:
            previous_render = self._render_refined_anchor_frame(previous, frame_id)
            current_render = self._render_refined_anchor_frame(current, frame_id)
            previous_depth = previous_render.depth
            current_depth = current_render.depth.to(previous_depth)
            previous_alpha = previous_render.alpha
            current_alpha = current_render.alpha.to(previous_alpha)
        else:
            previous_depth = previous.observation.refined_depth[
                0, previous_index
            ].detach()
            current_depth = current.observation.refined_depth[
                0, current_index
            ].detach().to(previous_depth)
            previous_alpha = torch.ones_like(previous_depth)
            current_alpha = torch.ones_like(previous_depth)

        previous_semantic_valid = (
            previous.finite_gaussian_mask[0, previous_index]
            & previous.static_mask[0, previous_index]
            & previous.geometry_consistency[0, previous_index]
            & ~previous.sky_mask[0, previous_index]
        ).to(previous_depth.device)
        current_semantic_valid = (
            current.finite_gaussian_mask[0, current_index]
            & current.static_mask[0, current_index]
            & current.geometry_consistency[0, current_index]
            & ~current.sky_mask[0, current_index]
        ).to(previous_depth.device)
        previous_valid = (
            previous_semantic_valid
            & torch.isfinite(previous_depth)
            & (previous_depth > 0.0)
            & torch.isfinite(previous_alpha)
            & (previous_alpha >= self.rendered_alignment_alpha_threshold)
        )
        current_valid = (
            current_semantic_valid
            & torch.isfinite(current_depth)
            & (current_depth > 0.0)
            & torch.isfinite(current_alpha)
            & (current_alpha >= self.rendered_alignment_alpha_threshold)
        )
        seed = (
            self.fibonacci_seed
            + 1_000_003 * int(previous.window_id)
            + 10_007 * int(current.window_id)
            + 101 * int(frame_id)
        ) & 0x7FFFFFFF
        samples = sample_joint_valid_fibonacci_uv(
            previous_depth,
            current_depth,
            count=self.rendered_alignment_max_points_per_frame,
            oversample_factor=self.fibonacci_oversample_factor,
            min_depth=self.fibonacci_min_depth,
            max_depth=self.fibonacci_max_depth,
            source_valid=previous_valid,
            target_valid=current_valid,
            source_sky_probability=previous.sky_prob[
                0, previous_index
            ].detach().to(previous_depth),
            target_sky_probability=current.sky_prob[
                0, current_index
            ].detach().to(previous_depth),
            sky_threshold=self.sky_threshold,
            seed=seed,
        )
        count = int(samples.source_depth.numel())
        if count < self.rendered_alignment_min_points_per_frame:
            raise RuntimeError(
                f"Frame {frame_id} has only {count} valid overlap points; "
                f"{self.rendered_alignment_min_points_per_frame} required"
            )
        previous_pose = previous.local_poses_c2w[previous_index].to(
            samples.bearing
        )
        current_pose = current.local_poses_c2w[current_index].to(samples.bearing)
        previous_camera = samples.bearing * samples.source_depth[:, None]
        current_camera = samples.bearing * samples.target_depth[:, None]
        previous_points = (
            previous_camera @ previous_pose[:3, :3].transpose(0, 1)
            + previous_pose[:3, 3]
        )
        current_points = (
            current_camera @ current_pose[:3, :3].transpose(0, 1)
            + current_pose[:3, 3]
        )
        row = torch.arange(count, device=samples.bearing.device, dtype=torch.long)
        hashed = (
            row * 1_103_515_245
            + int(seed) * 12_345
        ) & 0x7FFFFFFF
        holdout = (hashed % self.rendered_alignment_holdout_stride) == 0
        if not bool(holdout.any()):
            holdout[-1] = True
        if bool(holdout.all()):
            holdout[0] = False
        return OverlapFrameGeometry(
            frame_id=int(frame_id),
            previous_index=previous_index,
            current_index=current_index,
            bearing=samples.bearing.detach(),
            uv=samples.uv.detach(),
            previous_depth=samples.source_depth.detach(),
            current_depth=samples.target_depth.detach(),
            previous_points=previous_points.detach(),
            current_points=current_points.detach(),
            previous_pose=previous_pose.detach(),
            current_pose=current_pose.detach(),
            holdout_mask=holdout,
            previous_render=previous_render,
            current_render=current_render,
            previous_valid_image=previous_valid.detach(),
            current_valid_image=current_valid.detach(),
            sky_union_image=(
                previous.sky_mask[0, previous_index]
                | current.sky_mask[0, current_index].to(
                    previous.sky_mask.device
                )
            )
            .detach()
            .to(previous_depth.device),
        )

    def _collect_pointmap_overlap_frame_geometry(
        self,
        previous: LocalGaussianWindowPacket,
        current: LocalGaussianWindowPacket,
        frame_id: int,
    ) -> OverlapFrameGeometry:
        """Sample one shared frame directly from final chunk-local point maps."""

        previous_index = previous.frame_index(frame_id)
        current_index = current.frame_index(frame_id)
        previous_depth = previous.observation.refined_depth[
            0, previous_index
        ].detach()
        current_depth = current.observation.refined_depth[
            0, current_index
        ].detach().to(previous_depth)
        previous_valid = (
            previous.finite_gaussian_mask[0, previous_index]
            & previous.static_mask[0, previous_index]
            & previous.geometry_consistency[0, previous_index]
            & ~previous.sky_mask[0, previous_index]
            & torch.isfinite(previous_depth)
            & (previous_depth > 0.0)
        ).to(previous_depth.device)
        current_valid = (
            current.finite_gaussian_mask[0, current_index]
            & current.static_mask[0, current_index]
            & current.geometry_consistency[0, current_index]
            & ~current.sky_mask[0, current_index]
            & torch.isfinite(current_depth)
            & (current_depth > 0.0)
        ).to(previous_depth.device)

        previous_map = previous.observation.centers_world()[
            0, previous_index
        ].detach().to(previous_depth)
        current_map = current.observation.centers_world()[
            0, current_index
        ].detach().to(previous_depth)
        point_limit = min(
            int(self.rendered_alignment_max_points_per_frame),
            max(1, int(self.rendered_alignment_max_points) // 2),
        )
        seed = (
            self.fibonacci_seed
            + 1_000_003 * int(previous.window_id)
            + 10_007 * int(current.window_id)
            + 101 * int(frame_id)
        ) & 0x7FFFFFFF
        samples = sample_joint_valid_fibonacci_uv(
            previous_depth,
            current_depth,
            count=point_limit,
            oversample_factor=self.fibonacci_oversample_factor,
            min_depth=self.fibonacci_min_depth,
            max_depth=self.fibonacci_max_depth,
            source_valid=previous_valid,
            target_valid=current_valid,
            source_sky_probability=previous.sky_prob[
                0, previous_index
            ].detach().to(previous_depth),
            target_sky_probability=current.sky_prob[
                0, current_index
            ].detach().to(previous_depth),
            source_points=previous_map.permute(2, 0, 1),
            target_points=current_map.permute(2, 0, 1),
            sky_threshold=self.sky_threshold,
            seed=seed,
        )
        count = int(samples.uv.shape[0])
        if count < self.rendered_alignment_min_points_per_frame:
            raise RuntimeError(
                f"Frame {frame_id} has only {count} valid point-map samples; "
                f"{self.rendered_alignment_min_points_per_frame} required"
            )
        previous_points = sample_erp_with_wrap(
            previous_map.permute(2, 0, 1), samples.uv
        )
        current_points = sample_erp_with_wrap(
            current_map.permute(2, 0, 1), samples.uv
        )
        finite = torch.isfinite(previous_points).all(dim=-1) & torch.isfinite(
            current_points
        ).all(dim=-1)
        if int(finite.sum().item()) != count:
            samples_uv = samples.uv[finite]
            samples_bearing = samples.bearing[finite]
            previous_points = previous_points[finite]
            current_points = current_points[finite]
            previous_sample_depth = samples.source_depth[finite]
            current_sample_depth = samples.target_depth[finite]
        else:
            samples_uv = samples.uv
            samples_bearing = samples.bearing
            previous_sample_depth = samples.source_depth
            current_sample_depth = samples.target_depth
        count = int(samples_uv.shape[0])
        if count < self.rendered_alignment_min_points_per_frame:
            raise RuntimeError(
                f"Frame {frame_id} has only {count} finite point-map samples; "
                f"{self.rendered_alignment_min_points_per_frame} required"
            )
        row = torch.arange(count, device=samples_uv.device, dtype=torch.long)
        hashed = (row * 1_103_515_245 + int(seed) * 12_345) & 0x7FFFFFFF
        holdout = (hashed % self.rendered_alignment_holdout_stride) == 0
        if not bool(holdout.any()):
            holdout[-1] = True
        if bool(holdout.all()):
            holdout[0] = False
        return OverlapFrameGeometry(
            frame_id=int(frame_id),
            previous_index=previous_index,
            current_index=current_index,
            bearing=samples_bearing.detach(),
            uv=samples_uv.detach(),
            previous_depth=previous_sample_depth.detach(),
            current_depth=current_sample_depth.detach(),
            previous_points=previous_points.detach(),
            current_points=current_points.detach(),
            previous_pose=previous.local_poses_c2w[previous_index].detach(),
            current_pose=current.local_poses_c2w[current_index].detach(),
            holdout_mask=holdout,
            previous_valid_image=previous_valid.detach(),
            current_valid_image=current_valid.detach(),
            sky_union_image=(
                previous.sky_mask[0, previous_index]
                | current.sky_mask[0, current_index].to(previous.sky_mask.device)
            )
            .detach()
            .to(previous_depth.device),
        )

    @staticmethod
    def _balanced_frame_weights(
        frames: list[OverlapFrameGeometry],
        masks: list[torch.Tensor],
        *,
        point_weights: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if len(frames) != len(masks) or not frames:
            raise ValueError("Balanced overlap weights require matching frame masks")
        if point_weights is not None and len(point_weights) != len(frames):
            raise ValueError("Point weights must match the overlap frame count")
        pieces = []
        frame_weight = 1.0 / float(len(frames))
        for index, (frame, mask) in enumerate(zip(frames, masks)):
            count = int(mask.sum().item())
            if count <= 0:
                raise ValueError(f"Overlap frame {frame.frame_id} has no selected points")
            if point_weights is None:
                selected = torch.ones(
                    count,
                    device=frame.current_points.device,
                    dtype=frame.current_points.dtype,
                )
            else:
                selected = point_weights[index][mask].to(
                    device=frame.current_points.device,
                    dtype=frame.current_points.dtype,
                )
            selected = selected.clamp_min(0.0)
            if not bool((selected > 0.0).any()):
                raise ValueError(
                    f"Overlap frame {frame.frame_id} has no positive robust weights"
                )
            pieces.append(
                frame_weight
                * selected
                / selected.sum().clamp_min(1.0e-8)
            )
        return torch.cat(pieces, dim=0)

    def _pose_prior_from_overlap(
        self,
        frames: list[OverlapFrameGeometry],
        scale: float,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        rotations = [
            frame.previous_pose[:3, :3]
            @ frame.current_pose[:3, :3].transpose(0, 1)
            for frame in frames
        ]
        rotation = self._average_rotations(rotations)
        translations = [
            frame.previous_pose[:3, 3]
            - float(scale) * (rotation @ frame.current_pose[:3, 3])
            for frame in frames
        ]
        translation = torch.stack(translations, dim=0).mean(dim=0)
        pair_rotation = (
            0.0
            if len(rotations) < 2
            else self._rotation_error_deg(rotations[0], rotations[1])
        )
        pair_translation = (
            0.0
            if len(translations) < 2
            else float(
                torch.linalg.norm(translations[0] - translations[1])
                .detach()
                .cpu()
            )
        )
        return (
            sim3_from_components(float(scale), rotation, translation),
            {
                "pose_pair_rotation_deg": pair_rotation,
                "pose_pair_translation": pair_translation,
                "pose_frame_scale": [float(scale) for _ in frames],
                "pose_frame_rotation_deg": [
                    self._rotation_error_deg(
                        torch.eye(
                            3,
                            device=value.device,
                            dtype=value.dtype,
                        ),
                        value,
                    )
                    for value in rotations
                ],
                "pose_frame_translation": [
                    [float(component) for component in value.detach().cpu()]
                    for value in translations
                ],
                "pose_frame_translation_norm": [
                    float(torch.linalg.norm(value).detach().cpu())
                    for value in translations
                ],
            },
        )

    def _shared_pose_errors(
        self,
        transform: torch.Tensor,
        frames: list[OverlapFrameGeometry],
    ) -> tuple[list[float], list[float]]:
        rotation_errors: list[float] = []
        center_errors: list[float] = []
        for frame in frames:
            predicted = apply_sim3_to_c2w(
                transform.to(frame.current_pose),
                frame.current_pose,
            )
            rotation_errors.append(
                self._rotation_error_deg(
                    frame.previous_pose[:3, :3],
                    predicted[:3, :3],
                )
            )
            center_errors.append(
                float(
                    torch.linalg.norm(
                        predicted[:3, 3] - frame.previous_pose[:3, 3]
                    )
                    .detach()
                    .cpu()
                )
            )
        return rotation_errors, center_errors

    def _fit_pointmap_overlap_full_sim3(
        self,
        frames: list[OverlapFrameGeometry],
    ) -> tuple[torch.Tensor | None, list[torch.Tensor], dict[str, Any]]:
        """Fit current-chunk point maps into the previous chunk with uniform IRLS."""

        train_masks = [~frame.holdout_mask for frame in frames]
        current_train = torch.cat(
            [
                frame.current_points[mask]
                for frame, mask in zip(frames, train_masks)
            ],
            dim=0,
        )
        previous_train = torch.cat(
            [
                frame.previous_points[mask]
                for frame, mask in zip(frames, train_masks)
            ],
            dim=0,
        )
        diagnostics: dict[str, Any] = {
            "weight_mode": "uniform_then_huber_irls",
            "confidence_weighting": False,
            "train_points": int(current_train.shape[0]),
        }
        minimum_train = max(3, int(self.pointmap_overlap_aligner.min_points))
        if int(current_train.shape[0]) < minimum_train:
            diagnostics.update(
                {
                    "pointmap_sim3_accepted": False,
                    "pointmap_sim3_reason": "insufficient_training_points",
                }
            )
            return None, [
                torch.zeros(
                    int(frame.current_points.shape[0]),
                    device=frame.current_points.device,
                    dtype=torch.bool,
                )
                for frame in frames
            ], diagnostics

        weights = torch.ones(
            int(current_train.shape[0]),
            device=current_train.device,
            dtype=current_train.dtype,
        )
        try:
            alignment = self.pointmap_overlap_aligner.align(
                current_train,
                previous_train,
                weights,
            )
            transform = alignment.as_matrix().to(current_train)
        except (RuntimeError, ValueError) as exc:
            diagnostics.update(
                {
                    "pointmap_sim3_accepted": False,
                    "pointmap_sim3_reason": "umeyama_failed",
                    "pointmap_sim3_error": repr(exc),
                }
            )
            return None, [
                torch.zeros(
                    int(frame.current_points.shape[0]),
                    device=frame.current_points.device,
                    dtype=torch.bool,
                )
                for frame in frames
            ], diagnostics

        if not bool(torch.isfinite(transform).all()):
            diagnostics.update(
                {
                    "pointmap_sim3_accepted": False,
                    "pointmap_sim3_reason": "non_finite_transform",
                }
            )
            return None, [
                torch.zeros(
                    int(frame.current_points.shape[0]),
                    device=frame.current_points.device,
                    dtype=torch.bool,
                )
                for frame in frames
            ], diagnostics

        uniform_weights = torch.ones_like(weights)
        current_singular = self._weighted_point_singular_values(
            current_train, uniform_weights
        )
        previous_singular = self._weighted_point_singular_values(
            previous_train, uniform_weights
        )
        current_ratio = float(
            (current_singular[-1] / current_singular[0].clamp_min(1.0e-8))
            .detach()
            .cpu()
        )
        previous_ratio = float(
            (previous_singular[-1] / previous_singular[0].clamp_min(1.0e-8))
            .detach()
            .cpu()
        )
        covariance_ok = (
            current_ratio >= self.rendered_alignment_covariance_min_ratio
            and previous_ratio >= self.rendered_alignment_covariance_min_ratio
        )

        all_inlier_masks: list[torch.Tensor] = []
        train_ratios: list[float] = []
        train_means: list[float] = []
        holdout_ratios: list[float] = []
        holdout_medians: list[float] = []
        per_frame_medians: list[float] = []
        for frame in frames:
            residual = torch.linalg.norm(
                apply_sim3(transform, frame.current_points)
                - frame.previous_points,
                dim=-1,
            )
            inlier = residual <= self.max_overlap_residual
            all_inlier_masks.append(inlier)
            train_residual = residual[~frame.holdout_mask]
            holdout_residual = residual[frame.holdout_mask]
            train_inlier = train_residual <= self.max_overlap_residual
            holdout_inlier = holdout_residual <= self.max_overlap_residual
            train_ratios.append(float(train_inlier.float().mean().detach().cpu()))
            holdout_ratios.append(
                float(holdout_inlier.float().mean().detach().cpu())
            )
            train_means.append(
                float(
                    (
                        train_residual[train_inlier].mean()
                        if bool(train_inlier.any())
                        else train_residual.mean()
                    )
                    .detach()
                    .cpu()
                )
            )
            holdout_medians.append(
                float(holdout_residual.median().detach().cpu())
            )
            per_frame_medians.append(float(residual.median().detach().cpu()))

        train_ratio = sum(train_ratios) / float(len(train_ratios))
        train_mean = sum(train_means) / float(len(train_means))
        holdout_ratio = sum(holdout_ratios) / float(len(holdout_ratios))
        holdout_median = sum(holdout_medians) / float(len(holdout_medians))
        scale, _, translation = sim3_components(transform)
        scale_value = float(scale.detach().cpu())
        scale_ok = (
            math.isfinite(scale_value)
            and 1.0 / self.rendered_alignment_max_scale_change
            <= scale_value
            <= self.rendered_alignment_max_scale_change
        )
        quality_accepted = (
            bool(alignment.accepted)
            and scale_ok
            and covariance_ok
            and train_ratio >= self.rendered_alignment_min_inlier_ratio
            and train_mean <= self.max_overlap_residual
            and holdout_ratio >= self.rendered_alignment_min_inlier_ratio
            and holdout_median <= self.max_overlap_residual
        )
        if not bool(alignment.accepted):
            quality_reason = "robust_alignment_rejected"
        elif not scale_ok:
            quality_reason = "scale_gate_rejected"
        elif not covariance_ok:
            quality_reason = "covariance_degenerate"
        elif train_ratio < self.rendered_alignment_min_inlier_ratio:
            quality_reason = "training_inlier_gate_rejected"
        elif train_mean > self.max_overlap_residual:
            quality_reason = "training_residual_gate_rejected"
        elif (
            holdout_ratio < self.rendered_alignment_min_inlier_ratio
            or holdout_median > self.max_overlap_residual
        ):
            quality_reason = "holdout_gate_rejected"
        else:
            quality_reason = "accepted"
        acceptance_overridden = (
            not quality_accepted
            and self.rendered_alignment_acceptance_policy == "diagnostics_only"
        )
        accepted = bool(quality_accepted or acceptance_overridden)
        reason = (
            "accepted_diagnostics_only" if acceptance_overridden else quality_reason
        )
        diagnostics.update(
            {
                "pointmap_sim3_scale": scale_value,
                "pointmap_sim3_translation_norm": float(
                    torch.linalg.norm(translation).detach().cpu()
                ),
                "pointmap_sim3_irls_residual": float(alignment.residual),
                "pointmap_sim3_irls_inlier_ratio": float(alignment.inlier_ratio),
                "pointmap_sim3_train_inlier_ratio": train_ratio,
                "pointmap_sim3_train_mean_residual": train_mean,
                "pointmap_sim3_holdout_inlier_ratio": holdout_ratio,
                "pointmap_sim3_holdout_median_residual": holdout_median,
                "pointmap_sim3_current_singular_values": [
                    float(value) for value in current_singular.detach().cpu()
                ],
                "pointmap_sim3_previous_singular_values": [
                    float(value) for value in previous_singular.detach().cpu()
                ],
                "pointmap_sim3_current_covariance_ratio": current_ratio,
                "pointmap_sim3_previous_covariance_ratio": previous_ratio,
                "pointmap_sim3_per_frame_median_residual": per_frame_medians,
                "pointmap_sim3_accepted": bool(accepted),
                "pointmap_sim3_reason": reason,
                "pointmap_sim3_acceptance_policy": (
                    self.rendered_alignment_acceptance_policy
                ),
                "pointmap_sim3_quality_gate_passed": bool(quality_accepted),
                "pointmap_sim3_quality_gate_reason": quality_reason,
                "pointmap_sim3_acceptance_overridden": bool(
                    acceptance_overridden
                ),
                "pose_prior_used": False,
                "overlap_pose_factor_inserted": False,
            }
        )
        return (
            transform.detach() if accepted else None,
            all_inlier_masks,
            diagnostics,
        )

    def _pointmap_chain_log_scale(
        self,
        frames: list[OverlapFrameGeometry],
    ) -> dict[str, Any]:
        """Relative window scale from the shared frames' depth predictions.

        Both windows predict the same Fibonacci samples of the two overlap
        frames, so ``log s = log d_prev - log d_cur`` per sample (the Sim(3)
        from current-local to previous-local scales ray depth by ``s``).  The
        frame-balanced weighted median and its MAD need no tuned threshold.
        """

        values: list[torch.Tensor] = []
        weights: list[torch.Tensor] = []
        for frame in frames:
            previous_depth = frame.previous_depth.reshape(-1).double()
            current_depth = frame.current_depth.reshape(-1).double().to(previous_depth)
            valid = (
                torch.isfinite(previous_depth)
                & torch.isfinite(current_depth)
                & (previous_depth > 0.0)
                & (current_depth > 0.0)
            )
            count = int(valid.sum().item())
            if count == 0:
                continue
            values.append(previous_depth[valid].log() - current_depth[valid].log())
            weights.append(previous_depth.new_full((count,), 1.0 / float(count)))
        if not values:
            return {"chain_log_scale": None, "chain_log_scale_samples": 0}
        value = torch.cat(values)
        weight = torch.cat(weights)
        median = self._weighted_median_1d(value, weight)
        mad = self._weighted_median_1d((value - median).abs(), weight)
        return {
            "chain_log_scale": float(median),
            "chain_log_scale_mad": float(1.4826 * mad),
            "chain_log_scale_samples": int(value.numel()),
        }

    def _pointmap_overlap_alignment(
        self,
        previous: LocalGaussianWindowPacket,
        current: LocalGaussianWindowPacket,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        """Estimate current-local to previous-local Sim(3) from two point maps."""

        started = time.perf_counter()
        overlap = self._overlap_frame_ids(previous, current)
        diagnostics: dict[str, Any] = {
            "mode": "two_frame_pointmap_full_sim3",
            "alignment_method": "overlap_pointmap_uniform_irls_sim3",
            "source_window_id": int(previous.window_id),
            "target_window_id": int(current.window_id),
            "overlap_frame_ids": list(overlap),
        }
        if len(overlap) != 2:
            diagnostics.update(
                {
                    "accepted": False,
                    "reason": "two_overlap_frames_required",
                    "alignment_seconds": float(time.perf_counter() - started),
                }
            )
            return None, diagnostics
        frames: list[OverlapFrameGeometry] = []
        try:
            frames = [
                self._collect_pointmap_overlap_frame_geometry(
                    previous, current, frame_id
                )
                for frame_id in overlap
            ]
        except RuntimeError as exc:
            diagnostics.update(
                {
                    "accepted": False,
                    "reason": "insufficient_pointmap_support",
                    "error": str(exc),
                    "per_frame_valid_points": [
                        int(frame.current_points.shape[0]) for frame in frames
                    ],
                    "alignment_seconds": float(time.perf_counter() - started),
                }
            )
            return None, diagnostics
        per_frame_points = [
            int(frame.current_points.shape[0]) for frame in frames
        ]
        total_points = sum(per_frame_points)
        diagnostics.update(
            {
                "per_frame_valid_points": per_frame_points,
                "valid_points": total_points,
                "max_points_per_frame": int(
                    self.rendered_alignment_max_points_per_frame
                ),
                "fibonacci_oversample_factor": int(
                    self.fibonacci_oversample_factor
                ),
                "sky_filtered": True,
            }
        )
        if total_points < self.rendered_alignment_min_points:
            diagnostics.update(
                {
                    "accepted": False,
                    "reason": "insufficient_total_pointmap_support",
                    "alignment_seconds": float(time.perf_counter() - started),
                }
            )
            return None, diagnostics
        measurement, inlier_masks, fit_diagnostics = (
            self._fit_pointmap_overlap_full_sim3(frames)
        )
        diagnostics.update(fit_diagnostics)
        if getattr(self, "pointmap_chain_scale", False):
            diagnostics.update(self._pointmap_chain_log_scale(frames))
        if self.factor_whitener is not None and measurement is not None:
            masks = [
                mask.to(frame.current_points.device).bool()
                for frame, mask in zip(frames, inlier_masks)
            ]
            current_inliers = torch.cat(
                [frame.current_points[mask] for frame, mask in zip(frames, masks)], dim=0
            )
            previous_inliers = torch.cat(
                [frame.previous_points[mask] for frame, mask in zip(frames, masks)], dim=0
            )
            if int(current_inliers.shape[0]) >= 8:
                pointmap_variance, pointmap_fit_stats = (
                    self.factor_whitener.fit_log_scale_variance(
                        current_inliers,
                        previous_inliers,
                        measurement,
                        None,
                        systematic_log_scale=(
                            self.whitening_config.pointmap_systematic_log_scale
                        ),
                    )
                )
                diagnostics["pointmap_log_scale_variance"] = pointmap_variance
                diagnostics["pointmap_fit_statistics"] = pointmap_fit_stats
        diagnostics.update(
            {
                "accepted": measurement is not None,
                "reason": (
                    fit_diagnostics.get("pointmap_sim3_reason", "accepted")
                    if measurement is not None
                    else fit_diagnostics.get(
                        "pointmap_sim3_reason", "alignment_failed"
                    )
                ),
                "alignment_seconds": float(time.perf_counter() - started),
            }
        )
        return measurement, diagnostics

    def _collect_global_map_overlap_frame_geometry(
        self,
        previous: LocalGaussianWindowPacket,
        current: LocalGaussianWindowPacket,
        previous_transform: torch.Tensor,
        frame_id: int,
    ) -> OverlapFrameGeometry:
        """Pair global rendered geometry with the incoming local point map."""

        previous_index = previous.frame_index(frame_id)
        current_index = current.frame_index(frame_id)
        refined_alignment_depth = self._refined_alignment_depth.get(int(current.window_id))
        current_depth = (
            current.observation.refined_depth
            if refined_alignment_depth is None
            else refined_alignment_depth
        )[0, current_index].detach()
        global_pose = previous.global_poses(previous_transform)[previous_index]
        rendered = self._render_global_pose_frame(
            global_pose,
            image_size=current.observation.image_size,
        )
        global_depth = rendered.depth.to(current_depth)
        global_alpha = rendered.alpha.to(current_depth)
        confidence = current.observation.confidence[0, current_index].to(current_depth)
        while confidence.ndim > current_depth.ndim:
            confidence = confidence.squeeze(0)
        current_valid = (
            current.finite_gaussian_mask[0, current_index].to(current_depth.device)
            & current.static_mask[0, current_index].to(current_depth.device)
            & current.geometry_consistency[0, current_index].to(current_depth.device)
            & ~current.sky_mask[0, current_index].to(current_depth.device)
            & torch.isfinite(current_depth)
            & (current_depth >= self.fibonacci_min_depth)
            & (current_depth <= self.fibonacci_max_depth)
            & torch.isfinite(confidence)
            & (confidence >= self.rendered_alignment_min_confidence)
        )
        global_valid = (
            torch.isfinite(global_depth)
            & (global_depth >= self.fibonacci_min_depth)
            & (global_depth <= self.fibonacci_max_depth)
            & torch.isfinite(global_alpha)
            & (global_alpha >= self.rendered_alignment_alpha_threshold)
        )
        point_limit = min(
            int(self.rendered_alignment_max_points_per_frame),
            max(1, int(self.rendered_alignment_max_points) // 2),
        )
        seed = (
            self.fibonacci_seed
            + 1_000_003 * int(previous.window_id)
            + 10_007 * int(current.window_id)
            + 101 * int(frame_id)
        ) & 0x7FFFFFFF
        samples = sample_joint_valid_fibonacci_uv(
            global_depth,
            current_depth,
            count=point_limit,
            oversample_factor=self.fibonacci_oversample_factor,
            min_depth=self.fibonacci_min_depth,
            max_depth=self.fibonacci_max_depth,
            source_valid=global_valid,
            target_valid=current_valid,
            target_sky_probability=current.sky_prob[0, current_index]
            .detach()
            .to(current_depth),
            source_points=None,
            target_points=current.observation.centers_world()[
                0, current_index
            ]
            .detach()
            .to(current_depth)
            .permute(2, 0, 1),
            sky_threshold=self.sky_threshold,
            seed=seed,
        )
        count = int(samples.uv.shape[0])
        if count < self.rendered_alignment_min_points_per_frame:
            raise RuntimeError(
                f"Frame {frame_id} has only {count} valid global-map samples; "
                f"{self.rendered_alignment_min_points_per_frame} required"
            )
        global_camera_points = samples.bearing * samples.source_depth[:, None]
        global_points = (
            global_camera_points
            @ global_pose[:3, :3].to(global_camera_points).transpose(0, 1)
            + global_pose[:3, 3].to(global_camera_points)
        )
        current_pose = current.local_poses_c2w[current_index].to(samples.bearing)
        current_camera_points = samples.bearing * samples.target_depth[:, None]
        current_points = (
            current_camera_points @ current_pose[:3, :3].transpose(0, 1)
            + current_pose[:3, 3]
        )
        finite = torch.isfinite(global_points).all(dim=-1) & torch.isfinite(
            current_points
        ).all(dim=-1)
        global_points = global_points[finite]
        current_points = current_points[finite]
        if int(finite.sum().item()) < self.rendered_alignment_min_points_per_frame:
            raise RuntimeError(
                f"Frame {frame_id} has insufficient finite global-map samples"
            )
        return OverlapFrameGeometry(
            frame_id=int(frame_id),
            previous_index=previous_index,
            current_index=current_index,
            bearing=samples.bearing[finite].detach(),
            uv=samples.uv[finite].detach(),
            previous_depth=samples.source_depth[finite].detach(),
            current_depth=samples.target_depth[finite].detach(),
            previous_points=global_points.detach(),
            current_points=current_points.detach(),
            previous_pose=global_pose.detach(),
            current_pose=current_pose.detach(),
            holdout_mask=torch.zeros(
                int(finite.sum().item()), device=finite.device, dtype=torch.bool
            ),
            previous_render=rendered,
            previous_valid_image=global_valid.detach(),
            current_valid_image=current_valid.detach(),
            sky_union_image=current.sky_mask[0, current_index].detach().to(current_depth.device),
        )

    def _fit_global_map_irls_sim3(
        self,
        frames: list[OverlapFrameGeometry],
        *,
        fixed_scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Frame-balanced IRLS Umeyama Sim(3) from incoming to global points.

        With ``fixed_scale`` the incoming points are pre-scaled and only SE(3)
        is estimated (``scale_source=pointmap_chain``); the returned Sim(3)
        carries exactly that scale.
        """

        masks = [torch.ones_like(frame.holdout_mask) for frame in frames]
        current_points = torch.cat([frame.current_points for frame in frames], dim=0)
        global_points = torch.cat([frame.previous_points for frame in frames], dim=0)
        allow_scale = fixed_scale is None
        if fixed_scale is not None:
            if not (math.isfinite(float(fixed_scale)) and float(fixed_scale) > 0.0):
                raise ValueError("fixed_scale must be positive and finite")
            fit_points = current_points * float(fixed_scale)
        else:
            fit_points = current_points
        base_weights = self._balanced_frame_weights(frames, masks)
        robust_weights = base_weights.clone()
        candidate = weighted_umeyama(
            fit_points,
            global_points,
            robust_weights,
            allow_scale=allow_scale,
        )
        for _ in range(self.rendered_alignment_irls_iterations):
            irls_residual = torch.linalg.norm(
                apply_sim3(candidate, fit_points) - global_points,
                dim=-1,
            )
            centered = irls_residual - self._weighted_median_1d(
                irls_residual, base_weights
            )
            sigma = (
                1.4826
                * self._weighted_median_1d(centered.abs(), base_weights)
            ).clamp_min(1.0e-5)
            delta = (1.345 * sigma).clamp_min(1.0e-4)
            huber = torch.minimum(
                torch.ones_like(irls_residual),
                delta / irls_residual.clamp_min(1.0e-8),
            )
            huber_by_frame: list[torch.Tensor] = []
            cursor = 0
            for frame in frames:
                frame_count = int(frame.current_points.shape[0])
                huber_by_frame.append(huber[cursor : cursor + frame_count])
                cursor += frame_count
            robust_weights = self._balanced_frame_weights(
                frames,
                masks,
                point_weights=huber_by_frame,
            )
            candidate = weighted_umeyama(
                fit_points,
                global_points,
                robust_weights,
                allow_scale=allow_scale,
            )
        if not bool(torch.isfinite(candidate).all()):
            raise RuntimeError("non_finite_transform")
        if fixed_scale is not None:
            _, rotation, translation = sim3_components(candidate)
            candidate = sim3_from_components(
                candidate.new_tensor(float(fixed_scale)), rotation, translation
            )
        map_transform = candidate.detach()
        residual = torch.linalg.norm(
            apply_sim3(map_transform, current_points) - global_points,
            dim=-1,
        )
        return map_transform, robust_weights, residual

    def _fusion_v2_refiner_context(
        self,
        packet: LocalGaussianWindowPacket,
        start_transform: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Render the existing global map at every window view (local depth units)."""

        if self.renderer is None:
            raise RuntimeError("fusion_v2 Refiner context requires a renderer")
        scale = float(sim3_components(start_transform)[0].detach().cpu())
        height, width = (int(value) for value in packet.observation.image_size)
        device, dtype = self.map.xyz.device, self.map.xyz.dtype
        rgb, depth, alpha = [], [], []
        for index in range(int(packet.local_poses_c2w.shape[0])):
            pose = apply_sim3_to_c2w(
                start_transform.to(packet.local_poses_c2w),
                packet.local_poses_c2w[index],
            ).to(device=device, dtype=dtype)
            camera = PanoRenderCamera(height, width, pose)
            with torch.inference_mode():
                package = self.renderer.render_cameras([camera], self.map)
            rgb.append(self._single_camera_render_rgb(package))
            depth.append(self._single_camera_render_tensor(package, "depth"))
            alpha.append(self._single_camera_render_tensor(package, "alpha"))
        return {
            "rgb": torch.stack(rgb, dim=0),
            "depth": torch.stack(depth, dim=0) / max(scale, 1.0e-12),
            "alpha": torch.stack(alpha, dim=0),
        }

    @staticmethod
    def _fusion_v2_subset_overlap_frame(
        frame: OverlapFrameGeometry,
        keep: torch.Tensor,
    ) -> OverlapFrameGeometry:
        """Select a subset of the per-point fields of one overlap frame."""

        keep = keep.to(device=frame.current_points.device, dtype=torch.bool)
        return replace(
            frame,
            bearing=frame.bearing[keep],
            uv=frame.uv[keep],
            previous_depth=frame.previous_depth[keep],
            current_depth=frame.current_depth[keep],
            previous_points=frame.previous_points[keep],
            current_points=frame.current_points[keep],
            holdout_mask=frame.holdout_mask[keep],
        )

    @staticmethod
    def _single_camera_render_rgb(package: dict[str, Any]) -> torch.Tensor:
        value = package.get("render")
        if not torch.is_tensor(value):
            raise RuntimeError("Renderer package is missing tensor 'render'")
        if value.ndim == 4:
            if int(value.shape[0]) != 1:
                raise RuntimeError("Single-camera render must have a leading size of one")
            value = value[0]
        if value.ndim != 3 or int(value.shape[0]) != 3:
            raise RuntimeError(f"Single-camera render must be 3xHxW, got {tuple(value.shape)}")
        return value

    def _fusion_v2_post_alignment_refiner(
        self,
        previous: LocalGaussianWindowPacket,
        packet: LocalGaussianWindowPacket,
        previous_transform: torch.Tensor,
        coarse_transform: torch.Tensor,
    ) -> tuple[LocalGaussianWindowPacket, torch.Tensor, dict[str, Any]]:
        """Run the deferred Refiner after the coarse Sim(3) (upgrade plan P4).

        The Refiner keeps the packet's local metric frame (its depth-binned
        voxels were trained in that frame); its error encoder sees the window
        anchors composited over the global map rendered at the aligned poses.
        With ``two_stage_sim3`` the incoming Sim(3) is re-estimated from the
        refined window submap G_k (rendered depth) against the global render
        and kept only when its residual on the same correspondences is lower.
        """

        config = self.fusion_v2_config
        started = time.perf_counter()
        diagnostics: dict[str, Any] = {"fusion_v2_refiner_post_alignment": True}
        callback = self.pose_canonicalized_packet_refiner
        if callback is None:
            raise RuntimeError("Deferred Refiner callback is unavailable")
        kwargs: dict[str, Any] = {}
        context_seconds = 0.0
        if config.refiner_global_context and self.map.anchor_count() > 0:
            context_started = time.perf_counter()
            kwargs["render_context"] = self._fusion_v2_refiner_context(
                packet, coarse_transform
            )
            context_seconds = float(time.perf_counter() - context_started)
        if config.two_stage_sim3:
            kwargs["return_refined_render"] = True
        refiner_started = time.perf_counter()
        refined = callback(packet, **kwargs)
        diagnostics["fusion_v2_refiner_ms"] = 1000.0 * float(
            time.perf_counter() - refiner_started
        )
        diagnostics["fusion_v2_refiner_context_ms"] = 1000.0 * context_seconds
        diagnostics["fusion_v2_refiner_context_used"] = "render_context" in kwargs
        if refined.anchor_observation is None or not bool(
            refined.metadata.get("voxel_anchor_refiner_enabled", False)
        ):
            raise RuntimeError(
                "Pose-canonicalized Refiner callback did not return final anchors"
            )
        if bool(refined.metadata.get("voxel_anchor_refiner_pending", False)):
            raise RuntimeError("Pose-canonicalized Refiner packet is still pending")
        metadata = dict(refined.metadata)
        refined_depth = metadata.pop("voxel_anchor_refined_render_depth", None)
        refined_alpha = metadata.pop("voxel_anchor_refined_render_alpha", None)
        refined = replace(refined, metadata=metadata)
        transform = coarse_transform
        if config.two_stage_sim3:
            two_stage_started = time.perf_counter()
            use_refined = False
            try:
                if not (torch.is_tensor(refined_depth) and torch.is_tensor(refined_alpha)):
                    raise RuntimeError("refined_render_unavailable")
                reference = refined.observation.refined_depth
                depth = refined_depth.to(reference).reshape(-1, *refined_depth.shape[-2:])
                alpha = refined_alpha.to(reference).reshape(-1, *refined_alpha.shape[-2:])
                if tuple(depth.shape[-2:]) != tuple(reference.shape[-2:]):
                    depth = torch.nn.functional.interpolate(
                        depth.unsqueeze(1), size=tuple(reference.shape[-2:]), mode="nearest"
                    ).squeeze(1)
                    alpha = torch.nn.functional.interpolate(
                        alpha.unsqueeze(1), size=tuple(reference.shape[-2:]), mode="nearest"
                    ).squeeze(1)
                gated = torch.where(
                    torch.isfinite(alpha)
                    & (alpha >= float(config.two_stage_alpha_threshold))
                    & torch.isfinite(depth),
                    depth,
                    torch.zeros_like(depth),
                ).reshape(reference.shape)
                submap_packet = replace(
                    refined,
                    observation=refined.observation.with_geometry(
                        refined_depth=gated
                    ),
                )
                frames = [
                    self._collect_global_map_overlap_frame_geometry(
                        previous, submap_packet, previous_transform, frame_id
                    )
                    for frame_id in self._overlap_frame_ids(previous, submap_packet)
                ]
                if not frames:
                    raise RuntimeError("no_overlap_frames")
                # Fit the refined Sim(3) on training samples and compare both
                # candidates on held-out samples of the same refined-submap
                # correspondences, so the selection is not biased in-sample.
                stride = int(self.rendered_alignment_holdout_stride)
                holdout_masks = [
                    (
                        torch.arange(
                            int(frame.current_points.shape[0]),
                            device=frame.current_points.device,
                        )
                        % stride
                    )
                    == 0
                    for frame in frames
                ]
                train_frames = [
                    self._fusion_v2_subset_overlap_frame(frame, ~holdout)
                    for frame, holdout in zip(frames, holdout_masks)
                ]
                refined_transform, _, _ = self._fit_global_map_irls_sim3(
                    train_frames,
                    # pointmap_chain: the refit may move SE(3), never scale.
                    fixed_scale=(
                        float(sim3_components(coarse_transform)[0].detach().cpu())
                        if getattr(self, "pointmap_chain_scale", False)
                        else None
                    ),
                )
                current_points = torch.cat(
                    [
                        frame.current_points[holdout]
                        for frame, holdout in zip(frames, holdout_masks)
                    ],
                    dim=0,
                )
                global_points = torch.cat(
                    [
                        frame.previous_points[holdout]
                        for frame, holdout in zip(frames, holdout_masks)
                    ],
                    dim=0,
                )
                centers = torch.cat(
                    [
                        frame.previous_pose[:3, 3]
                        .to(frame.previous_points)
                        .expand(int(holdout.sum().item()), 3)
                        for frame, holdout in zip(frames, holdout_masks)
                    ],
                    dim=0,
                )
                coarse_residual = fusion_v2_ops.relative_alignment_residual(
                    coarse_transform, current_points, global_points, centers
                )
                refined_residual = fusion_v2_ops.relative_alignment_residual(
                    refined_transform, current_points, global_points, centers
                )
                use_refined, selection = fusion_v2_ops.select_two_stage_sim3(
                    coarse_transform=coarse_transform,
                    refined_transform=refined_transform,
                    coarse_residual=coarse_residual,
                    refined_residual=refined_residual,
                    config=config,
                )
                diagnostics.update(selection)
                diagnostics["two_stage_holdout_points"] = int(current_points.shape[0])
                diagnostics["two_stage_train_points"] = int(
                    sum(int(frame.current_points.shape[0]) for frame in train_frames)
                )
                if use_refined:
                    transform = refined_transform.to(coarse_transform)
            except (RuntimeError, ValueError) as exc:
                diagnostics["two_stage_reason"] = f"failed: {exc}"
            diagnostics["two_stage_used_refined"] = bool(use_refined)
            diagnostics["two_stage_ms"] = 1000.0 * float(
                time.perf_counter() - two_stage_started
            )
        diagnostics["fusion_v2_refiner_post_total_ms"] = 1000.0 * float(
            time.perf_counter() - started
        )
        return refined, transform, diagnostics

    def _fuse_map_and_pointmap_scale(
        self,
        map_transform: torch.Tensor,
        previous_transform: torch.Tensor,
        pointmap_measurement: torch.Tensor | None,
        pointmap_diagnostics: dict[str, Any],
        diagnostics: dict[str, Any],
    ) -> torch.Tensor:
        """Inverse-variance fusion of the map-render and point-map window scales.

        Both are conditional on the previous window.  The rendered map is a
        function of earlier estimates (its errors feed back), so it carries
        the larger systematic floor; the fused scale initializes the node, and
        the graph keeps both observations (map anchor edge + chain depth).
        The anchor origin (the overlap frame's camera centre) is kept fixed.
        """

        map_scale, map_rotation, map_translation = sim3_components(map_transform)
        map_log = float(torch.log(map_scale).detach().cpu())
        map_variance = diagnostics.get("map_log_scale_variance")
        diagnostics["map_log_scale_observation"] = map_log
        pointmap_variance = pointmap_diagnostics.get("pointmap_log_scale_variance")
        fusion: dict[str, Any] = {
            "enabled": True,
            "map_log_scale": map_log,
            "map_log_scale_variance": map_variance,
            "pointmap_log_scale_variance": pointmap_variance,
            "fused": False,
        }
        if (
            pointmap_measurement is None
            or map_variance is None
            or pointmap_variance is None
        ):
            fusion["reason"] = "missing_scale_observation"
            diagnostics["map_scale_fusion"] = fusion
            return map_transform
        pointmap_absolute = previous_transform @ pointmap_measurement.to(previous_transform)
        pointmap_log = float(torch.log(sim3_components(pointmap_absolute)[0]).detach().cpu())
        fused_log, fused_variance = fuse_log_scales(
            [(map_log, float(map_variance)), (pointmap_log, float(pointmap_variance))]
        )
        fusion.update(
            {
                "pointmap_log_scale": pointmap_log,
                "fused_log_scale": fused_log,
                "fused_log_scale_variance": fused_variance,
                "map_weight": (1.0 / float(map_variance))
                / (1.0 / float(map_variance) + 1.0 / float(pointmap_variance)),
                "fused": True,
                "reason": "inverse_variance",
            }
        )
        diagnostics["map_scale_fusion"] = fusion
        return sim3_from_components(
            map_scale.new_tensor(math.exp(fused_log)),
            map_rotation,
            map_translation,
        ).detach()

    @staticmethod
    def _chain_absolute_scale(
        previous_transform: torch.Tensor,
        pointmap_measurement: torch.Tensor | None,
        pointmap_diagnostics: dict[str, Any],
    ) -> tuple[float | None, str]:
        """Absolute window scale from the point-map chain (never from the map).

        Prefers the depth-ratio median; falls back to the overlap point-map
        Sim(3) scale (also chain evidence).  ``None`` only when neither the
        shared depths nor the point-map fit are available.
        """

        previous_scale = float(sim3_components(previous_transform)[0].detach().cpu())
        chain_log = pointmap_diagnostics.get("chain_log_scale")
        if chain_log is not None and math.isfinite(float(chain_log)):
            return previous_scale * math.exp(float(chain_log)), "depth_ratio_median"
        if pointmap_measurement is not None:
            absolute = previous_transform @ pointmap_measurement.to(previous_transform)
            return float(sim3_components(absolute)[0].detach().cpu()), "pointmap_sim3"
        return None, "unavailable_map_scale_used"

    def _chain_anchor_se3_information(
        self,
        frames: list[OverlapFrameGeometry],
        map_transform: torch.Tensor,
        robust_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """SE(3)-only information of the map anchor from its own fit.

        The WLS covariance of the fixed-scale fit (right perturbation, the
        convention of ``Log(M^-1 T_root^-1 T_node)``) gives the Hessian; the
        SE(3) block conditioned on the known scale is ``H[:6, :6]`` and the
        log-scale row/column stay zero, so the map never constrains scale.
        With unified whitening the covariance is calibrated like every other
        Sim(3) measurement (equicorrelation design effect + systematic floor);
        otherwise count normalisation follows this graph's dense factors.
        """

        current_points = torch.cat([frame.current_points for frame in frames], dim=0)
        global_points = torch.cat([frame.previous_points for frame in frames], dim=0)
        whitened = self.factor_whitener is not None
        if whitened:
            depth_reference = float(current_points.norm(dim=-1).median().detach().cpu())
            covariance, _, stats = self.factor_whitener.sim3_measurement_sqrt_information(
                global_points,
                current_points,
                map_transform,
                robust_weights,
                depth_reference=depth_reference,
            )
        else:
            covariance, stats = sim3_fit_covariance(
                current_points,
                global_points,
                map_transform,
                robust_weights,
                perturbation="right",
            )
        hessian = torch.linalg.pinv(covariance, hermitian=True)
        information = torch.zeros_like(hessian)
        information[:6, :6] = 0.5 * (hessian[:6, :6] + hessian[:6, :6].T)
        normalization = 1.0
        if not whitened and self.normalize_dense_information_by_count:
            normalization = min(
                1.0,
                float(self.dense_information_reference_count)
                / max(1.0, float(stats["fit_effective_points"])),
            )
        information = information * normalization
        return information.to(map_transform), {
            **{key: float(value) for key, value in stats.items()},
            "count_normalization": float(normalization),
            "whitened": float(whitened),
            "information_trace_rotation": float(information[3:6, 3:6].trace()),
            "information_trace_translation": float(information[:3, :3].trace()),
        }

    def _global_map_overlap_alignment(
        self,
        previous: LocalGaussianWindowPacket,
        current: LocalGaussianWindowPacket,
        previous_transform: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, bool, dict[str, Any]]:
        """Estimate an absolute incoming Sim(3), falling back to point-map alignment."""

        started = time.perf_counter()
        overlap = self._overlap_frame_ids(previous, current)
        diagnostics: dict[str, Any] = {
            "mode": "two_frame_global_map_full_sim3",
            "alignment_method": "global_render_to_incoming_pointmap_uniform_irls_sim3",
            "source_window_id": int(previous.window_id),
            "target_window_id": int(current.window_id),
            "overlap_frame_ids": list(overlap),
            "incoming_render_count": 0,
        }
        map_transform: torch.Tensor | None = None
        frames: list[OverlapFrameGeometry] = []
        map_error: str | None = None
        chain_scale: float | None = None
        chain_mode = bool(getattr(self, "pointmap_chain_scale", False))
        if chain_mode:
            # Scale first, from the point-map chain only; the map below
            # estimates SE(3) with this scale fixed.
            self._chain_scale_anchor_information.pop(int(current.window_id), None)
            pointmap_measurement, pointmap_diagnostics = (
                self._pointmap_overlap_alignment(previous, current)
            )
            chain_scale, chain_source = self._chain_absolute_scale(
                previous_transform, pointmap_measurement, pointmap_diagnostics
            )
            diagnostics.update(
                {
                    "scale_source": "pointmap_chain",
                    "chain_scale_source": chain_source,
                    "chain_absolute_scale": chain_scale,
                    "chain_log_scale": pointmap_diagnostics.get("chain_log_scale"),
                    "chain_log_scale_mad": pointmap_diagnostics.get("chain_log_scale_mad"),
                }
            )
        if len(overlap) != 2:
            map_error = "two_overlap_frames_required"
        else:
            try:
                frames = [
                    self._collect_global_map_overlap_frame_geometry(
                        previous, current, previous_transform, frame_id
                    )
                    for frame_id in overlap
                ]
                per_frame = [int(frame.current_points.shape[0]) for frame in frames]
                diagnostics.update(
                    {
                        "per_frame_valid_points": per_frame,
                        "valid_points": sum(per_frame),
                        "per_frame_valid_coverage": [
                            float(
                                (
                                    frame.previous_valid_image
                                    & frame.current_valid_image
                                )
                                .float()
                                .mean()
                                .detach()
                                .cpu()
                            )
                            for frame in frames
                        ],
                        "render_count": len(frames),
                        "render_seconds": sum(
                            float(frame.previous_render.render_seconds) for frame in frames
                            if frame.previous_render is not None
                        ),
                    }
                )
                if sum(per_frame) < self.rendered_alignment_min_points:
                    raise RuntimeError("insufficient_total_global_map_support")
                map_transform, robust_weights, residual = (
                    self._fit_global_map_irls_sim3(frames, fixed_scale=chain_scale)
                )
                if chain_mode and chain_scale is not None:
                    information, information_stats = (
                        self._chain_anchor_se3_information(
                            frames, map_transform, robust_weights
                        )
                    )
                    self._chain_scale_anchor_information[int(current.window_id)] = (
                        information
                    )
                    diagnostics["map_anchor_se3_information"] = information_stats
                if self.factor_whitener is not None:
                    map_variance, map_fit_stats = (
                        self.factor_whitener.fit_log_scale_variance(
                            torch.cat([frame.current_points for frame in frames], dim=0),
                            torch.cat([frame.previous_points for frame in frames], dim=0),
                            map_transform,
                            robust_weights,
                            systematic_log_scale=(
                                self.whitening_config.map_systematic_log_scale
                            ),
                        )
                    )
                    diagnostics["map_log_scale_variance"] = map_variance
                    diagnostics["map_fit_statistics"] = map_fit_stats
                per_frame_weight_sums: list[float] = []
                cursor = 0
                for frame in frames:
                    frame_count = int(frame.current_points.shape[0])
                    per_frame_weight_sums.append(
                        float(
                            robust_weights[cursor : cursor + frame_count]
                            .sum()
                            .detach()
                            .cpu()
                        )
                    )
                    cursor += frame_count
                scale = float(sim3_components(map_transform)[0].detach().cpu())
                root_scale = 1.0
                if self.graph.fixed_node_id is not None:
                    root_scale = float(
                        sim3_components(
                            self.graph.transform(self.graph.fixed_node_id)
                        )[0]
                        .detach()
                        .cpu()
                    )
                diagnostics.update(
                    {
                        "accepted": True,
                        "reason": "accepted_finite_with_sufficient_support",
                        "fallback_used": False,
                        "absolute_scale": scale,
                        "s_absolute": scale,
                        "map_anchor_scale": scale,
                        "root_relative_scale": scale / max(root_scale, 1.0e-12),
                        "irls_residual": float(
                            (
                                robust_weights * residual
                            ).sum().detach().cpu()
                            / robust_weights.sum().clamp_min(1.0e-8).detach().cpu()
                        ),
                        "median_residual": float(residual.median().detach().cpu()),
                        "per_frame_final_weight_sum": per_frame_weight_sums,
                        "quality_gating_enabled": False,
                    }
                )
            except (RuntimeError, ValueError) as exc:
                map_error = str(exc)

        if not chain_mode:
            pointmap_measurement, pointmap_diagnostics = (
                self._pointmap_overlap_alignment(previous, current)
            )
        diagnostics["pointmap_comparison"] = pointmap_diagnostics
        if pointmap_measurement is not None:
            packet_absolute = previous_transform @ pointmap_measurement.to(previous_transform)
            packet_scale = float(sim3_components(packet_absolute)[0].detach().cpu())
            diagnostics["pointmap_comparison_absolute_scale"] = packet_scale
            if map_transform is not None:
                map_scale = float(sim3_components(map_transform)[0].detach().cpu())
                diagnostics["map_packet_log_scale_difference"] = abs(
                    math.log(max(map_scale, 1.0e-12) / max(packet_scale, 1.0e-12))
                )
        scale_guard = self.global_map_max_pointmap_log_scale_difference
        diagnostics["map_pointmap_scale_guard_threshold"] = scale_guard
        diagnostics["map_pointmap_scale_guard_rejected"] = False
        if (
            scale_guard is not None
            and map_transform is not None
            and "map_packet_log_scale_difference" in diagnostics
            and float(diagnostics["map_packet_log_scale_difference"]) > scale_guard
        ):
            # The rendered global map and the incoming point map disagree on
            # scale (e.g. near-camera floaters / partially built rooms bias the
            # rendered depth).  Do not let the map pin this window's scale.
            diagnostics["map_pointmap_scale_guard_rejected"] = True
            map_error = "global_map_pointmap_scale_disagreement"
            map_transform = None
        if (
            map_transform is not None
            and self.factor_whitener is not None
            and self.whitening_config.map_scale_fusion
        ):
            map_transform = self._fuse_map_and_pointmap_scale(
                map_transform,
                previous_transform,
                pointmap_measurement,
                pointmap_diagnostics,
                diagnostics,
            )
        if map_transform is not None:
            relative_reference = sim3_inverse(previous_transform) @ map_transform.to(previous_transform)
            diagnostics["alignment_seconds"] = float(time.perf_counter() - started)
            return map_transform, relative_reference.detach(), True, diagnostics
        diagnostics.update(
            {
                "map_anchor_accepted": False,
                "map_anchor_failure_reason": map_error or "unknown",
                "fallback_used": True,
            }
        )
        if pointmap_measurement is None:
            diagnostics.update(
                {
                    "accepted": False,
                    "reason": "global_map_and_pointmap_alignment_failed",
                    "alignment_seconds": float(time.perf_counter() - started),
                }
            )
            return None, None, False, diagnostics
        fallback_transform = previous_transform @ pointmap_measurement.to(previous_transform)
        fallback_scale = float(sim3_components(fallback_transform)[0].detach().cpu())
        diagnostics.update(
            {
                "accepted": True,
                "reason": "fallback_pointmap_full_sim3",
                "absolute_scale": fallback_scale,
                "s_absolute": fallback_scale,
                "alignment_seconds": float(time.perf_counter() - started),
            }
        )
        return fallback_transform.detach(), pointmap_measurement.detach(), False, diagnostics

    def _fit_two_frame_full_sim3(
        self,
        frames: list[OverlapFrameGeometry],
    ) -> tuple[torch.Tensor | None, list[torch.Tensor], dict[str, Any]]:
        train_masks = [~frame.holdout_mask for frame in frames]
        current_train = torch.cat(
            [
                frame.current_points[mask]
                for frame, mask in zip(frames, train_masks)
            ],
            dim=0,
        )
        previous_train = torch.cat(
            [
                frame.previous_points[mask]
                for frame, mask in zip(frames, train_masks)
            ],
            dim=0,
        )
        base_weights = self._balanced_frame_weights(frames, train_masks)
        raw_current_singular = self._weighted_point_singular_values(
            current_train, base_weights
        )
        raw_previous_singular = self._weighted_point_singular_values(
            previous_train, base_weights
        )
        raw_current_ratio = float(
            (
                raw_current_singular[-1]
                / raw_current_singular[0].clamp_min(1.0e-8)
            )
            .detach()
            .cpu()
        )
        raw_previous_ratio = float(
            (
                raw_previous_singular[-1]
                / raw_previous_singular[0].clamp_min(1.0e-8)
            )
            .detach()
            .cpu()
        )
        diagnostics: dict[str, Any] = {
            "full_sim3_raw_current_singular_values": [
                float(value) for value in raw_current_singular.detach().cpu()
            ],
            "full_sim3_raw_previous_singular_values": [
                float(value) for value in raw_previous_singular.detach().cpu()
            ],
            "full_sim3_raw_current_covariance_ratio": raw_current_ratio,
            "full_sim3_raw_previous_covariance_ratio": raw_previous_ratio,
        }
        try:
            transform = weighted_umeyama(
                current_train,
                previous_train,
                base_weights,
                allow_scale=True,
            )
            for _ in range(self.rendered_alignment_irls_iterations):
                residual = torch.linalg.norm(
                    apply_sim3(transform, current_train) - previous_train,
                    dim=-1,
                )
                median = residual.median()
                gate = max(
                    self.max_overlap_residual,
                    float((2.5 * median).detach().cpu()),
                )
                inliers = residual <= gate
                if int(inliers.sum().item()) < self.overlap_aligner.min_points:
                    break
                centered = residual[inliers] - residual[inliers].median()
                mad = centered.abs().median()
                delta = (
                    max(float(self.overlap_aligner.huber_delta), 1.0e-8)
                    if self.overlap_aligner.huber_delta is not None
                    else max(float((1.4826 * mad).detach().cpu()), 1.0e-6)
                )
                huber = torch.minimum(
                    torch.ones_like(residual),
                    residual.new_tensor(delta)
                    / residual.clamp_min(1.0e-8),
                )
                robust_parts: list[torch.Tensor] = []
                offset = 0
                for mask in train_masks:
                    count = int(mask.sum().item())
                    robust_parts.append(
                        (
                            huber[offset : offset + count]
                            * inliers[offset : offset + count].to(huber)
                        )
                    )
                    offset += count
                robust_weights = self._balanced_frame_weights(
                    frames,
                    train_masks,
                    point_weights=[
                        torch.zeros(
                            int(frame.current_points.shape[0]),
                            device=frame.current_points.device,
                            dtype=frame.current_points.dtype,
                        ).masked_scatter(mask, values)
                        for frame, mask, values in zip(
                            frames,
                            train_masks,
                            robust_parts,
                        )
                    ],
                )
                if int((robust_weights > 0.0).sum().item()) < 3:
                    break
                transform = weighted_umeyama(
                    current_train,
                    previous_train,
                    robust_weights,
                    allow_scale=True,
                )
        except (RuntimeError, ValueError) as exc:
            diagnostics.update(
                {
                    "full_sim3_accepted": False,
                    "full_sim3_reason": "umeyama_failed",
                    "full_sim3_error": repr(exc),
                }
            )
            return None, [
                torch.zeros(
                    int(frame.current_points.shape[0]),
                    device=frame.current_points.device,
                    dtype=torch.bool,
                )
                for frame in frames
            ], diagnostics

        scale, rotation, translation = sim3_components(transform)
        all_inlier_masks = []
        per_frame_ratios = []
        per_frame_residuals = []
        train_residual_parts: list[torch.Tensor] = []
        holdout_residual_parts: list[torch.Tensor] = []
        for frame in frames:
            residual = torch.linalg.norm(
                apply_sim3(transform, frame.current_points)
                - frame.previous_points,
                dim=-1,
            )
            mask = residual <= self.max_overlap_residual
            all_inlier_masks.append(mask)
            per_frame_ratios.append(float(mask.float().mean().detach().cpu()))
            per_frame_residuals.append(float(residual.median().detach().cpu()))
            train_residual_parts.append(residual[~frame.holdout_mask])
            holdout_residual_parts.append(residual[frame.holdout_mask])
        covariance_masks = [
            (~frame.holdout_mask) & inliers
            for frame, inliers in zip(frames, all_inlier_masks)
        ]
        try:
            covariance_weights = self._balanced_frame_weights(
                frames,
                covariance_masks,
            )
            current_covariance_points = torch.cat(
                [
                    frame.current_points[mask]
                    for frame, mask in zip(frames, covariance_masks)
                ],
                dim=0,
            )
            previous_covariance_points = torch.cat(
                [
                    frame.previous_points[mask]
                    for frame, mask in zip(frames, covariance_masks)
                ],
                dim=0,
            )
            current_singular = self._weighted_point_singular_values(
                current_covariance_points,
                covariance_weights,
            )
            previous_singular = self._weighted_point_singular_values(
                previous_covariance_points,
                covariance_weights,
            )
            current_ratio = float(
                (
                    current_singular[-1]
                    / current_singular[0].clamp_min(1.0e-8)
                )
                .detach()
                .cpu()
            )
            previous_ratio = float(
                (
                    previous_singular[-1]
                    / previous_singular[0].clamp_min(1.0e-8)
                )
                .detach()
                .cpu()
            )
        except ValueError:
            current_singular = current_train.new_zeros(3)
            previous_singular = previous_train.new_zeros(3)
            current_ratio = 0.0
            previous_ratio = 0.0
        diagnostics.update(
            {
                "full_sim3_current_singular_values": [
                    float(value) for value in current_singular.detach().cpu()
                ],
                "full_sim3_previous_singular_values": [
                    float(value) for value in previous_singular.detach().cpu()
                ],
                "full_sim3_current_covariance_ratio": current_ratio,
                "full_sim3_previous_covariance_ratio": previous_ratio,
            }
        )
        train_ratio = sum(
            float(
                (part <= self.max_overlap_residual)
                .float()
                .mean()
                .detach()
                .cpu()
            )
            for part in train_residual_parts
        ) / float(len(train_residual_parts))
        train_mean = sum(
            float(
                (
                    part[part <= self.max_overlap_residual].mean()
                    if bool((part <= self.max_overlap_residual).any())
                    else part.mean()
                )
                .detach()
                .cpu()
            )
            for part in train_residual_parts
        ) / float(len(train_residual_parts))
        holdout_ratio = sum(
            float(
                (part <= self.max_overlap_residual)
                .float()
                .mean()
                .detach()
                .cpu()
            )
            for part in holdout_residual_parts
        ) / float(len(holdout_residual_parts))
        holdout_median = sum(
            float(part.median().detach().cpu())
            for part in holdout_residual_parts
        ) / float(len(holdout_residual_parts))
        scale_value = float(scale.detach().cpu())
        pose_prior, pose_pair = self._pose_prior_from_overlap(
            frames, scale_value
        )
        _, prior_rotation, prior_translation = sim3_components(
            pose_prior.to(transform)
        )
        rotation_correction = self._rotation_error_deg(
            prior_rotation, rotation
        )
        translation_correction = float(
            torch.linalg.norm(translation - prior_translation).detach().cpu()
        )
        shared_rotation_errors, shared_center_errors = self._shared_pose_errors(
            transform, frames
        )
        scale_ok = (
            math.isfinite(scale_value)
            and 1.0 / self.rendered_alignment_max_scale_change
            <= scale_value
            <= self.rendered_alignment_max_scale_change
        )
        covariance_ok = (
            current_ratio >= self.rendered_alignment_covariance_min_ratio
            and previous_ratio >= self.rendered_alignment_covariance_min_ratio
        )
        accepted = (
            scale_ok
            and covariance_ok
            and train_ratio >= self.rendered_alignment_min_inlier_ratio
            and train_mean <= self.max_overlap_residual
            and holdout_ratio >= self.rendered_alignment_min_inlier_ratio
            and holdout_median <= self.max_overlap_residual
            and rotation_correction
            <= self.rendered_alignment_max_rotation_correction_deg
            and translation_correction
            <= self.rendered_alignment_max_translation_correction
            and max(shared_rotation_errors, default=0.0)
            <= self.rendered_alignment_max_shared_rotation_error_deg
            and max(shared_center_errors, default=0.0)
            <= self.rendered_alignment_max_shared_center_error
        )
        if not covariance_ok:
            reason = "covariance_degenerate"
        elif not scale_ok:
            reason = "scale_gate_rejected"
        elif train_ratio < self.rendered_alignment_min_inlier_ratio:
            reason = "training_inlier_gate_rejected"
        elif train_mean > self.max_overlap_residual:
            reason = "training_residual_gate_rejected"
        elif (
            holdout_ratio < self.rendered_alignment_min_inlier_ratio
            or holdout_median > self.max_overlap_residual
        ):
            reason = "holdout_gate_rejected"
        elif (
            rotation_correction
            > self.rendered_alignment_max_rotation_correction_deg
            or translation_correction
            > self.rendered_alignment_max_translation_correction
        ):
            reason = "pose_prior_correction_gate_rejected"
        elif (
            max(shared_rotation_errors, default=0.0)
            > self.rendered_alignment_max_shared_rotation_error_deg
            or max(shared_center_errors, default=0.0)
            > self.rendered_alignment_max_shared_center_error
        ):
            reason = "shared_pose_gate_rejected"
        else:
            reason = "accepted"
        diagnostics.update(
            {
                "full_sim3_scale": scale_value,
                "full_sim3_rotation_deg": float(
                    torch.rad2deg(
                        torch.linalg.norm(sim3_log(transform)[3:6])
                    )
                    .detach()
                    .cpu()
                ),
                "full_sim3_translation_norm": float(
                    torch.linalg.norm(translation).detach().cpu()
                ),
                "full_sim3_train_inlier_ratio": train_ratio,
                "full_sim3_train_mean_residual": train_mean,
                "full_sim3_holdout_inlier_ratio": holdout_ratio,
                "full_sim3_holdout_median_residual": holdout_median,
                "full_sim3_rotation_correction_deg": rotation_correction,
                "full_sim3_translation_correction": translation_correction,
                "full_sim3_shared_rotation_errors_deg": shared_rotation_errors,
                "full_sim3_shared_center_errors": shared_center_errors,
                "full_sim3_per_frame_inlier_ratio": per_frame_ratios,
                "full_sim3_per_frame_median_residual": per_frame_residuals,
                "full_sim3_accepted": bool(accepted),
                "full_sim3_reason": reason,
                **pose_pair,
            }
        )
        return (
            transform.detach() if accepted else None,
            all_inlier_masks,
            diagnostics,
        )

    def _fit_two_frame_scale_pose_fallback(
        self,
        frames: list[OverlapFrameGeometry],
    ) -> tuple[torch.Tensor | None, list[torch.Tensor], dict[str, Any]]:
        train_masks = [~frame.holdout_mask for frame in frames]
        log_ratios = torch.cat(
            [
                frame.previous_depth[mask].clamp_min(1.0e-8).log()
                - frame.current_depth[mask].clamp_min(1.0e-8).log()
                for frame, mask in zip(frames, train_masks)
            ],
            dim=0,
        )
        base_weights = self._balanced_frame_weights(frames, train_masks)
        estimate = (base_weights * log_ratios).sum() / base_weights.sum().clamp_min(
            1.0e-8
        )
        for _ in range(self.rendered_alignment_irls_iterations):
            residual = log_ratios - estimate
            centered = residual - residual.median()
            mad = centered.abs().median()
            delta = (1.345 * 1.4826 * mad).clamp_min(1.0e-4)
            huber = torch.minimum(
                torch.ones_like(residual),
                delta / residual.abs().clamp_min(1.0e-8),
            )
            robust_parts: list[torch.Tensor] = []
            offset = 0
            for mask in train_masks:
                count = int(mask.sum().item())
                robust_parts.append(huber[offset : offset + count])
                offset += count
            weights = self._balanced_frame_weights(
                frames,
                train_masks,
                point_weights=[
                    torch.zeros(
                        int(frame.current_points.shape[0]),
                        device=frame.current_points.device,
                        dtype=frame.current_points.dtype,
                    ).masked_scatter(mask, values)
                    for frame, mask, values in zip(
                        frames,
                        train_masks,
                        robust_parts,
                    )
                ],
            )
            estimate = (weights * log_ratios).sum() / weights.sum().clamp_min(
                1.0e-8
            )
        scale = float(estimate.exp().detach().cpu())
        transform, pose_pair = self._pose_prior_from_overlap(frames, scale)
        all_inlier_masks: list[torch.Tensor] = []
        relative_error_parts: list[torch.Tensor] = []
        holdout_error_parts: list[torch.Tensor] = []
        per_frame_ratios = []
        for frame in frames:
            relative_error = (
                (scale * frame.current_depth - frame.previous_depth).abs()
                / frame.previous_depth.abs().clamp_min(1.0e-6)
            )
            inliers = (
                relative_error
                <= self.rendered_alignment_max_median_relative_error
            )
            all_inlier_masks.append(inliers)
            relative_error_parts.append(relative_error[~frame.holdout_mask])
            holdout_error_parts.append(relative_error[frame.holdout_mask])
            per_frame_ratios.append(
                float(inliers.float().mean().detach().cpu())
            )
        shared_rotation_errors, shared_center_errors = self._shared_pose_errors(
            transform, frames
        )
        scale_ok = (
            math.isfinite(scale)
            and 1.0 / self.rendered_alignment_max_scale_change
            <= scale
            <= self.rendered_alignment_max_scale_change
        )
        train_ratio = sum(
            float(
                (
                    error
                    <= self.rendered_alignment_max_median_relative_error
                )
                .float()
                .mean()
                .detach()
                .cpu()
            )
            for error in relative_error_parts
        ) / float(len(relative_error_parts))
        holdout_ratio = sum(
            float(
                (
                    error
                    <= self.rendered_alignment_max_median_relative_error
                )
                .float()
                .mean()
                .detach()
                .cpu()
            )
            for error in holdout_error_parts
        ) / float(len(holdout_error_parts))
        train_median = sum(
            float(error.median().detach().cpu())
            for error in relative_error_parts
        ) / float(len(relative_error_parts))
        holdout_median = sum(
            float(error.median().detach().cpu())
            for error in holdout_error_parts
        ) / float(len(holdout_error_parts))
        accepted = (
            scale_ok
            and train_ratio >= self.rendered_alignment_min_inlier_ratio
            and holdout_ratio >= self.rendered_alignment_min_inlier_ratio
            and train_median
            <= self.rendered_alignment_max_median_relative_error
            and holdout_median
            <= self.rendered_alignment_max_median_relative_error
            and max(shared_rotation_errors, default=0.0)
            <= self.rendered_alignment_max_shared_rotation_error_deg
            and max(shared_center_errors, default=0.0)
            <= self.rendered_alignment_max_shared_center_error
        )
        if not scale_ok:
            reason = "scale_gate_rejected"
        elif train_ratio < self.rendered_alignment_min_inlier_ratio:
            reason = "training_inlier_gate_rejected"
        elif (
            train_median
            > self.rendered_alignment_max_median_relative_error
        ):
            reason = "training_residual_gate_rejected"
        elif (
            holdout_ratio < self.rendered_alignment_min_inlier_ratio
            or holdout_median
            > self.rendered_alignment_max_median_relative_error
        ):
            reason = "holdout_gate_rejected"
        elif (
            max(shared_rotation_errors, default=0.0)
            > self.rendered_alignment_max_shared_rotation_error_deg
            or max(shared_center_errors, default=0.0)
            > self.rendered_alignment_max_shared_center_error
        ):
            reason = "shared_pose_gate_rejected"
        else:
            reason = "accepted"
        diagnostics = {
            "fallback_scale": scale,
            "fallback_train_inlier_ratio": train_ratio,
            "fallback_holdout_inlier_ratio": holdout_ratio,
            "fallback_train_median_relative_error": train_median,
            "fallback_holdout_median_relative_error": holdout_median,
            "fallback_per_frame_inlier_ratio": per_frame_ratios,
            "fallback_shared_rotation_errors_deg": shared_rotation_errors,
            "fallback_shared_center_errors": shared_center_errors,
            "fallback_accepted": bool(accepted),
            "fallback_reason": reason,
            **pose_pair,
        }
        return (
            transform.detach() if accepted else None,
            all_inlier_masks,
            diagnostics,
        )

    def _set_two_frame_rendered_diagnostic(
        self,
        frames: list[OverlapFrameGeometry],
        transform: torch.Tensor,
        inlier_masks: list[torch.Tensor],
    ) -> None:
        rendered = [
            (frame, inliers)
            for frame, inliers in zip(frames, inlier_masks)
            if frame.previous_render is not None
            and frame.current_render is not None
        ]
        if not rendered:
            self._last_rendered_overlap_diagnostic = None
            return
        scale, _, _ = sim3_components(transform)
        panels: dict[str, list[torch.Tensor]] = {
            "local_depth": [],
            "aligned_local_depth": [],
            "global_depth": [],
            "relative_error": [],
            "local_alpha": [],
            "global_alpha": [],
            "sky_mask": [],
            "valid_mask": [],
            "inlier_mask": [],
        }
        frame_ids = []
        for frame, inliers in rendered:
            assert frame.previous_render is not None
            assert frame.current_render is not None
            current_depth = frame.current_render.depth
            previous_depth = frame.previous_render.depth.to(current_depth)
            aligned = current_depth * scale.to(current_depth)
            relative_error = (
                (aligned - previous_depth).abs()
                / previous_depth.abs().clamp_min(1.0e-6)
            )
            inlier_map = torch.zeros_like(current_depth, dtype=torch.bool)
            if bool(inliers.any()):
                uv = frame.uv[inliers]
                columns = torch.floor(uv[:, 0]).long().clamp(
                    0, int(inlier_map.shape[-1]) - 1
                )
                rows = torch.floor(uv[:, 1]).long().clamp(
                    0, int(inlier_map.shape[-2]) - 1
                )
                inlier_map[0, rows, columns] = True
            panels["local_depth"].append(current_depth.detach().cpu().float())
            panels["aligned_local_depth"].append(aligned.detach().cpu().float())
            panels["global_depth"].append(previous_depth.detach().cpu().float())
            panels["relative_error"].append(
                relative_error.detach().cpu().float()
            )
            panels["local_alpha"].append(
                frame.current_render.alpha.detach().cpu().float()
            )
            panels["global_alpha"].append(
                frame.previous_render.alpha.detach().cpu().float()
            )
            previous_packet_valid = frame.previous_valid_image
            current_packet_valid = frame.current_valid_image
            assert previous_packet_valid is not None
            assert current_packet_valid is not None
            panels["valid_mask"].append(
                (previous_packet_valid & current_packet_valid)
                .detach()
                .cpu()
                .bool()
            )
            sky_union = frame.sky_union_image
            assert sky_union is not None
            panels["sky_mask"].append(
                sky_union.detach().cpu().bool()
            )
            panels["inlier_mask"].append(inlier_map.detach().cpu().bool())
            frame_ids.append(frame.frame_id)
        self._last_rendered_overlap_diagnostic = {
            name: torch.stack(values, dim=0)
            for name, values in panels.items()
        }
        self._last_rendered_overlap_diagnostic["frame_ids"] = torch.tensor(
            frame_ids, dtype=torch.long
        )

    def _two_frame_overlap_constraints(
        self,
        previous: LocalGaussianWindowPacket,
        current: LocalGaussianWindowPacket,
        *,
        previous_anchor_node: int,
        current_anchor_node: int,
        use_rendered_anchors: bool,
    ) -> tuple[
        Sim3GraphEdge | None,
        tuple[DenseSphericalFactorBlock, ...],
        tuple[CoincidentPanoramaFactor, ...],
        dict[str, Any],
    ]:
        solve_start = time.perf_counter()
        overlap = self._overlap_frame_ids(previous, current)
        if len(overlap) != 2:
            return None, (), (), {
                "mode": self.rendered_overlap_alignment_mode,
                "accepted": False,
                "reason": "two_overlap_frames_required",
                "overlap_frame_ids": list(overlap),
            }
        frames: list[OverlapFrameGeometry] = []
        try:
            for frame_id in overlap:
                frames.append(
                    self._collect_overlap_frame_geometry(
                        previous,
                        current,
                        frame_id,
                        use_rendered_anchors=use_rendered_anchors,
                    )
                )
        except RuntimeError as exc:
            if frames and use_rendered_anchors:
                reference = frames[0].current_points
                self._set_two_frame_rendered_diagnostic(
                    frames,
                    sim3_identity(
                        device=reference.device,
                        dtype=reference.dtype,
                    ),
                    [
                        torch.zeros(
                            int(frame.current_points.shape[0]),
                            device=frame.current_points.device,
                            dtype=torch.bool,
                        )
                        for frame in frames
                    ],
                )
            return None, (), (), {
                "mode": self.rendered_overlap_alignment_mode,
                "accepted": False,
                "reason": "insufficient_two_frame_support",
                "overlap_frame_ids": list(overlap),
                "error": str(exc),
                "alignment_seconds": float(time.perf_counter() - solve_start),
            }

        if self.two_frame_scale_pose_enabled:
            measurement, inlier_masks, fallback_diagnostics = (
                self._fit_two_frame_scale_pose_fallback(frames)
            )
            full_diagnostics: dict[str, Any] = {
                "full_sim3_accepted": False,
                "full_sim3_reason": "disabled_by_mode",
            }
            method = "scale_pose_only"
        else:
            measurement, inlier_masks, full_diagnostics = (
                self._fit_two_frame_full_sim3(frames)
            )
            fallback_diagnostics = {}
            method = "full_sim3"
            if (
                measurement is None
                and self.rendered_alignment_failure_policy
                == "scale_pose_then_error"
            ):
                measurement, inlier_masks, fallback_diagnostics = (
                    self._fit_two_frame_scale_pose_fallback(frames)
                )
                method = "scale_pose_fallback"
        diagnostics: dict[str, Any] = {
            "mode": self.rendered_overlap_alignment_mode,
            "source_window_id": int(previous.window_id),
            "target_window_id": int(current.window_id),
            "overlap_frame_ids": list(overlap),
            "valid_points": sum(
                int(frame.current_points.shape[0]) for frame in frames
            ),
            "per_frame_valid_points": [
                int(frame.current_points.shape[0]) for frame in frames
            ],
            "alignment_method": method,
            "accepted": measurement is not None,
            "reason": (
                "accepted"
                if measurement is not None
                else fallback_diagnostics.get(
                    "fallback_reason",
                    full_diagnostics.get("full_sim3_reason", "alignment_failed"),
                )
            ),
            "render_seconds": sum(
                (
                    0.0
                    if frame.previous_render is None
                    else frame.previous_render.render_seconds
                )
                + (
                    0.0
                    if frame.current_render is None
                    else frame.current_render.render_seconds
                )
                for frame in frames
            ),
            "alignment_seconds": float(time.perf_counter() - solve_start),
            **full_diagnostics,
            **fallback_diagnostics,
        }
        per_frame_inlier_ratio = [
            float(mask.float().mean().detach().cpu())
            for mask in inlier_masks
        ]
        diagnostics["per_frame_inlier_ratio"] = per_frame_inlier_ratio
        diagnostics["inlier_ratio"] = sum(per_frame_inlier_ratio) / float(
            len(per_frame_inlier_ratio)
        )
        if measurement is None:
            if use_rendered_anchors:
                candidate_scale = float(
                    fallback_diagnostics.get(
                        "fallback_scale",
                        full_diagnostics.get("full_sim3_scale", 1.0),
                    )
                )
                reference = frames[0].current_points
                diagnostic_transform = sim3_from_components(
                    candidate_scale,
                    torch.eye(
                        3,
                        device=reference.device,
                        dtype=reference.dtype,
                    ),
                    torch.zeros(
                        3,
                        device=reference.device,
                        dtype=reference.dtype,
                    ),
                )
                self._set_two_frame_rendered_diagnostic(
                    frames,
                    diagnostic_transform,
                    inlier_masks,
                )
            return None, (), (), diagnostics
        scale, rotation, translation = sim3_components(measurement)
        diagnostics.update(
            {
                "measurement_scale": float(scale.detach().cpu()),
                "measurement_rotation_deg": float(
                    torch.rad2deg(
                        torch.linalg.norm(sim3_log(measurement)[3:6])
                    )
                    .detach()
                    .cpu()
                ),
                "measurement_translation_norm": float(
                    torch.linalg.norm(translation).detach().cpu()
                ),
                "chunk_scale_normalization": 1.0,
                "canonical_rotation_mismatch_deg": 0.0,
                "canonical_translation_mismatch": 0.0,
            }
        )
        self._set_two_frame_rendered_diagnostic(
            frames, measurement, inlier_masks
        )
        total_inliers = sum(int(mask.sum().item()) for mask in inlier_masks)
        confidence = min(
            8.0,
            max(1.0, math.sqrt(float(max(1, total_inliers)) / 64.0)),
        )
        information = measurement.new_tensor(
            [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.75]
        ) * confidence
        sim3_edge = Sim3GraphEdge(
            source=int(previous_anchor_node),
            target=int(current_anchor_node),
            measurement_target_to_source=measurement.detach(),
            information_diag=information.detach(),
            edge_type="overlap_two_frame_sim3",
            metadata=dict(diagnostics),
        )
        dense_factors: list[DenseSphericalFactorBlock] = []
        pose_factors: list[CoincidentPanoramaFactor] = []
        for frame, inliers in zip(frames, inlier_masks):
            keep = inliers
            if int(keep.sum().item()) < self.min_dense_factors:
                continue
            frame_diagnostics = {
                "source_window_id": int(previous.window_id),
                "target_window_id": int(current.window_id),
                "source_frame_id": int(frame.frame_id),
                "target_frame_id": int(frame.frame_id),
                "overlap_frame_id": int(frame.frame_id),
                "num_matches": int(keep.sum().item()),
                "alignment_method": method,
                "weight_mode": "equal_solid_angle_per_frame",
            }
            dense_factors.append(
                DenseSphericalFactorBlock(
                    source=int(previous_anchor_node),
                    target=int(current_anchor_node),
                    source_local_pose=frame.previous_pose.detach(),
                    target_local_pose=frame.current_pose.detach(),
                    source_bearing=frame.bearing[keep].detach(),
                    target_bearing=frame.bearing[keep].detach(),
                    source_depth=frame.previous_depth[keep].detach(),
                    target_depth=frame.current_depth[keep].detach(),
                    factor_weight=torch.ones(
                        int(keep.sum().item()),
                        device=frame.bearing.device,
                        dtype=frame.bearing.dtype,
                    ),
                    depth_factor_weight=self.depth_factor_weight,
                    s2_huber_delta_deg=self.s2_huber_delta_deg,
                    use_depth=True,
                    edge_type="overlap_dense_spherical",
                    **self._dense_factor_information_options(),
                    metadata=frame_diagnostics,
                )
            )
            pose_factors.append(
                CoincidentPanoramaFactor(
                    source=int(previous_anchor_node),
                    target=int(current_anchor_node),
                    source_local_pose=frame.previous_pose.detach(),
                    target_local_pose=frame.current_pose.detach(),
                    measured_source_to_target_rotation=torch.eye(
                        3,
                        device=frame.bearing.device,
                        dtype=frame.bearing.dtype,
                    ),
                    center_weight=confidence,
                    rotation_weight=confidence,
                    edge_type="overlap_shared_pose_consistency",
                    metadata=frame_diagnostics,
                )
            )
        if len(dense_factors) != 2 or len(pose_factors) != 2:
            diagnostics.update(
                {
                    "accepted": False,
                    "reason": "insufficient_inlier_factors_after_alignment",
                }
            )
            return None, (), (), diagnostics
        return (
            sim3_edge,
            tuple(dense_factors),
            tuple(pose_factors),
            diagnostics,
        )

    def consume_rendered_overlap_diagnostic(
        self,
    ) -> dict[str, torch.Tensor] | None:
        diagnostic = self._last_rendered_overlap_diagnostic
        self._last_rendered_overlap_diagnostic = None
        return diagnostic

    def consume_overlap_alignment_failure(
        self,
    ) -> dict[str, Any] | None:
        diagnostic = self._last_overlap_alignment_failure
        self._last_overlap_alignment_failure = None
        return diagnostic

    @staticmethod
    def _rebuild_packet_anchor_geometry(packet: LocalGaussianWindowPacket) -> bool:
        """Re-voxelize anchors after a non-uniform per-frame depth replacement."""

        if packet.anchor_observation is None:
            return False
        if bool(packet.metadata.get("voxel_anchor_refiner_enabled", False)):
            raise RuntimeError(
                "Refined anchor packets must never be re-voxelized in the backend"
            )
        config = packet.anchor_observation.config
        observation = packet.observation
        images = observation.refined_depth.new_zeros(
            observation.batch_size,
            observation.num_source_views,
            3,
            *observation.image_size,
        )
        packet.anchor_observation = voxelize_per_pixel_gaussians(
            observation,
            packet.adapter_features.to(observation.refined_depth),
            images,
            config,
            valid_mask=packet.finite_gaussian_mask.to(observation.refined_depth.device),
        ).detach_for_backend()
        packet.metadata["anchor_geometry_rebuilt_after_depth_sync"] = True
        return True

    @classmethod
    def _replace_packet_depth(
        cls,
        packet: LocalGaussianWindowPacket,
        depth: torch.Tensor,
        *,
        rebuild_anchors: bool = True,
    ) -> None:
        target = depth.detach().to(packet.observation.refined_depth)
        if tuple(target.shape) != tuple(packet.observation.refined_depth.shape):
            raise ValueError("Replacement packet depth must match refined_depth shape")
        packet.observation = packet.observation.with_geometry(refined_depth=target.clone())
        if rebuild_anchors:
            cls._rebuild_packet_anchor_geometry(packet)

    @classmethod
    def _restore_packet_pre_shift_depth(
        cls,
        packet: LocalGaussianWindowPacket,
    ) -> bool:
        if packet.pre_depth_shift_depth is None:
            return False
        cls._replace_packet_depth(packet, packet.pre_depth_shift_depth)
        packet.pre_depth_shift_depth = None
        packet.metadata["depth_shift_rollback"] = True
        return True

    @classmethod
    def _synchronize_shared_canonical_depth(
        cls,
        source: LocalGaussianWindowPacket,
        target: LocalGaussianWindowPacket,
        frame_id: int,
    ) -> None:
        source_index = source.frame_index(frame_id)
        target_index = target.frame_index(frame_id)
        source_depth = source.observation.refined_depth[0, source_index]
        target_depth = target.observation.refined_depth
        if tuple(source_depth.shape) != tuple(target_depth[0, target_index].shape):
            raise ValueError("Canonical shared-frame depth requires matching ERP resolution")
        synchronized = target_depth.detach().clone()
        synchronized[0, target_index] = source_depth.to(synchronized)
        cls._replace_packet_depth(target, synchronized)
        target.metadata["canonical_shared_depth_frame_id"] = int(frame_id)
        target.metadata["canonical_shared_depth_owner_window"] = int(source.window_id)

    def _shared_frame_alignment(
        self,
        source: LocalGaussianWindowPacket,
        target: LocalGaussianWindowPacket,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        overlap = sorted(set(source.frame_ids) & set(target.frame_ids))
        if self.enforce_exact_overlap and len(overlap) != self.expected_overlap_frames:
            return None, {
                "reason": "unexpected_overlap_count",
                "overlap_frame_ids": overlap,
                "expected_overlap_frames": self.expected_overlap_frames,
            }
        if len(overlap) != 1:
            return None, {"reason": "single_overlap_required", "overlap_frame_ids": overlap}
        frame_id = int(overlap[0])
        source_index = source.frame_index(frame_id)
        target_index = target.frame_index(frame_id)
        source_depth = source.observation.refined_depth[0, source_index].detach()
        target_depth = target.observation.refined_depth[0, target_index].detach().to(source_depth)
        edge_seed = (
            self.fibonacci_seed
            + 1_000_003 * int(source.window_id)
            + 10_007 * int(target.window_id)
            + 101 * frame_id
        ) & 0x7FFFFFFF
        samples = sample_joint_valid_fibonacci_uv(
            source_depth,
            target_depth,
            count=self.max_overlap_points,
            oversample_factor=self.fibonacci_oversample_factor,
            min_depth=self.fibonacci_min_depth,
            max_depth=self.fibonacci_max_depth,
            source_valid=source.finite_gaussian_mask[0, source_index].detach(),
            target_valid=target.finite_gaussian_mask[0, target_index].detach().to(source_depth.device),
            source_sky_probability=source.sky_prob[0, source_index].detach(),
            target_sky_probability=target.sky_prob[0, target_index].detach().to(source_depth.device),
            sky_threshold=self.sky_threshold,
            seed=edge_seed,
        )
        if int(samples.uv.shape[0]) < self.overlap_aligner.min_points:
            return None, {
                "reason": "insufficient_joint_fibonacci_support",
                "overlap_frame_ids": overlap,
                "overlap_points": int(samples.uv.shape[0]),
                "fibonacci_seed": edge_seed,
            }

        source_pose = source.local_poses_c2w[source_index].to(samples.bearing)
        target_pose = target.local_poses_c2w[target_index].to(samples.bearing)
        source_camera = samples.bearing * samples.source_depth[:, None]
        target_camera = samples.bearing * samples.target_depth[:, None]
        source_points = source_camera @ source_pose[:3, :3].transpose(0, 1) + source_pose[:3, 3]
        target_points = target_camera @ target_pose[:3, :3].transpose(0, 1) + target_pose[:3, 3]
        # Fibonacci samples are equal-solid-angle. All accepted points enter
        # Umeyama with equal measurement weight; only robust residual gating
        # inside SubmapAligner may change their influence.
        alignment = self.overlap_aligner.align(
            target_points,
            source_points,
            torch.ones(int(target_points.shape[0]), device=target_points.device, dtype=target_points.dtype),
        )
        diagnostics = {
            "overlap_frame_ids": overlap,
            "source_frame_id": frame_id,
            "target_frame_id": frame_id,
            "overlap_points": int(target_points.shape[0]),
            "overlap_residual": float(alignment.residual),
            "overlap_inlier_ratio": float(alignment.inlier_ratio),
            "fibonacci_seed": int(samples.seed),
            "fibonacci_longitude_phase": float(samples.longitude_phase),
            "descriptor_gate": False,
            "weight_mode": "fibonacci_equal_joint_geometry_mask",
        }
        if not alignment.accepted:
            diagnostics["reason"] = "overlap_alignment_rejected"
            return None, diagnostics
        return alignment.as_matrix().detach(), diagnostics

    def _fallback_boundary_matches(
        self,
        packet: LocalGaussianWindowPacket,
    ) -> BoundaryMatchBlock | None:
        if not self.allow_boundary_matching_fallback:
            return None
        from models.spherical_selfi_stage3_ba import build_stage3_match_cache

        generator = torch.Generator(device=packet.adapter_features.device)
        generator.manual_seed((self.fibonacci_seed + int(packet.window_id)) & 0x7FFFFFFF)
        cache = build_stage3_match_cache(
            packet.adapter_features,
            packet.observation.refined_depth,
            num_queries=min(self.max_overlap_points, int(packet.observation.image_size[0] * packet.observation.image_size[1])),
            min_depth=self.fibonacci_min_depth,
            max_depth=self.fibonacci_max_depth,
            fibonacci_oversample_factor=self.fibonacci_oversample_factor,
            use_spherical_area_correction=True,
            forward_backward=bool(
                self.config.get("global_graph", {}).get("forward_backward", True)
            ),
            fb_tolerance_deg=float(self.config.get("global_graph", {}).get("fb_tolerance_deg", 1.0)),
            min_factor_weight=0.0,
            edge_topology="all_directed",
            static_valid_mask=packet.finite_gaussian_mask,
            generator=generator,
        )
        last = cache.num_views - 1
        entropy_scale = max(math.log(max(2, packet.observation.image_size[0] * packet.observation.image_size[1])), 1.0e-8)
        pieces: dict[str, list[torch.Tensor]] = {
            "source_uv": [], "target_uv": [], "source_bearing": [], "target_bearing": [],
            "top1_cosine": [], "top2_margin": [], "normalized_entropy": [],
        }
        for edge_index, pair in enumerate(cache.edges.detach().cpu().tolist()):
            src, tgt = int(pair[0]), int(pair[1])
            if (src, tgt) not in {(0, last), (last, 0)}:
                continue
            keep = cache.valid_mask[0, edge_index]
            if src == 0:
                values = (
                    cache.source_uv[0, 0, keep], cache.target_uv[0, edge_index, keep],
                    cache.source_ray[0, 0, keep], cache.target_ray[0, edge_index, keep],
                )
            else:
                values = (
                    cache.target_uv[0, edge_index, keep], cache.source_uv[0, last, keep],
                    cache.target_ray[0, edge_index, keep], cache.source_ray[0, last, keep],
                )
            for name, value in zip(
                ("source_uv", "target_uv", "source_bearing", "target_bearing"), values
            ):
                pieces[name].append(value)
            pieces["top1_cosine"].append(cache.top1_cosine[0, edge_index, keep])
            pieces["top2_margin"].append(cache.top2_margin[0, edge_index, keep])
            pieces["normalized_entropy"].append(
                (cache.entropy[0, edge_index, keep] / entropy_scale).clamp(0.0, 1.0)
            )
        if not pieces["source_uv"]:
            return None
        return BoundaryMatchBlock(
            **{name: torch.cat(value, dim=0).detach().clone() for name, value in pieces.items()}
        )

    @staticmethod
    def _balanced_chunk_stride_weights(
        direction: torch.Tensor,
        selected: torch.Tensor,
        *,
        dtype: torch.dtype,
        quality: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Balance query directions while retaining soft row quality."""

        weights = torch.zeros(
            int(direction.numel()),
            device=direction.device,
            dtype=dtype,
        )
        present = [
            value
            for value in (0, 1)
            if bool((selected & (direction == value)).any())
        ]
        if not present:
            raise RuntimeError("Chunk-stride weights require at least one row")
        row_quality = (
            torch.ones_like(direction, dtype=dtype)
            if quality is None
            else quality.to(device=direction.device, dtype=dtype).reshape(-1)
        )
        if int(row_quality.numel()) != int(direction.numel()):
            raise ValueError("Chunk-stride quality must match correspondence count")
        row_quality = row_quality.clamp_min(0.0)
        direction_weight = 1.0 / float(len(present))
        for value in present:
            rows = selected & (direction == value)
            count = int(rows.sum().item())
            values = row_quality[rows]
            total = values.sum()
            if float(total.detach().cpu()) <= 1.0e-12:
                weights[rows] = direction_weight / float(count)
            else:
                weights[rows] = direction_weight * values / total
        return weights

    @staticmethod
    def _chunk_stride_holdout_mask(
        direction: torch.Tensor,
        *,
        source_frame: int,
        target_frame: int,
        stride: int,
    ) -> torch.Tensor:
        """Return a deterministic split for every available query direction."""

        count = int(direction.numel())
        rows = torch.arange(count, device=direction.device, dtype=torch.int64)
        hashed = (
            rows * 1_000_003
            + int(source_frame) * 10_007
            + int(target_frame) * 101
            + direction.to(torch.int64) * 97
        )
        holdout = (hashed.remainder(int(stride))) == 0
        for value in torch.unique(direction).tolist():
            members = torch.nonzero(direction == value, as_tuple=False).flatten()
            if int(members.numel()) < 2:
                holdout[members] = False
                continue
            if not bool(holdout.index_select(0, members).any()):
                holdout[members[-1]] = True
            if bool(holdout.index_select(0, members).all()):
                holdout[members[0]] = False
        # Umeyama needs at least three optimization rows. With very sparse
        # support, prefer using every finite correspondence over manufacturing
        # a holdout that would make the dense edge impossible to construct.
        if int((~holdout).sum().item()) < 3:
            holdout.zero_()
        return holdout

    @staticmethod
    def _chunk_stride_alignment_errors(
        transform_target_to_source: torch.Tensor,
        source_bearing: torch.Tensor,
        target_bearing: torch.Tensor,
        source_depth: torch.Tensor,
        target_depth: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        target_points = target_bearing * target_depth[:, None]
        predicted_source = apply_sim3(
            transform_target_to_source.to(target_points), target_points
        )
        predicted_depth = torch.linalg.norm(predicted_source, dim=-1).clamp_min(
            1.0e-8
        )
        predicted_bearing = predicted_source / predicted_depth[:, None]
        cosine = (predicted_bearing * source_bearing).sum(dim=-1).clamp(-1.0, 1.0)
        angular_deg = torch.rad2deg(torch.acos(cosine))
        relative_depth = (
            (predicted_depth - source_depth).abs()
            / source_depth.abs().clamp_min(1.0e-6)
        )
        return angular_deg, relative_depth

    @staticmethod
    def _spherical_coverage_ratio(bearing: torch.Tensor) -> float:
        value = bearing / torch.linalg.norm(
            bearing, dim=-1, keepdim=True
        ).clamp_min(1.0e-8)
        latitude = torch.asin(value[:, 1].clamp(-1.0, 1.0))
        longitude = torch.atan2(value[:, 0], value[:, 2])
        latitude_bin = torch.floor(
            (latitude + 0.5 * math.pi) / math.pi * 3.0
        ).long().clamp(0, 2)
        longitude_bin = torch.floor(
            (longitude + math.pi) / (2.0 * math.pi) * 8.0
        ).long().clamp(0, 7)
        occupied = torch.unique(latitude_bin * 8 + longitude_bin)
        return float(occupied.numel()) / 24.0

    def _chunk_stride_pose_fallback(
        self,
        packet: LocalGaussianWindowPacket,
        *,
        target_index: int,
        edge_type: str,
        diagnostics: dict[str, Any],
    ) -> tuple[Sim3GraphEdge, torch.Tensor, None, dict[str, Any]]:
        """Keep the chunk graph connected with canonical BA odometry.

        The fallback is used only when a finite dense S2+depth factor cannot be
        formed. It deliberately carries no scale information: packet overlap
        depth has already canonicalized the local unit and pure-chain node
        scale remains graph-owned.
        """

        if not 0 < int(target_index) < len(packet.frame_ids):
            raise RuntimeError(
                "Chunk-stride BA fallback target index is outside the packet"
            )
        source_pose = packet.local_poses_c2w[0]
        target_pose = packet.local_poses_c2w[int(target_index)]
        relative_pose = canonicalize_c2w(
            invert_c2w(source_pose) @ target_pose
        )
        if tuple(relative_pose.shape) != (4, 4) or not bool(
            torch.isfinite(relative_pose).all()
        ):
            raise RuntimeError(
                "Chunk-stride BA fallback requires a finite canonical pose"
            )
        measurement = sim3_from_components(
            1.0,
            relative_pose[:3, :3],
            relative_pose[:3, 3],
        )
        metadata = dict(diagnostics)
        metadata.update(
            {
                "accepted": True,
                "quality_gating_enabled": False,
                "fallback_used": True,
                "fallback_reason": str(
                    diagnostics.get("reason", "dense_factor_unavailable")
                ),
                "reason": "canonical_ba_pose_fallback",
                "factor_representation": "sim3_pose_fallback",
                "source_frame_id": int(packet.frame_ids[0]),
                "target_frame_id": int(packet.frame_ids[int(target_index)]),
            }
        )
        factor = Sim3GraphEdge(
            source=int(packet.frame_ids[0]),
            target=int(packet.frame_ids[int(target_index)]),
            measurement_target_to_source=measurement.detach(),
            information_diag=measurement.new_tensor(
                [0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 0.0]
            ),
            edge_type=str(edge_type),
            metadata=metadata,
        )
        return factor, measurement.detach(), None, metadata

    def _chunk_stride_factor(
        self,
        packet: LocalGaussianWindowPacket,
        *,
        edge_type: str = "chunk_stride_dense_spherical",
        expected_target_index: int | None = None,
        validate_local_ba: bool = True,
        reference_measurement: torch.Tensor | None = None,
        allow_pose_fallback: bool = True,
        target_packet: LocalGaussianWindowPacket | None = None,
        target_packet_index: int | None = None,
    ) -> tuple[
        DenseSphericalFactorBlock | Sim3GraphEdge | None,
        torch.Tensor | None,
        ChunkStrideHoldout | None,
        dict[str, Any],
    ]:
        """Fit one independently matched chunk-anchor S²+depth factor."""

        matches = packet.chunk_stride_matches
        fallback_target_index = int(
            self.chunk_stride_target_index
            if expected_target_index is None
            else expected_target_index
        )
        target_index = (
            fallback_target_index
            if matches is None
            else int(matches.target_index)
        )
        ba_residual = packet.metadata.get(
            "local_ba_final_median_residual_deg"
        )
        ba_trust_touched = bool(
            packet.metadata.get("local_ba_trust_region_touched", False)
        )
        ba_quality_diagnostic = {
            "local_ba_validation_requested": bool(validate_local_ba),
            "local_ba_accepted": packet.metadata.get("local_ba_accepted"),
            "local_ba_final_median_residual_deg": ba_residual,
            "local_ba_trust_region_touched": ba_trust_touched,
            "quality_gating_enabled": False,
        }
        if matches is None:
            diagnostics = {
                **ba_quality_diagnostic,
                "reason": "chunk_stride_matches_unavailable",
                "raw_chunk_stride_matches": 0,
                "hard_gated_chunk_stride_matches": 0,
                "edge_type": str(edge_type),
            }
            if allow_pose_fallback:
                return self._chunk_stride_pose_fallback(
                    packet,
                    target_index=fallback_target_index,
                    edge_type=edge_type,
                    diagnostics=diagnostics,
                )
            return None, None, None, diagnostics
        if (
            int(matches.source_index) != 0
            or target_index >= len(packet.frame_ids)
            or target_index <= 0
            or (
                expected_target_index is not None
                and target_index != int(expected_target_index)
            )
        ):
            diagnostics = {
                **ba_quality_diagnostic,
                "reason": "unexpected_chunk_stride_match_indices",
                "source_index": int(matches.source_index),
                "target_index": int(matches.target_index),
            }
            if allow_pose_fallback:
                return self._chunk_stride_pose_fallback(
                    packet,
                    target_index=fallback_target_index,
                    edge_type=edge_type,
                    diagnostics=diagnostics,
                )
            return None, None, None, diagnostics

        geometry_target = packet if target_packet is None else target_packet
        geometry_target_index = (
            target_index
            if target_packet_index is None
            else int(target_packet_index)
        )
        cross_packet = geometry_target is not packet
        if (
            geometry_target_index < 0
            or geometry_target_index >= len(geometry_target.frame_ids)
            or (
                cross_packet
                and int(packet.frame_ids[target_index])
                != int(geometry_target.frame_ids[geometry_target_index])
            )
            or (
                cross_packet
                and tuple(packet.observation.image_size)
                != tuple(geometry_target.observation.image_size)
            )
        ):
            return None, None, None, {
                **ba_quality_diagnostic,
                "reason": "cross_packet_chunk_stride_target_mismatch",
                "matched_target_frame_id": int(packet.frame_ids[target_index]),
                "geometry_target_frame_id": (
                    None
                    if geometry_target_index < 0
                    or geometry_target_index >= len(geometry_target.frame_ids)
                    else int(geometry_target.frame_ids[geometry_target_index])
                ),
                "source_image_size": list(packet.observation.image_size),
                "target_image_size": list(geometry_target.observation.image_size),
            }

        source_depth = sample_erp_with_wrap(
            packet.observation.refined_depth[0, 0], matches.source_uv
        )[..., 0]
        target_depth = sample_erp_with_wrap(
            geometry_target.observation.refined_depth[
                0, geometry_target_index
            ],
            matches.target_uv,
        )[..., 0]

        def sampled_mask(value: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
            return sample_erp_with_wrap(value.float(), uv)[..., 0] >= 0.5

        source_valid = (
            sampled_mask(packet.finite_gaussian_mask[0, 0], matches.source_uv)
            & sampled_mask(packet.static_mask[0, 0], matches.source_uv)
            & sampled_mask(packet.geometry_consistency[0, 0], matches.source_uv)
        )
        target_valid = (
            sampled_mask(
                geometry_target.finite_gaussian_mask[
                    0, geometry_target_index
                ],
                matches.target_uv,
            )
            & sampled_mask(
                geometry_target.static_mask[0, geometry_target_index],
                matches.target_uv,
            )
            & sampled_mask(
                geometry_target.geometry_consistency[
                    0, geometry_target_index
                ],
                matches.target_uv,
            )
        )
        source_sky = sample_erp_with_wrap(
            packet.sky_prob[0, 0], matches.source_uv
        )[..., 0]
        target_sky = sample_erp_with_wrap(
            geometry_target.sky_prob[0, geometry_target_index], matches.target_uv
        )[..., 0]
        keep = (
            source_valid
            & target_valid
            & (source_sky < self.sky_threshold)
            & (target_sky < self.sky_threshold)
            & torch.isfinite(source_depth)
            & torch.isfinite(target_depth)
            & (source_depth >= self.fibonacci_min_depth)
            & (target_depth >= self.fibonacci_min_depth)
            & (source_depth <= self.fibonacci_max_depth)
            & (target_depth <= self.fibonacci_max_depth)
            & (matches.top1_cosine >= self.min_match_cosine)
            & (matches.normalized_entropy <= self.max_match_entropy)
        )
        source_frame = int(packet.frame_ids[0])
        target_frame = int(geometry_target.frame_ids[geometry_target_index])
        diagnostics: dict[str, Any] = {
            **ba_quality_diagnostic,
            "source_window_id": int(packet.window_id),
            "target_window_id": int(geometry_target.window_id),
            "source_frame_id": source_frame,
            "target_frame_id": target_frame,
            "cross_packet_geometry": bool(cross_packet),
            "matched_target_index": int(target_index),
            "geometry_target_index": int(geometry_target_index),
            "raw_chunk_stride_matches": int(matches.count),
            "hard_gated_chunk_stride_matches": int(keep.sum().item()),
            "sky_rejected": int(
                (
                    (source_sky >= self.sky_threshold)
                    | (target_sky >= self.sky_threshold)
                ).sum().item()
            ),
            "weight_mode": "bidirectional_half_balanced",
            "umeyama_iterations": int(self.chunk_stride_irls_iterations),
            "edge_type": str(edge_type),
            "independent_correspondences": True,
        }
        if int(keep.sum().item()) < 3:
            diagnostics["reason"] = "insufficient_finite_chunk_stride_matches"
            if allow_pose_fallback:
                return self._chunk_stride_pose_fallback(
                    packet,
                    target_index=fallback_target_index,
                    edge_type=edge_type,
                    diagnostics=diagnostics,
                )
            return None, None, None, diagnostics

        direction = matches.query_direction[keep].to(source_depth.device).long()
        source_bearing = matches.source_bearing[keep].to(source_depth)
        target_bearing = matches.target_bearing[keep].to(source_depth)
        source_depth = source_depth[keep]
        target_depth = target_depth[keep]
        descriptor_quality = (
            matches.top1_cosine[keep].to(source_depth).clamp(0.0, 1.0)
            * (
                1.0
                - matches.normalized_entropy[keep]
                .to(source_depth)
                .clamp(0.0, 1.0)
            )
        ).clamp_min(1.0e-3)
        try:
            holdout_mask = self._chunk_stride_holdout_mask(
                direction,
                source_frame=source_frame,
                target_frame=target_frame,
                stride=self.chunk_stride_holdout_stride,
            )
            train_mask = ~holdout_mask
            descriptor_reference_weight = self._balanced_chunk_stride_weights(
                direction,
                train_mask,
                dtype=source_depth.dtype,
            )
            descriptor_score = float(
                (
                    descriptor_reference_weight * descriptor_quality
                ).sum().detach().cpu()
            )
            base_weight = self._balanced_chunk_stride_weights(
                direction,
                train_mask,
                dtype=source_depth.dtype,
                quality=descriptor_quality,
            )
        except RuntimeError as error:
            diagnostics.update(
                {"reason": "chunk_stride_weighting_failed", "detail": str(error)}
            )
            if allow_pose_fallback:
                return self._chunk_stride_pose_fallback(
                    packet,
                    target_index=fallback_target_index,
                    edge_type=edge_type,
                    diagnostics=diagnostics,
                )
            return None, None, None, diagnostics

        source_points = source_bearing * source_depth[:, None]
        target_points = target_bearing * target_depth[:, None]
        train_rows = torch.nonzero(train_mask, as_tuple=False).flatten()
        robust_weight = base_weight.clone()
        try:
            measurement = weighted_umeyama(
                target_points.index_select(0, train_rows),
                source_points.index_select(0, train_rows),
                robust_weight.index_select(0, train_rows),
                allow_scale=True,
            )
            for _ in range(self.chunk_stride_irls_iterations):
                residual = torch.linalg.norm(
                    apply_sim3(measurement, target_points) - source_points,
                    dim=-1,
                )
                train_residual = residual.index_select(0, train_rows)
                train_base_weight = base_weight.index_select(0, train_rows)
                centered = train_residual - self._weighted_median_1d(
                    train_residual,
                    train_base_weight,
                )
                sigma = (
                    1.4826
                    * self._weighted_median_1d(
                        centered.abs(), train_base_weight
                    )
                ).clamp_min(1.0e-5)
                delta = (1.345 * sigma).clamp_min(1.0e-4)
                huber = torch.minimum(
                    torch.ones_like(residual),
                    delta / residual.clamp_min(1.0e-8),
                )
                robust_weight = base_weight * huber
                measurement = weighted_umeyama(
                    target_points.index_select(0, train_rows),
                    source_points.index_select(0, train_rows),
                    robust_weight.index_select(0, train_rows),
                    allow_scale=True,
                )
        except (RuntimeError, ValueError) as error:
            diagnostics.update(
                {"reason": "chunk_stride_umeyama_failed", "detail": str(error)}
            )
            if allow_pose_fallback:
                return self._chunk_stride_pose_fallback(
                    packet,
                    target_index=fallback_target_index,
                    edge_type=edge_type,
                    diagnostics=diagnostics,
                )
            return None, None, None, diagnostics

        residual = torch.linalg.norm(
            apply_sim3(measurement, target_points) - source_points,
            dim=-1,
        )
        median_depth = float(source_depth[train_mask].median().detach().cpu())
        inlier_threshold = max(1.0e-3, 0.10 * median_depth)
        inliers = train_mask & (residual <= inlier_threshold)
        inlier_ratio = float(
            (
                (base_weight * inliers.to(base_weight)).sum()
                / base_weight.sum().clamp_min(1.0e-8)
            )
            .detach()
            .cpu()
        )
        diagnostic_mask = (
            inliers if int(inliers.sum().item()) >= 3 else train_mask
        )
        inlier_weight = self._balanced_chunk_stride_weights(
            direction,
            diagnostic_mask,
            dtype=source_depth.dtype,
            quality=descriptor_quality,
        )
        source_singular = self._weighted_point_singular_values(
            source_points[diagnostic_mask], inlier_weight[diagnostic_mask]
        )
        target_singular = self._weighted_point_singular_values(
            target_points[diagnostic_mask], inlier_weight[diagnostic_mask]
        )
        source_ratio = float(
            (source_singular[-1] / source_singular[0].clamp_min(1.0e-12))
            .detach()
            .cpu()
        )
        target_ratio = float(
            (target_singular[-1] / target_singular[0].clamp_min(1.0e-12))
            .detach()
            .cpu()
        )
        covariance_ratio = min(source_ratio, target_ratio)

        scale, rotation, translation = sim3_components(measurement)
        if reference_measurement is None:
            local_pose = packet.local_poses_c2w[target_index].to(measurement)
            reference_rotation = local_pose[:3, :3]
            reference_translation = local_pose[:3, 3]
        else:
            _, reference_rotation, reference_translation = sim3_components(
                reference_measurement.to(measurement)
            )
        rotation_error = self._rotation_error_deg(
            reference_rotation, rotation
        )
        translation_error = float(
            torch.linalg.norm(translation - reference_translation).detach().cpu()
        )
        holdout_available = bool(holdout_mask.any())
        train_angular, train_depth_error = self._chunk_stride_alignment_errors(
            measurement,
            source_bearing[train_mask],
            target_bearing[train_mask],
            source_depth[train_mask],
            target_depth[train_mask],
        )
        train_weight = base_weight[train_mask]
        train_angular_median = float(
            self._weighted_median_1d(
                train_angular, train_weight
            ).detach().cpu()
        )
        train_depth_median = float(
            self._weighted_median_1d(
                train_depth_error, train_weight
            ).detach().cpu()
        )
        if holdout_available:
            holdout_angular, holdout_depth = self._chunk_stride_alignment_errors(
                measurement,
                source_bearing[holdout_mask],
                target_bearing[holdout_mask],
                source_depth[holdout_mask],
                target_depth[holdout_mask],
            )
            holdout_weight = self._balanced_chunk_stride_weights(
                direction,
                holdout_mask,
                dtype=source_depth.dtype,
                quality=descriptor_quality,
            )[holdout_mask]
            holdout_angular_median = float(
                self._weighted_median_1d(
                    holdout_angular, holdout_weight
                ).detach().cpu()
            )
            holdout_depth_median = float(
                self._weighted_median_1d(
                    holdout_depth, holdout_weight
                ).detach().cpu()
            )
        else:
            holdout_angular_median = 0.0
            holdout_depth_median = 0.0
        source_coverage = self._spherical_coverage_ratio(
            source_bearing[diagnostic_mask]
        )
        target_coverage = self._spherical_coverage_ratio(
            target_bearing[diagnostic_mask]
        )
        coverage = 0.5 * (source_coverage + target_coverage)
        support_score = min(
            1.0,
            float(train_mask.sum().item())
            / float(max(self.dense_information_reference_count, 1.0)),
        )
        angular_reference = (
            holdout_angular_median
            if holdout_available
            else train_angular_median
        )
        depth_reference = (
            holdout_depth_median if holdout_available else train_depth_median
        )
        angular_scale_deg = max(float(self.s2_huber_delta_deg), 1.0e-3)
        angular_score = 1.0 / (
            1.0 + (max(0.0, angular_reference) / angular_scale_deg) ** 2
        )
        depth_score = 1.0 / (
            1.0 + (max(0.0, depth_reference) / 0.25) ** 2
        )
        common_quality = (
            max(support_score, 1.0e-6)
            * max(coverage, 1.0e-6)
            * max(descriptor_score, 1.0e-6)
        )
        s2_information_scale = max(
            0.05,
            min(
                1.0,
                (common_quality * max(angular_score, 1.0e-6)) ** 0.25,
            ),
        )
        depth_information_scale = max(
            0.05,
            min(
                1.0,
                (common_quality * max(depth_score, 1.0e-6)) ** 0.25,
            ),
        )
        information_confidence = math.sqrt(
            s2_information_scale * depth_information_scale
        )
        scale_value = float(scale.detach().cpu())
        diagnostics.update(
            {
                "reason": "accepted_without_geometric_quality_gate",
                "accepted": True,
                "quality_gating_enabled": False,
                "fallback_used": False,
                "factor_representation": "dense_spherical_depth",
                "train_matches": int(train_mask.sum().item()),
                "holdout_matches": int(holdout_mask.sum().item()),
                "holdout_available": holdout_available,
                "umeyama_inliers": int(inliers.sum().item()),
                "umeyama_inlier_ratio": inlier_ratio,
                "umeyama_inlier_threshold": inlier_threshold,
                "scale": scale_value,
                "rotation_error_vs_local_ba_deg": rotation_error,
                "translation_error_vs_local_ba": translation_error,
                "median_scene_depth": median_depth,
                "source_covariance_singular_values": [
                    float(value) for value in source_singular.detach().cpu()
                ],
                "target_covariance_singular_values": [
                    float(value) for value in target_singular.detach().cpu()
                ],
                "covariance_ratio": covariance_ratio,
                "holdout_median_angular_error_deg": holdout_angular_median,
                "holdout_median_relative_depth_error": holdout_depth_median,
                "train_median_angular_error_deg": train_angular_median,
                "train_median_relative_depth_error": train_depth_median,
                "source_spherical_coverage": source_coverage,
                "target_spherical_coverage": target_coverage,
                "support_score": support_score,
                "descriptor_score": descriptor_score,
                "angular_score": angular_score,
                "depth_score": depth_score,
                "information_confidence": information_confidence,
                "s2_information_scale": s2_information_scale,
                "depth_information_scale": depth_information_scale,
                "effective_s2_information": (
                    self.dense_information_reference_count
                    * s2_information_scale
                ),
                "effective_depth_information": (
                    self.dense_information_reference_count
                    * max(float(self.depth_factor_weight), 0.0)
                    * depth_information_scale
                ),
                "local_ba_final_median_residual_deg": (
                    None if ba_residual is None else float(ba_residual)
                ),
                "local_ba_trust_region_touched": ba_trust_touched,
            }
        )
        selected = torch.nonzero(train_mask, as_tuple=False).flatten()
        identity = torch.eye(
            4, device=source_depth.device, dtype=source_depth.dtype
        )
        factor = DenseSphericalFactorBlock(
            source=source_frame,
            target=target_frame,
            source_local_pose=identity,
            target_local_pose=identity.clone(),
            source_bearing=source_bearing.index_select(0, selected),
            target_bearing=target_bearing.index_select(0, selected),
            source_depth=source_depth.index_select(0, selected),
            target_depth=target_depth.index_select(0, selected),
            factor_weight=(
                robust_weight.index_select(0, selected)
            ),
            depth_factor_weight=self.depth_factor_weight,
            s2_huber_delta_deg=self.s2_huber_delta_deg,
            use_depth=True,
            edge_type=str(edge_type),
            s2_information_scale=s2_information_scale,
            depth_information_scale=depth_information_scale,
            **self._dense_factor_information_options(),
            metadata=dict(diagnostics),
        )
        if self.factor_whitener is not None:
            # query_direction 0: Fibonacci query on the source (exact), match
            # localized on the target; 1: the reverse.
            selected_direction = direction.index_select(0, selected)
            factor.target_noisy = selected_direction == 0
            factor.source_noisy = selected_direction == 1
        holdout = (
            ChunkStrideHoldout(
                source=source_frame,
                target=target_frame,
                edge_type=str(edge_type),
                source_bearing=source_bearing[holdout_mask].detach().clone(),
                target_bearing=target_bearing[holdout_mask].detach().clone(),
                source_depth=source_depth[holdout_mask].detach().clone(),
                target_depth=target_depth[holdout_mask].detach().clone(),
                initial_angular_median_deg=holdout_angular_median,
                initial_relative_depth_median=holdout_depth_median,
            )
            if holdout_available
            else None
        )
        return factor, measurement.detach(), holdout, diagnostics

    def _independent_chunk_skip_factor(
        self,
        previous: LocalGaussianWindowPacket,
        current: LocalGaussianWindowPacket,
        *,
        target_index: int | None = None,
    ) -> tuple[
        DenseSphericalFactorBlock | None,
        ChunkStrideHoldout | None,
        dict[str, Any],
    ]:
        """Match Ck to Ck+2 from scratch and build an independent cycle edge.

        ``target_index`` selects the view of ``current`` (default: the chunk
        stride target).  The full-Sim(3) Span-2 edge passes window k-2 as
        ``previous`` and ``target_index=0`` so both endpoints are the windows'
        anchor nodes.
        """

        if not self.chunk_skip_enabled:
            return None, None, {"enabled": False, "reason": "disabled"}
        target_index = int(
            self.chunk_stride_target_index if target_index is None else target_index
        )
        if target_index >= len(current.frame_ids):
            return None, None, {
                "enabled": True,
                "reason": "target_index_out_of_range",
            }
        source_frame = int(previous.frame_ids[0])
        target_frame = int(current.frame_ids[target_index])
        if source_frame not in self.graph.nodes or target_frame not in self.graph.nodes:
            return None, None, {
                "enabled": True,
                "reason": "missing_skip_endpoint",
                "source_frame_id": source_frame,
                "target_frame_id": target_frame,
            }

        # Only the immediately previous full packet is used here.  Keeping the
        # native adapter grid avoids quantizing a 2-degree holdout gate to the
        # 32x64 loop-verification grid.
        source = previous
        target = current
        if (
            source.observation.image_size != target.observation.image_size
            or tuple(source.verification_features.shape[-3:])
            != tuple(target.verification_features.shape[-3:])
        ):
            return None, None, {
                "enabled": True,
                "reason": "skip_verification_shape_mismatch",
            }

        def pair_views(name: str) -> torch.Tensor:
            left = getattr(source, name)[:, 0:1]
            right = getattr(target, name)[:, target_index : target_index + 1]
            return torch.cat([left, right.to(left)], dim=1)

        source_observation = source.observation

        def observation_views(name: str) -> torch.Tensor:
            left = getattr(source_observation, name)[:, 0:1]
            right = getattr(target.observation, name)[
                :, target_index : target_index + 1
            ]
            return torch.cat([left, right.to(left)], dim=1)

        pair_pose = torch.eye(
            4,
            device=source.local_poses_c2w.device,
            dtype=source.local_poses_c2w.dtype,
        ).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
        pair_observation = replace(
            source_observation,
            initial_depth=observation_views("initial_depth"),
            depth_residual=observation_views("depth_residual"),
            refined_depth=observation_views("refined_depth"),
            poses_c2w=pair_pose.to(source_observation.poses_c2w),
            local_quaternion=observation_views("local_quaternion"),
            log_scale_multiplier=observation_views("log_scale_multiplier"),
            rgb_sh=observation_views("rgb_sh"),
            density_sh=observation_views("density_sh"),
            confidence=observation_views("confidence"),
            valid_mask=observation_views("valid_mask").bool(),
            frame_ids=torch.tensor(
                [[source_frame, target_frame]],
                device=source_observation.frame_ids.device,
                dtype=source_observation.frame_ids.dtype,
            ),
        )
        pair_features = torch.cat(
            [
                source.verification_features[:, 0:1],
                target.verification_features[
                    :, target_index : target_index + 1
                ].to(source.verification_features),
            ],
            dim=1,
        )
        pair_packet = LocalGaussianWindowPacket(
            window_id=int(current.window_id),
            anchor_frame_id=source_frame,
            frame_ids=(source_frame, target_frame),
            local_poses_c2w=pair_pose[0].float(),
            observation=pair_observation,
            adapter_features=pair_features,
            retrieval_descriptors=torch.cat(
                [
                    source.retrieval_descriptors[0:1],
                    target.retrieval_descriptors[
                        target_index : target_index + 1
                    ].to(source.retrieval_descriptors),
                ],
                dim=0,
            ),
            verification_features=pair_features,
            valid_mask=pair_views("valid_mask").bool(),
            finite_gaussian_mask=pair_views("finite_gaussian_mask").bool(),
            sky_prob=pair_views("sky_prob").float(),
            sky_mask=pair_views("sky_mask").bool(),
            static_mask=pair_views("static_mask").bool(),
            geometry_consistency=pair_views("geometry_consistency").bool(),
            metadata={
                "skip_source_window_id": int(previous.window_id),
                "skip_target_window_id": int(current.window_id),
            },
        )
        valid = (
            pair_packet.finite_gaussian_mask
            & pair_packet.static_mask
            & pair_packet.geometry_consistency
            & ~pair_packet.sky_mask
        )
        generator = torch.Generator(device=pair_features.device)
        seed = (
            self.fibonacci_seed
            + 1_000_003 * source_frame
            + 10_007 * target_frame
        ) & 0x7FFFFFFF
        generator.manual_seed(seed)
        try:
            cache = build_stage3_match_cache(
                pair_features,
                pair_observation.refined_depth,
                num_queries=self.chunk_skip_num_queries,
                min_depth=self.fibonacci_min_depth,
                max_depth=self.fibonacci_max_depth,
                temperature=self.chunk_skip_temperature,
                query_chunk_size=self.chunk_skip_query_chunk_size,
                fibonacci_oversample_factor=self.chunk_skip_oversample_factor,
                use_spherical_area_correction=self.chunk_skip_area_correction,
                forward_backward=self.chunk_skip_forward_backward,
                fb_tolerance_deg=self.chunk_skip_fb_tolerance_deg,
                min_factor_weight=self.chunk_skip_min_factor_weight,
                factor_weight_mode="descriptor_confidence",
                subpixel_refine_radius=self.chunk_skip_subpixel_refine_radius,
                edge_topology="all_directed",
                static_valid_mask=valid,
                generator=generator,
            )
        except (RuntimeError, ValueError) as error:
            return None, None, {
                "enabled": True,
                "reason": "independent_skip_matching_failed",
                "detail": str(error),
                "source_frame_id": source_frame,
                "target_frame_id": target_frame,
            }
        pair_packet.chunk_stride_matches = chunk_stride_matches_from_cache(
            cache,
            pair_observation.image_size,
            stride=1,
        )
        source_transform = self.graph.transform(source_frame)
        reference = (
            sim3_inverse(source_transform)
            @ self.graph.transform(target_frame).to(source_transform)
        )
        factor, _, holdout, diagnostics = self._chunk_stride_factor(
            pair_packet,
            edge_type="chunk_skip_dense_spherical",
            expected_target_index=1,
            validate_local_ba=False,
            reference_measurement=reference,
            allow_pose_fallback=False,
        )
        diagnostics.update(
            {
                "enabled": True,
                "matching_seed": int(seed),
                "source_window_id": int(previous.window_id),
                "target_window_id": int(current.window_id),
                "independent_from_sequential_and_overlap": True,
                "span2": bool(self.full_sim3_span2),
            }
        )
        if factor is not None and self.full_sim3_span2:
            factor.metadata["full_sim3_span2"] = True
            if not self.pointmap_chain_scale and not (
                self.whitening_enabled and self.whitening_config.map_scale_fusion
            ):
                # The rendered map owns window scale (chain policy): the
                # Span-2 edge constrains R/t only, like the stride factor.
                factor.use_depth = False
                factor.optimize_scale = False
                factor.metadata["map_controls_scale"] = True
        return factor, holdout, diagnostics

    def _boundary_factor(
        self,
        packet: LocalGaussianWindowPacket,
    ) -> tuple[DenseSphericalFactorBlock | None, dict[str, Any]]:
        matches = packet.boundary_matches or self._fallback_boundary_matches(packet)
        if matches is None:
            return None, {"reason": "boundary_matches_unavailable"}
        first_index, last_index = 0, len(packet.frame_ids) - 1
        source_depth = sample_erp_with_wrap(
            packet.observation.refined_depth[0, first_index], matches.source_uv
        )[..., 0]
        target_depth = sample_erp_with_wrap(
            packet.observation.refined_depth[0, last_index], matches.target_uv
        )[..., 0]
        source_valid = sample_erp_with_wrap(
            packet.finite_gaussian_mask[0, first_index].float(), matches.source_uv
        )[..., 0] >= 0.5
        target_valid = sample_erp_with_wrap(
            packet.finite_gaussian_mask[0, last_index].float(), matches.target_uv
        )[..., 0] >= 0.5
        source_sky = sample_erp_with_wrap(
            packet.sky_prob[0, first_index], matches.source_uv
        )[..., 0]
        target_sky = sample_erp_with_wrap(
            packet.sky_prob[0, last_index], matches.target_uv
        )[..., 0]
        keep = (
            source_valid
            & target_valid
            & (source_sky < self.sky_threshold)
            & (target_sky < self.sky_threshold)
            & torch.isfinite(source_depth)
            & torch.isfinite(target_depth)
            & (source_depth >= self.fibonacci_min_depth)
            & (target_depth >= self.fibonacci_min_depth)
            & (source_depth <= self.fibonacci_max_depth)
            & (target_depth <= self.fibonacci_max_depth)
            & (matches.top1_cosine >= self.min_match_cosine)
            & (matches.normalized_entropy <= self.max_match_entropy)
        )
        count = int(keep.sum())
        diagnostics = {
            "source_window_id": int(packet.window_id),
            "target_window_id": int(packet.window_id),
            "source_frame_id": int(packet.frame_ids[0]),
            "target_frame_id": int(packet.frame_ids[-1]),
            "raw_boundary_matches": int(matches.count),
            "hard_gated_boundary_matches": count,
            "sky_rejected": int(((source_sky >= self.sky_threshold) | (target_sky >= self.sky_threshold)).sum()),
            "weight_mode": "fibonacci_equal_after_hard_gates",
        }
        if count < self.min_dense_factors:
            diagnostics["reason"] = "insufficient_boundary_matches"
            return None, diagnostics
        identity = torch.eye(4, device=source_depth.device, dtype=source_depth.dtype)
        factor = DenseSphericalFactorBlock(
            source=int(packet.frame_ids[0]),
            target=int(packet.frame_ids[-1]),
            source_local_pose=identity,
            target_local_pose=identity.clone(),
            source_bearing=matches.source_bearing[keep].to(source_depth),
            target_bearing=matches.target_bearing[keep].to(source_depth),
            source_depth=source_depth[keep],
            target_depth=target_depth[keep],
            factor_weight=torch.ones(count, device=source_depth.device, dtype=source_depth.dtype),
            depth_factor_weight=self.depth_factor_weight,
            s2_huber_delta_deg=self.s2_huber_delta_deg,
            use_depth=True,
            edge_type="boundary_dense_spherical",
            **self._dense_factor_information_options(),
            metadata=diagnostics,
        )
        return factor, diagnostics

    @staticmethod
    def _boundary_local_pose_fallback_edge(
        packet: LocalGaussianWindowPacket,
        diagnostics: dict[str, Any],
    ) -> Sim3GraphEdge:
        """Keep a chunk connected when its optional first/last match block fails.

        The local S2 BA pose is already the accepted odometry estimate for the
        window.  It is therefore a safer bounded fallback than either dropping
        the window or leaving its end node disconnected.  Scale remains one in
        chunk coordinates; the owner Sim(3) applies the selected bridge scale
        exactly once when the chunk is placed in the global frame.
        """

        relative_pose = packet.local_poses_c2w[-1].detach()
        if relative_pose.shape != (4, 4) or not bool(
            torch.isfinite(relative_pose).all()
        ):
            raise RuntimeError("Local BA boundary pose must be a finite 4x4 matrix")
        measurement = sim3_from_components(
            1.0,
            relative_pose[:3, :3],
            relative_pose[:3, 3],
        )
        metadata = dict(diagnostics)
        metadata.update(
            {
                "accepted": True,
                "fallback_used": True,
                "fallback_reason": diagnostics.get("reason", "unknown"),
                "reason": "local_ba_pose_fallback",
                "source_frame_id": int(packet.frame_ids[0]),
                "target_frame_id": int(packet.frame_ids[-1]),
            }
        )
        return Sim3GraphEdge(
            source=int(packet.frame_ids[0]),
            target=int(packet.frame_ids[-1]),
            measurement_target_to_source=measurement,
            information_diag=measurement.new_tensor(
                [0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 0.25]
            ),
            edge_type="boundary_local_ba_pose_fallback",
            metadata=metadata,
        )

    def _overlap_edge(
        self,
        source: LocalGaussianWindowPacket,
        target: LocalGaussianWindowPacket,
    ) -> tuple[
        Sim3GraphEdge | None,
        DenseSphericalFactorBlock | None,
        CoincidentPanoramaFactor | None,
        dict[str, Any],
    ]:
        overlap = sorted(set(source.frame_ids) & set(target.frame_ids))
        if self.enforce_exact_overlap and len(overlap) != self.expected_overlap_frames:
            return None, None, None, {
                "reason": "unexpected_overlap_count",
                "overlap_frame_ids": overlap,
                "expected_overlap_frames": self.expected_overlap_frames,
            }
        if len(overlap) != 1:
            return None, None, None, {"reason": "single_overlap_required", "overlap_frame_ids": overlap}
        frame_id = int(overlap[0])
        source_index = source.frame_index(frame_id)
        target_index = target.frame_index(frame_id)
        source_depth = source.observation.refined_depth[0, source_index].detach()
        target_depth = target.observation.refined_depth[0, target_index].detach().to(source_depth)
        edge_seed = (
            self.fibonacci_seed
            + 1_000_003 * int(source.window_id)
            + 10_007 * int(target.window_id)
            + 101 * frame_id
        ) & 0x7FFFFFFF
        samples = sample_joint_valid_fibonacci_uv(
            source_depth,
            target_depth,
            count=self.max_overlap_points,
            oversample_factor=self.fibonacci_oversample_factor,
            min_depth=self.fibonacci_min_depth,
            max_depth=self.fibonacci_max_depth,
            source_valid=source.finite_gaussian_mask[0, source_index].detach(),
            target_valid=target.finite_gaussian_mask[0, target_index].detach().to(source_depth.device),
            source_sky_probability=source.sky_prob[0, source_index].detach(),
            target_sky_probability=target.sky_prob[0, target_index].detach().to(source_depth.device),
            sky_threshold=self.sky_threshold,
            seed=edge_seed,
        )
        if int(samples.uv.shape[0]) < self.overlap_aligner.min_points:
            return None, None, None, {
                "reason": "insufficient_joint_fibonacci_support",
                "overlap_frame_ids": overlap,
                "overlap_points": int(samples.uv.shape[0]),
                "fibonacci_seed": edge_seed,
            }
        source_pose = source.local_poses_c2w[source_index].to(samples.bearing)
        target_pose = target.local_poses_c2w[target_index].to(samples.bearing)
        source_camera = samples.bearing * samples.source_depth[:, None]
        target_camera = samples.bearing * samples.target_depth[:, None]
        source_points = source_camera @ source_pose[:3, :3].transpose(0, 1) + source_pose[:3, 3]
        target_points = target_camera @ target_pose[:3, :3].transpose(0, 1) + target_pose[:3, 3]
        # A shared panorama supplies exact same-pixel correspondences.  The
        # joint finite/depth/sky mask above is the only hard gate; equal-solid-
        # angle Fibonacci samples enter Umeyama with equal weights.
        weights = torch.ones(
            int(target_points.shape[0]),
            device=target_points.device,
            dtype=target_points.dtype,
        )
        # Measurement maps target anchor coordinates into source anchor coordinates.
        alignment = self.overlap_aligner.align(target_points, source_points, weights)
        diagnostics = {
            "overlap_frame_ids": overlap,
            "source_frame_id": frame_id,
            "target_frame_id": frame_id,
            "overlap_points": int(weights.numel()),
            "overlap_residual": float(alignment.residual),
            "overlap_inlier_ratio": float(alignment.inlier_ratio),
            "fibonacci_seed": int(samples.seed),
            "fibonacci_longitude_phase": float(samples.longitude_phase),
            "descriptor_gate": False,
            "weight_mode": "fibonacci_equal_joint_geometry_mask",
        }
        if not alignment.accepted:
            diagnostics["reason"] = "overlap_alignment_rejected"
            return None, None, None, diagnostics
        information = source_points.new_tensor([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.75])
        information *= max(1.0, float(weights.numel()) * float(alignment.inlier_ratio))
        sim3_edge = Sim3GraphEdge(
                source=int(source.window_id),
                target=int(target.window_id),
                measurement_target_to_source=alignment.as_matrix().detach(),
                information_diag=information.detach(),
                edge_type="overlap",
                metadata=diagnostics,
            )
        dense_factor = DenseSphericalFactorBlock(
            source=int(source.window_id),
            target=int(target.window_id),
            source_local_pose=source_pose.detach(),
            target_local_pose=target_pose.detach(),
            source_bearing=samples.bearing.detach(),
            target_bearing=samples.bearing.detach(),
            source_depth=samples.source_depth.detach(),
            target_depth=samples.target_depth.detach(),
            factor_weight=weights.detach(),
            depth_factor_weight=self.depth_factor_weight,
            s2_huber_delta_deg=self.s2_huber_delta_deg,
            edge_type="overlap_dense_spherical",
            **self._dense_factor_information_options(),
            metadata=diagnostics,
        )
        shared_pose_factor = CoincidentPanoramaFactor(
            source=int(source.window_id),
            target=int(target.window_id),
            source_local_pose=source_pose.detach(),
            target_local_pose=target_pose.detach(),
            measured_source_to_target_rotation=torch.eye(3, device=source_pose.device, dtype=source_pose.dtype),
            center_weight=max(1.0, float(weights.numel()) * 0.25),
            rotation_weight=max(1.0, float(weights.numel()) * 0.25),
            edge_type="shared_frame_pose_consistency",
            metadata=diagnostics,
        )
        return sim3_edge, dense_factor, shared_pose_factor, diagnostics

    def _initial_transform(
        self,
        previous_id: int,
        edge: Sim3GraphEdge | None,
    ) -> torch.Tensor:
        previous = self.graph.transform(previous_id)
        if edge is None:
            return previous.clone()
        return previous @ edge.measurement_target_to_source.to(previous)

    def _register_chunk_stride_segments(
        self,
        packet: LocalGaussianWindowPacket,
        *,
        source_node: int,
        target_node: int,
    ) -> dict[str, Any]:
        """Register immutable two-frame pose owners for a size=4/stride=2 packet."""

        target_index = int(self.chunk_stride_target_index)
        if target_index >= len(packet.frame_ids):
            raise RuntimeError(
                "chunk_first_stride packet is missing its next anchor frame"
            )
        source_reference = packet.local_poses_c2w[0]
        target_reference = packet.local_poses_c2w[target_index]
        source_inverse = invert_c2w(source_reference)
        target_inverse = invert_c2w(target_reference)
        preserved = 0
        registered = 0
        max_rotation_mismatch = 0.0
        max_translation_mismatch = 0.0
        for index, frame_id in enumerate(packet.frame_ids):
            frame = int(frame_id)
            if index < target_index:
                owner = int(source_node)
                local_pose = source_inverse @ packet.local_poses_c2w[index]
            else:
                owner = int(target_node)
                local_pose = target_inverse @ packet.local_poses_c2w[index]
            local_pose = canonicalize_c2w(local_pose.detach())
            existing_owner = self.frame_pose_owner_node.get(frame)
            existing_pose = self.frame_local_pose_in_owner.get(frame)
            if existing_owner is not None:
                if int(existing_owner) != owner or existing_pose is None:
                    raise RuntimeError(
                        f"Frame {frame} already belongs to pose owner "
                        f"{existing_owner}, not {owner}"
                    )
                max_rotation_mismatch = max(
                    max_rotation_mismatch,
                    self._rotation_error_deg(
                        existing_pose[:3, :3].to(local_pose),
                        local_pose[:3, :3],
                    ),
                )
                max_translation_mismatch = max(
                    max_translation_mismatch,
                    float(
                        torch.linalg.norm(
                            existing_pose[:3, 3].to(local_pose)
                            - local_pose[:3, 3]
                        )
                        .detach()
                        .cpu()
                    ),
                )
                preserved += 1
                continue
            self.frame_pose_owner_node[frame] = owner
            self.frame_local_pose_in_owner[frame] = local_pose.clone()
            registered += 1
        return {
            "registered_frames": registered,
            "preserved_overlap_frames": preserved,
            "max_preserved_rotation_mismatch_deg": max_rotation_mismatch,
            "max_preserved_translation_mismatch": max_translation_mismatch,
        }

    def _register_independent_chunk_ownership(
        self,
        packet: LocalGaussianWindowPacket,
        *,
        owner_node: int,
    ) -> dict[str, Any]:
        """Make one chunk-first node authoritative for every packet frame."""

        reference_inverse = invert_c2w(packet.local_poses_c2w[0])
        transferred = 0
        registered = 0
        for index, frame_id in enumerate(packet.frame_ids):
            frame = int(frame_id)
            existing_owner = self.frame_pose_owner_node.get(frame)
            if existing_owner is not None and int(existing_owner) != int(owner_node):
                transferred += 1
            elif existing_owner is None:
                registered += 1
            local_pose = canonicalize_c2w(
                reference_inverse @ packet.local_poses_c2w[index]
            ).detach()
            self.frame_pose_owner_node[frame] = int(owner_node)
            self.frame_local_pose_in_owner[frame] = local_pose.clone()
            self.frame_owner_window[frame] = int(packet.window_id)
            self.frame_depth_owner_window[frame] = int(packet.window_id)
        return {
            "registered_frames": registered,
            "transferred_overlap_frames": transferred,
            "pose_owner_policy": "latest_independent_chunk",
        }

    def _chunk_stride_holdout_diagnostics(
        self,
        *,
        affected_node_ids: set[int] | None = None,
    ) -> dict[str, Any]:
        """Validate held-out sequential/skip edges touched by a transaction."""

        angular_errors: list[float] = []
        depth_errors: list[float] = []
        angular_ratios: list[float] = []
        depth_ratios: list[float] = []
        per_edge: list[dict[str, Any]] = []
        selected_nodes = (
            None
            if affected_node_ids is None
            else {int(node) for node in affected_node_ids}
        )
        for key in sorted(self._chunk_stride_holdouts):
            holdout = self._chunk_stride_holdouts[key]
            if selected_nodes is not None and {
                int(holdout.source),
                int(holdout.target),
            }.isdisjoint(selected_nodes):
                continue
            if holdout.source not in self.graph.nodes or holdout.target not in self.graph.nodes:
                per_edge.append(
                    {
                        "source": holdout.source,
                        "target": holdout.target,
                        "edge_type": holdout.edge_type,
                        "reason": "missing_graph_endpoint",
                        "accepted": True,
                        "quality_gating_enabled": False,
                    }
                )
                continue
            source_transform = self.graph.transform(holdout.source)
            relative = (
                sim3_inverse(source_transform)
                @ self.graph.transform(holdout.target).to(source_transform)
            )
            angular, depth = self._chunk_stride_alignment_errors(
                relative,
                holdout.source_bearing.to(relative),
                holdout.target_bearing.to(relative),
                holdout.source_depth.to(relative),
                holdout.target_depth.to(relative),
            )
            angular_median = float(angular.median().detach().cpu())
            depth_median = float(depth.median().detach().cpu())
            angular_ratio = angular_median / max(
                holdout.initial_angular_median_deg, 1.0e-4
            )
            depth_ratio = depth_median / max(
                holdout.initial_relative_depth_median, 1.0e-6
            )
            angular_errors.append(angular_median)
            depth_errors.append(depth_median)
            angular_ratios.append(angular_ratio)
            depth_ratios.append(depth_ratio)
            per_edge.append(
                {
                    "source": holdout.source,
                    "target": holdout.target,
                    "edge_type": holdout.edge_type,
                    "angular_median_deg": angular_median,
                    "relative_depth_median": depth_median,
                    "angular_worsening_ratio": angular_ratio,
                    "depth_worsening_ratio": depth_ratio,
                    "accepted": True,
                    "quality_gating_enabled": False,
                }
            )
        return {
            "enabled": bool(self.chunk_first_stride_graph),
            "factor_count": len(per_edge),
            "max_angular_median_deg": max(angular_errors, default=0.0),
            "max_relative_depth_median": max(depth_errors, default=0.0),
            "max_angular_worsening_ratio": max(angular_ratios, default=1.0),
            "max_depth_worsening_ratio": max(depth_ratios, default=1.0),
            "per_edge": per_edge,
            "accepted": True,
            "quality_gating_enabled": False,
        }

    def _refresh_geometry_updates(
        self,
        *,
        complete_snapshot: bool = True,
        affected_node_ids: set[int] | None = None,
        reason: str | None = None,
    ) -> None:
        if self.chunk_first_stride_graph:
            updates: dict[int, FrameGeometryUpdate] = {}
            window_transforms = self._window_anchor_transforms()
            window_scales = {
                int(window_id): float(
                    sim3_components(transform)[0].detach().cpu()
                )
                for window_id, transform in window_transforms.items()
            }
            window_input_scales = {
                int(window_id): float(
                    self.packets[int(window_id)].metadata.get(
                        "global_alignment_local_scale", 1.0
                    )
                )
                for window_id in self.window_order
                if int(window_id) in self.packets
            }
            selected_nodes = (
                None
                if affected_node_ids is None
                else {int(node) for node in affected_node_ids}
            )
            selected_frames = [
                int(frame)
                for frame in sorted(self.frame_pose_owner_node)
                if complete_snapshot
                or selected_nodes is None
                or int(self.frame_pose_owner_node[int(frame)]) in selected_nodes
                or len(self.window_order) <= 1
            ]
            for frame in selected_frames:
                owner_node = int(self.frame_pose_owner_node[frame])
                local_pose = self.frame_local_pose_in_owner[frame]
                if owner_node not in self.graph.nodes:
                    raise RuntimeError(
                        f"Frame {frame} references missing pose owner node {owner_node}"
                    )
                node_transform = self.graph.transform(owner_node).to(local_pose)
                node_scale = float(
                    sim3_components(node_transform)[0].detach().cpu()
                )
                pose = apply_sim3_to_c2w(node_transform, local_pose)
                if not bool(torch.isfinite(pose).all()) or not math.isfinite(
                    node_scale
                ):
                    raise RuntimeError(
                        f"Frame {frame} produced non-finite canonical geometry"
                    )
                owner_window = int(
                    self.frame_owner_window.get(
                        frame,
                        min(self.frame_windows.get(frame, {0})),
                    )
                )
                depth_owner = int(
                    self.frame_depth_owner_window.get(frame, owner_window)
                )
                depth_scales_by_window = {
                    int(candidate): float(window_scales[int(candidate)])
                    * float(window_input_scales.get(int(candidate), 1.0))
                    for candidate in self.frame_windows.get(frame, {owner_window})
                    if int(candidate) in window_scales
                }
                updates[frame] = FrameGeometryUpdate(
                    frame_id=frame,
                    pose_c2w=pose.detach().cpu().float(),
                    depth_scale=(
                        node_scale
                        * float(window_input_scales.get(owner_window, 1.0))
                    ),
                    owner_window_id=owner_window,
                    depth_owner_window_id=depth_owner,
                    pose_owner_node_id=owner_node,
                    depth_scales_by_window=depth_scales_by_window,
                )
            if complete_snapshot:
                self._geometry_updates = dict(updates)
            else:
                self._geometry_updates.update(updates)
            if not updates and not complete_snapshot:
                return
            self._geometry_revision += 1
            batch_updates = dict(updates)
            batch_complete = bool(complete_snapshot)
            batch_affected = set(selected_nodes or ())
            if self._pending_geometry_batch is not None:
                previous_batch = self._pending_geometry_batch
                batch_affected.update(previous_batch.affected_node_ids)
                if previous_batch.complete_snapshot or batch_complete:
                    batch_complete = True
                    batch_updates = dict(self._geometry_updates)
                else:
                    batch_updates = {
                        **previous_batch.updates,
                        **batch_updates,
                    }
            self._pending_geometry_batch = FrameGeometryUpdateBatch(
                revision=int(self._geometry_revision),
                complete_snapshot=batch_complete,
                updates=batch_updates,
                affected_node_ids=tuple(
                    sorted(
                        batch_affected
                        if batch_affected
                        else self.graph.nodes
                    )
                ),
                reason=(
                    reason
                    or (
                        "chunk_first_stride_complete_geometry_refresh"
                        if batch_complete
                        else "chunk_first_stride_incremental_geometry_refresh"
                    )
                ),
            )
            return
        if self.boundary_frame_graph:
            updates: dict[int, FrameGeometryUpdate] = {}
            window_transforms = self._window_anchor_transforms()
            window_scales = {
                int(window_id): float(
                    sim3_components(window_transforms[int(window_id)])[0].detach().cpu()
                )
                for window_id in self.window_order
                if int(window_id) in window_transforms
            }
            window_input_scales = {
                int(window_id): float(
                    self.packets[int(window_id)].metadata.get(
                        "global_alignment_local_scale", 1.0
                    )
                )
                for window_id in self.window_order
            }
            window_depth_scales = {
                int(window_id): window_scales[int(window_id)]
                * window_input_scales[int(window_id)]
                for window_id in self.window_order
            }
            for window_id in self.window_order:
                packet = self.packets[window_id]
                anchor_node = self.window_anchor_nodes[int(window_id)]
                anchor_transform = window_transforms[int(window_id)].to(packet.local_poses_c2w)
                left_anchored_poses = packet.global_poses(anchor_transform)
                for index, frame_id in enumerate(packet.frame_ids):
                    frame = int(frame_id)
                    owner = int(self.frame_owner_window.get(frame, int(window_id)))
                    if frame in self.graph.nodes:
                        node_transform = self.graph.transform(frame)
                        node_scale, node_rotation, node_translation = sim3_components(node_transform)
                        pose = torch.eye(4, device=node_transform.device, dtype=node_transform.dtype)
                        pose[:3, :3] = node_rotation
                        pose[:3, 3] = node_translation
                        depth_scale = (
                            float(node_scale.detach().cpu())
                            * window_input_scales.get(owner, 1.0)
                        )
                    else:
                        pose = left_anchored_poses[index]
                        depth_scale = float(window_depth_scales[owner])
                    updates[frame] = FrameGeometryUpdate(
                        frame_id=frame,
                        pose_c2w=pose.detach().cpu().float(),
                        depth_scale=depth_scale,
                        owner_window_id=owner,
                        depth_owner_window_id=owner,
                        depth_scales_by_window={
                            int(candidate): float(window_depth_scales[int(candidate)])
                            for candidate in self.frame_windows.get(frame, {owner})
                            if int(candidate) in window_depth_scales
                        },
                    )
            self._geometry_updates.update(updates)
            return

        updates: dict[int, FrameGeometryUpdate] = {}
        window_scales = {
            int(window_id): float(sim3_components(self.graph.transform(window_id))[0].detach().cpu())
            for window_id in self.window_order
        }
        for window_id in self.window_order:
            packet = self.packets[window_id]
            transform = self.graph.transform(window_id).to(packet.local_poses_c2w)
            poses = packet.global_poses(transform)
            for frame_id, pose in zip(packet.frame_ids, poses):
                # Later overlapping windows have the freshest multi-view estimate.
                depth_owner = int(
                    self.frame_depth_owner_window.get(
                        int(frame_id), min(self.frame_windows.get(int(frame_id), {int(window_id)}))
                    )
                )
                updates[int(frame_id)] = FrameGeometryUpdate(
                    frame_id=int(frame_id),
                    pose_c2w=pose.detach().cpu().float(),
                    depth_scale=float(window_scales.get(depth_owner, window_scales[int(window_id)])),
                    owner_window_id=int(window_id),
                    depth_owner_window_id=depth_owner,
                    depth_scales_by_window={
                        int(owner): float(window_scales[int(owner)])
                        for owner in self.frame_windows.get(int(frame_id), {int(window_id)})
                        if int(owner) in window_scales
                    },
                )
                self.frame_owner_window[int(frame_id)] = int(window_id)
        self._geometry_updates.update(updates)

    def _refresh_pose_updates(self) -> None:
        """Compatibility wrapper for older internal call sites."""

        self._refresh_geometry_updates()

    def pop_frame_geometry_updates(self) -> dict[int, FrameGeometryUpdate]:
        batch = self._pending_geometry_batch
        updates = (
            dict(batch.updates)
            if batch is not None
            else dict(self._geometry_updates)
        )
        self._geometry_updates.clear()
        self._pending_geometry_batch = None
        return updates

    def pop_frame_geometry_update_batch(self) -> FrameGeometryUpdateBatch | None:
        batch = self._pending_geometry_batch
        self._pending_geometry_batch = None
        self._geometry_updates.clear()
        return batch

    def pop_pose_updates(self) -> dict[int, torch.Tensor]:
        """Backward-compatible pose-only view of pending geometry updates."""

        return {
            int(frame_id): update.pose_c2w
            for frame_id, update in self.pop_frame_geometry_updates().items()
        }

    def pointmap_sim3_aligned_pose_snapshot(self) -> dict[int, torch.Tensor]:
        """Return the diagnostic point-map Sim(3) chain before graph feedback."""

        return {
            int(frame_id): pose.detach().cpu().float().clone()
            for frame_id, pose in self._pointmap_sim3_pose_by_frame.items()
        }

    def _record_pointmap_sim3_alignment(
        self,
        packet: LocalGaussianWindowPacket,
        transform: torch.Tensor,
    ) -> None:
        """Extend the feedback-free point-map Sim(3) trajectory."""

        window_id = int(packet.window_id)
        value = canonicalize_sim3(transform.detach()).to(
            packet.local_poses_c2w
        )
        poses = packet.global_poses(value)
        if len(poses) != len(packet.frame_ids):
            raise RuntimeError(
                f"Window {window_id} produced {len(poses)} Sim(3)-aligned "
                f"poses for {len(packet.frame_ids)} frames"
            )
        self._pointmap_sim3_window_transforms[window_id] = value.detach().clone()
        for frame_id, pose in zip(packet.frame_ids, poses):
            frame_id = int(frame_id)
            canonical = canonicalize_c2w(pose.detach().float())
            if not bool(torch.isfinite(canonical).all()):
                raise RuntimeError(
                    f"Window {window_id} produced a non-finite Sim(3)-aligned "
                    f"pose for frame {frame_id}"
                )
            # The frontend trajectory is an online, causal pose stream.  The
            # overlap frames already have a canonical global pose from the
            # preceding chunk; retain that first owner and append only frames
            # that have not appeared before.  The current chunk's transform
            # is still stored above and remains available for its geometry and
            # for converting the genuinely new local poses.
            if frame_id not in self._pointmap_sim3_pose_by_frame:
                self._pointmap_sim3_pose_by_frame[frame_id] = (
                    canonical.detach().cpu().clone()
                )

    @staticmethod
    def _pfgs360_anchor_pixels(
        xyz_world: torch.Tensor,
        pose_c2w: torch.Tensor,
        *,
        image_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project world-space anchor centers to seam-wrapped panoramic pixels."""

        height, width = (int(value) for value in image_size)
        pose = pose_c2w.to(device=xyz_world.device, dtype=xyz_world.dtype)
        camera_xyz = (xyz_world - pose[:3, 3]) @ pose[:3, :3]
        ray_depth = torch.linalg.norm(camera_xyz, dim=-1)
        valid = (
            torch.isfinite(camera_xyz).all(dim=-1)
            & torch.isfinite(ray_depth)
            & (ray_depth > 1.0e-8)
        )
        bearing = camera_xyz / ray_depth[:, None].clamp_min(1.0e-8)
        pixel = bearing_to_erp_pixel(bearing, height, width, wrap=True)
        valid &= (
            torch.isfinite(pixel).all(dim=-1)
            & (pixel[:, 1] >= 0.0)
            & (pixel[:, 1] <= float(height - 1))
        )
        return pixel, valid

    @staticmethod
    def _pfgs360_pixel_indices(
        pixel: torch.Tensor,
        valid: torch.Tensor,
        *,
        image_size: tuple[int, int],
    ) -> torch.Tensor:
        height, width = (int(value) for value in image_size)
        if int(pixel.shape[0]) == 0:
            return torch.zeros(0, dtype=torch.long)
        u = torch.remainder(torch.round(pixel[:, 0]).long(), width)
        v = torch.round(pixel[:, 1]).long().clamp(0, height - 1)
        return (v * width + u)[valid].detach().cpu()

    @staticmethod
    def _pfgs360_quaternion_matrix(quaternion: torch.Tensor) -> torch.Tensor:
        value = quaternion / torch.linalg.norm(
            quaternion, dim=-1, keepdim=True
        ).clamp_min(1.0e-8)
        w, x, y, z = value.unbind(dim=-1)
        return torch.stack(
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
            dim=-1,
        ).reshape(*value.shape[:-1], 3, 3)

    @classmethod
    def _pfgs360_anchor_footprint_admission(
        cls,
        prepared: PreparedPacketFusion,
        pose_c2w: torch.Tensor,
        *,
        source_supported: torch.Tensor,
        image_size: tuple[int, int],
        target_mask: torch.Tensor | None,
        sigma: float = 2.0,
        min_radius_pixels: float = 1.0,
        max_radius_pixels: float = 8.0,
        min_pixels: int = 1,
        min_coverage: float = 0.05,
        chunk_size: int = 4096,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        """Admit anchors whose seam-safe projected covariance overlaps a mask."""

        batch = prepared.batch
        count = len(batch)
        height, width = (int(value) for value in image_size)
        selected = torch.zeros(count, device=batch.xyz.device, dtype=torch.bool)
        union_mask = torch.zeros(
            1, height, width, device=batch.xyz.device, dtype=torch.bool
        )
        pixel, projected = cls._pfgs360_anchor_pixels(
            batch.xyz, pose_c2w, image_size=image_size
        )
        supported = (
            projected
            & source_supported.to(device=batch.xyz.device, dtype=torch.bool)
        )
        rows = torch.nonzero(supported, as_tuple=False).flatten()
        if int(rows.numel()) == 0:
            return selected, union_mask, pixel, {
                "footprint_supported": 0.0,
                "footprint_admitted": 0.0,
                "footprint_pixels": 0.0,
                "footprint_hit_pixels": 0.0,
            }

        pose = pose_c2w.to(batch.xyz)
        camera_xyz = (batch.xyz - pose[:3, 3]) @ pose[:3, :3]
        x, y, z = camera_xyz.unbind(dim=-1)
        radius_sq = camera_xyz.square().sum(dim=-1).clamp_min(1.0e-12)
        horizontal = torch.sqrt((x.square() + z.square()).clamp_min(1.0e-12))
        jacobian = batch.xyz.new_zeros(count, 2, 3)
        jacobian[:, 0, 0] = (
            float(width) / (2.0 * math.pi)
        ) * z / horizontal.square()
        jacobian[:, 0, 2] = (
            -float(width) / (2.0 * math.pi)
        ) * x / horizontal.square()
        jacobian[:, 1, 0] = (
            -float(height) / math.pi
        ) * x * y / (radius_sq * horizontal)
        jacobian[:, 1, 1] = (
            float(height) / math.pi
        ) * horizontal / radius_sq
        jacobian[:, 1, 2] = (
            -float(height) / math.pi
        ) * z * y / (radius_sq * horizontal)

        rotation_world = cls._pfgs360_quaternion_matrix(batch.rotation)
        covariance_world = (
            rotation_world
            @ torch.diag_embed(batch.scale.square())
            @ rotation_world.transpose(-1, -2)
        )
        world_to_camera = pose[:3, :3].transpose(0, 1)
        covariance_camera = (
            world_to_camera.unsqueeze(0)
            @ covariance_world
            @ world_to_camera.transpose(0, 1).unsqueeze(0)
        )
        covariance_2d = (
            jacobian @ covariance_camera @ jacobian.transpose(-1, -2)
        )
        covariance_2d = 0.5 * (
            covariance_2d + covariance_2d.transpose(-1, -2)
        )
        covariance_2d = covariance_2d + torch.eye(
            2, device=batch.xyz.device, dtype=batch.xyz.dtype
        ).unsqueeze(0) * 1.0e-6
        finite_covariance = torch.isfinite(covariance_2d).all(dim=(-2, -1))
        supported &= finite_covariance
        rows = torch.nonzero(supported, as_tuple=False).flatten()
        if int(rows.numel()) == 0:
            return selected, union_mask, pixel, {
                "footprint_supported": 0.0,
                "footprint_admitted": 0.0,
                "footprint_pixels": 0.0,
                "footprint_hit_pixels": 0.0,
            }

        supported_covariance = covariance_2d.index_select(0, rows)
        covariance_xx = supported_covariance[:, 0, 0]
        covariance_xy = supported_covariance[:, 0, 1]
        covariance_yy = supported_covariance[:, 1, 1]
        eigen_midpoint = 0.5 * covariance_xx + 0.5 * covariance_yy
        eigen_radius = torch.hypot(
            0.5 * (covariance_xx - covariance_yy),
            covariance_xy,
        )
        maximum_variance = (
            float(max_radius_pixels) / max(float(sigma), 1.0e-8)
        ) ** 2
        eigenvalues = torch.stack(
            [
                eigen_midpoint - eigen_radius,
                eigen_midpoint + eigen_radius,
            ],
            dim=-1,
        )
        eigenvalues = torch.nan_to_num(
            eigenvalues,
            nan=1.0e-8,
            posinf=maximum_variance,
            neginf=1.0e-8,
        ).clamp(1.0e-8, maximum_variance)
        major_angle = 0.5 * torch.atan2(
            2.0 * covariance_xy,
            covariance_xx - covariance_yy,
        )
        cosine = torch.cos(major_angle)
        sine = torch.sin(major_angle)
        eigenvectors = torch.stack(
            [
                torch.stack([-sine, cosine], dim=-1),
                torch.stack([cosine, sine], dim=-1),
            ],
            dim=-1,
        )
        supported_radii = (
            float(sigma) * torch.sqrt(eigenvalues.clamp_min(1.0e-8))
        ).clamp(float(min_radius_pixels), float(max_radius_pixels))
        inverse_limited = (
            eigenvectors
            @ torch.diag_embed(
                (supported_radii / float(sigma)).square().reciprocal()
            )
            @ eigenvectors.transpose(-1, -2)
        )
        inverse_covariance = batch.xyz.new_zeros(count, 2, 2)
        inverse_covariance.index_copy_(
            0,
            rows,
            inverse_limited,
        )
        extent = torch.ones(count, device=batch.xyz.device, dtype=torch.long)
        extent.index_copy_(
            0,
            rows,
            torch.ceil(supported_radii.amax(dim=-1)).long().clamp(
                int(math.ceil(min_radius_pixels)),
                int(math.ceil(max_radius_pixels)),
            ),
        )
        target = (
            None
            if target_mask is None
            else target_mask.to(
                device=batch.xyz.device, dtype=torch.bool
            ).reshape(height, width)
        )
        maximum = int(math.ceil(max_radius_pixels))
        axis = torch.arange(
            -maximum, maximum + 1, device=batch.xyz.device, dtype=torch.long
        )
        dy, dx = torch.meshgrid(axis, axis, indexing="ij")
        offsets = torch.stack([dx.reshape(-1), dy.reshape(-1)], dim=-1)
        offsets_float = offsets.to(dtype=batch.xyz.dtype)
        footprint_pixels = 0
        hit_pixels = 0
        for start in range(0, int(rows.numel()), max(1, int(chunk_size))):
            selected_rows = rows[start : start + max(1, int(chunk_size))]
            local_offsets = offsets_float.unsqueeze(0).expand(
                int(selected_rows.numel()), -1, -1
            )
            local_extent = extent.index_select(0, selected_rows)
            inside_box = (
                local_offsets[..., 0].abs() <= local_extent[:, None]
            ) & (
                local_offsets[..., 1].abs() <= local_extent[:, None]
            )
            inverse = inverse_covariance.index_select(0, selected_rows)
            mahalanobis = torch.einsum(
                "npi,nij,npj->np",
                local_offsets,
                inverse,
                local_offsets,
            )
            inside = inside_box & (
                mahalanobis <= float(sigma) * float(sigma) + 1.0e-6
            )
            centers = torch.round(pixel.index_select(0, selected_rows)).long()
            u = torch.remainder(
                centers[:, None, 0] + offsets[None, :, 0], width
            )
            v_raw = centers[:, None, 1] + offsets[None, :, 1]
            valid_v = (v_raw >= 0) & (v_raw < height)
            valid_footprint = inside & valid_v
            footprint_count = valid_footprint.sum(dim=-1)
            if target is None:
                hit = valid_footprint
            else:
                sampled = target[
                    v_raw.clamp(0, height - 1),
                    u,
                ]
                hit = valid_footprint & sampled
            hit_count = hit.sum(dim=-1)
            if target is None:
                admitted = footprint_count >= int(min_pixels)
            else:
                admitted = (
                    (hit_count >= int(min_pixels))
                    & (
                        hit_count.to(batch.xyz.dtype)
                        / footprint_count.clamp_min(1).to(batch.xyz.dtype)
                        >= float(min_coverage)
                    )
                )
            admitted_rows = selected_rows[admitted]
            selected[admitted_rows] = True
            admitted_pixels = valid_footprint & admitted[:, None]
            if bool(admitted_pixels.any()):
                union_mask[0, v_raw[admitted_pixels], u[admitted_pixels]] = True
            footprint_pixels += int(
                footprint_count[admitted].sum().detach().cpu()
            )
            hit_pixels += int(hit_count[admitted].sum().detach().cpu())
        return selected, union_mask, pixel, {
            "footprint_supported": float(rows.numel()),
            "footprint_admitted": float(selected.sum().item()),
            "footprint_pixels": float(footprint_pixels),
            "footprint_hit_pixels": float(hit_pixels),
        }

    def _fusion_v2_settings(self) -> FusionV2Config:
        pfgs = dict(
            dict(getattr(self, "map_optimize_config", {}) or {}).get("pfgs360", {})
            or {}
        )
        return FusionV2Config.from_settings(pfgs)

    def _fusion_v2_classify_view(
        self,
        batch,
        pose_c2w: torch.Tensor,
        *,
        supported: torch.Tensor,
        dia_selected: torch.Tensor,
        frame_maps: dict[str, torch.Tensor] | None,
        config: FusionV2Config,
    ) -> torch.Tensor:
        """Residual-guided, visibility-consistent decision codes of one view."""

        if frame_maps is None:
            raise RuntimeError("fusion_v2 admission maps are missing for a new frame")
        height, width = (int(value) for value in frame_maps["depth"].shape[-2:])
        pixel, projected = self._pfgs360_anchor_pixels(
            batch.xyz,
            pose_c2w,
            image_size=(height, width),
        )
        pose = pose_c2w.to(device=batch.xyz.device, dtype=batch.xyz.dtype)
        candidate_depth = torch.linalg.norm(batch.xyz - pose[:3, 3], dim=-1)
        codes, score = fusion_v2_ops.classify_candidates(
            candidate_depth=candidate_depth,
            pixel=pixel,
            supported=supported.to(projected.device) & projected,
            candidate_opacity=batch.opacity,
            maps=frame_maps,
            dia_selected=dia_selected,
            config=config,
        )
        return fusion_v2_ops.apply_candidate_nms(
            codes,
            score,
            pixel,
            width=width,
            config=config,
        )

    @torch.no_grad()
    def _fusion_v2_blend_merged(
        self,
        prepared,
        merged: torch.Tensor,
        *,
        existing_visible: torch.Tensor,
        num_packet_anchors: int,
        config: FusionV2Config,
    ) -> int:
        """Opacity-weighted SH-DC update of old anchors matched by merged rows."""

        rows = torch.nonzero(merged, as_tuple=False).flatten()
        if int(rows.numel()) == 0 or self.map.anchor_count() == 0:
            return 0
        if prepared.source_anchor_indices is None:
            raise RuntimeError("fusion_v2 merge requires source-anchor identities")
        subset = prepared.index(rows.to(prepared.batch.xyz.device))
        sources = subset.source_anchor_indices.long()
        incoming_visibility = torch.zeros(
            int(num_packet_anchors), device=sources.device, dtype=torch.bool
        )
        incoming_visibility[sources] = True
        matched = self.fusion.visible_map_match_indices(
            subset,
            incoming_anchor_visibility=incoming_visibility,
            existing_anchor_visibility=existing_visible,
            radius_voxels=1.0,
        )
        valid = matched >= 0
        if not bool(valid.any()):
            return 0
        old_rows = matched[valid].to(self.map.features.device)
        unique_rows, inverse = torch.unique(old_rows, return_inverse=True)
        features = self.map.features.detach().index_select(0, unique_rows)
        if self.map.gaussian_parameterization == "traditional_3dgs":
            old_dc = features
        else:
            from .adapter import SH_C0

            old_dc = (torch.sigmoid(features) - 0.5) / SH_C0
        new_dc = subset.batch.sh_coefficients[valid.to(subset.batch.xyz.device)][:, 0, :]
        new_opacity = subset.batch.opacity[valid.to(subset.batch.xyz.device)]
        old_opacity = self.map.get_opacity.detach().index_select(0, unique_rows)
        blended = fusion_v2_ops.opacity_weighted_dc_blend(
            old_dc,
            old_opacity,
            new_dc.to(old_dc),
            new_opacity.to(old_dc),
            inverse.to(old_dc.device),
            weight=float(config.merge_blend_weight),
        )
        self.map.features[unique_rows] = self.map._feature_parameter_from_sh_dc(
            blended
        ).to(self.map.features)
        return int(unique_rows.numel())

    @staticmethod
    def _fusion_v2_window_stats(
        final_codes: torch.Tensor,
        baseline_selected: torch.Tensor,
        *,
        classify_seconds: float,
        merged_updated: int,
    ) -> dict[str, float]:
        stats = fusion_v2_ops.code_statistics(final_codes)
        stats.update(
            {
                "fusion_v2_baseline_dia_selected": float(
                    baseline_selected.sum().item()
                ),
                "fusion_v2_merge_updated_anchors": float(merged_updated),
                "fusion_v2_classify_ms": 1000.0 * float(classify_seconds),
            }
        )
        return stats

    @staticmethod
    def _remap_pfgs360_evidence(
        evidence: ExistingAnchorEvidenceUpdate | None,
        old_to_new: torch.Tensor | None,
    ) -> ExistingAnchorEvidenceUpdate | None:
        if evidence is None or old_to_new is None:
            return evidence
        mapping = old_to_new.detach().cpu().long()
        rows = evidence.indices.detach().cpu().long()
        if int(rows.numel()) == 0:
            return evidence
        remapped = mapping.index_select(0, rows)
        valid = remapped >= 0
        if not bool(valid.any()):
            return None
        return ExistingAnchorEvidenceUpdate(
            indices=remapped[valid],
            observation_count_delta=evidence.observation_count_delta[valid],
            confidence_accum_delta=evidence.confidence_accum_delta[valid],
            last_seen_frame=evidence.last_seen_frame[valid],
        )

    @torch.no_grad()
    def _update_pfgs360_refined_anchors_atomic(
        self,
        packet: LocalGaussianWindowPacket,
        window_transform: torch.Tensor,
        *,
        event: str,
        owner_window_id: int,
        observations,
        new_frame_ids: tuple[int, ...],
        mono_inlier_masks: dict[int, torch.Tensor],
        optimized_poses: dict[int, torch.Tensor],
        existing_anchor_visibility: dict[int, torch.Tensor],
        provisional_delete_mask: torch.Tensor | None = None,
        provisional_reset_mask: torch.Tensor | None = None,
        confirmed_delete_mask: torch.Tensor | None = None,
        confirmed_reset_mask: torch.Tensor | None = None,
        atomic_plan: dict[str, Any] | None = None,
        old_to_new: torch.Tensor | None = None,
        fusion_v2_maps: dict[int, dict[str, torch.Tensor]] | None = None,
        multiview_maps: list[dict[str, torch.Tensor]] | None = None,
    ) -> dict[str, Any]:
        event_name = str(event).strip().lower()
        settings = dict(self.map_optimize_config.get("pfgs360", {}) or {})
        footprint_cfg = dict(settings.get("anchor_footprint", {}) or {})
        growth_hash_dedup_enabled = bool(
            settings.get("growth_hash_dedup_enabled", False)
        )
        fusion_v2 = FusionV2Config.from_settings(settings)
        if fusion_v2.enabled and fusion_v2.hash_dedup:
            growth_hash_dedup_enabled = True
        world_voxel = WorldVoxelFusionConfig.from_settings(settings)
        hash_radius_voxels = 1.0
        if world_voxel.enabled:
            # World-voxel fusion consumes every hash match (fuse / replace /
            # reject); matched candidates are never appended.
            growth_hash_dedup_enabled = True
            hash_radius_voxels = float(world_voxel.match_radius_voxels)
        fusion_v2_active = (
            fusion_v2.admission_active and fusion_v2_maps is not None
        )
        prepared = self.fusion.prepare_packet_batch(
            packet,
            window_transform,
            apply_semantic_gates=False,
        )
        compacted, compact_stats = self.fusion.compact_prepared_incoming(
            prepared
        )
        if event_name == "bootstrap":
            stats = self.fusion.commit_prepared_packet(
                packet,
                window_transform,
                compacted,
                append_only=True,
                incoming_already_compacted=True,
                extra_stats={
                    **compact_stats,
                    "pfgs360_refined_bootstrap": 1,
                    "pfgs360_anchor_candidates": len(prepared.batch),
                    "pfgs360_anchor_selected": len(compacted.batch),
                    "pfgs360_hash_radius_voxels": 1.0,
                    "existing_removed_by_compaction": 0,
                },
            )
            if int(stats.get("existing_removed_by_compaction", -1)) != 0:
                raise RuntimeError(
                    "Append-only bootstrap removed existing anchors by compaction"
                )
            self.mapper._pending_pfgs360_anchor_admission = None
            return {
                "candidate": len(prepared.batch),
                "selected": len(compacted.batch),
                "inserted": int(stats.get("inserted", 0)),
                **compact_stats,
            }
        if event_name == "atomic_commit":
            if atomic_plan is None:
                raise RuntimeError("Atomic refined-anchor commit requires a plan")
            final_prepared = atomic_plan["final_prepared"]
            evidence = self._remap_pfgs360_evidence(
                atomic_plan.get("evidence_update"),
                old_to_new,
            )
            extra_stats = dict(atomic_plan["stats"])
            extra_stats.update(
                {
                    "confirmed_delete": int(
                        0
                        if confirmed_delete_mask is None
                        else confirmed_delete_mask.sum().item()
                    ),
                    "confirmed_reset": int(
                        0
                        if confirmed_reset_mask is None
                        else confirmed_reset_mask.sum().item()
                    ),
                    "existing_removed_by_compaction": 0,
                }
            )
            voxel_plan = atomic_plan.get("world_voxel_plan")
            if voxel_plan is not None:
                # DIA culls ran between finalize and commit: remap plan rows.
                applied = self.fusion.apply_world_voxel_fusion(
                    voxel_plan,
                    config=world_voxel,
                    owner_window_id=int(packet.window_id),
                    anchor_to_global=window_transform,
                    frame_id=int(packet.frame_ids[-1]),
                    old_to_new=old_to_new,
                )
                self._clear_pfgs360_moment_rows(applied.pop("replaced_rows"))
                extra_stats.update(applied)
            commit_stats = self.fusion.commit_prepared_packet(
                packet,
                window_transform,
                final_prepared,
                evidence_update=evidence,
                extra_stats=extra_stats,
                append_only=True,
                incoming_already_compacted=True,
            )
            transaction_anchors_before = int(
                atomic_plan["anchors_before_transaction"]
            )
            transaction_anchors_after = int(
                commit_stats.get("anchors_after", self.map.anchor_count())
            )
            commit_stats["anchors_before"] = transaction_anchors_before
            commit_stats["net_map_change"] = (
                transaction_anchors_after - transaction_anchors_before
            )
            if int(commit_stats.get("existing_removed_by_compaction", -1)) != 0:
                raise RuntimeError(
                    "Append-only refined growth compacted the existing map"
                )
            view_diagnostics = list(atomic_plan["view_diagnostics"])
            kept_sources = final_prepared.source_anchor_indices
            if kept_sources is None:
                raise RuntimeError("Atomic refined commit lost source identities")
            kept_set = kept_sources.to(compacted.batch.xyz.device)
            for diagnostic in view_diagnostics:
                selected_sources = diagnostic.pop("_selected_sources")
                pixel = diagnostic.pop("_pixel")
                selected_rows = diagnostic.pop("_selected_rows")
                inserted = selected_rows & torch.isin(
                    compacted.source_anchor_indices.to(selected_rows.device),
                    kept_set.to(selected_rows.device),
                )
                rejected = selected_rows & ~inserted
                image_size = tuple(atomic_plan["image_size"])
                diagnostic["hash_rejected_pixels"] = self._pfgs360_pixel_indices(
                    pixel,
                    rejected.to(pixel.device),
                    image_size=image_size,
                )
                diagnostic["inserted_pixels"] = self._pfgs360_pixel_indices(
                    pixel,
                    inserted.to(pixel.device),
                    image_size=image_size,
                )
                _ = selected_sources
            self.mapper._pending_pfgs360_anchor_admission = {
                "window_id": int(packet.window_id),
                "image_size": tuple(atomic_plan["image_size"]),
                "views": view_diagnostics,
                "candidate": int(atomic_plan["stats"]["pfgs360_anchor_candidates"]),
                "source_view_rejected": int(
                    atomic_plan["stats"]["pfgs360_anchor_source_rejected"]
                ),
                "dia_selected": int(
                    atomic_plan["stats"]["pfgs360_anchor_dia_selected"]
                ),
                "hash_rejected": int(
                    atomic_plan["stats"]["pfgs360_anchor_hash_rejected"]
                ),
                "inserted": int(commit_stats.get("inserted", 0)),
            }
            fusion_v2_commit_stats = {
                str(key): float(value)
                for key, value in atomic_plan["stats"].items()
                if str(key).startswith("fusion_v2_")
                and isinstance(value, (int, float))
            }
            world_voxel_commit_stats = {
                str(key): float(value)
                for key, value in extra_stats.items()
                if str(key).startswith(("world_voxel_fusion_", "multiview_admission_"))
                and isinstance(value, (int, float))
            }
            if fusion_v2_commit_stats:
                fusion_v2_commit_stats["fusion_v2_hash_rejected"] = float(
                    atomic_plan["stats"]["pfgs360_anchor_hash_rejected"]
                )
                fusion_v2_commit_stats["fusion_v2_inserted"] = float(
                    commit_stats.get("inserted", 0)
                )
            return {
                **fusion_v2_commit_stats,
                **world_voxel_commit_stats,
                "candidate": int(
                    atomic_plan["stats"]["pfgs360_anchor_candidates"]
                ),
                "selected": int(
                    atomic_plan["stats"]["pfgs360_anchor_dia_selected"]
                ),
                "hash_rejected": int(
                    atomic_plan["stats"]["pfgs360_anchor_hash_rejected"]
                ),
                "inserted": int(commit_stats.get("inserted", 0)),
                "incoming_precompact": int(
                    commit_stats.get("incoming_precompact", 0)
                ),
                "incoming_hash_kept": int(len(final_prepared.batch)),
                "incoming_appended": int(
                    commit_stats.get("incoming_appended", 0)
                ),
                "incoming_retained": int(
                    commit_stats.get("incoming_retained", 0)
                ),
                "net_map_change": int(commit_stats.get("net_map_change", 0)),
                "existing_removed_by_compaction": 0,
                "anchors_before": int(commit_stats.get("anchors_before", 0)),
                "anchors_after": int(commit_stats.get("anchors_after", 0)),
            }

        if event_name not in {"atomic_prepare", "atomic_finalize"}:
            raise ValueError(f"Unsupported atomic anchor event {event!r}")
        if event_name == "atomic_finalize":
            if atomic_plan is None:
                raise RuntimeError("Atomic refined-anchor finalize requires a plan")
            delete = (
                torch.zeros(self.map.anchor_count(), dtype=torch.bool)
                if confirmed_delete_mask is None
                else confirmed_delete_mask.detach().cpu().bool()
            )
            reset = (
                torch.zeros_like(delete)
                if confirmed_reset_mask is None
                else confirmed_reset_mask.detach().cpu().bool()
            )
            ignored = (delete | reset).to(
                device=atomic_plan["existing_visible"].device
            )
            visible = atomic_plan["existing_visible"] & ~ignored
            voxel_plan = None
            if world_voxel.enabled:
                owner_mask = self._world_voxel_owner_mask(int(owner_window_id), world_voxel)
                if owner_mask is not None:
                    visible = visible & owner_mask.to(visible.device)
                final_prepared, hash_stats, voxel_plan = (
                    self.fusion.world_voxel_fusion_plan(
                        atomic_plan["selected_prepared"],
                        incoming_anchor_visibility=atomic_plan[
                            "incoming_visibility"
                        ],
                        existing_anchor_visibility=visible,
                        camera_centers=atomic_plan["selected_camera_centers"],
                        config=world_voxel,
                    )
                )
                evidence = None
            elif growth_hash_dedup_enabled:
                final_prepared, hash_stats, evidence = (
                    self.fusion.filter_against_visible_map(
                        atomic_plan["selected_prepared"],
                        incoming_anchor_visibility=atomic_plan[
                            "incoming_visibility"
                        ],
                        existing_anchor_visibility=visible,
                        radius_voxels=1.0,
                        update_existing_statistics=True,
                    )
                )
            else:
                final_prepared = atomic_plan["selected_prepared"]
                evidence = None
                matched_old = atomic_plan["matched_old_by_incoming"]
                hash_stats = {
                    "hash_requested": int(final_prepared.requested),
                    "hash_candidates": len(final_prepared.batch),
                    "hash_visible_incoming": int(
                        atomic_plan["incoming_visibility"].sum().item()
                    ),
                    "hash_visible_existing": int(visible.sum().item()),
                    "hash_matches": int((matched_old >= 0).sum().item()),
                    "hash_hits": 0,
                    "hash_kept": len(final_prepared.batch),
                    "hash_radius_voxels": 1.0,
                    "hash_dedup_enabled": 0,
                }
            selected_sources = atomic_plan[
                "selected_prepared"
            ].source_anchor_indices
            kept_sources = final_prepared.source_anchor_indices
            if selected_sources is None or kept_sources is None:
                raise RuntimeError("Atomic Hash lost source-anchor identity")
            hash_rejected = int(
                (~torch.isin(selected_sources, kept_sources)).sum().item()
            )
            atomic_plan = dict(atomic_plan)
            atomic_plan["final_prepared"] = final_prepared
            atomic_plan["evidence_update"] = evidence
            atomic_plan["world_voxel_plan"] = voxel_plan
            atomic_plan["stats"] = {
                **atomic_plan["stats"],
                **hash_stats,
                "pfgs360_anchor_hash_rejected": hash_rejected,
                "incoming_hash_kept": len(final_prepared.batch),
                "growth_hash_dedup_enabled": int(
                    growth_hash_dedup_enabled
                ),
                "unconfirmed_old_points_preserved": int(
                    (
                        (
                            atomic_plan["provisional_delete"]
                            | atomic_plan["provisional_reset"]
                        )
                        & ~(delete | reset)
                    ).sum().item()
                ),
            }
            return {"_atomic_plan": atomic_plan}

        if compacted.source_anchor_indices is None:
            raise RuntimeError("Atomic refined growth requires source indices")
        source_view_mask = packet.metadata.get("voxel_anchor_source_view_mask")
        if not torch.is_tensor(source_view_mask):
            raise RuntimeError("Atomic refined growth requires source-view bits")
        frame_ids = tuple(int(value) for value in new_frame_ids)
        if not self._pfgs360_growth_frame_count_ok(len(frame_ids)):
            raise RuntimeError(
                "Atomic refined growth requires exactly two new frames"
            )
        frame_to_index = {
            int(frame_id): index
            for index, frame_id in enumerate(packet.frame_ids)
        }
        source_rows = compacted.source_anchor_indices.to(
            device=source_view_mask.device, dtype=torch.long
        )
        support_bits = source_view_mask.long().index_select(0, source_rows)
        image_size = tuple(
            int(value) for value in packet.anchor_observation.image_size
        )
        selected_union = torch.zeros(
            len(compacted.batch),
            device=compacted.batch.xyz.device,
            dtype=torch.bool,
        )
        supported_union = torch.zeros_like(selected_union)
        existing_visible = torch.zeros(
            self.map.anchor_count(),
            device=self.map.xyz.device,
            dtype=torch.bool,
        )
        view_diagnostics: list[dict[str, Any]] = []
        observation_by_frame = {
            int(value.frame_id): value for value in observations
        }
        footprint_options = {
            "sigma": float(footprint_cfg.get("sigma", 2.0)),
            "min_radius_pixels": float(
                footprint_cfg.get("min_radius_pixels", 1.0)
            ),
            "max_radius_pixels": float(
                footprint_cfg.get("max_radius_pixels", 8.0)
            ),
            "min_pixels": int(footprint_cfg.get("min_pixels", 1)),
            "min_coverage": float(footprint_cfg.get("min_coverage", 0.05)),
        }
        per_view_rows: dict[int, torch.Tensor] = {}
        per_view_pixels: dict[int, torch.Tensor] = {}
        footprint_stats: dict[str, float] = {}
        fusion_v2_view_codes: list[torch.Tensor] = []
        fusion_v2_baseline = torch.zeros_like(selected_union)
        fusion_v2_seconds = 0.0
        # Observing camera centre per candidate: first new frame supporting it.
        camera_centers = compacted.batch.xyz.new_zeros(len(compacted.batch), 3)
        center_assigned = torch.zeros_like(selected_union)
        for frame_id in frame_ids:
            frame_index = frame_to_index[frame_id]
            pose = optimized_poses.get(frame_id)
            mask = mono_inlier_masks.get(frame_id)
            visible = existing_anchor_visibility.get(frame_id)
            if pose is None or mask is None or visible is None:
                raise RuntimeError(
                    f"Incomplete atomic refined inputs for frame {frame_id}"
                )
            if int(visible.numel()) != self.map.anchor_count():
                raise RuntimeError("Atomic Hash visibility is stale")
            existing_visible |= visible.to(existing_visible)
            source_supported = (
                support_bits.to(compacted.batch.xyz.device)
                & (1 << int(frame_index))
            ) != 0
            supported_union |= source_supported
            take = source_supported.to(center_assigned.device) & ~center_assigned
            camera_centers[take] = pose[:3, 3].to(camera_centers)
            center_assigned |= take
            selected, _, pixel, view_stats = (
                self._pfgs360_anchor_footprint_admission(
                    compacted,
                    pose,
                    source_supported=source_supported,
                    image_size=image_size,
                    target_mask=mask,
                    **footprint_options,
                )
            )
            if fusion_v2_active:
                fusion_v2_started = time.perf_counter()
                fusion_v2_baseline |= selected
                codes = self._fusion_v2_classify_view(
                    compacted.batch,
                    pose,
                    supported=source_supported,
                    dia_selected=selected,
                    frame_maps=fusion_v2_maps.get(int(frame_id)),
                    config=fusion_v2,
                )
                fusion_v2_view_codes.append(codes)
                selected = fusion_v2_ops.admitted(codes)
                fusion_v2_seconds += float(time.perf_counter() - fusion_v2_started)
            selected_union |= selected
            per_view_rows[frame_id] = selected
            per_view_pixels[frame_id] = pixel
            for key, value in view_stats.items():
                footprint_stats[key] = footprint_stats.get(key, 0.0) + float(
                    value
                )
            view_diagnostics.append(
                {
                    "frame_id": frame_id,
                    "image": observation_by_frame[
                        frame_id
                    ].image.detach().cpu(),
                    "mono_inlier_mask": mask.detach().cpu().bool(),
                    "candidate_pixels": self._pfgs360_pixel_indices(
                        pixel,
                        source_supported,
                        image_size=image_size,
                    ),
                    "dia_selected_pixels": self._pfgs360_pixel_indices(
                        pixel,
                        selected,
                        image_size=image_size,
                    ),
                    "_pixel": pixel,
                    "_selected_rows": selected,
                    "_selected_sources": compacted.source_anchor_indices[
                        selected
                    ],
                }
            )
        multiview_stats = self._pfgs360_multiview_admission(
            compacted.batch.xyz, multiview_maps, selected_union, settings
        )
        if multiview_stats:
            keep = multiview_stats.pop("_keep")
            selected_union &= keep
            for frame_id in list(per_view_rows):
                per_view_rows[frame_id] = per_view_rows[frame_id] & keep
        fusion_v2_stats: dict[str, float] = {}
        if fusion_v2_active:
            fusion_v2_started = time.perf_counter()
            final_codes = fusion_v2_ops.combine_view_codes(fusion_v2_view_codes)
            merged_updated = 0
            if str(fusion_v2.merge_mode) == "blend":
                merged_updated = self._fusion_v2_blend_merged(
                    compacted,
                    final_codes == fusion_v2_ops.CODE_MERGED,
                    existing_visible=existing_visible,
                    num_packet_anchors=packet.anchor_observation.num_anchors,
                    config=fusion_v2,
                )
            fusion_v2_seconds += float(time.perf_counter() - fusion_v2_started)
            fusion_v2_stats = self._fusion_v2_window_stats(
                final_codes,
                fusion_v2_baseline,
                classify_seconds=fusion_v2_seconds,
                merged_updated=merged_updated,
            )
        selected_rows = torch.nonzero(
            selected_union, as_tuple=False
        ).flatten()
        selected_prepared = compacted.index(selected_rows)
        if frame_ids and not bool(center_assigned.all()):
            camera_centers[~center_assigned] = optimized_poses[frame_ids[-1]][
                :3, 3
            ].to(camera_centers)
        selected_camera_centers = camera_centers.index_select(
            0, selected_rows.to(camera_centers.device)
        )
        incoming_visibility = torch.zeros(
            packet.anchor_observation.num_anchors,
            device=source_view_mask.device,
            dtype=torch.bool,
        )
        if int(selected_rows.numel()) > 0:
            sources = compacted.source_anchor_indices.index_select(
                0, selected_rows.to(compacted.source_anchor_indices.device)
            )
            incoming_visibility[sources.to(incoming_visibility.device)] = True
        provisional_delete = (
            torch.zeros(self.map.anchor_count(), dtype=torch.bool)
            if provisional_delete_mask is None
            else provisional_delete_mask.detach().cpu().bool()
        )
        provisional_reset = (
            torch.zeros_like(provisional_delete)
            if provisional_reset_mask is None
            else provisional_reset_mask.detach().cpu().bool()
        )
        provisional = (provisional_delete | provisional_reset).to(
            existing_visible.device
        )
        if growth_hash_dedup_enabled:
            matched_old = self.fusion.visible_map_match_indices(
                selected_prepared,
                incoming_anchor_visibility=incoming_visibility,
                existing_anchor_visibility=existing_visible,
                radius_voxels=hash_radius_voxels,
            )
        else:
            matched_old = torch.full(
                (len(selected_prepared.batch),),
                -1,
                device=selected_prepared.batch.xyz.device,
                dtype=torch.long,
            )
        matched = matched_old >= 0
        matched_provisional = torch.zeros_like(matched)
        if bool(matched.any()):
            matched_provisional[matched] = provisional.to(
                matched_old.device
            ).index_select(0, matched_old[matched])
        tentative_keep = (
            (~matched | matched_provisional)
            if growth_hash_dedup_enabled
            else torch.ones_like(matched)
        )
        tentative = selected_prepared.index(
            torch.nonzero(tentative_keep, as_tuple=False).flatten()
        )
        first_hash_stats = {
            "hash_requested": int(selected_prepared.requested),
            "hash_candidates": len(selected_prepared.batch),
            "hash_visible_incoming": int(
                incoming_visibility.sum().item()
            ),
            "hash_visible_existing": int(existing_visible.sum().item()),
            "hash_matches": int(matched.sum().item()),
            "hash_hits": int(
                (matched & ~matched_provisional).sum().item()
                if growth_hash_dedup_enabled
                else 0
            ),
            "hash_provisional_matches": int(
                matched_provisional.sum().item()
            ),
            "hash_kept": len(tentative.batch),
            "hash_radius_voxels": 1.0,
            "hash_dedup_enabled": int(growth_hash_dedup_enabled),
        }
        tentative_sources = tentative.source_anchor_indices
        if tentative_sources is None:
            raise RuntimeError("Atomic tentative Hash lost source identity")
        footprint_masks: dict[int, torch.Tensor] = {}
        compacted_sources = compacted.source_anchor_indices
        for frame_id in frame_ids:
            supported = per_view_rows[frame_id] & torch.isin(
                compacted_sources.to(per_view_rows[frame_id].device),
                tentative_sources.to(per_view_rows[frame_id].device),
            )
            _, footprint_mask, _, _ = (
                self._pfgs360_anchor_footprint_admission(
                    compacted,
                    optimized_poses[frame_id],
                    source_supported=supported,
                    image_size=image_size,
                    target_mask=None,
                    **footprint_options,
                )
            )
            footprint_masks[frame_id] = footprint_mask.detach()
        plan = {
            "anchors_before_transaction": self.map.anchor_count(),
            "selected_prepared": selected_prepared,
            "tentative_prepared": tentative,
            "incoming_visibility": incoming_visibility,
            "existing_visible": existing_visible,
            "provisional_delete": provisional_delete,
            "provisional_reset": provisional_reset,
            "matched_old_by_incoming": matched_old.detach().cpu(),
            "selected_camera_centers": selected_camera_centers.detach(),
            "footprint_masks": footprint_masks,
            "view_diagnostics": view_diagnostics,
            "image_size": image_size,
            "stats": {
                **compact_stats,
                **first_hash_stats,
                **footprint_stats,
                **fusion_v2_stats,
                **multiview_stats,
                "pfgs360_refined_bootstrap": 0,
                "pfgs360_anchor_candidates": len(prepared.batch),
                "pfgs360_anchor_source_rejected": len(compacted.batch)
                - int(supported_union.sum().item()),
                "pfgs360_anchor_dia_selected": int(
                    selected_union.sum().item()
                ),
                "pfgs360_anchor_tentative": len(tentative.batch),
            },
        }
        return {
            "_atomic_plan": plan,
            "_footprint_masks": footprint_masks,
            "candidate": len(prepared.batch),
            "selected": int(selected_union.sum().item()),
            "tentative": len(tentative.batch),
        }

    @torch.no_grad()
    def _update_pfgs360_refined_anchors(
        self,
        packet: LocalGaussianWindowPacket,
        window_transform: torch.Tensor,
        *,
        event: str,
        owner_window_id: int,
        observations,
        new_frame_ids: tuple[int, ...],
        mono_inlier_masks: dict[int, torch.Tensor],
        optimized_poses: dict[int, torch.Tensor],
        existing_anchor_visibility: dict[int, torch.Tensor],
        fusion_v2_maps: dict[int, dict[str, torch.Tensor]] | None = None,
        multiview_maps: list[dict[str, torch.Tensor]] | None = None,
        **atomic_kwargs,
    ) -> dict[str, Any]:
        """Insert Refiner anchors selected by PFGS360 DIA masks.

        The Refiner packet is deliberately consumed only after the DIA query
        has classified and modified the old map.  Consequently the old-point
        delete/reset set is independent of whether refined-anchor growth is
        enabled.
        """

        if packet.anchor_observation is None:
            raise RuntimeError("PFGS360 refined growth requires anchor_observation")
        if int(owner_window_id) != int(packet.window_id):
            raise RuntimeError("PFGS360 refined growth owner does not match packet")
        pfgs_settings = dict(
            getattr(self, "map_optimize_config", {}).get("pfgs360", {})
            or {}
        )
        growth_hash_dedup_enabled = bool(
            pfgs_settings.get("growth_hash_dedup_enabled", False)
        )
        if bool(
            pfgs_settings.get("atomic_refined_anchor_replacement", False)
        ):
            fusion_v2_kwargs = (
                {} if fusion_v2_maps is None else {"fusion_v2_maps": fusion_v2_maps}
            )
            return self._update_pfgs360_refined_anchors_atomic(
                packet,
                window_transform,
                event=event,
                owner_window_id=owner_window_id,
                observations=observations,
                new_frame_ids=new_frame_ids,
                mono_inlier_masks=mono_inlier_masks,
                optimized_poses=optimized_poses,
                existing_anchor_visibility=existing_anchor_visibility,
                multiview_maps=multiview_maps,
                **fusion_v2_kwargs,
                **atomic_kwargs,
            )
        fusion_v2 = FusionV2Config.from_settings(pfgs_settings)
        if fusion_v2.enabled and fusion_v2.hash_dedup:
            growth_hash_dedup_enabled = True
        world_voxel = WorldVoxelFusionConfig.from_settings(pfgs_settings)
        fusion_v2_active = (
            fusion_v2.admission_active and fusion_v2_maps is not None
        )
        source_view_mask = packet.metadata.get("voxel_anchor_source_view_mask")
        if not torch.is_tensor(source_view_mask):
            raise RuntimeError("PFGS360 refined growth requires source-view bits")
        prepared = self.fusion.prepare_packet_batch(
            packet,
            window_transform,
            apply_semantic_gates=False,
        )
        if prepared.source_anchor_indices is None:
            raise RuntimeError("PFGS360 refined growth requires source indices")
        source_rows = prepared.source_anchor_indices.to(
            device=source_view_mask.device,
            dtype=torch.long,
        )
        support = source_view_mask.to(dtype=torch.long).index_select(0, source_rows)
        candidate_count = len(prepared.batch)
        event_name = str(event).strip().lower()

        if event_name == "bootstrap":
            selected_prepared = prepared
            stats = self.fusion.commit_prepared_packet(
                packet,
                window_transform,
                selected_prepared,
                extra_stats={
                    "pfgs360_refined_bootstrap": 1,
                    "pfgs360_anchor_candidates": candidate_count,
                    "pfgs360_anchor_selected": len(selected_prepared.batch),
                    "pfgs360_hash_radius_voxels": 1.0,
                },
            )
            self.mapper._pending_pfgs360_anchor_admission = None
            return {
                "candidate": candidate_count,
                "selected": len(selected_prepared.batch),
                "inserted": int(stats.get("inserted", 0)),
                "source_view_rejected": 0,
                "hash_rejected": 0,
            }
        if event_name != "growth":
            raise ValueError(f"Unsupported PFGS360 anchor event {event!r}")

        frame_ids = tuple(int(value) for value in new_frame_ids)
        if not self._pfgs360_growth_frame_count_ok(len(frame_ids)):
            raise RuntimeError(
                "PFGS360 refined growth requires exactly the two new chunk frames"
            )
        frame_to_index = {
            int(frame_id): index for index, frame_id in enumerate(packet.frame_ids)
        }
        if any(frame_id not in frame_to_index for frame_id in frame_ids):
            raise RuntimeError("PFGS360 new frames are not contained in the live packet")

        image_size = tuple(int(value) for value in packet.anchor_observation.image_size)
        selected_union = torch.zeros(
            candidate_count,
            device=prepared.batch.xyz.device,
            dtype=torch.bool,
        )
        supported_union = torch.zeros_like(selected_union)
        existing_visible = torch.zeros(
            self.map.anchor_count(),
            device=self.map.xyz.device,
            dtype=torch.bool,
        )
        view_diagnostics: list[dict[str, Any]] = []
        projected_by_frame: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        fusion_v2_view_codes: list[torch.Tensor] = []
        fusion_v2_baseline = torch.zeros_like(selected_union)
        fusion_v2_seconds = 0.0
        observation_by_frame = {
            int(value.frame_id): value for value in observations
        }
        camera_centers = prepared.batch.xyz.new_zeros(candidate_count, 3)
        center_assigned = torch.zeros_like(selected_union)
        for frame_id in frame_ids:
            frame_index = int(frame_to_index[frame_id])
            pose = optimized_poses.get(frame_id)
            mask = mono_inlier_masks.get(frame_id)
            visible = existing_anchor_visibility.get(frame_id)
            if pose is None or mask is None or visible is None:
                raise RuntimeError(
                    f"Incomplete PFGS360 refined growth inputs for frame {frame_id}"
                )
            if int(visible.numel()) != self.map.anchor_count():
                raise RuntimeError("PFGS360 Hash visibility is stale after DIA deletion")
            existing_visible |= visible.to(existing_visible)
            pixel, projected = self._pfgs360_anchor_pixels(
                prepared.batch.xyz,
                pose,
                image_size=image_size,
            )
            source_supported = (
                support.to(device=pixel.device) & (1 << frame_index)
            ) != 0
            supported = projected & source_supported
            sampled = sample_erp_with_wrap(
                mask.to(device=pixel.device, dtype=torch.float32),
                pixel,
                mode="nearest",
            ).reshape(-1)
            selected = supported & torch.isfinite(sampled) & (sampled >= 0.5)
            if fusion_v2_active:
                fusion_v2_started = time.perf_counter()
                fusion_v2_baseline |= selected.to(fusion_v2_baseline.device)
                codes = self._fusion_v2_classify_view(
                    prepared.batch,
                    pose,
                    supported=supported,
                    dia_selected=selected,
                    frame_maps=fusion_v2_maps.get(int(frame_id)),
                    config=fusion_v2,
                )
                fusion_v2_view_codes.append(codes)
                selected = fusion_v2_ops.admitted(codes).to(selected.device)
                fusion_v2_seconds += float(time.perf_counter() - fusion_v2_started)
            supported_union |= supported
            selected_union |= selected
            take = supported.to(center_assigned.device) & ~center_assigned
            camera_centers[take] = pose[:3, 3].to(camera_centers)
            center_assigned |= take
            projected_by_frame[frame_id] = (pixel, supported, selected)
            view_diagnostics.append(
                {
                    "frame_id": frame_id,
                    "image": observation_by_frame[frame_id].image.detach().cpu(),
                    "mono_inlier_mask": mask.detach().cpu().bool(),
                    "candidate_pixels": self._pfgs360_pixel_indices(
                        pixel,
                        supported,
                        image_size=image_size,
                    ),
                    "dia_selected_pixels": self._pfgs360_pixel_indices(
                        pixel,
                        selected,
                        image_size=image_size,
                    ),
                }
            )

        multiview_stats = self._pfgs360_multiview_admission(
            prepared.batch.xyz, multiview_maps, selected_union, pfgs_settings
        )
        if multiview_stats:
            selected_union &= multiview_stats.pop("_keep")
        fusion_v2_stats: dict[str, float] = {}
        if fusion_v2_active:
            fusion_v2_started = time.perf_counter()
            final_codes = fusion_v2_ops.combine_view_codes(fusion_v2_view_codes)
            merged_updated = 0
            if str(fusion_v2.merge_mode) == "blend":
                merged_updated = self._fusion_v2_blend_merged(
                    prepared,
                    final_codes == fusion_v2_ops.CODE_MERGED,
                    existing_visible=existing_visible,
                    num_packet_anchors=packet.anchor_observation.num_anchors,
                    config=fusion_v2,
                )
            fusion_v2_seconds += float(time.perf_counter() - fusion_v2_started)
            fusion_v2_stats = self._fusion_v2_window_stats(
                final_codes,
                fusion_v2_baseline,
                classify_seconds=fusion_v2_seconds,
                merged_updated=merged_updated,
            )
        selected_rows = torch.nonzero(selected_union, as_tuple=False).flatten()
        selected_prepared = prepared.index(selected_rows)
        incoming_visibility = torch.zeros(
            packet.anchor_observation.num_anchors,
            device=source_view_mask.device,
            dtype=torch.bool,
        )
        if int(selected_rows.numel()) > 0:
            selected_sources = prepared.source_anchor_indices.index_select(
                0, selected_rows.to(prepared.source_anchor_indices.device)
            )
            incoming_visibility[selected_sources.to(incoming_visibility.device)] = True
        world_voxel_stats: dict[str, int] = {}
        if world_voxel.enabled:
            if frame_ids and not bool(center_assigned.all()):
                camera_centers[~center_assigned] = optimized_poses[frame_ids[-1]][
                    :3, 3
                ].to(camera_centers)
            owner_mask = self._world_voxel_owner_mask(int(owner_window_id), world_voxel)
            filtered, hash_stats, voxel_plan = self.fusion.world_voxel_fusion_plan(
                selected_prepared,
                incoming_anchor_visibility=incoming_visibility,
                existing_anchor_visibility=(
                    existing_visible
                    if owner_mask is None
                    else existing_visible & owner_mask.to(existing_visible.device)
                ),
                camera_centers=camera_centers.index_select(
                    0, selected_rows.to(camera_centers.device)
                ),
                config=world_voxel,
            )
            evidence_update = None
            applied = self.fusion.apply_world_voxel_fusion(
                voxel_plan,
                config=world_voxel,
                owner_window_id=int(packet.window_id),
                anchor_to_global=window_transform,
                frame_id=int(packet.frame_ids[-1]),
            )
            self._clear_pfgs360_moment_rows(applied.pop("replaced_rows"))
            world_voxel_stats = {
                str(key): int(value)
                for key, value in {**hash_stats, **applied}.items()
                if str(key).startswith("world_voxel_fusion_")
            }
        elif growth_hash_dedup_enabled:
            filtered, hash_stats, evidence_update = (
                self.fusion.filter_against_visible_map(
                    selected_prepared,
                    incoming_anchor_visibility=incoming_visibility,
                    existing_anchor_visibility=existing_visible,
                    radius_voxels=1.0,
                    update_existing_statistics=True,
                )
            )
        else:
            filtered = selected_prepared
            evidence_update = None
            hash_stats = {
                "hash_requested": int(selected_prepared.requested),
                "hash_candidates": len(selected_prepared.batch),
                "hash_visible_incoming": int(
                    incoming_visibility.sum().item()
                ),
                "hash_visible_existing": int(existing_visible.sum().item()),
                "hash_matches": 0,
                "hash_hits": 0,
                "hash_kept": len(selected_prepared.batch),
                "hash_radius_voxels": 1.0,
                "hash_dedup_enabled": 0,
            }
        selected_sources = selected_prepared.source_anchor_indices
        kept_sources = filtered.source_anchor_indices
        if selected_sources is None or kept_sources is None:
            raise RuntimeError("PFGS360 refined Hash lost source-anchor identity")
        hash_rejected_sources = selected_sources[
            ~torch.isin(selected_sources, kept_sources)
        ]
        kept_source_set = kept_sources.to(source_rows.device)
        rejected_source_set = hash_rejected_sources.to(source_rows.device)
        for diagnostic, frame_id in zip(view_diagnostics, frame_ids):
            pixel, supported, selected = projected_by_frame[frame_id]
            row_sources = prepared.source_anchor_indices.to(source_rows.device)
            rejected = selected & torch.isin(row_sources, rejected_source_set)
            inserted = selected & torch.isin(row_sources, kept_source_set)
            diagnostic["hash_rejected_pixels"] = self._pfgs360_pixel_indices(
                pixel,
                rejected.to(pixel.device),
                image_size=image_size,
            )
            diagnostic["inserted_pixels"] = self._pfgs360_pixel_indices(
                pixel,
                inserted.to(pixel.device),
                image_size=image_size,
            )

        commit_stats = self.fusion.commit_prepared_packet(
            packet,
            window_transform,
            filtered,
            evidence_update=evidence_update,
            extra_stats={
                **hash_stats,
                "pfgs360_refined_bootstrap": 0,
                "pfgs360_anchor_candidates": candidate_count,
                "pfgs360_anchor_source_supported": int(supported_union.sum().item()),
                "pfgs360_anchor_dia_selected": int(selected_union.sum().item()),
                "pfgs360_anchor_hash_rejected": int(hash_rejected_sources.numel()),
                "growth_hash_dedup_enabled": int(
                    growth_hash_dedup_enabled
                ),
            },
        )
        self.mapper._pending_pfgs360_anchor_admission = {
            "window_id": int(packet.window_id),
            "image_size": image_size,
            "views": view_diagnostics,
            "candidate": candidate_count,
            "source_view_rejected": candidate_count
            - int(supported_union.sum().item()),
            "dia_selected": int(selected_union.sum().item()),
            "hash_rejected": int(hash_rejected_sources.numel()),
            "inserted": int(commit_stats.get("inserted", 0)),
        }
        if fusion_v2_stats:
            fusion_v2_stats["fusion_v2_hash_rejected"] = float(
                hash_rejected_sources.numel()
            )
            fusion_v2_stats["fusion_v2_inserted"] = float(
                commit_stats.get("inserted", 0)
            )
        return {
            **fusion_v2_stats,
            **world_voxel_stats,
            **multiview_stats,
            "candidate": candidate_count,
            "source_view_rejected": candidate_count
            - int(supported_union.sum().item()),
            "selected": int(selected_union.sum().item()),
            "hash_rejected": int(hash_rejected_sources.numel()),
            "inserted": int(commit_stats.get("inserted", 0)),
            "anchors_before": int(commit_stats.get("anchors_before", 0)),
            "anchors_after": int(commit_stats.get("anchors_after", 0)),
        }

    def _pfgs360_multiview_admission(
        self,
        candidate_xyz: torch.Tensor,
        multiview_maps: list[dict[str, torch.Tensor]] | None,
        selected: torch.Tensor,
        settings: dict[str, Any],
    ) -> dict[str, Any]:
        """FastGS-style multi-view consistent admission of refined anchors.

        Keeps candidates on which at least ``min_votes`` views agree that the
        map is wrong (visible + high-error pixel), or that fill a coverage
        hole of a new frame.  Empty when disabled.
        """

        config = MultiViewConsistencyConfig.from_settings(settings).admission
        if not config.enabled or not multiview_maps:
            return {}
        votes, hole = fusion_v2_ops.multiview_admission_votes(
            candidate_xyz.detach(),
            list(multiview_maps),
            visibility_relative_depth=float(config.visibility_relative_depth),
            hole_alpha=float(config.hole_alpha),
        )
        keep = ((votes >= int(config.min_votes)) | hole).to(selected.device)
        considered = selected.bool()
        return {
            "_keep": keep,
            "multiview_admission_views": len(multiview_maps),
            "multiview_admission_considered": int(considered.sum().item()),
            "multiview_admission_kept": int((considered & keep).sum().item()),
            "multiview_admission_hole": int(
                (considered & hole.to(selected.device)).sum().item()
            ),
        }

    def _clear_pfgs360_moment_rows(self, rows: torch.Tensor) -> None:
        """Zero row-aligned PFGS360 Adam moments of rows rewritten in place."""

        rows_cpu = rows.detach().cpu().long().reshape(-1)
        if int(rows_cpu.numel()) == 0:
            return
        moments = dict(getattr(self.mapper, "_pfgs360_gaussian_moments", {}) or {})
        count = self.map.anchor_count()
        for state in moments.values():
            for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                value = state.get(field) if isinstance(state, dict) else None
                if torch.is_tensor(value) and value.ndim > 0 and int(value.shape[0]) == count:
                    value[rows_cpu.to(value.device)] = 0

    def _heldout_eval_enabled(self) -> bool:
        selector = self.heldout_selector
        return selector is not None and bool(getattr(selector, "enabled", False))

    def _pfgs360_growth_frame_count_ok(self, count: int) -> bool:
        # The mainline chunk adds exactly two new frames.  With held-out
        # evaluation one of them may be withheld (every_n >= 2 guarantees at
        # most one of two consecutive frames), leaving a single growth view.
        if self._heldout_eval_enabled():
            return int(count) in {1, 2}
        return int(count) == 2

    def _pfgs360_chunk_new_frame_ids(
        self,
        packet: LocalGaussianWindowPacket,
    ) -> tuple[int, int]:
        frame_ids = tuple(
            int(frame_id)
            for frame_id in packet.frame_ids[self.expected_overlap_frames :]
        )
        if len(frame_ids) != 2:
            raise RuntimeError(
                "PFGS360 refined growth requires exactly the two new chunk frames"
            )
        return frame_ids

    @staticmethod
    def _pfgs360_huber_owner_correction(
        corrections: list[torch.Tensor],
        *,
        iterations: int = 5,
    ) -> torch.Tensor:
        """Robustly average left-multiplied SE(3) owner corrections."""

        if not corrections:
            raise ValueError("Owner correction averaging requires samples")
        values = torch.stack(
            [canonicalize_c2w(value) for value in corrections],
            dim=0,
        )
        reference_rotation = values[0, :3, :3]
        initial_rotation_residual = so3_log(
            reference_rotation.transpose(0, 1).unsqueeze(0)
            @ values[:, :3, :3]
        )
        mean_rotation = reference_rotation @ so3_exp(
            initial_rotation_residual.median(dim=0).values
        )
        mean_translation = values[:, :3, 3].median(dim=0).values
        for _ in range(max(1, int(iterations))):
            rotation_residual = so3_log(
                mean_rotation.transpose(0, 1).unsqueeze(0)
                @ values[:, :3, :3]
            )
            translation_residual = (
                values[:, :3, 3] - mean_translation.unsqueeze(0)
            )
            rotation_norm = torch.linalg.norm(
                rotation_residual,
                dim=-1,
            )
            translation_norm = torch.linalg.norm(
                translation_residual,
                dim=-1,
            )

            def huber_weights(residual: torch.Tensor) -> torch.Tensor:
                median = residual.median()
                mad = (residual - median).abs().median()
                threshold = (1.5 * mad).clamp_min(1.0e-6)
                return torch.where(
                    residual <= threshold,
                    torch.ones_like(residual),
                    threshold / residual.clamp_min(1.0e-8),
                )

            weights = (
                huber_weights(rotation_norm)
                * huber_weights(translation_norm)
            ).clamp_min(1.0e-8)
            weights = weights / weights.sum().clamp_min(1.0e-8)
            rotation_step = (
                weights.unsqueeze(-1) * rotation_residual
            ).sum(dim=0)
            mean_rotation = mean_rotation @ so3_exp(rotation_step)
            mean_translation = (
                weights.unsqueeze(-1) * values[:, :3, 3]
            ).sum(dim=0)
        output = torch.eye(
            4,
            device=values.device,
            dtype=values.dtype,
        )
        output[:3, :3] = mean_rotation
        output[:3, 3] = mean_translation
        return canonicalize_c2w(output)

    def _writeback_pfgs360_owner_poses(
        self,
        *,
        optimized_frame_ids: tuple[int, ...],
    ) -> dict[str, float]:
        """Publish robust owner R/t while preserving scale and rendering."""

        if self.mapper is None or not self.chunk_first_stride_graph:
            return {
                "pose_owner_writeback_count": 0.0,
                "pose_owner_scale_max_change": 0.0,
            }
        selected = {
            int(frame_id)
            for frame_id in optimized_frame_ids
            if int(frame_id) in self.frame_pose_owner_node
            and self.mapper.refined_pose_c2w(int(frame_id)) is not None
        }
        by_owner: dict[int, list[int]] = {}
        for frame_id in sorted(selected):
            by_owner.setdefault(
                int(self.frame_pose_owner_node[frame_id]),
                [],
            ).append(frame_id)
        root = self.graph.fixed_node_id
        updated_owners: set[int] = set()
        max_scale_change = 0.0
        max_log_scale_change = 0.0
        max_effective_pose_change = 0.0
        max_effective_rotation_error = 0.0
        max_effective_translation_error = 0.0
        total_rebased_rows = 0.0
        for owner, frame_ids in sorted(by_owner.items()):
            if root is not None and int(owner) == int(root):
                continue
            if owner not in self.graph.nodes:
                raise RuntimeError(
                    f"PFGS360 pose writeback references missing owner {owner}"
                )
            old_owner = self.graph.transform(owner).detach().clone()
            old_scale, old_rotation, old_translation = sim3_components(
                old_owner
            )
            corrections: list[torch.Tensor] = []
            for frame_id in frame_ids:
                local_pose = self.frame_local_pose_in_owner[frame_id].to(
                    old_owner
                )
                canonical = apply_sim3_to_c2w(
                    old_owner,
                    local_pose,
                )
                optimized = self.mapper.refined_pose_c2w(frame_id)
                assert optimized is not None
                optimized = optimized.to(canonical)
                correction = optimized @ invert_c2w(canonical)
                corrections.append(canonicalize_c2w(correction))
            mean = self._pfgs360_huber_owner_correction(
                corrections,
                iterations=5,
            ).to(old_owner)
            # Pose writeback is SE(3)-only.  Project the composed rotation back
            # to SO(3) before rebuilding the Sim(3), otherwise float32 SVD and
            # determinant round-off can be misinterpreted as a scale update.
            new_rotation = project_rotation_to_so3(
                mean[:3, :3] @ old_rotation
            )
            new_translation = (
                mean[:3, :3] @ old_translation + mean[:3, 3]
            )
            new_owner = sim3_from_components(
                old_scale,
                new_rotation,
                new_translation,
            )
            new_scale = sim3_components(new_owner)[0]
            max_scale_change = max(
                max_scale_change,
                abs(float((new_scale - old_scale).detach().cpu())),
            )
            log_scale_change = (
                new_scale.clamp_min(torch.finfo(new_scale.dtype).eps).log()
                - old_scale.clamp_min(torch.finfo(old_scale.dtype).eps).log()
            ).abs()
            max_log_scale_change = max(
                max_log_scale_change,
                float(log_scale_change.detach().cpu()),
            )
            rebase = self.map.rebase_owner_preserving_world(
                owner,
                new_owner,
                adam_moments=self.mapper._pfgs360_gaussian_moments,
            )
            total_rebased_rows += float(
                rebase.get("owner_rows_rebased", 0.0)
            )
            self.graph.nodes[owner] = canonicalize_sim3(new_owner).detach()
            updated_owners.add(owner)

            owner_frames = [
                int(frame_id)
                for frame_id, candidate_owner in self.frame_pose_owner_node.items()
                if int(candidate_owner) == owner
                and int(frame_id) in self.mapper.pose_deltas
            ]
            for frame_id in owner_frames:
                local = self.frame_local_pose_in_owner[frame_id].to(
                    new_owner
                )
                canonical = apply_sim3_to_c2w(new_owner, local)
                pose_delta = self.mapper.pose_deltas[frame_id]
                before = pose_delta().detach().clone()
                pose_delta.rebase_preserving_effective_pose(canonical)
                after = pose_delta().detach()
                max_effective_pose_change = max(
                    max_effective_pose_change,
                    float((after - before).abs().max().detach().cpu()),
                )
                effective_error = after @ invert_c2w(before)
                rotation_error = torch.linalg.norm(
                    so3_log(effective_error[:3, :3])
                )
                # Camera-to-world translation is the camera center.  Compare
                # centers directly: the translation block of after@before^-1
                # also contains rotation-around-origin round-off and grows
                # spuriously with the global coordinate magnitude.
                translation_error = torch.linalg.norm(
                    after[:3, 3] - before[:3, 3]
                )
                max_effective_rotation_error = max(
                    max_effective_rotation_error,
                    float(rotation_error.detach().cpu()),
                )
                max_effective_translation_error = max(
                    max_effective_translation_error,
                    float(translation_error.detach().cpu()),
                )
                observation = self.mapper.observations.get(frame_id)
                if observation is not None:
                    observation.pose_c2w = canonical.detach().cpu().float()
        if updated_owners:
            self._refresh_factor_local_poses(updated_owners)
            self._refresh_geometry_updates(
                complete_snapshot=True,
                affected_node_ids=updated_owners,
                reason="pfgs360_official_owner_writeback",
            )
        # Sim(3) stores scale implicitly in a float32 3x3 block.  Reconstructing
        # the block and decomposing it again is not bit-exact, so guard the
        # scale-invariant log ratio at a tolerance still far below any
        # meaningful graph update.
        if max_log_scale_change > 1.0e-5:
            raise RuntimeError(
                "PFGS360 owner pose writeback changed graph scale: "
                f"max_abs={max_scale_change:.9g}, "
                f"max_log={max_log_scale_change:.9g}"
            )
        # A raw element-wise matrix comparison is coordinate-magnitude
        # dependent and rejects harmless float32 quantization in large scenes.
        # Check the actual SE(3) discrepancy instead.
        if (
            max_effective_rotation_error > 1.0e-4
            # Pose deltas and owner nodes are persisted in float32.  Rebasing
            # large-coordinate trajectories can therefore leave sub-millimetre
            # round-off even when the effective SE(3) pose is preserved.  Keep
            # this tolerance far below the photometric/graph motion scale while
            # avoiding false aborts from numerical quantization.
            or max_effective_translation_error > 5.0e-4
        ):
            raise RuntimeError(
                "PFGS360 owner pose writeback reapplied a photometric "
                "residual: "
                f"rotation_rad={max_effective_rotation_error:.9g}, "
                f"translation={max_effective_translation_error:.9g}, "
                f"raw_matrix={max_effective_pose_change:.9g}"
            )
        return {
            "pose_owner_writeback_count": float(len(updated_owners)),
            "pose_owner_rebased_gaussians": float(total_rebased_rows),
            "pose_owner_scale_max_change": float(max_scale_change),
            "pose_owner_log_scale_max_change": float(
                max_log_scale_change
            ),
            "pose_effective_pose_max_change": float(
                max_effective_pose_change
            ),
            "pose_effective_rotation_error_rad": float(
                max_effective_rotation_error
            ),
            "pose_effective_translation_error": float(
                max_effective_translation_error
            ),
        }

    def _pfgs360_nonkeyframe_views(
        self, host_frame_ids: tuple[int, ...] | None
    ) -> tuple[tuple[Any, torch.Tensor], ...]:
        """``(view, c2w)`` of registered non-keyframes for frozen-pose JOINT.

        ``host_frame_ids`` keeps only non-keyframes hosted by those keyframes
        (``None``: all).  Poses are resolved from the current keyframe poses
        exactly as in the final trajectory export; held-out frames are skipped.
        """

        from frontend.spherical_selfi.keyframe_gate import resolve_nonkeyframe_poses

        provider = self.nonkeyframe_records_provider
        if provider is None:
            raise RuntimeError("pfgs360.nonkeyframe_views needs the frontend non-keyframe records")
        views = getattr(self.mapper, "nonkeyframe_views", {})
        hosts = None if host_frame_ids is None else {int(value) for value in host_frame_ids}
        heldout = self._heldout_eval_enabled()
        records = {
            int(frame_id): record
            for frame_id, record in dict(provider() or {}).items()
            if int(frame_id) in views
            and not (heldout and self.heldout_selector.is_heldout(int(frame_id)))
            and (hosts is None or int(record.host_frame_id) in hosts)
        }
        poses = resolve_nonkeyframe_poses(
            records,
            base_pose=lambda value: self.mapper.refined_pose_c2w(int(value)),
            window_scale=self.window_global_scale,
        )
        return tuple((views[frame_id], poses[frame_id].float()) for frame_id in sorted(poses))

    def _pfgs360_runtime_settings(self) -> dict[str, Any]:
        """Resolve one authoritative PFGS360 optimizer configuration."""

        pfgs = dict(
            self.map_optimize_config.get("pfgs360", {}) or {}
        )
        return {
            **pfgs,
            "initial_steps": int(
                self.map_optimize_config.get("initial_steps", 1000)
            ),
            "camera_steps": int(
                self.map_optimize_config.get("camera_steps", 50)
            ),
            "joint_steps": int(
                self.map_optimize_config.get("joint_steps", 50)
            ),
            "final_finetune_steps": int(
                self.map_optimize_config.get(
                    "final_finetune_steps",
                    10000,
                )
            ),
            "finetune_topology_steps": int(
                self.map_optimize_config.get(
                    "finetune_topology_steps",
                    500,
                )
            ),
            "seed": int(self.map_optimize_config.get("seed", 123)),
            "pose_lr": float(
                self.map_optimize_config.get("pose_lr", 1.0e-3)
            ),
            "joint_pose_lr": float(
                self.map_optimize_config.get(
                    "joint_pose_lr",
                    1.0e-3,
                )
            ),
            "pose_grad_clip_value": float(
                self.map_optimize_config.get(
                    "pose_grad_clip_value",
                    1.0e-2,
                )
            ),
            "adam_eps": float(
                self.map_optimize_config.get("adam_eps", 1.0e-15)
            ),
            "xyz_lr": float(
                self.map_optimize_config.get("xyz_lr", 1.6e-4)
            ),
            "features_lr": float(
                self.map_optimize_config.get(
                    "feature_lr",
                    2.5e-3,
                )
            ),
            "sh_rest_lr": float(
                self.map_optimize_config.get(
                    "sh_rest_lr",
                    1.25e-4,
                )
            ),
            "opacity_logit_lr": float(
                self.map_optimize_config.get(
                    "opacity_lr",
                    5.0e-2,
                )
            ),
            "scaling_lr": float(
                self.map_optimize_config.get(
                    "scaling_lr",
                    5.0e-3,
                )
            ),
            "rotation_lr": float(
                self.map_optimize_config.get(
                    "rotation_lr",
                    1.0e-3,
                )
            ),
            "latter_half_sample_probability": float(
                self.map_optimize_config.get(
                    "latter_half_probability",
                    self.map_optimize_config.get(
                        "latter_half_sample_probability",
                        0.7,
                    ),
                )
            ),
        }

    def _run_final_map_refinement(self) -> dict[str, float]:
        """Sequence-end refinement with ``map_optimization.final_steps``.

        PFGS360 strategies: JOINT over every registered non-held-out frame
        (``PanoGaussianMapper.refine_pfgs360_final``); other strategies keep
        the legacy call.
        """

        if self.final_map_steps <= 0 or not self.window_order:
            return {}
        if self.map_optimization_strategy not in {"pfgs360_full_50_50", "pfgs360_official_chunkwise"}:
            return self._run_map_optimization(
                int(self.window_order[-1]), tuple(self.frame_owner_window), self.final_map_steps
            )
        frame_ids = tuple(sorted(int(value) for value in self.mapper.observations))
        if self._heldout_eval_enabled():
            frame_ids = tuple(self.heldout_selector.filter_train(frame_ids))
        settings = {
            **self._pfgs360_runtime_settings(),
            "active_owner_window_ids": tuple(int(value) for value in self.window_order),
            # map_optimization.final_sky_occluder_cleanup (default false).
            "final_sky_occluder_cleanup": bool(
                self.map_optimize_config.get("final_sky_occluder_cleanup", False)
            ),
        }
        if self.nonkeyframe_views_final:
            settings["frozen_views"] = self._pfgs360_nonkeyframe_views(None)
        if self.final_freeze_poses:
            settings["joint_freeze_poses"] = True
        return self.mapper.refine_pfgs360_final(
            frame_ids=frame_ids,
            steps=int(self.final_map_steps),
            owner_window_id=int(self.window_order[-1]),
            settings=settings,
        )

    def _run_map_optimization(self, window_id: int, frame_ids: tuple[int, ...], steps: int) -> dict[str, float]:
        if self.mapper is None or int(steps) <= 0:
            return {}
        self.mapper.optimizer = self.map.make_optimizer(
            lr=float(self.config.get("map_optimization", {}).get("lr", 2.0e-3))
        )
        # Mapper keyframes are registered by prepare_spherical_selfi_window().
        # They are durable input state, not part of the pose proposal.  Capture
        # the rollback boundary only after registration so rejecting a proposal
        # never tries to restore a pre-registration keyframe topology.
        backend_transaction = None
        if self.chunk_first_stride_graph:
            self._last_mapper_committed_state_diagnostic = None
        try:
            live_packet = self._optimization_packets.get(int(window_id))
            if live_packet is not None and not self.boundary_frame_graph:
                graph_node = (
                    self.window_anchor_nodes[int(window_id)]
                    if self.boundary_frame_graph
                    else int(window_id)
                )
                window_scale, _, _ = sim3_components(self.graph.transform(graph_node))
                for frame_index, frame_id in enumerate(live_packet.frame_ids):
                    self.mapper.set_spherical_selfi_observation_geometry(
                        int(frame_id),
                        target_depth_local=live_packet.observation.refined_depth[0, frame_index],
                        depth_scale=float(window_scale.detach().cpu()),
                        owner_window_id=int(window_id),
                        depth_confidence=(
                            live_packet.observation.confidence[0, frame_index]
                            * live_packet.finite_gaussian_mask[0, frame_index].float()
                            * live_packet.static_mask[0, frame_index].float()
                            * live_packet.geometry_consistency[0, frame_index].float()
                        ),
                        sky_mask=live_packet.sky_mask[0, frame_index],
                    )
            prepared = self.mapper.prepare_spherical_selfi_window(frame_ids)
            if prepared != len(frame_ids):
                raise RuntimeError(
                    f"window {window_id} has {prepared}/{len(frame_ids)} registered RGB observations"
                )
            if self.chunk_first_stride_graph:
                backend_transaction = self._snapshot_boundary_transaction()
            optimized_frame_ids = tuple(
                dict.fromkeys(int(frame_id) for frame_id in frame_ids)
            )
            active_owner_window_ids = self._map_optimization_window_ids(
                int(window_id)
            )
            if self.map_optimization_strategy in {
                "pfgs360_full_50_50",
                "pfgs360_official_chunkwise",
            }:
                pfgs_settings = dict(
                    self.map_optimize_config.get("pfgs360", {}) or {}
                )
                frame_scope = str(
                    pfgs_settings.get("frame_scope", "all_visited")
                ).strip().lower()
                if frame_scope == "recent_chunks":
                    # The queue has already expanded ``frame_ids`` to the
                    # unique physical frames owned by the configured recent
                    # chunk window; do not silently widen it back to the full
                    # trajectory here.
                    visited_frame_ids = tuple(
                        dict.fromkeys(int(value) for value in optimized_frame_ids)
                    )
                elif frame_scope == "all_visited":
                    visited_frame_ids = tuple(
                        sorted(int(value) for value in self.mapper.observations)
                    )
                else:
                    raise ValueError(
                        "PFGS360 frame_scope must be 'all_visited' or "
                        "'recent_chunks'"
                    )
                heldout_frame_ids: tuple[int, ...] = ()
                if self._heldout_eval_enabled():
                    # Held-out evaluation frames stay in the pose graph but
                    # never enter CAMERA/DIA/JOINT sampling, sky stages or
                    # refined-anchor growth.
                    heldout_frame_ids = tuple(
                        int(value)
                        for value in visited_frame_ids
                        if self.heldout_selector.is_heldout(int(value))
                    )
                    visited_frame_ids = self.heldout_selector.filter_train(
                        visited_frame_ids
                    )
                if not visited_frame_ids:
                    raise RuntimeError(
                        "PFGS360 recent-chunk optimization has no registered frames"
                    )
                if live_packet is None:
                    raise RuntimeError(
                        "PFGS360 refined growth requires the live chunk packet"
                    )
                gaussian_owner_window_ids = (
                    self._map_optimization_gaussian_owner_window_ids(
                        int(window_id)
                    )
                )
                new_frame_ids = self._pfgs360_chunk_new_frame_ids(live_packet)
                if self._heldout_eval_enabled():
                    new_frame_ids = self.heldout_selector.filter_train(
                        new_frame_ids
                    )
                refined_anchor_update = None
                if str(pfgs_settings.get("growth_source", "raw_depth")).strip().lower() == "refined_anchor":
                    if live_packet is None or live_packet.anchor_observation is None:
                        raise RuntimeError(
                            "Refined-anchor PFGS360 growth requires the live Refiner packet"
                        )
                    window_transform = self._window_anchor_transforms()[int(window_id)]

                    def refined_anchor_update(**kwargs):
                        return self._update_pfgs360_refined_anchors(
                            live_packet,
                            window_transform,
                            **kwargs,
                        )

                common_settings = {
                    **self._pfgs360_runtime_settings(),
                    "active_owner_window_ids": tuple(
                        gaussian_owner_window_ids
                    ),
                }
                history_frame_ids = self._photometric_history_frame_ids(int(window_id))
                if history_frame_ids:
                    common_settings["history_frame_ids"] = history_frame_ids
                if self.nonkeyframe_views_online:
                    common_settings["frozen_views"] = self._pfgs360_nonkeyframe_views(
                        tuple(int(value) for value in visited_frame_ids)
                    )
                world_voxel_settings = WorldVoxelFusionConfig.from_settings(
                    dict(self.map_optimize_config.get("pfgs360", {}) or {})
                )
                if world_voxel_settings.enabled and world_voxel_settings.max_owner_window_gap > 0:
                    common_settings["world_voxel_allowed_owner_windows"] = tuple(
                        sorted(
                            fusion_v2_ops.allowed_owner_windows(
                                int(window_id),
                                int(world_voxel_settings.max_owner_window_gap),
                                self.accepted_loop_pairs,
                            )
                        )
                    )
                if self._heldout_eval_enabled():
                    # Multi-view statistics may look at older frames; held-out
                    # frames must never inform the map.
                    common_settings["heldout_frame_ids"] = tuple(
                        int(value)
                        for value in self.mapper.observations
                        if self.heldout_selector.is_heldout(int(value))
                    )
                if (
                    self.map_optimization_strategy
                    == "pfgs360_official_chunkwise"
                ):
                    metrics = (
                        self.mapper.optimize_pfgs360_official_chunkwise(
                            window_id=int(window_id),
                            frame_ids=visited_frame_ids,
                            new_frame_ids=new_frame_ids,
                            settings=common_settings,
                            refined_anchor_update=refined_anchor_update,
                        )
                    )
                    writeback = self._writeback_pfgs360_owner_poses(
                        optimized_frame_ids=visited_frame_ids,
                    )
                    metrics.update(writeback)
                    metrics["pose_to_graph_sync_disabled"] = 0.0
                else:
                    metrics = self.mapper.optimize_pfgs360_full_50_50(
                        window_id=int(window_id),
                        frame_ids=visited_frame_ids,
                        new_frame_ids=new_frame_ids,
                        settings={
                            **common_settings,
                            "camera_steps": int(
                                self.map_optimize_config.get(
                                    "camera_steps",
                                    50,
                                )
                            ),
                            "joint_steps": int(
                                self.map_optimize_config.get(
                                    "joint_steps",
                                    50,
                                )
                            ),
                        },
                        refined_anchor_update=refined_anchor_update,
                    )
                    metrics["pose_to_graph_sync_disabled"] = 1.0
                metrics["optimized_frame_count"] = float(len(visited_frame_ids))
                metrics["new_frame_count"] = float(len(new_frame_ids))
                if self._heldout_eval_enabled():
                    metrics["heldout_excluded_frame_count"] = float(
                        len(heldout_frame_ids)
                    )
                metrics["active_chunk_count"] = float(
                    len(gaussian_owner_window_ids)
                )
                metrics["pose_frame_chunk_count"] = float(
                    len(active_owner_window_ids)
                )
                if self.map.has_skybox:
                    metrics.update(
                        self.mapper.optimize_cubemap_sky(
                            window_id=int(window_id),
                            recent_frame_ids=visited_frame_ids,
                            new_frame_ids=new_frame_ids,
                            seed=int(
                                self.map_optimize_config.get("seed", 123)
                            ),
                        )
                    )
                else:
                    metrics.update(
                        self.mapper.optimize_sky_sphere(
                            window_id=int(window_id),
                            recent_frame_ids=visited_frame_ids,
                            seed=int(
                                self.map_optimize_config.get("seed", 123)
                            ),
                            excluded_frame_ids=common_settings.get(
                                "heldout_frame_ids", ()
                            ),
                        )
                    )
                return metrics
            if self.map_optimization_strategy == "gaussian_only_staged":
                recent_frame_ids = self._map_optimization_frame_ids(
                    int(window_id)
                )
                metrics = self.mapper.optimize_spherical_selfi_staged(
                    window_id=int(window_id),
                    frame_ids=list(recent_frame_ids),
                    active_owner_window_ids=list(active_owner_window_ids),
                    settings={
                        "sample_observations_per_step": int(
                            self.map_optimize_config.get(
                                "sample_observations_per_step", 2
                            )
                        ),
                        "seed": int(self.map_optimize_config.get("seed", 123)),
                        "appearance": dict(
                            self.map_optimize_config.get("appearance", {}) or {}
                        ),
                        "geometry": dict(
                            self.map_optimize_config.get("geometry", {}) or {}
                        ),
                        "acceptance": dict(
                            self.map_optimize_config.get("acceptance", {}) or {}
                        ),
                    },
                )
                metrics["optimized_frame_count"] = float(
                    len(recent_frame_ids)
                )
                metrics["active_owner_window_count"] = float(
                    len(active_owner_window_ids)
                )
                metrics["pose_refine_enabled"] = 0.0
                metrics["photometric_only"] = 0.0
                return metrics
            if self.map_optimization_strategy == "gaussian_only_joint_3dgs":
                recent_frame_ids = self._map_optimization_frame_ids(
                    int(window_id)
                )
                metrics = self.mapper.optimize_spherical_selfi_joint_3dgs(
                    window_id=int(window_id),
                    frame_ids=list(recent_frame_ids),
                    active_owner_window_ids=list(active_owner_window_ids),
                    settings={
                        "steps": int(steps),
                        "sample_observations_per_step": int(
                            self.map_optimize_config.get(
                                "sample_observations_per_step", 2
                            )
                        ),
                        "seed": int(self.map_optimize_config.get("seed", 123)),
                        "rgb_l1_weight": float(
                            self.map_optimize_config.get("rgb_l1_weight", 0.8)
                        ),
                        "dssim_weight": float(
                            self.map_optimize_config.get("dssim_weight", 0.2)
                        ),
                        "max_rgb_worsening": float(
                            self.map_optimize_config.get(
                                "max_rgb_worsening", 0.005
                            )
                        ),
                        "xyz_lr": float(
                            self.map_optimize_config.get("xyz_lr", 5.0e-4)
                        ),
                        "feature_lr": float(
                            self.map_optimize_config.get("feature_lr", 2.0e-3)
                        ),
                        "sh_rest_lr": float(
                            self.map_optimize_config.get("sh_rest_lr", 1.0e-4)
                        ),
                        "opacity_lr": float(
                            self.map_optimize_config.get("opacity_lr", 1.0e-3)
                        ),
                        "scaling_lr": float(
                            self.map_optimize_config.get("scaling_lr", 1.0e-4)
                        ),
                        "rotation_lr": float(
                            self.map_optimize_config.get("rotation_lr", 1.0e-4)
                        ),
                    },
                )
                metrics["optimized_frame_count"] = float(
                    len(recent_frame_ids)
                )
                metrics["active_owner_window_count"] = float(
                    len(active_owner_window_ids)
                )
                metrics["pose_refine_enabled"] = 0.0
                metrics["photometric_only"] = 1.0
                return metrics
            fixed_frame_ids: list[int] = []
            settings = {
                "gaussian_lr": float(self.map_optimize_config.get("gaussian_lr", self.map_optimize_config.get("lr", 2.0e-3))),
                "separate_gaussian_lrs": bool(self.map_optimize_config.get("separate_gaussian_lrs", False)),
                "xyz_lr": float(self.map_optimize_config.get("xyz_lr", 5.0e-4)),
                "feature_lr": float(self.map_optimize_config.get("feature_lr", 2.0e-3)),
                "sh_rest_lr": float(self.map_optimize_config.get("sh_rest_lr", 1.0e-4)),
                "opacity_lr": float(self.map_optimize_config.get("opacity_lr", 1.0e-3)),
                "scaling_lr": float(self.map_optimize_config.get("scaling_lr", 1.0e-4)),
                "rotation_lr": float(self.map_optimize_config.get("rotation_lr", 1.0e-4)),
                "scale_gaussian_parameter_updates": bool(
                    self.map_optimize_config.get("scale_gaussian_parameter_updates", False)
                ),
                "pose_lr": float(self.map_optimize_config.get("pose_lr", 1.0e-3)),
                "pose_refine_enable": bool(
                    self.map_optimize_config.get("pose_refine_enable", True)
                ),
                "pose_prior_weight": (
                    0.0
                    if self.map_optimize_photometric_only
                    else float(self.map_optimize_config.get("pose_prior_weight", 0.0))
                ),
                "pose_grad_clip": float(self.map_optimize_config.get("pose_grad_clip", 1.0e-3)),
                "visible_neighbor_lr_scale": float(self.map_optimize_config.get("visible_neighbor_lr_scale", 0.1)),
                "sampler_seed": int(self.map_optimize_config.get("seed", 123)) + int(window_id),
                "fixed_pose_frame_ids": fixed_frame_ids,
                "active_owner_window_ids": active_owner_window_ids,
                "photometric_only": self.map_optimize_photometric_only,
                "optimize_skybox": self.map_optimize_skybox,
            }
            metrics = self.mapper.optimize_spherical_selfi_window(
                window_id=int(window_id),
                frame_ids=list(optimized_frame_ids),
                iters=int(steps),
                settings=settings,
                extra_loss_fn=(
                    None
                    if self.map_optimize_photometric_only
                    else lambda trainable_pose_ids: self._joint_graph_pose_loss(
                        int(window_id), trainable_pose_ids
                    )
                ),
            )
            metrics["pose_refine_enabled"] = float(settings["pose_refine_enable"])
            metrics["optimized_frame_count"] = float(len(optimized_frame_ids))
            metrics["active_owner_window_count"] = float(
                len(active_owner_window_ids)
            )
            metrics["photometric_only"] = float(
                self.map_optimize_photometric_only
            )
            if float(metrics.get("window_rollback", 0.0)) == 0.0:
                try:
                    self._synchronize_joint_optimized_window(
                        int(window_id),
                        optimized_frame_ids=optimized_frame_ids,
                    )
                except (RuntimeError, ValueError, KeyError) as exc:
                    if backend_transaction is not None:
                        self._restore_boundary_transaction(backend_transaction)
                    if self.geometry_rollback_on_failure:
                        self.mapper.rollback_spherical_selfi_window()
                    else:
                        self.mapper.commit_spherical_selfi_window()
                    metrics["steps"] = 0.0
                    metrics["window_rollback"] = 1.0
                    metrics["geometry_sync_failed"] = 1.0
                    self.mapper.stats.notes.append(
                        f"spherical-Selfi geometry synchronization rolled back: {exc!r}"
                    )
                else:
                    self.mapper.commit_spherical_selfi_window()
                    committed = self._last_mapper_committed_state_diagnostic
                    if committed:
                        metrics["committed_pose_revision"] = float(
                            committed.get(
                                "committed_revision",
                                self._pose_state_revision,
                            )
                        )
                        metrics["committed_render_views"] = float(
                            committed.get("view_count", 0)
                        )
                        metrics["committed_render_loss"] = float(
                            committed.get("mean_loss", 0.0)
                        )
                        metrics["committed_render_psnr"] = float(
                            committed.get("mean_psnr", 0.0)
                        )
                        metrics["committed_tail_render_loss"] = float(
                            committed.get("tail_mean_loss", 0.0)
                        )
            return metrics
        except SkySphereCameraBoundaryError:
            if (
                self.map_optimization_strategy
                == "pfgs360_official_chunkwise"
            ):
                raise
            if backend_transaction is not None:
                self._restore_boundary_transaction(backend_transaction)
            if self.geometry_rollback_on_failure:
                self.mapper.rollback_spherical_selfi_window()
            else:
                self.mapper.commit_spherical_selfi_window()
            raise
        except (RuntimeError, ValueError, KeyError) as exc:
            if (
                self.map_optimization_strategy
                == "pfgs360_official_chunkwise"
            ):
                raise
            if backend_transaction is not None:
                self._restore_boundary_transaction(backend_transaction)
            if self.geometry_rollback_on_failure:
                self.mapper.rollback_spherical_selfi_window()
            else:
                self.mapper.commit_spherical_selfi_window()
            self.mapper.stats.notes.append(f"spherical-Selfi map optimization skipped: {exc!r}")
            warnings.warn(
                "spherical-Selfi map optimization transaction rolled back: "
                f"{exc!r}",
                RuntimeWarning,
                stacklevel=2,
            )
            return {"steps": 0.0, "loss": 0.0, "window_rollback": 1.0}
        finally:
            self._optimization_packets.pop(int(window_id), None)

    def _joint_graph_pose_loss(self, window_id: int, trainable_pose_ids: set[int]) -> torch.Tensor:
        """Evaluate dense graph correspondences on differentiable SE(3) camera poses."""

        if self.mapper is None:
            return self.map.get_xyz.new_zeros(())
        device, dtype = self.map.get_xyz.device, self.map.get_xyz.dtype
        lambda_s2 = float(self.map_optimize_config.get("s2_loss_weight", 0.1))
        lambda_depth = float(self.map_optimize_config.get("match_depth_loss_weight", 0.01))
        costs: list[torch.Tensor] = []

        def camera_pose(frame_id: int) -> torch.Tensor | None:
            pose_delta = self.mapper.pose_deltas.get(int(frame_id))
            if pose_delta is None:
                return None
            pose = pose_delta()
            return pose if int(frame_id) in trainable_pose_ids else pose.detach()

        packet = self.packets.get(int(window_id))
        window_frames = set() if packet is None else {int(value) for value in packet.frame_ids}
        for factor in self.graph.edges:
            if not isinstance(factor, DenseSphericalFactorBlock):
                continue
            source_frame_id = factor.metadata.get("source_frame_id")
            target_frame_id = factor.metadata.get("target_frame_id")
            if source_frame_id is None or target_frame_id is None:
                continue
            if (
                int(source_frame_id) not in window_frames
                and int(target_frame_id) not in window_frames
                and int(source_frame_id) not in trainable_pose_ids
                and int(target_frame_id) not in trainable_pose_ids
            ):
                continue
            source_pose = camera_pose(int(source_frame_id))
            target_pose = camera_pose(int(target_frame_id))
            if source_pose is None or target_pose is None:
                continue
            source_scale, _, _ = sim3_components(self.graph.transform(int(factor.source)).detach())
            target_scale, _, _ = sim3_components(self.graph.transform(int(factor.target)).detach())
            source_bearing = factor.source_bearing.to(device=device, dtype=dtype)
            target_bearing = factor.target_bearing.to(device=device, dtype=dtype)
            source_depth = factor.source_depth.to(device=device, dtype=dtype) * source_scale.to(device=device, dtype=dtype)
            expected_target_depth = factor.target_depth.to(device=device, dtype=dtype) * target_scale.to(device=device, dtype=dtype)
            weight = factor.factor_weight.to(device=device, dtype=dtype).clamp_min(0.0)
            source_pose = source_pose.to(device=device, dtype=dtype)
            target_pose = target_pose.to(device=device, dtype=dtype)
            source_camera = source_bearing * source_depth[:, None]
            world = source_camera @ source_pose[:3, :3].transpose(0, 1) + source_pose[:3, 3]
            target_camera = (world - target_pose[:3, 3]) @ target_pose[:3, :3]
            predicted_depth = torch.linalg.norm(target_camera, dim=-1).clamp_min(1.0e-8)
            predicted_bearing = target_camera / predicted_depth[:, None]
            s2 = s2_log_tangent_coordinates(target_bearing, predicted_bearing)
            s2_norm = torch.linalg.norm(s2, dim=-1)
            s2_delta = torch.as_tensor(
                torch.pi * float(factor.s2_huber_delta_deg) / 180.0,
                device=device,
                dtype=dtype,
            ).clamp_min(1.0e-8)
            s2_huber = torch.where(
                s2_norm <= s2_delta,
                0.5 * s2_norm.square(),
                s2_delta * (s2_norm - 0.5 * s2_delta),
            )
            factor_loss = lambda_s2 * (weight * s2_huber).sum() / weight.sum().clamp_min(1.0e-8)
            if factor.use_depth and lambda_depth > 0.0:
                depth_residual = torch.log(predicted_depth / expected_target_depth.clamp_min(1.0e-8))
                depth_delta = depth_residual.new_tensor(0.25)
                depth_abs = depth_residual.abs()
                depth_huber = torch.where(
                    depth_abs <= depth_delta,
                    0.5 * depth_residual.square(),
                    depth_delta * (depth_abs - 0.5 * depth_delta),
                )
                factor_loss = factor_loss + lambda_depth * (
                    weight * depth_huber
                ).sum() / weight.sum().clamp_min(1.0e-8)
            costs.append(factor_loss)
        return torch.stack(costs).mean() if costs else torch.zeros((), device=device, dtype=dtype)

    def run_pending_map_optimization(self) -> dict[str, float]:
        """Run low-rate map updates after the system registered window images."""

        if not self._pending_map_optimization and not self._pending_seam_owner_windows:
            return {}
        pending = list(self._pending_map_optimization)
        self._pending_map_optimization.clear()
        last_metrics: dict[str, float] = {}
        rolled_back = False
        for window_id, frame_ids, steps in pending:
            with measure_stage(
                self.stage_profiler, int(window_id), "photometric_total"
            ):
                last_metrics = self._run_map_optimization(
                    window_id, frame_ids, steps
                )
            if self.stage_profiler is not None:
                for stage, key in (
                    ("photometric_camera", "camera_seconds"),
                    ("photometric_dia", "dia_seconds"),
                    ("photometric_joint", "joint_seconds"),
                ):
                    value = last_metrics.get(key)
                    if isinstance(value, (int, float)) and not isinstance(
                        value, bool
                    ):
                        self.stage_profiler.add(int(window_id), stage, value)
            rolled_back = rolled_back or bool(
                float(last_metrics.get("window_rollback", 0.0)) > 0.0
            )
        if self._pending_seam_owner_windows:
            seam_owners = set(self._pending_seam_owner_windows)
            self._pending_seam_owner_windows.clear()
            deduplicated = 0
            if self.loop_seam_dedup_enabled and not rolled_back:
                deduplicated = self.fusion.deduplicate_owner_neighborhood(
                    seam_owners
                )
                if deduplicated > 0 and self.mapper is not None:
                    if self.map_optimization_strategy in {
                        "pfgs360_full_50_50",
                        "pfgs360_official_chunkwise",
                    }:
                        # External seam compaction does not expose a row
                        # mapping.  Drop only Adam moments; map parameters and
                        # PFGS schedule remain intact and the next JOINT stage
                        # recreates correctly shaped state.
                        self.mapper._pfgs360_gaussian_moments = {}
                    self.mapper.optimizer = self.map.make_optimizer(
                        lr=float(
                            self.config.get("map_optimization", {}).get(
                                "lr", 2.0e-3
                            )
                        )
                    )
                    self.mapper.stats.n_anchors = self.map.anchor_count()
            last_metrics["seam_deduplicated"] = float(deduplicated)
            last_metrics["seam_refinement_rollback"] = float(rolled_back)
        return last_metrics

    def _enqueue_map_optimization(
        self,
        window_id: int,
        frame_ids: tuple[int, ...],
        steps: int,
    ) -> None:
        if int(steps) <= 0:
            return
        window = int(window_id)
        selected_frame_ids = tuple(int(value) for value in frame_ids)
        if self.map_optimize_recent_windows > 1:
            recent_frame_ids = self._map_optimization_frame_ids(window)
            if recent_frame_ids:
                selected_frame_ids = recent_frame_ids
        for index, (queued_window, queued_frames, queued_steps) in enumerate(
            self._pending_map_optimization
        ):
            if int(queued_window) == window:
                self._pending_map_optimization[index] = (
                    window,
                    tuple(
                        dict.fromkeys(
                            [int(value) for value in queued_frames]
                            + [int(value) for value in selected_frame_ids]
                        )
                    ),
                    max(int(queued_steps), int(steps)),
                )
                return
        self._pending_map_optimization.append(
            (window, selected_frame_ids, int(steps))
        )

    def _map_optimization_window_ids(self, window_id: int) -> tuple[int, ...]:
        window = int(window_id)
        try:
            index = self.window_order.index(window)
        except ValueError:
            return (window,) if window in self.packets else ()
        start = max(0, index - self.map_optimize_recent_windows + 1)
        return tuple(int(value) for value in self.window_order[start : index + 1])

    def _map_optimization_gaussian_owner_window_ids(
        self, window_id: int
    ) -> tuple[int, ...]:
        window = int(window_id)
        try:
            index = self.window_order.index(window)
        except ValueError:
            return (window,) if window in self.packets else ()
        start = max(
            0,
            index - self.map_optimize_gaussian_owner_windows + 1,
        )
        return tuple(
            int(value) for value in self.window_order[start : index + 1]
        )

    def _map_optimization_frame_ids(self, window_id: int) -> tuple[int, ...]:
        frame_ids: list[int] = []
        for selected_window in self._map_optimization_window_ids(window_id):
            packet = self._optimization_packets.get(int(selected_window))
            if packet is None:
                packet = self.packets.get(int(selected_window))
            if packet is None:
                continue
            for frame_id in packet.frame_ids:
                value = int(frame_id)
                if value not in frame_ids:
                    frame_ids.append(value)
        return tuple(frame_ids)

    def _loop_neighborhood_windows(
        self,
        accepted_loops: list[PanoramaLoopVerification],
    ) -> list[int]:
        selected: set[int] = set()
        for result in accepted_loops:
            selected.update(
                [int(result.source_window_id), int(result.target_window_id)]
            )
        if self.hierarchical_submaps_enabled:
            submap_ids = {
                int(self.window_to_submap[window_id])
                for window_id in selected
                if window_id in self.window_to_submap
            }
            expanded = {
                candidate
                for submap_id in submap_ids
                for candidate in range(
                    max(0, submap_id - self.loop_neighborhood_submap_radius),
                    min(
                        len(self.submaps),
                        submap_id + self.loop_neighborhood_submap_radius + 1,
                    ),
                )
            }
            selected.update(
                int(window_id)
                for submap_id in expanded
                for window_id in self.submaps[submap_id].window_ids
            )
        else:
            index_by_window = {
                int(window_id): index for index, window_id in enumerate(self.window_order)
            }
            for window_id in tuple(selected):
                if window_id not in index_by_window:
                    continue
                index = index_by_window[window_id]
                for offset in (-1, 1):
                    neighbor = index + offset
                    if 0 <= neighbor < len(self.window_order):
                        selected.add(int(self.window_order[neighbor]))
        return [window_id for window_id in self.window_order if int(window_id) in selected]

    def _packet_variants(
        self,
        window_id: int,
        *,
        extra_packets: tuple[LocalGaussianWindowPacket, ...] = (),
    ) -> list[LocalGaussianWindowPacket]:
        variants: list[LocalGaussianWindowPacket] = []
        for candidate in (
            self.packets.get(int(window_id)),
            self._optimization_packets.get(int(window_id)),
            self._last_full_packet,
            *extra_packets,
        ):
            if candidate is None or int(candidate.window_id) != int(window_id):
                continue
            if all(id(candidate) != id(existing) for existing in variants):
                variants.append(candidate)
        return variants

    def _refresh_factor_local_poses(self, affected_windows: set[int]) -> None:
        for factor in self.graph.edges:
            if not isinstance(factor, (DenseSphericalFactorBlock, CoincidentPanoramaFactor)):
                continue
            if self.boundary_frame_graph:
                source_window = factor.metadata.get("source_window_id")
                target_window = factor.metadata.get("target_window_id")
                if source_window is not None and int(source_window) in affected_windows:
                    factor.source_local_pose = torch.eye(
                        4,
                        device=factor.source_local_pose.device,
                        dtype=factor.source_local_pose.dtype,
                    )
                if target_window is not None and int(target_window) in affected_windows:
                    factor.target_local_pose = torch.eye(
                        4,
                        device=factor.target_local_pose.device,
                        dtype=factor.target_local_pose.dtype,
                    )
                continue
            if int(factor.source) in affected_windows:
                packet = self.packets[int(factor.source)]
                frame_id = int(factor.metadata.get("source_frame_id", packet.frame_ids[0]))
                if frame_id in packet.frame_ids:
                    factor.source_local_pose = packet.local_poses_c2w[
                        packet.frame_index(frame_id)
                    ].detach()
            if int(factor.target) in affected_windows:
                packet = self.packets[int(factor.target)]
                frame_id = int(factor.metadata.get("target_frame_id", packet.frame_ids[0]))
                if frame_id in packet.frame_ids:
                    factor.target_local_pose = packet.local_poses_c2w[
                        packet.frame_index(frame_id)
                    ].detach()

    def _validate_pose_round_trip(
        self,
        transform: torch.Tensor,
        local_pose: torch.Tensor,
        global_pose: torch.Tensor,
        *,
        frame_id: int,
        window_id: int,
    ) -> None:
        if not self.geometry_validation_enabled:
            return
        reconstructed = apply_sim3_to_c2w(transform.to(local_pose), local_pose)
        if not bool(torch.isfinite(reconstructed).all()):
            raise RuntimeError(f"non-finite Sim(3) pose round-trip for window={window_id} frame={frame_id}")
        if not torch.allclose(
            reconstructed,
            global_pose.to(reconstructed),
            atol=self.geometry_tolerance,
            rtol=self.geometry_tolerance,
        ):
            error = float((reconstructed - global_pose.to(reconstructed)).abs().max().detach().cpu())
            raise RuntimeError(
                f"Sim(3) pose round-trip failed for window={window_id} frame={frame_id}: max_error={error:.3e}"
            )

    def _synchronize_joint_optimized_window(
        self,
        window_id: int,
        *,
        optimized_frame_ids: tuple[int, ...] | None = None,
    ) -> None:
        """Transactionally rebase optimized SE(3) poses while graph scale stays authoritative."""

        if self.chunk_first_stride_graph:
            self._synchronize_chunk_stride_optimized_window(
                window_id,
                optimized_frame_ids=optimized_frame_ids,
            )
            return
        if self.boundary_frame_graph:
            self._synchronize_boundary_optimized_window(window_id)
            return
        if self.mapper is None or int(window_id) not in self.packets:
            return
        packet = self.packets[int(window_id)]
        optimized_by_frame: dict[int, torch.Tensor] = {}
        for frame_id in packet.frame_ids:
            pose = self.mapper.refined_pose_c2w(int(frame_id))
            if pose is None:
                raise RuntimeError(f"missing optimized pose for frame {frame_id}")
            if tuple(pose.shape) != (4, 4) or not bool(torch.isfinite(pose).all()):
                raise RuntimeError(f"invalid optimized pose for frame {frame_id}")
            optimized_by_frame[int(frame_id)] = canonicalize_c2w(pose.float())

        old_nodes = {node: value.clone() for node, value in self.graph.nodes.items()}
        geometry_snapshot = dict(self._geometry_updates)
        affected_windows = {
            int(owner)
            for frame_id in optimized_by_frame
            for owner in self.frame_windows.get(int(frame_id), {int(window_id)})
        }
        packet_snapshots = {
            id(variant): (
                variant,
                variant.local_poses_c2w.clone(),
                variant.observation,
            )
            for owner in affected_windows
            for variant in self._packet_variants(owner)
        }

        try:
            self.graph.nodes = {
                int(node): canonicalize_sim3(transform)
                for node, transform in self.graph.nodes.items()
            }
            current_sim3 = self.graph.transform(int(window_id))
            scale, _, _ = sim3_components(current_sim3)
            anchor_pose = optimized_by_frame[int(packet.frame_ids[0])].to(current_sim3)
            rebased = sim3_from_components(
                scale,
                anchor_pose[:3, :3],
                anchor_pose[:3, 3],
            )
            self.graph.nodes[int(window_id)] = rebased.detach()

            for owner in affected_windows:
                transform = self.graph.transform(owner)
                for variant in self._packet_variants(owner):
                    local_poses = variant.local_poses_c2w.clone()
                    changed = False
                    for frame_id, global_pose in optimized_by_frame.items():
                        if frame_id not in variant.frame_ids:
                            continue
                        index = variant.frame_index(frame_id)
                        local = rebase_c2w_to_sim3_anchor(
                            transform.to(local_poses), global_pose.to(local_poses)
                        )
                        if owner == int(window_id) and index == 0:
                            local = torch.eye(4, device=local.device, dtype=local.dtype)
                        self._validate_pose_round_trip(
                            transform,
                            local,
                            global_pose,
                            frame_id=frame_id,
                            window_id=owner,
                        )
                        local_poses[index] = local
                        changed = True
                    if changed:
                        variant.local_poses_c2w = local_poses.detach()
                        variant.observation = variant.observation.with_geometry(
                            poses_c2w=local_poses.unsqueeze(0).to(variant.observation.poses_c2w)
                        )

            self._refresh_factor_local_poses(affected_windows)
            graph_reference = {node: value.clone() for node, value in self.graph.nodes.items()}
            active = self.window_order[-self.recent_optimization_windows :]
            graph_result = self.graph.optimize(active)
            if not torch.isfinite(torch.tensor(graph_result.final_objective)):
                raise RuntimeError("graph optimization produced a non-finite objective")
            if graph_result.final_objective > graph_result.initial_objective + 1.0e-10:
                raise RuntimeError("graph optimization increased its robust objective")
            self.fusion.apply_owner_corrections(graph_reference, self.graph.nodes)
            self._refresh_geometry_updates()
        except Exception:
            self.graph.nodes = {node: value.clone() for node, value in old_nodes.items()}
            self._geometry_updates = geometry_snapshot
            for variant, local_poses, observation in packet_snapshots.values():
                variant.local_poses_c2w = local_poses
                variant.observation = observation
            self._refresh_factor_local_poses(affected_windows)
            raise

    def _synchronize_chunk_packet_variants(
        self,
        affected_windows: set[int],
        *,
        extra_packets: tuple[LocalGaussianWindowPacket, ...] = (),
        revision: int | None = None,
    ) -> int:
        """Make every retained packet mirror the canonical rigid segments."""

        window_transforms = self._window_anchor_transforms()
        synchronized = 0
        for window_id in sorted(int(value) for value in affected_windows):
            if window_id not in window_transforms:
                continue
            owner_transform = window_transforms[window_id]
            for variant in self._packet_variants(
                window_id,
                extra_packets=extra_packets,
            ):
                local_poses = variant.local_poses_c2w.detach().clone()
                changed = False
                for index, frame_id in enumerate(variant.frame_ids):
                    frame = int(frame_id)
                    owner_node = self.frame_pose_owner_node.get(frame)
                    canonical_local = self.frame_local_pose_in_owner.get(frame)
                    if (
                        owner_node is None
                        or canonical_local is None
                        or int(owner_node) not in self.graph.nodes
                    ):
                        continue
                    global_pose = apply_sim3_to_c2w(
                        self.graph.transform(int(owner_node)).to(canonical_local),
                        canonical_local,
                    )
                    local_poses[index] = canonicalize_c2w(
                        rebase_c2w_to_sim3_anchor(
                            owner_transform.to(global_pose),
                            global_pose,
                        )
                    ).to(local_poses)
                    changed = True
                if changed:
                    variant.local_poses_c2w = local_poses.detach()
                    variant.observation = variant.observation.with_geometry(
                        poses_c2w=local_poses.unsqueeze(0).to(
                            variant.observation.poses_c2w
                        )
                    )
                    if variant.anchor_observation is not None:
                        variant.anchor_observation = replace(
                            variant.anchor_observation,
                            local_poses_c2w=local_poses.unsqueeze(0).to(
                                variant.anchor_observation.local_poses_c2w
                            ),
                        )
                    if revision is not None:
                        variant.metadata["canonical_pose_revision"] = int(
                            revision
                        )
                    synchronized += 1
        return synchronized

    def _pose_state_affected_sets(
        self,
        affected_node_ids: set[int],
        *,
        affected_submap_ids: set[int] | None = None,
        extra_packets: tuple[LocalGaussianWindowPacket, ...] = (),
    ) -> tuple[set[int], set[int], set[int], set[int]]:
        nodes = {int(value) for value in affected_node_ids}
        submaps = {
            int(value) for value in (affected_submap_ids or set())
        }
        windows: set[int] = set()
        for submap_id, record in self.submaps.items():
            if (
                int(submap_id) in submaps
                or not nodes.isdisjoint(
                    int(value) for value in record.boundary_node_ids
                )
            ):
                submaps.add(int(submap_id))
                nodes.update(int(value) for value in record.boundary_node_ids)
                windows.update(int(value) for value in record.window_ids)
        frames = {
            int(frame_id)
            for frame_id, owner in self.frame_pose_owner_node.items()
            if int(owner) in nodes
        }
        for frame_id in frames:
            windows.update(
                int(value) for value in self.frame_windows.get(frame_id, set())
            )
        windows.update(
            int(window_id)
            for window_id, anchor_node in self.window_anchor_nodes.items()
            if int(anchor_node) in nodes
        )
        for packet in extra_packets:
            windows.add(int(packet.window_id))
            frames.update(
                int(frame_id)
                for frame_id in packet.frame_ids
                if int(frame_id) in self.frame_pose_owner_node
                and int(frame_id) in self.frame_local_pose_in_owner
            )
        for window_id in tuple(windows):
            submap_id = self.window_to_submap.get(int(window_id))
            if submap_id is not None:
                submaps.add(int(submap_id))
        return nodes, frames, windows, submaps

    def _canonical_frame_global_poses(
        self,
        frame_ids: set[int],
    ) -> dict[int, torch.Tensor]:
        poses: dict[int, torch.Tensor] = {}
        for frame_id in sorted(int(value) for value in frame_ids):
            owner_node = self.frame_pose_owner_node.get(frame_id)
            local_pose = self.frame_local_pose_in_owner.get(frame_id)
            if (
                owner_node is None
                or local_pose is None
                or int(owner_node) not in self.graph.nodes
            ):
                raise RuntimeError(
                    f"Frame {frame_id} has no complete canonical pose state"
                )
            pose = apply_sim3_to_c2w(
                self.graph.transform(int(owner_node)).to(local_pose),
                local_pose,
            )
            if not bool(torch.isfinite(pose).all()):
                raise RuntimeError(
                    f"Frame {frame_id} has a non-finite canonical pose"
                )
            poses[frame_id] = pose.detach().clone()
        return poses

    def _refresh_affected_submap_local_geometry(
        self,
        submap_ids: set[int],
    ) -> None:
        if not self.hierarchical_submaps_enabled:
            return
        for submap_id in sorted(int(value) for value in submap_ids):
            if submap_id in self.submaps:
                self._update_submap_local_geometry(submap_id)

    def _synchronize_mapper_pose_cache(
        self,
        frame_global_poses: dict[int, torch.Tensor],
        *,
        revision: int,
    ) -> int:
        if self.mapper is None or not frame_global_poses:
            return 0
        apply_state = getattr(
            self.mapper,
            "apply_canonical_pose_state",
            None,
        )
        if not callable(apply_state):
            return 0
        applied = apply_state(
            frame_global_poses,
            revision=int(revision),
        )
        for frame_id in frame_global_poses:
            if (
                int(frame_id) in getattr(self.mapper, "pose_deltas", {})
                or int(frame_id) in getattr(self.mapper, "observations", {})
            ):
                self._mapper_pose_revision_by_frame[int(frame_id)] = int(
                    revision
                )
        return int(applied)

    def _pose_state_consistency_report(
        self,
        candidate: PoseStateCandidate,
        *,
        extra_packets: tuple[LocalGaussianWindowPacket, ...] = (),
    ) -> PoseStateConsistencyReport:
        matrix_errors: list[float] = []
        rotation_errors: list[float] = []
        center_errors: list[float] = []
        submap_errors: list[float] = []
        lazy_owner_errors: list[float] = []
        mapper_errors: list[float] = []
        non_finite_count = 0
        revision_mismatch_count = 0
        packet_variant_count = 0
        submap_transform_count = 0
        lazy_owner_count = 0
        mapper_pose_count = 0

        def matrix_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
            nonlocal non_finite_count
            actual_value = actual.detach().to(expected)
            expected_value = expected.detach()
            if not bool(torch.isfinite(actual_value).all()) or not bool(
                torch.isfinite(expected_value).all()
            ):
                non_finite_count += 1
                return float("inf")
            return float(
                (actual_value - expected_value).abs().max().detach().cpu()
            )

        for window_id in candidate.affected_window_ids:
            window_transform = candidate.window_transforms.get(int(window_id))
            if window_transform is None:
                continue
            for packet in self._packet_variants(
                int(window_id),
                extra_packets=extra_packets,
            ):
                packet_variant_count += 1
                if int(
                    packet.metadata.get("canonical_pose_revision", -1)
                ) != int(candidate.revision):
                    revision_mismatch_count += 1
                packet_poses = packet.global_poses(
                    window_transform.to(packet.local_poses_c2w)
                )
                for index, frame_id in enumerate(packet.frame_ids):
                    expected = candidate.frame_global_poses.get(int(frame_id))
                    if expected is None:
                        continue
                    actual = packet_poses[index]
                    matrix_errors.append(matrix_error(actual, expected))
                    rotation_errors.append(
                        self._pose_state_rotation_error_deg(
                            actual[:3, :3].to(expected),
                            expected[:3, :3],
                        )
                    )
                    center_errors.append(
                        float(
                            torch.linalg.norm(
                                actual[:3, 3].to(expected)
                                - expected[:3, 3]
                            )
                            .detach()
                            .cpu()
                        )
                    )

        if self.hierarchical_submaps_enabled:
            assert self.submap_graph is not None
            for submap_id in candidate.affected_submap_ids:
                if (
                    int(submap_id) not in self.submaps
                    or int(submap_id) not in self.submap_graph.nodes
                ):
                    continue
                record = self.submaps[int(submap_id)]
                submap_transform = self.submap_graph.transform(int(submap_id))
                for node_id, local in record.local_boundary_transforms.items():
                    if int(node_id) not in self.graph.nodes:
                        continue
                    reconstructed = submap_transform.to(local) @ local
                    submap_errors.append(
                        matrix_error(
                            reconstructed,
                            self.graph.transform(int(node_id)),
                        )
                    )
                    submap_transform_count += 1
                for window_id, local in record.local_window_transforms.items():
                    anchor_node = self.window_anchor_nodes.get(int(window_id))
                    if anchor_node is None or int(anchor_node) not in self.graph.nodes:
                        continue
                    reconstructed = submap_transform.to(local) @ local
                    submap_errors.append(
                        matrix_error(
                            reconstructed,
                            self.graph.transform(int(anchor_node)),
                        )
                    )
                    submap_transform_count += 1

        lazy_current = self.map._lazy_owner_current_transforms
        for window_id, expected in candidate.window_transforms.items():
            current = lazy_current.get(int(window_id))
            if current is None:
                continue
            lazy_owner_errors.append(matrix_error(current, expected))
            lazy_owner_count += 1

        if self.mapper is not None and callable(
            getattr(self.mapper, "apply_canonical_pose_state", None)
        ):
            mapper_observations = getattr(self.mapper, "observations", {})
            refined_pose = getattr(self.mapper, "refined_pose_c2w", None)
            canonical_pose = getattr(self.mapper, "canonical_pose_c2w", None)
            for frame_id, expected in candidate.frame_global_poses.items():
                observation = mapper_observations.get(int(frame_id))
                refined = (
                    refined_pose(int(frame_id))
                    if callable(refined_pose)
                    else None
                )
                if observation is None and refined is None:
                    continue
                mapper_pose_count += 1
                if refined is not None:
                    if (
                        self.map_optimization_strategy
                        in {
                            "pfgs360_full_50_50",
                            "pfgs360_official_chunkwise",
                        }
                        and callable(canonical_pose)
                    ):
                        canonical = canonical_pose(int(frame_id))
                        if canonical is not None:
                            mapper_errors.append(matrix_error(canonical, expected))
                        if not bool(torch.isfinite(refined).all()):
                            non_finite_count += 1
                    else:
                        mapper_errors.append(matrix_error(refined, expected))
                if observation is not None:
                    mapper_errors.append(
                        matrix_error(observation.pose_c2w, expected)
                    )
                    if int(observation.pose_revision) != int(
                        candidate.revision
                    ):
                        revision_mismatch_count += 1
                if int(
                    self._mapper_pose_revision_by_frame.get(
                        int(frame_id), -1
                    )
                ) != int(candidate.revision):
                    revision_mismatch_count += 1

        max_matrix = max(matrix_errors, default=0.0)
        max_rotation = max(rotation_errors, default=0.0)
        max_center = max(center_errors, default=0.0)
        max_submap = max(submap_errors, default=0.0)
        max_lazy = max(lazy_owner_errors, default=0.0)
        max_mapper = max(mapper_errors, default=0.0)
        # Absolute matrix-entry tolerances scale with the pose magnitude: the
        # float32 round trip of a Sim(3) with entries ~10 already reaches
        # ~1e-5 (Holo Indoor_016 submap check: 1.013e-5 at |entry| 11.8),
        # while genuine state divergence is orders of magnitude larger.
        magnitude = max(
            (
                float(value.detach().abs().max().cpu())
                for value in (
                    *candidate.window_transforms.values(),
                    *candidate.frame_global_poses.values(),
                )
                if torch.is_tensor(value) and int(value.numel()) > 0
            ),
            default=0.0,
        )
        tolerance = 1.0e-5 * max(1.0, magnitude)
        accepted = bool(
            non_finite_count == 0
            and revision_mismatch_count == 0
            and max_matrix <= tolerance
            and max_rotation <= 1.0e-4
            and max_center <= tolerance
            and max_submap <= tolerance
            and max_lazy <= tolerance
            and max_mapper <= tolerance
        )
        reason = "accepted"
        if non_finite_count:
            reason = "non_finite_pose_state"
        elif revision_mismatch_count:
            reason = "pose_revision_mismatch"
        elif not accepted:
            reason = "pose_round_trip_mismatch"
        return PoseStateConsistencyReport(
            candidate_revision=int(candidate.revision),
            committed_revision=int(self._pose_state_revision),
            accepted=accepted,
            frame_count=len(candidate.frame_global_poses),
            packet_variant_count=packet_variant_count,
            submap_transform_count=submap_transform_count,
            lazy_owner_count=lazy_owner_count,
            mapper_pose_count=mapper_pose_count,
            max_matrix_error=max_matrix,
            max_rotation_error_deg=max_rotation,
            max_center_error=max_center,
            max_submap_matrix_error=max_submap,
            max_lazy_owner_matrix_error=max_lazy,
            max_mapper_matrix_error=max_mapper,
            non_finite_count=non_finite_count,
            revision_mismatch_count=revision_mismatch_count,
            reason=reason,
        )

    def _materialize_pose_state_candidate(
        self,
        *,
        affected_node_ids: set[int],
        old_window_transforms: dict[int, torch.Tensor],
        reason: str,
        affected_submap_ids: set[int] | None = None,
        extra_packets: tuple[LocalGaussianWindowPacket, ...] = (),
    ) -> tuple[
        PoseStateCandidate,
        PoseStateConsistencyReport,
        dict[str, int],
    ]:
        self._apply_pending_keyframe_frame_locals()
        nodes, frames, windows, submaps = self._pose_state_affected_sets(
            affected_node_ids,
            affected_submap_ids=affected_submap_ids,
            extra_packets=extra_packets,
        )
        revision = max(
            int(self._geometry_revision),
            int(self._pose_state_revision),
        ) + 1
        self._refresh_affected_submap_local_geometry(submaps)
        all_window_transforms = self._window_anchor_transforms()
        missing_windows = windows.difference(all_window_transforms)
        if missing_windows:
            raise RuntimeError(
                "Canonical pose candidate is missing window transforms: "
                f"{sorted(missing_windows)}"
            )
        frame_global_poses = self._canonical_frame_global_poses(frames)
        packet_variant_count = self._synchronize_chunk_packet_variants(
            windows,
            extra_packets=extra_packets,
            revision=revision,
        )
        candidate = PoseStateCandidate(
            revision=revision,
            reason=str(reason),
            affected_node_ids=tuple(sorted(nodes)),
            affected_frame_ids=tuple(sorted(frames)),
            affected_window_ids=tuple(sorted(windows)),
            affected_submap_ids=tuple(sorted(submaps)),
            frame_global_poses=frame_global_poses,
            window_transforms={
                int(window_id): all_window_transforms[int(window_id)].clone()
                for window_id in windows
            },
            packet_variant_count=packet_variant_count,
        )
        correction = (
            self.fusion.apply_owner_corrections(
                old_window_transforms,
                all_window_transforms,
            )
            if self._owner_transforms_changed(
                old_window_transforms,
                all_window_transforms,
            )
            else {"moved": 0, "deduplicated": 0}
        )
        self._synchronize_mapper_pose_cache(
            frame_global_poses,
            revision=revision,
        )
        report = self._pose_state_consistency_report(
            candidate,
            extra_packets=extra_packets,
        )
        self._last_pose_state_diagnostic = report.as_diagnostics()
        if not report.accepted:
            magnitude = max(
                (
                    float(value.detach().abs().max().cpu())
                    for value in (
                        *candidate.window_transforms.values(),
                        *candidate.frame_global_poses.values(),
                    )
                ),
                default=0.0,
            )
            raise RuntimeError(
                "Canonical pose-state consistency failed: "
                f"{report.reason}; matrix={report.max_matrix_error:.3e}, "
                f"rotation={report.max_rotation_error_deg:.3e}deg, "
                f"center={report.max_center_error:.3e}, "
                f"submap={report.max_submap_matrix_error:.3e}, "
                f"lazy_owner={report.max_lazy_owner_matrix_error:.3e}, "
                f"mapper={report.max_mapper_matrix_error:.3e}, "
                f"max_abs_entry={magnitude:.3e}, "
                f"revision_mismatches={report.revision_mismatch_count}"
            )
        self._pose_state_revision = int(revision)
        for window_id in windows:
            self._window_pose_revision[int(window_id)] = int(revision)
        report = replace(report, committed_revision=int(revision))
        self._last_pose_state_diagnostic = report.as_diagnostics()
        self._last_pose_state_diagnostic["transaction_committed"] = True
        return candidate, report, correction

    def _committed_mapper_render_diagnostics(
        self,
        frame_ids: set[int],
        *,
        revision: int,
    ) -> dict[str, Any]:
        """Render the map after owner/camera state has reached one revision."""

        if self.mapper is None:
            return {
                "enabled": False,
                "candidate_revision": int(revision),
                "committed_revision": int(self._pose_state_revision),
                "reason": "mapper_unavailable",
            }
        render_diagnostic = getattr(
            self.mapper,
            "render_keyframe_diagnostic",
            None,
        )
        if not callable(render_diagnostic):
            return {
                "enabled": False,
                "candidate_revision": int(revision),
                "committed_revision": int(self._pose_state_revision),
                "reason": "mapper_render_diagnostic_unavailable",
            }
        rows: list[dict[str, Any]] = []
        started = time.perf_counter()
        for frame_id in sorted(int(value) for value in frame_ids):
            diagnostic = render_diagnostic(frame_id)
            if diagnostic is None:
                continue
            owner_node = self.frame_pose_owner_node.get(frame_id)
            rows.append(
                {
                    "frame_id": frame_id,
                    "pose_owner_node_id": (
                        None if owner_node is None else int(owner_node)
                    ),
                    "is_segment_tail": bool(
                        owner_node is not None and int(owner_node) != frame_id
                    ),
                    "loss": float(diagnostic.loss),
                    "psnr": float(diagnostic.psnr),
                    "anchor_count": int(diagnostic.anchor_count),
                }
            )
        losses = [float(row["loss"]) for row in rows]
        psnrs = [float(row["psnr"]) for row in rows]
        tail_rows = [row for row in rows if bool(row["is_segment_tail"])]
        return {
            "enabled": True,
            "candidate_revision": int(revision),
            "committed_revision": int(self._pose_state_revision),
            "view_count": len(rows),
            "tail_view_count": len(tail_rows),
            "mean_loss": (
                sum(losses) / len(losses) if losses else 0.0
            ),
            "mean_psnr": (
                sum(psnrs) / len(psnrs) if psnrs else 0.0
            ),
            "tail_mean_loss": (
                sum(float(row["loss"]) for row in tail_rows)
                / len(tail_rows)
                if tail_rows
                else 0.0
            ),
            "render_seconds": float(time.perf_counter() - started),
            "per_frame": rows,
            "reason": "committed_pose_owner_state",
        }

    def _synchronize_chunk_stride_optimized_window_impl(
        self,
        window_id: int,
        *,
        optimized_frame_ids: tuple[int, ...] | None = None,
    ) -> None:
        """Validate and publish one mapper pose proposal to canonical segments."""

        if self.mapper is None or int(window_id) not in self.packets:
            return
        packet = self.packets[int(window_id)]
        selected_frame_ids = (
            tuple(int(value) for value in packet.frame_ids)
            if optimized_frame_ids is None
            else tuple(dict.fromkeys(int(value) for value in optimized_frame_ids))
        )
        optimized_by_frame: dict[int, torch.Tensor] = {}
        for frame_id in selected_frame_ids:
            pose = self.mapper.refined_pose_c2w(int(frame_id))
            if pose is None:
                raise RuntimeError(f"missing optimized pose for frame {frame_id}")
            if tuple(pose.shape) != (4, 4) or not bool(torch.isfinite(pose).all()):
                raise RuntimeError(f"invalid optimized pose for frame {frame_id}")
            if int(frame_id) not in self.frame_pose_owner_node:
                raise RuntimeError(
                    f"frame {frame_id} has no canonical chunk-stride owner"
                )
            optimized_by_frame[int(frame_id)] = canonicalize_c2w(pose.float())

        affected_nodes = {
            int(self.frame_pose_owner_node[int(frame_id)])
            for frame_id in optimized_by_frame
        }
        affected_factors = tuple(
            factor
            for factor in self.graph.edges
            if getattr(factor, "edge_type", "")
            in {
                "chunk_stride_dense_spherical",
                "chunk_skip_dense_spherical",
            }
            and (
                int(factor.source) in affected_nodes
                or int(factor.target) in affected_nodes
            )
        )
        sequential_factors = tuple(
            factor
            for factor in affected_factors
            if factor.edge_type == "chunk_stride_dense_spherical"
        )
        skip_factors = tuple(
            factor
            for factor in affected_factors
            if factor.edge_type == "chunk_skip_dense_spherical"
        )
        sequence_before = float(
            self.graph.objective(factors=sequential_factors).detach().cpu()
        )
        skip_before = float(
            self.graph.objective(factors=skip_factors).detach().cpu()
        )
        old_window_transforms = self._window_anchor_transforms()

        # Node scales remain graph-owned.  The mapper proposes only global
        # SE(3) R/t; both frames in each rigid segment are then reconstructed
        # from the same canonical owner node.
        for owner in sorted(affected_nodes):
            if owner not in optimized_by_frame:
                continue
            current = self.graph.transform(owner)
            scale, _, _ = sim3_components(current)
            pose = optimized_by_frame[owner].to(current)
            self.graph.nodes[owner] = sim3_from_components(
                scale,
                pose[:3, :3],
                pose[:3, 3],
            ).detach()
        for frame_id, global_pose in optimized_by_frame.items():
            owner = int(self.frame_pose_owner_node[frame_id])
            owner_transform = self.graph.transform(owner)
            if frame_id == owner:
                local_pose = torch.eye(
                    4,
                    device=owner_transform.device,
                    dtype=owner_transform.dtype,
                )
            else:
                local_pose = rebase_c2w_to_sim3_anchor(
                    owner_transform,
                    global_pose.to(owner_transform),
                )
            self._validate_pose_round_trip(
                owner_transform,
                local_pose,
                global_pose,
                frame_id=frame_id,
                window_id=window_id,
            )
            self.frame_local_pose_in_owner[frame_id] = local_pose.detach().clone()

        sequence_after = float(
            self.graph.objective(factors=sequential_factors).detach().cpu()
        )
        skip_after = float(
            self.graph.objective(factors=skip_factors).detach().cpu()
        )
        sequence_ratio = sequence_after / max(sequence_before, 1.0e-12)
        skip_ratio = skip_after / max(skip_before, 1.0e-12)
        holdout = self._chunk_stride_holdout_diagnostics(
            affected_node_ids=affected_nodes
        )
        if (
            not math.isfinite(sequence_after)
            or not math.isfinite(skip_after)
        ):
            raise RuntimeError(
                "mapper pose proposal produced a non-finite graph objective: "
                f"sequence_ratio={sequence_ratio:.6f}, "
                f"skip_ratio={skip_ratio:.6f}"
            )
        candidate, report, _ = self._materialize_pose_state_candidate(
            affected_node_ids=affected_nodes,
            old_window_transforms=old_window_transforms,
            reason="mapper_pose_candidate",
        )
        self._last_mapper_committed_state_diagnostic = (
            self._committed_mapper_render_diagnostics(
                set(candidate.affected_frame_ids),
                revision=int(candidate.revision),
            )
        )
        self._last_mapper_committed_state_diagnostic[
            "pose_state_consistency"
        ] = report.as_diagnostics()
        self._last_mapper_committed_state_diagnostic[
            "geometric_quality_diagnostics"
        ] = {
            "quality_gating_enabled": False,
            "sequence_objective_before": sequence_before,
            "sequence_objective_after": sequence_after,
            "sequence_objective_ratio": sequence_ratio,
            "skip_objective_before": skip_before,
            "skip_objective_after": skip_after,
            "skip_objective_ratio": skip_ratio,
            "holdout": holdout,
        }
        self._refresh_geometry_updates(
            complete_snapshot=True,
            affected_node_ids=affected_nodes,
            reason="mapper_pose_transaction_commit",
        )

    def _synchronize_chunk_stride_optimized_window(
        self,
        window_id: int,
        *,
        optimized_frame_ids: tuple[int, ...] | None = None,
    ) -> None:
        transaction = self._snapshot_boundary_transaction()
        try:
            self._synchronize_chunk_stride_optimized_window_impl(
                window_id,
                optimized_frame_ids=optimized_frame_ids,
            )
        except Exception:
            self._restore_boundary_transaction(transaction)
            raise

    def _synchronize_boundary_optimized_window(self, window_id: int) -> None:
        """Synchronize global render-optimized poses with boundary nodes and packets."""

        if self.mapper is None or int(window_id) not in self.packets:
            return
        packet = self.packets[int(window_id)]
        optimized_by_frame: dict[int, torch.Tensor] = {}
        for frame_id in packet.frame_ids:
            pose = self.mapper.refined_pose_c2w(int(frame_id))
            if pose is None:
                raise RuntimeError(f"missing optimized pose for frame {frame_id}")
            if tuple(pose.shape) != (4, 4) or not bool(torch.isfinite(pose).all()):
                raise RuntimeError(f"invalid optimized pose for frame {frame_id}")
            optimized_by_frame[int(frame_id)] = canonicalize_c2w(pose.float())

        affected_windows = {
            int(owner)
            for frame_id in optimized_by_frame
            for owner in self.frame_windows.get(int(frame_id), {int(window_id)})
        }
        old_nodes = {node: value.clone() for node, value in self.graph.nodes.items()}
        geometry_snapshot = dict(self._geometry_updates)
        packet_snapshots = {
            id(variant): (variant, variant.local_poses_c2w.clone(), variant.observation)
            for owner in affected_windows
            for variant in self._packet_variants(owner)
        }
        factor_snapshots = {
            id(factor): (
                factor,
                factor.source_local_pose.clone(),
                factor.target_local_pose.clone(),
            )
            for factor in self.graph.edges
            if isinstance(factor, (DenseSphericalFactorBlock, CoincidentPanoramaFactor))
        }

        try:
            # The graph/map feedback loop crosses a float32 matrix boundary.
            # Retract every node before using R.T as R^-1 so numerical shear
            # cannot accumulate from one window to the next.
            self.graph.nodes = {
                int(node): canonicalize_sim3(transform)
                for node, transform in self.graph.nodes.items()
            }
            # Boundary-node scale remains the Sim(3) gauge authority; render BA
            # contributes only the optimized global SE(3) rotation/translation.
            for frame_id, global_pose in optimized_by_frame.items():
                if int(frame_id) not in self.graph.nodes:
                    continue
                current = self.graph.transform(int(frame_id))
                scale, _, _ = sim3_components(current)
                pose = global_pose.to(current)
                self.graph.nodes[int(frame_id)] = sim3_from_components(
                    scale,
                    pose[:3, :3],
                    pose[:3, 3],
                ).detach()

            for owner in affected_windows:
                anchor_node = self.window_anchor_nodes[int(owner)]
                transform = self.graph.transform(anchor_node)
                for variant in self._packet_variants(owner):
                    local_poses = variant.local_poses_c2w.clone()
                    changed = False
                    for frame_id, global_pose in optimized_by_frame.items():
                        if frame_id not in variant.frame_ids:
                            continue
                        index = variant.frame_index(frame_id)
                        local = rebase_c2w_to_sim3_anchor(
                            transform.to(local_poses), global_pose.to(local_poses)
                        )
                        if int(frame_id) == int(anchor_node):
                            local = torch.eye(4, device=local.device, dtype=local.dtype)
                        self._validate_pose_round_trip(
                            transform,
                            local,
                            global_pose,
                            frame_id=frame_id,
                            window_id=owner,
                        )
                        local_poses[index] = local
                        changed = True
                    if changed:
                        variant.local_poses_c2w = local_poses.detach()
                        variant.observation = variant.observation.with_geometry(
                            poses_c2w=local_poses.unsqueeze(0).to(
                                variant.observation.poses_c2w
                            )
                        )

            self._refresh_factor_local_poses(affected_windows)
            if self.hierarchical_submaps_enabled:
                for submap_id in {
                    self.window_to_submap[owner]
                    for owner in affected_windows
                    if owner in self.window_to_submap
                }:
                    self._update_submap_local_geometry(submap_id)
            # The graph BA cadence stays governed by optimization_start_nodes /
            # optimization_interval_edges.  Synchronization itself must not turn
            # the configured periodic graph BA into an every-window solve.
            self._refresh_geometry_updates()
        except Exception:
            self.graph.nodes = {node: value.clone() for node, value in old_nodes.items()}
            self._geometry_updates = geometry_snapshot
            for variant, local_poses, observation in packet_snapshots.values():
                variant.local_poses_c2w = local_poses
                variant.observation = observation
            for factor, source_pose, target_pose in factor_snapshots.values():
                factor.source_local_pose = source_pose
                factor.target_local_pose = target_pose
            raise

    @staticmethod
    def _canonical_loop_pair(result: PanoramaLoopVerification) -> tuple[int, int]:
        return tuple(sorted((int(result.source_window_id), int(result.target_window_id))))

    def _materialize_loop_pose_factor(
        self,
        measurement: LoopPoseMeasurement,
    ) -> Sim3GraphEdge | CoincidentPanoramaFactor:
        """Convert a verified backend-neutral measurement into a graph factor."""

        if measurement.kind == "sim3":
            assert measurement.measurement_target_to_source is not None
            assert measurement.information_diag is not None
            information = measurement.information_diag
            if self.normalize_dense_information_by_count:
                count = max(
                    1.0,
                    float(
                        measurement.metadata.get(
                            "verified_num_matches",
                            measurement.metadata.get("num_matches", 1.0),
                        )
                    ),
                )
                information = information * (
                    self.dense_information_reference_count / count
                )
            return Sim3GraphEdge(
                source=int(measurement.source),
                target=int(measurement.target),
                measurement_target_to_source=measurement.measurement_target_to_source,
                information_diag=information,
                edge_type=measurement.edge_type,
                robust_delta=measurement.robust_delta,
                dcs_phi=measurement.dcs_phi,
                metadata=dict(measurement.metadata),
            )
        assert measurement.source_local_pose is not None
        assert measurement.target_local_pose is not None
        assert measurement.measured_source_to_target_rotation is not None
        center_weight = float(measurement.center_weight)
        rotation_weight = float(measurement.rotation_weight)
        if self.normalize_dense_information_by_count:
            count = max(
                1.0,
                float(
                    measurement.metadata.get(
                        "verified_num_matches",
                        measurement.metadata.get("num_matches", 1.0),
                    )
                ),
            )
            normalization = self.dense_information_reference_count / count
            center_weight *= normalization
            rotation_weight *= normalization
        return CoincidentPanoramaFactor(
            source=int(measurement.source),
            target=int(measurement.target),
            source_local_pose=measurement.source_local_pose,
            target_local_pose=measurement.target_local_pose,
            measured_source_to_target_rotation=measurement.measured_source_to_target_rotation,
            center_weight=center_weight,
            rotation_weight=rotation_weight,
            robust_delta=float(measurement.robust_delta),
            edge_type=measurement.edge_type,
            dcs_phi=measurement.dcs_phi,
            metadata=dict(measurement.metadata),
        )

    def _materialize_dense_loop_factor(
        self,
        measurement: DenseSphericalLoopMeasurement,
    ) -> DenseSphericalFactorBlock:
        factor = DenseSphericalFactorBlock(
            source=int(measurement.source),
            target=int(measurement.target),
            source_local_pose=measurement.source_local_pose,
            target_local_pose=measurement.target_local_pose,
            source_bearing=measurement.source_bearing,
            target_bearing=measurement.target_bearing,
            source_depth=measurement.source_depth,
            target_depth=measurement.target_depth,
            factor_weight=measurement.factor_weight,
            depth_factor_weight=float(measurement.depth_factor_weight),
            s2_huber_delta_deg=float(measurement.s2_huber_delta_deg),
            use_depth=bool(measurement.use_depth),
            robust_delta=float(measurement.robust_delta),
            edge_type=measurement.edge_type,
            dcs_phi=measurement.dcs_phi,
            **self._dense_factor_information_options(),
            metadata=dict(measurement.metadata),
        )
        return self._attach_localization(
            factor,
            [
                self._part_localization(
                    measurement, int(measurement.source_depth.numel()), swapped=False
                )
            ],
        )

    def _loop_path_consistency(
        self,
        result: PanoramaLoopVerification,
        *,
        source_node: int,
        target_node: int,
        graph: GlobalSim3FactorGraph | None = None,
        measurement: LoopPoseMeasurement | None = None,
        depth_reference: float | None = None,
    ) -> tuple[bool, dict[str, float | str]]:
        """Compare a verified loop measurement with the graph's current path."""

        factor = result.factor if measurement is None else measurement
        if factor is None:
            return False, {"reason": "missing_loop_summary_factor"}
        active_graph = self.graph if graph is None else graph
        source_transform = active_graph.transform(source_node)
        target_transform = active_graph.transform(target_node).to(source_transform)
        if factor.kind == "sim3":
            assert factor.measurement_target_to_source is not None
            predicted = sim3_inverse(source_transform) @ target_transform
            error = sim3_inverse(factor.measurement_target_to_source.to(predicted)) @ predicted
            tangent = sim3_log(error)
            translation = float(tangent[:3].norm().detach().cpu())
            rotation = float(tangent[3:6].norm().detach().cpu())
            log_scale = abs(float(tangent[6].detach().cpu()))
        elif factor.kind == "coincident":
            assert factor.source_local_pose is not None
            assert factor.target_local_pose is not None
            assert factor.measured_source_to_target_rotation is not None
            source_pose = factor.source_local_pose.to(source_transform)
            target_pose = factor.target_local_pose.to(source_transform)
            source_center = apply_sim3(source_transform, source_pose[:3, 3])
            target_center = apply_sim3(target_transform, target_pose[:3, 3])
            _, source_rotation, _ = sim3_components(source_transform)
            _, target_rotation, _ = sim3_components(target_transform)
            predicted_rotation = (
                source_rotation @ source_pose[:3, :3]
            ).transpose(0, 1) @ (target_rotation @ target_pose[:3, :3])
            measured = factor.measured_source_to_target_rotation.to(predicted_rotation)
            rotation_error = measured.transpose(0, 1) @ predicted_rotation
            rotation = float(sim3_log(sim3_from_components(
                rotation_error.new_tensor(1.0), rotation_error, rotation_error.new_zeros(3)
            ))[3:6].norm().detach().cpu())
            translation = float((target_center - source_center).norm().detach().cpu())
            log_scale = 0.0
        diagnostics: dict[str, float | str] = {
            "translation_error": translation,
            "rotation_error_deg": math.degrees(rotation),
            "log_scale_error": log_scale,
        }
        max_translation = self.loop_path_max_translation
        max_rotation = self.loop_path_max_rotation
        if self.loop_commit_gate == "chi2":
            # Scale-normalised translation gate and an AMB3R-style rotation
            # drift budget that grows with sqrt(#windows between loop ends).
            if depth_reference is not None and math.isfinite(depth_reference) and depth_reference > 0.0:
                max_translation = self.loop_chi2_path_translation_ratio * float(depth_reference)
            window_gap = abs(int(result.target_window_id) - int(result.source_window_id))
            max_rotation = math.radians(
                self.loop_chi2_rotation_budget_deg * math.sqrt(max(1, window_gap))
            )
            diagnostics.update(
                {
                    "depth_reference": float("nan") if depth_reference is None else float(depth_reference),
                    "max_translation": float(max_translation),
                    "max_rotation_deg": math.degrees(max_rotation),
                    "window_gap": int(window_gap),
                }
            )
        accepted = (
            math.isfinite(translation)
            and math.isfinite(rotation)
            and math.isfinite(log_scale)
            and translation <= max_translation
            and rotation <= max_rotation
            and log_scale <= self.loop_path_max_log_scale
        )
        diagnostics["reason"] = "accepted" if accepted else "path_inconsistent"
        return accepted, diagnostics

    @staticmethod
    def _compose_submap_local_pose(
        window_to_submap: torch.Tensor,
        camera_to_window: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        """Compose a window-local SE(3) pose with a local Sim(3) gauge."""

        scale, rotation, translation = sim3_components(window_to_submap)
        pose = camera_to_window.to(window_to_submap)
        composed = torch.eye(4, device=pose.device, dtype=pose.dtype)
        composed[:3, :3] = rotation @ pose[:3, :3]
        composed[:3, 3] = scale * (rotation @ pose[:3, 3]) + translation
        return composed, float(scale.detach().cpu())

    def _loop_measurement_for_submaps(
        self,
        result: PanoramaLoopVerification,
    ) -> LoopPoseMeasurement | None:
        measurement = result.factor
        if measurement is None:
            return None
        source_window = int(result.source_window_id)
        target_window = int(result.target_window_id)
        source_submap = self.window_to_submap.get(source_window)
        target_submap = self.window_to_submap.get(target_window)
        if source_submap is None or target_submap is None or source_submap == target_submap:
            return None
        source_local = self.submaps[source_submap].local_window_transforms[source_window]
        target_local = self.submaps[target_submap].local_window_transforms[target_window].to(source_local)
        if measurement.kind == "sim3":
            assert measurement.measurement_target_to_source is not None
            assert measurement.information_diag is not None
            submap_measurement = (
                source_local
                @ measurement.measurement_target_to_source.to(source_local)
                @ sim3_inverse(target_local)
            )
            return LoopPoseMeasurement(
                kind="sim3",
                source=int(source_submap),
                target=int(target_submap),
                edge_type=measurement.edge_type,
                measurement_target_to_source=submap_measurement,
                information_diag=measurement.information_diag,
                robust_delta=measurement.robust_delta,
                dcs_phi=measurement.dcs_phi,
                metadata=dict(measurement.metadata),
            )
        assert measurement.source_local_pose is not None
        assert measurement.target_local_pose is not None
        assert measurement.measured_source_to_target_rotation is not None
        source_pose, _ = self._compose_submap_local_pose(
            source_local, measurement.source_local_pose
        )
        target_pose, _ = self._compose_submap_local_pose(
            target_local, measurement.target_local_pose
        )
        return LoopPoseMeasurement(
            kind="coincident",
            source=int(source_submap),
            target=int(target_submap),
            edge_type=measurement.edge_type,
            source_local_pose=source_pose,
            target_local_pose=target_pose,
            measured_source_to_target_rotation=measurement.measured_source_to_target_rotation,
            center_weight=measurement.center_weight,
            rotation_weight=measurement.rotation_weight,
            robust_delta=measurement.robust_delta,
            dcs_phi=measurement.dcs_phi,
            metadata=dict(measurement.metadata),
        )

    def _loop_measurement_for_boundary_nodes(
        self,
        result: PanoramaLoopVerification,
    ) -> LoopPoseMeasurement | None:
        measurement = result.factor
        if measurement is None:
            return None
        source = self.window_anchor_nodes.get(int(result.source_window_id))
        target = self.window_anchor_nodes.get(int(result.target_window_id))
        if source is None or target is None or int(source) == int(target):
            return None
        values = {
            "kind": measurement.kind,
            "source": int(source),
            "target": int(target),
            "edge_type": measurement.edge_type,
            "robust_delta": measurement.robust_delta,
            "dcs_phi": measurement.dcs_phi,
            "metadata": dict(measurement.metadata),
        }
        if measurement.kind == "sim3":
            return LoopPoseMeasurement(
                **values,
                measurement_target_to_source=measurement.measurement_target_to_source,
                information_diag=measurement.information_diag,
            )
        return LoopPoseMeasurement(
            **values,
            source_local_pose=measurement.source_local_pose,
            target_local_pose=measurement.target_local_pose,
            measured_source_to_target_rotation=(
                measurement.measured_source_to_target_rotation
            ),
            center_weight=measurement.center_weight,
            rotation_weight=measurement.rotation_weight,
        )

    def _merge_loop_submap_dense_factors(
        self,
        result: PanoramaLoopVerification,
    ) -> DenseSphericalFactorBlock | None:
        source_window = int(result.source_window_id)
        target_window = int(result.target_window_id)
        source_submap = self.window_to_submap.get(source_window)
        target_submap = self.window_to_submap.get(target_window)
        if source_submap is None or target_submap is None or source_submap == target_submap:
            return None
        source_local = self.submaps[source_submap].local_window_transforms[source_window]
        target_local = self.submaps[target_submap].local_window_transforms[target_window].to(source_local)
        source_bearing_parts: list[torch.Tensor] = []
        target_bearing_parts: list[torch.Tensor] = []
        source_depth_parts: list[torch.Tensor] = []
        target_depth_parts: list[torch.Tensor] = []
        weight_parts: list[torch.Tensor] = []
        source_pose_reference: torch.Tensor | None = None
        target_pose_reference: torch.Tensor | None = None
        reference: DenseSphericalLoopMeasurement | None = None
        use_depth = False
        localization_parts: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ] = []
        for factor in result.dense_factors:
            if int(factor.source) == source_window and int(factor.target) == target_window:
                source_bearing, target_bearing = factor.source_bearing, factor.target_bearing
                source_depth, target_depth = factor.source_depth, factor.target_depth
                source_pose_raw, target_pose_raw = factor.source_local_pose, factor.target_local_pose
                swapped = False
            elif int(factor.source) == target_window and int(factor.target) == source_window:
                source_bearing, target_bearing = factor.target_bearing, factor.source_bearing
                source_depth, target_depth = factor.target_depth, factor.source_depth
                source_pose_raw, target_pose_raw = factor.target_local_pose, factor.source_local_pose
                swapped = True
            else:
                continue
            localization_parts.append(
                self._part_localization(
                    factor, int(factor.source_depth.numel()), swapped=swapped
                )
            )
            source_pose, source_scale = self._compose_submap_local_pose(
                source_local, source_pose_raw
            )
            target_pose, target_scale = self._compose_submap_local_pose(
                target_local, target_pose_raw
            )
            if source_pose_reference is None:
                source_pose_reference = source_pose
                target_pose_reference = target_pose
            elif not (
                torch.allclose(source_pose_reference, source_pose, atol=1.0e-4, rtol=1.0e-4)
                and torch.allclose(target_pose_reference, target_pose, atol=1.0e-4, rtol=1.0e-4)
            ):
                raise ValueError("Bidirectional loop blocks disagree on their submap-local frame poses")
            source_bearing_parts.append(source_bearing)
            target_bearing_parts.append(target_bearing)
            source_depth_parts.append(source_depth * source_scale)
            target_depth_parts.append(target_depth * target_scale)
            weight_parts.append(factor.factor_weight)
            reference = factor
            use_depth = use_depth or bool(factor.use_depth)
        if reference is None or source_pose_reference is None or target_pose_reference is None:
            return None
        source_bearing = torch.cat(source_bearing_parts, dim=0)
        target_bearing = torch.cat([value.to(source_bearing) for value in target_bearing_parts], dim=0)
        source_depth = torch.cat([value.to(source_bearing) for value in source_depth_parts], dim=0)
        target_depth = torch.cat([value.to(source_bearing) for value in target_depth_parts], dim=0)
        weight = torch.cat([value.to(source_bearing) for value in weight_parts], dim=0)
        metadata = dict(result.metadata)
        metadata.update(
            {
                "source_window_id": source_window,
                "target_window_id": target_window,
                "source_submap_id": int(source_submap),
                "target_submap_id": int(target_submap),
                "num_matches": int(source_depth.numel()),
                "hierarchical_submap_factor": True,
            }
        )
        submap_factor = DenseSphericalFactorBlock(
            source=int(source_submap),
            target=int(target_submap),
            source_local_pose=source_pose_reference,
            target_local_pose=target_pose_reference,
            source_bearing=source_bearing,
            target_bearing=target_bearing,
            source_depth=source_depth,
            target_depth=target_depth,
            factor_weight=weight,
            depth_factor_weight=float(reference.depth_factor_weight),
            s2_huber_delta_deg=float(reference.s2_huber_delta_deg),
            use_depth=use_depth,
            robust_delta=float(reference.robust_delta),
            edge_type="submap_loop_dense_spherical",
            dcs_phi=reference.dcs_phi,
            **self._dense_factor_information_options(),
            metadata=metadata,
        )
        return self._attach_localization(submap_factor, localization_parts)

    @staticmethod
    def _reject_loop_result(
        result: PanoramaLoopVerification,
        reason: str,
        **metadata: Any,
    ) -> None:
        result.accepted = False
        result.reason = str(reason)
        result.metadata.update(metadata)

    def _loop_depth_reference(
        self,
        result: PanoramaLoopVerification,
        *,
        submap_frame: bool,
    ) -> float:
        """Median loop-match depth in the loop graph's source-node units."""

        depths = [
            torch.cat([factor.source_depth.reshape(-1), factor.target_depth.reshape(-1).to(factor.source_depth)])
            for factor in result.dense_factors
        ]
        if not depths:
            value = result.metadata.get("median_match_depth")
            median = float(value) if value is not None else float("nan")
        else:
            merged = torch.cat([value.detach().float().cpu() for value in depths])
            merged = merged[torch.isfinite(merged) & (merged > 0.0)]
            median = float(merged.median()) if int(merged.numel()) else float("nan")
        if submap_frame and math.isfinite(median):
            source_window = int(result.source_window_id)
            submap_id = self.window_to_submap.get(source_window)
            if submap_id is not None:
                local = self.submaps[submap_id].local_window_transforms.get(source_window)
                if local is not None:
                    median *= float(sim3_components(local)[0].detach().cpu())
        return median

    def _loop_chi2_commit_ok(
        self,
        graph_result: Sim3GraphOptimizeResult,
        factors: list[DenseSphericalFactorBlock | Sim3GraphEdge | CoincidentPanoramaFactor],
        records: list[dict[str, Any]],
        *,
        graph: GlobalSim3FactorGraph,
        pre_nodes: dict[int, torch.Tensor],
    ) -> tuple[bool, dict[str, Any]]:
        """Post-convergence chi-square consistency gate for loop transactions.

        Instead of bounding the growth of the non-loop objective (which a real
        large-drift loop must increase), each loop is tested in the information
        metric of a calibrated noise model: its converged Sim(3)/coincident
        residual must satisfy ``r^T Sigma^-1 r <= chi2_dof(p)``, its dense S2
        residual median must be small, and the applied relative-rotation
        correction must respect an AMB3R-style ``deg / sqrt(window gap)`` budget.
        """

        graph_converged = bool(graph_result.accepted) or graph_result.reason in {
            "converged_gradient",
            "converged_step",
        }
        objective_ok = (
            math.isfinite(graph_result.final_objective)
            and graph_result.final_objective <= graph_result.initial_objective + 1.0e-9
        )
        scales = [
            float(factor.metadata.get("dcs_scale", 1.0))
            for factor in factors
            if factor.dcs_phi is not None
        ]
        minimum_scale = min(scales, default=1.0)
        accepted = bool(graph_converged and objective_ok)
        if self.loop_chi2_min_dcs_scale > 0.0 and minimum_scale < self.loop_chi2_min_dcs_scale:
            accepted = False
        loops: list[dict[str, Any]] = []
        for record in records:
            pose_factor = record["pose_factor"]
            depth_reference = float(record["depth_reference"])
            source_node = int(pose_factor.source)
            target_node = int(pose_factor.target)
            source_transform = graph.transform(source_node)
            target_transform = graph.transform(target_node).to(source_transform)
            with torch.no_grad():
                residual, _ = GlobalSim3FactorGraph._factor_residual(
                    pose_factor, source_transform, target_transform
                )
            residual = residual.detach().double().cpu()
            translation_sigma = self.loop_chi2_translation_sigma_ratio * (
                depth_reference if math.isfinite(depth_reference) and depth_reference > 0.0 else 1.0
            )
            sigma = [translation_sigma] * 3 + [self.loop_chi2_rotation_sigma] * 3
            if isinstance(pose_factor, Sim3GraphEdge):
                sigma.append(self.loop_chi2_log_scale_sigma)
            sigma_tensor = residual.new_tensor(sigma)
            dof = int(sigma_tensor.numel())
            chi_square = float(((residual / sigma_tensor) ** 2).sum())
            threshold = chi_square_quantile(self.loop_chi2_probability, dof)
            dense_medians = []
            for dense in record["dense_factors"]:
                with torch.no_grad():
                    dense_residual, _ = GlobalSim3FactorGraph._factor_residual(
                        dense,
                        graph.transform(int(dense.source)),
                        graph.transform(int(dense.target)).to(source_transform),
                    )
                count = int(dense.source_depth.numel())
                angular = dense_residual[: 2 * count].reshape(count, 2).norm(dim=-1)
                if count:
                    dense_medians.append(math.degrees(float(angular.median().detach().cpu())))
            dense_median = max(dense_medians, default=0.0)
            before_source = pre_nodes.get(source_node, source_transform)
            before_target = pre_nodes.get(target_node, target_transform)
            _, rotation_source_before, _ = sim3_components(before_source)
            _, rotation_target_before, _ = sim3_components(before_target.to(before_source))
            _, rotation_source_after, _ = sim3_components(source_transform)
            _, rotation_target_after, _ = sim3_components(target_transform)
            relative_before = rotation_source_before.transpose(0, 1) @ rotation_target_before
            relative_after = rotation_source_after.transpose(0, 1) @ rotation_target_after.to(
                rotation_source_after
            )
            change = relative_before.transpose(0, 1).to(relative_after) @ relative_after
            correction_deg = math.degrees(
                float(
                    torch.atan2(
                        0.5
                        * torch.stack(
                            [
                                change[2, 1] - change[1, 2],
                                change[0, 2] - change[2, 0],
                                change[1, 0] - change[0, 1],
                            ]
                        ).norm(),
                        (0.5 * (change.trace() - 1.0)).clamp(-1.0, 1.0),
                    )
                    .detach()
                    .cpu()
                )
            )
            window_gap = max(1, int(record["window_gap"]))
            correction_budget = self.loop_chi2_rotation_budget_deg * math.sqrt(window_gap)
            chi_square_ok = math.isfinite(chi_square) and chi_square <= threshold
            dense_ok = (
                self.loop_chi2_max_dense_median_residual_deg <= 0.0
                or dense_median <= self.loop_chi2_max_dense_median_residual_deg
            )
            correction_ok = math.isfinite(correction_deg) and correction_deg <= correction_budget
            loop_ok = bool(chi_square_ok and dense_ok and correction_ok)
            accepted = accepted and loop_ok
            loops.append(
                {
                    "source_window_id": int(record["source_window_id"]),
                    "target_window_id": int(record["target_window_id"]),
                    "chi_square": chi_square,
                    "chi_square_dof": dof,
                    "chi_square_threshold": threshold,
                    "chi_square_ok": bool(chi_square_ok),
                    "depth_reference": depth_reference,
                    "dense_median_residual_deg": dense_median,
                    "dense_ok": bool(dense_ok),
                    "rotation_correction_deg": correction_deg,
                    "rotation_correction_budget_deg": correction_budget,
                    "rotation_correction_ok": bool(correction_ok),
                    "window_gap": window_gap,
                    "accepted": loop_ok,
                }
            )
        return accepted, {
            "gate": "chi2",
            "probability": self.loop_chi2_probability,
            "graph_converged": bool(graph_converged),
            "objective_non_increasing": bool(objective_ok),
            "minimum_dcs_scale": float(minimum_scale),
            "loops": loops,
        }

    def _innovation_chain_order(self) -> list[int]:
        """Odometry-chain node order of the graph used for Sigma_pred."""

        if self.boundary_frame_graph:
            return [int(node) for node in self.boundary_node_order]
        return [int(window_id) for window_id in self.window_order]

    def _innovation_propagator(self) -> innovation_ops.ChainCovariancePropagator:
        return innovation_ops.ChainCovariancePropagator(
            self.graph,
            self.loop_innovation_config,
            node_order=self._innovation_chain_order(),
        )

    def _loop_measurement_covariance(
        self,
        result: PanoramaLoopVerification,
        measurement: LoopPoseMeasurement,
        *,
        depth_reference_global: float,
    ) -> torch.Tensor:
        """``Sigma_meas`` of a window-level loop pose measurement.

        Sim(3): WLS covariance of ``x_src ~ M x_tgt`` over the verified inlier
        correspondences (right perturbation of ``M``, i.e. the residual
        coordinates of ``Log(M^-1 T_s^-1 T_t)``) plus the systematic floor.
        Coincident centres: configured centre/rotation noise (global units).
        """

        assert self.factor_whitener is not None
        cfg = self.loop_innovation_config
        if measurement.kind != "sim3":
            translation = float(cfg["coincident_translation_depth_ratio"]) * float(
                depth_reference_global
            )
            rotation = math.radians(float(cfg["coincident_rotation_deg"]))
            return torch.diag(
                torch.tensor([translation**2] * 3 + [rotation**2] * 3, dtype=torch.float64)
            )
        assert measurement.measurement_target_to_source is not None
        source_window = int(result.source_window_id)
        target_window = int(result.target_window_id)
        source_points: list[torch.Tensor] = []
        target_points: list[torch.Tensor] = []
        target_depths: list[torch.Tensor] = []
        for part in result.dense_factors:
            if int(part.source) == source_window and int(part.target) == target_window:
                source_pose, target_pose = part.source_local_pose, part.target_local_pose
                source_bearing, target_bearing = part.source_bearing, part.target_bearing
                source_depth, target_depth = part.source_depth, part.target_depth
            elif int(part.source) == target_window and int(part.target) == source_window:
                source_pose, target_pose = part.target_local_pose, part.source_local_pose
                source_bearing, target_bearing = part.target_bearing, part.source_bearing
                source_depth, target_depth = part.target_depth, part.source_depth
            else:
                continue
            source_camera = source_bearing.double() * source_depth.double().reshape(-1, 1)
            target_camera = target_bearing.double() * target_depth.double().reshape(-1, 1).to(source_camera)
            source_pose_d = source_pose.double().to(source_camera)
            target_pose_d = target_pose.double().to(source_camera)
            source_points.append(source_camera @ source_pose_d[:3, :3].T + source_pose_d[:3, 3])
            target_points.append(target_camera @ target_pose_d[:3, :3].T + target_pose_d[:3, 3])
            target_depths.append(target_depth.double().reshape(-1).to(source_camera))
        measurement_transform = measurement.measurement_target_to_source.double()
        if not source_points or sum(int(value.shape[0]) for value in source_points) < 8:
            # No inlier geometry: the systematic floor alone (conservative
            # only through the chain term) is the best available model.
            depth = float(depth_reference_global)
            return torch.diag(
                torch.tensor(
                    [(self.whitening_config.translation_depth_ratio * depth) ** 2] * 3
                    + [self.whitening_config.rotation_sigma**2] * 3
                    + [self.whitening_config.log_scale_sigma**2],
                    dtype=torch.float64,
                )
            )
        source_all = torch.cat(source_points, dim=0)
        target_all = torch.cat([value.to(source_all) for value in target_points], dim=0)
        depth_all = torch.cat([value.to(source_all) for value in target_depths], dim=0)
        depth_all = depth_all[torch.isfinite(depth_all) & (depth_all > 0.0)]
        target_depth_reference = float(depth_all.median()) if int(depth_all.numel()) else 1.0
        covariance, _, stats = self.factor_whitener.sim3_measurement_sqrt_information(
            source_all,
            target_all,
            measurement_transform.to(source_all),
            None,
            depth_reference=target_depth_reference,
        )
        result.metadata.setdefault("innovation_measurement_fit", stats)
        return covariance.double()

    def _loop_innovation_gate(
        self,
        result: PanoramaLoopVerification,
        *,
        propagator: innovation_ops.ChainCovariancePropagator,
    ) -> tuple[bool, dict[str, Any]]:
        """Pre-fit chi-square of a window-level loop measurement on the chain graph."""

        measurement = result.factor
        if measurement is None:
            return False, {"reason": "missing_loop_summary_factor"}
        source_window = int(result.source_window_id)
        target_window = int(result.target_window_id)
        transforms = self._window_anchor_transforms()
        if self.boundary_frame_graph:
            source_node = self.window_anchor_nodes.get(source_window)
            target_node = self.window_anchor_nodes.get(target_window)
        else:
            source_node, target_node = source_window, target_window
        if (
            source_node is None
            or target_node is None
            or source_window not in transforms
            or target_window not in transforms
        ):
            return False, {"reason": "missing_loop_graph_endpoint"}
        return self._innovation_check(
            result,
            source_node=int(source_node),
            target_node=int(target_node),
            source_transform=transforms[source_window],
            target_transform=transforms[target_window],
            propagator=propagator,
        )

    def _innovation_check(
        self,
        result: PanoramaLoopVerification,
        *,
        source_node: int,
        target_node: int,
        source_transform: torch.Tensor,
        target_transform: torch.Tensor,
        propagator: innovation_ops.ChainCovariancePropagator,
    ) -> tuple[bool, dict[str, Any]]:
        """Innovation chi-square of ``result.factor`` between two chain nodes."""

        measurement = result.factor
        if measurement is None:
            return False, {"reason": "missing_loop_summary_factor"}
        source_transform = source_transform.double()
        target_transform = target_transform.double().to(source_transform)
        depth_local = self._loop_depth_reference(result, submap_frame=False)
        if not math.isfinite(depth_local) or depth_local <= 0.0:
            depth_local = 1.0
        depth_global = depth_local * float(
            sim3_components(source_transform)[0].detach().cpu()
        )
        try:
            chain = propagator.covariance(
                int(source_node), int(target_node), depth_reference=depth_global
            )
        except KeyError:
            return False, {"reason": "loop_endpoint_not_on_chain"}
        measurement_covariance = self._loop_measurement_covariance(
            result, measurement, depth_reference_global=depth_global
        )
        probability = float(self.loop_innovation_config["probability"])
        if measurement.kind == "sim3":
            assert measurement.measurement_target_to_source is not None
            test = innovation_ops.sim3_innovation_test(
                measurement.measurement_target_to_source,
                measurement_covariance,
                source_transform,
                target_transform,
                chain,
                probability=probability,
                se3_only=bool(self.loop_se3_only),
            )
        else:
            factor = self._materialize_loop_pose_factor(measurement)
            test = innovation_ops.factor_innovation_test(
                self.graph,
                factor,
                measurement_covariance,
                chain,
                source_transform=source_transform,
                target_transform=target_transform,
                probability=probability,
            )
        diagnostics = test.diagnostics()
        diagnostics.update(
            {
                "gate": "innovation",
                "kind": measurement.kind,
                "depth_reference_global": float(depth_global),
                "measurement_sigma_trace": float(
                    measurement_covariance.diagonal().sum().clamp_min(0.0).sqrt()
                ),
            }
        )
        result.metadata["innovation_measurement_sigma_diag"] = [
            math.sqrt(max(float(value), 0.0)) for value in measurement_covariance.diagonal()
        ]
        self._loop_measurement_covariances[id(result)] = measurement_covariance
        return bool(test.accepted), diagnostics

    def _whitened_loop_pose_factor(
        self,
        result: PanoramaLoopVerification,
        measurement: LoopPoseMeasurement,
        factor: Sim3GraphEdge | CoincidentPanoramaFactor,
        *,
        submap_frame: bool,
    ) -> Sim3GraphEdge | CoincidentPanoramaFactor:
        """Attach the loop measurement covariance to an inserted Sim(3) loop factor."""

        if not isinstance(factor, Sim3GraphEdge) or self.factor_whitener is None:
            return factor
        covariance = self._loop_measurement_covariances.get(id(result))
        if covariance is None:
            transforms = self._window_anchor_transforms()
            source_transform = transforms.get(int(result.source_window_id))
            depth_local = self._loop_depth_reference(result, submap_frame=False)
            if not math.isfinite(depth_local) or depth_local <= 0.0:
                depth_local = 1.0
            scale = (
                1.0
                if source_transform is None
                else float(sim3_components(source_transform)[0].detach().cpu())
            )
            covariance = self._loop_measurement_covariance(
                result, result.factor, depth_reference_global=depth_local * scale
            )
        covariance = covariance.double()
        if submap_frame:
            # M_sub = A M B^-1 with B the target window's submap-local
            # transform: right perturbations map by Ad(B).
            target_submap = self.window_to_submap.get(int(result.target_window_id))
            if target_submap is not None:
                local = self.submaps[int(target_submap)].local_window_transforms.get(
                    int(result.target_window_id)
                )
                if local is not None:
                    adjoint = sim3_adjoint(local).double()
                    covariance = adjoint @ covariance @ adjoint.T
        from .factor_whitening import covariance_sqrt_information

        factor.sqrt_information = covariance_sqrt_information(covariance).to(
            factor.measurement_target_to_source.dtype
        )
        factor.metadata["unified_whitening"] = True
        return factor

    # ------------------------------------------------------------------
    # AMB3R-style submap pose graph (amb3r_backend; default off)
    # ------------------------------------------------------------------

    def _amb3r_reject(self, result: PanoramaLoopVerification | None, reason: str, **metadata: Any) -> None:
        counts = self._amb3r_stats["rejections"]
        counts[reason] = int(counts.get(reason, 0)) + 1
        if result is not None:
            self._reject_loop_result(result, f"amb3r_{reason}", amb3r=_json_safe(metadata))

    def _amb3r_window_packet(
        self, window_id: int, pending: dict[int, LocalGaussianWindowPacket]
    ) -> LocalGaussianWindowPacket | None:
        packet = self.packets.get(int(window_id))
        if packet is None:
            packet = pending.get(int(window_id))
        return packet

    def _amb3r_submap_frames(
        self, submap_id: int, pending: dict[int, LocalGaussianWindowPacket]
    ) -> dict[int, tuple[int, int]]:
        """``frame_id -> (window_id, index)`` for every frame of a submap."""

        record = self.submaps[int(submap_id)]
        windows = [int(value) for value in record.window_ids]
        frames: dict[int, tuple[int, int]] = {}
        for window_id in windows:
            packet = self._amb3r_window_packet(window_id, pending)
            if packet is None:
                continue
            for index, frame_id in enumerate(packet.frame_ids):
                frame = int(frame_id)
                owner = self.frame_owner_window.get(frame)
                if frame not in frames or (owner is not None and int(owner) == window_id):
                    frames[frame] = (window_id, index)
        return dict(sorted(frames.items()))

    def _amb3r_submap_geometry(
        self,
        submap_id: int,
        frame_ids: list[int],
        frame_map: dict[int, tuple[int, int]],
        pending: dict[int, LocalGaussianWindowPacket],
    ) -> dict[str, torch.Tensor] | None:
        """Submap-frame points / camera poses / valid mask of ``frame_ids``.

        Uses the compact (loop-verification resolution) packet of each frame's
        window: refined depth, sky / static / finite masks and the window's
        local pose, moved into the submap frame through the window anchor.
        """

        transforms = self._window_anchor_transforms()
        submap_transform = self.submap_graph.transform(int(submap_id)).detach().double().cpu()
        inverse_submap = sim3_inverse(submap_transform)
        points, poses, valid = [], [], []
        hw: tuple[int, int] | None = None
        for frame in frame_ids:
            window_id, index = frame_map[int(frame)]
            packet = self._amb3r_window_packet(window_id, pending)
            if packet is None or int(window_id) not in transforms:
                return None
            depth = packet.observation.refined_depth[0, index, 0].detach().double().cpu()
            frame_hw = (int(depth.shape[-2]), int(depth.shape[-1]))
            if hw is None:
                hw = frame_hw
            elif hw != frame_hw:
                raise ValueError("amb3r_backend: compact packets must share one resolution")
            mask = (
                torch.isfinite(depth)
                & (depth >= self.fibonacci_min_depth)
                & (depth <= self.fibonacci_max_depth)
                & (packet.sky_prob[0, index, 0].detach().cpu().float() < self.sky_threshold)
                & packet.finite_gaussian_mask[0, index, 0].detach().cpu().bool()
                & packet.static_mask[0, index, 0].detach().cpu().bool()
            )
            rays = self._amb3r_rays(frame_hw)
            local_pose = packet.local_poses_c2w[index].detach().double().cpu()
            anchor = transforms[int(window_id)].detach().double().cpu()
            camera = rays * depth.reshape(-1, 1)
            anchor_points = camera @ local_pose[:3, :3].T + local_pose[:3, 3]
            submap_points = apply_sim3(inverse_submap, apply_sim3(anchor, anchor_points))
            global_pose = apply_sim3_to_c2w(anchor, local_pose)
            points.append(submap_points)
            poses.append(rebase_c2w_to_sim3_anchor(submap_transform, global_pose))
            valid.append(mask.reshape(-1))
        if hw is None:
            return None
        return {
            "points": torch.stack(points),
            "poses": torch.stack(poses),
            "valid": torch.stack(valid),
            "hw": torch.tensor(hw),
        }

    _amb3r_ray_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _amb3r_rays(self, hw: tuple[int, int]) -> torch.Tensor:
        cached = self._amb3r_ray_cache.get(hw)
        if cached is None:
            height, width = hw
            row, column = torch.meshgrid(
                torch.arange(height, dtype=torch.float64) + 0.5,
                torch.arange(width, dtype=torch.float64) + 0.5,
                indexing="ij",
            )
            uv = torch.stack([column, row], dim=-1).reshape(-1, 2)
            cached = erp_pixel_to_unit_ray(uv.float(), height, width).double()
            self._amb3r_ray_cache = {**self._amb3r_ray_cache, hw: cached}
        return cached

    def _amb3r_joint_forward(
        self, frame_ids: list[int], hw: tuple[int, int]
    ) -> dict[str, torch.Tensor] | None:
        """Joint PanoVGGT forward: points in the joint frame (per pixel)."""

        assert self.joint_geometry_forward is not None
        started = time.perf_counter()
        try:
            output = self.joint_geometry_forward(list(frame_ids), tuple(hw))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self._amb3r_stats["rejections"]["joint_forward_oom"] = (
                int(self._amb3r_stats["rejections"].get("joint_forward_oom", 0)) + 1
            )
            return None
        self._amb3r_stats["joint_forwards"] += 1
        self._amb3r_stats["joint_views"] += len(frame_ids)
        self._amb3r_stats["joint_forward_sec"] += float(time.perf_counter() - started)
        poses = output["poses_c2w"].detach().double().cpu()
        depth = output["depth"].detach().double().cpu()
        if tuple(depth.shape) != (len(frame_ids), *hw) or tuple(poses.shape) != (len(frame_ids), 4, 4):
            raise ValueError(
                "joint_geometry_forward must return poses Sx4x4 and depth SxHxW at the requested size"
            )
        rays = self._amb3r_rays(tuple(hw))
        camera = rays[None] * depth.reshape(len(frame_ids), -1, 1)
        points = torch.einsum("sij,snj->sni", poses[:, :3, :3], camera) + poses[:, None, :3, 3]
        valid = torch.isfinite(depth.reshape(len(frame_ids), -1)) & (depth.reshape(len(frame_ids), -1) > 0.0)
        return {"points": points, "poses": poses, "valid": valid}

    def _amb3r_fit(
        self,
        local: dict[str, torch.Tensor],
        joint: dict[str, torch.Tensor],
        rows: slice,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        """``g`` with ``x_submap = g x_joint`` over the shared frames."""

        cfg = self.amb3r["align"]
        keep = local["valid"] & joint["valid"][rows]
        return amb3r_ops.align_overlap_poses(
            local["points"],
            local["poses"],
            joint["points"][rows],
            joint["poses"][rows],
            keep,
            min_points=int(cfg["min_points"]),
            ratio_trim=float(cfg["ratio_trim"]),
        )

    def _amb3r_odometry(self) -> list[torch.Tensor]:
        """Chained adjacent-edge Sim(3) of every submap (un-optimized)."""

        adjacent = {
            int(edge.target): edge.measurement_target_to_source.double().cpu()
            for edge in self.submap_graph.edges
            if getattr(edge, "edge_type", "") == "amb3r_adjacent"
            and int(edge.target) == int(edge.source) + 1
        }
        chain = [torch.eye(4, dtype=torch.float64)]
        for submap_id in range(1, len(self.submaps)):
            step = adjacent.get(submap_id)
            chain.append(chain[-1] @ (torch.eye(4, dtype=torch.float64) if step is None else step))
        return chain

    def _amb3r_optimize(
        self, reason: str, extra_packets: tuple[LocalGaussianWindowPacket, ...]
    ) -> tuple[Sim3GraphOptimizeResult | None, bool]:
        """LM over the submap graph; commit through the canonical pose state.

        Returns ``(result, numerically_ok)``.  Only numerical failure is
        treated as a failure (AMB3R has no post-fit transaction check).
        """

        graph = self.submap_graph
        assert graph is not None
        if len(graph.nodes) < 2 or not graph.edges or not self.global_graph_optimization_enabled:
            return None, True
        if self._active_submap_id is not None:
            self._update_submap_local_geometry(self._active_submap_id)
        old_window_transforms = self._window_anchor_transforms()
        amb3r_ops.refresh_translation_whitening(graph, self.amb3r)
        saved = (graph.max_iterations, graph.analytic_sim3_linearization)
        graph.max_iterations = int(self.amb3r["iterations"])
        graph.analytic_sim3_linearization = bool(self.amb3r["analytic_jacobian"])
        started = time.perf_counter()
        try:
            result = graph.optimize()
        finally:
            graph.max_iterations, graph.analytic_sim3_linearization = saved
        self._amb3r_stats["optimizations"] += 1
        self._amb3r_stats["optimize_sec"] += float(time.perf_counter() - started)
        numeric_ok = (
            math.isfinite(float(result.final_objective))
            and not str(result.reason).startswith("non_finite")
            and all(bool(torch.isfinite(value).all()) for value in graph.nodes.values())
        )
        if result.accepted and numeric_ok:
            submap_ids = {int(value) for value in result.optimized_node_ids}
            self._apply_submap_graph_to_boundary_graph()
            nodes = {
                int(node)
                for submap_id in submap_ids
                if submap_id in self.submaps
                for node in self.submaps[submap_id].boundary_node_ids
            }
            if nodes and self.chunk_first_stride_graph:
                self._materialize_pose_state_candidate(
                    affected_node_ids=nodes,
                    affected_submap_ids=submap_ids,
                    old_window_transforms=old_window_transforms,
                    reason=f"amb3r_{reason}",
                    extra_packets=extra_packets,
                )
            elif nodes:
                # Legacy boundary-frame graphs keep no canonical pose state;
                # move the fused owners like the hierarchical finalize path.
                new_window_transforms = self._window_anchor_transforms()
                if self._owner_transforms_changed(old_window_transforms, new_window_transforms):
                    self.fusion.apply_owner_corrections(old_window_transforms, new_window_transforms)
        return result, numeric_ok

    def _amb3r_covisibility(
        self, source: int, target: int, pending: dict[int, LocalGaussianWindowPacket]
    ) -> float | None:
        """AMB3R ``frac_strong`` covisibility from stored SphereGlue keypoints."""

        cfg = self.amb3r["long_context"]
        matcher = self._amb3r_keypoint_matcher
        if matcher is None:
            return None
        count = max(1, int(cfg["covis_keypoint_sets_per_submap"]))

        def keypoint_sets(submap_id: int) -> list[tuple[int, Any]]:
            sets = []
            for window_id in self.submaps[int(submap_id)].window_ids:
                packet = self._amb3r_window_packet(int(window_id), pending)
                if packet is not None and packet.loop_keypoints is not None:
                    sets.append((int(window_id), packet.loop_keypoints))
            if len(sets) <= count:
                return sets
            picks = torch.linspace(0, len(sets) - 1, count).round().long().tolist()
            return [sets[index] for index in sorted(set(picks))]

        values = []
        for source_window, source_set in keypoint_sets(source):
            for target_window, target_set in keypoint_sets(target):
                key = (source_window, target_window)
                value = self._amb3r_covis_cache.get(key)
                if value is None:
                    value = 0.0
                    minimum = min(source_set.count, target_set.count)
                    if minimum >= 2:
                        source_index, target_index, _ = matcher(source_set, target_set)
                        if int(source_index.numel()) >= int(cfg["covis_min_matches"]):
                            height, width = source_set.image_size
                            source_bearing = erp_pixel_to_unit_ray(
                                source_set.keypoints_xy[source_index.long()].float() + 0.5, height, width
                            )
                            target_bearing = erp_pixel_to_unit_ray(
                                target_set.keypoints_xy[target_index.long()].float() + 0.5, height, width
                            )
                            inliers = amb3r_ops.spherical_essential_inliers(
                                source_bearing,
                                target_bearing,
                                threshold_deg=float(cfg["covis_inlier_threshold_deg"]),
                                iterations=int(cfg["covis_ransac_iterations"]),
                            )
                            if int(inliers.sum()) >= int(cfg["covis_min_matches"]):
                                value = float(inliers.sum()) / float(minimum)
                    self._amb3r_covis_cache[key] = value
                values.append(value)
        if not values:
            return 0.0
        strong = sum(1 for value in values if value >= float(cfg["covis_strong_at"]))
        return float(strong) / float(len(values))

    def _amb3r_long_context_window(
        self, group: list[int], pending: dict[int, LocalGaussianWindowPacket]
    ) -> int:
        """Edges between the far-apart submaps of one long-context window."""

        cfg = self.amb3r["long_context"]
        min_shared = int(self.amb3r["align"]["min_shared_frames"])
        per_submap = max(min_shared, int(cfg["views"]) // max(len(group), 1))
        frame_maps = {a: self._amb3r_submap_frames(a, pending) for a in group}
        selected: dict[int, list[int]] = {}
        for a in group:
            frames = list(frame_maps[a])
            if len(frames) < min_shared:
                continue
            if len(frames) > per_submap:
                picks = torch.linspace(0, len(frames) - 1, per_submap).round().long().tolist()
                frames = [frames[index] for index in sorted(set(picks))]
            selected[a] = frames
        if len(selected) < 2:
            self._amb3r_reject(None, "long_context_too_few_submaps")
            return 0
        order = [frame for a in sorted(selected) for frame in selected[a]]
        local = {a: self._amb3r_submap_geometry(a, selected[a], frame_maps[a], pending) for a in selected}
        hw_values = {tuple(int(v) for v in value["hw"]) for value in local.values() if value is not None}
        if len(hw_values) != 1:
            self._amb3r_reject(None, "long_context_geometry_unavailable")
            return 0
        hw = hw_values.pop()
        joint = self._amb3r_joint_forward(order, hw)
        self._amb3r_stats["long_context_windows"] += 1
        if joint is None:
            return 0
        fits: dict[int, torch.Tensor] = {}
        offset = 0
        diagnostics: dict[int, Any] = {}
        for a in sorted(selected):
            rows = slice(offset, offset + len(selected[a]))
            offset += len(selected[a])
            if local[a] is None:
                continue
            transform, info = self._amb3r_fit(local[a], joint, rows)
            diagnostics[a] = info
            if (
                transform is not None
                and bool(torch.isfinite(transform).all())
                and float(info.get("residual_rel", 1.0e9)) <= float(cfg["max_residual_rel"])
            ):
                fits[a] = transform
        added = 0
        keys = sorted(fits)
        for x, i in enumerate(keys):
            for j in keys[x + 1 :]:
                gap = j - i
                if gap < int(cfg["min_node_gap"]) or (i, j) in self._amb3r_lc_seen:
                    continue
                measurement = fits[i] @ sim3_inverse(fits[j])
                if not bool(torch.isfinite(measurement).all()):
                    continue
                self._amb3r_lc_seen.add((i, j))
                covis = None
                if float(cfg["min_covis"]) > 0.0:
                    covis = self._amb3r_covisibility(i, j, pending)
                    if covis is not None and covis < float(cfg["min_covis"]):
                        self._amb3r_reject(None, "long_context_covisibility")
                        continue
                span = gap == int(cfg["span_gap"])
                self.submap_graph.add_edge(
                    amb3r_ops.amb3r_edge(
                        i,
                        j,
                        measurement.float(),
                        weight=self.amb3r["span_weight"] if span else self.amb3r["long_context_weight"],
                        config=self.amb3r,
                        edge_type="amb3r_span" if span else "amb3r_long_context",
                        metadata={
                            "covisibility": covis,
                            "residual_rel": [
                                float(diagnostics[i]["residual_rel"]),
                                float(diagnostics[j]["residual_rel"]),
                            ],
                            "group": list(group),
                        },
                    )
                )
                self._amb3r_stats["span_edges" if span else "long_context_edges"] += 1
                added += 1
        return added

    def _amb3r_long_context_step(
        self,
        *,
        final: bool,
        pending: dict[int, LocalGaussianWindowPacket],
        extra_packets: tuple[LocalGaussianWindowPacket, ...],
    ) -> dict[str, Any]:
        """Fire every long-context window whose submaps have all been frozen."""

        cfg = self.amb3r["long_context"]
        diagnostics: dict[str, Any] = {"windows": 0, "edges": 0}
        if not bool(cfg["enabled"]):
            return diagnostics
        count = len(self.submaps)
        if not final:
            count = sum(1 for submap_id in range(count) if self.submaps[submap_id].frozen)
        nodes = int(cfg["nodes_per_window"])
        every = int(cfg["every_nodes"])
        min_gap = int(cfg["min_node_gap"])
        added = 0
        while self._amb3r_lc_next < count:
            start = self._amb3r_lc_next
            stop = min(start + nodes, count)
            if stop - start < nodes and not final:
                break
            if stop - start < min_gap + 1:
                self._amb3r_lc_next = count
                break
            added += self._amb3r_long_context_window(list(range(start, stop)), pending)
            diagnostics["windows"] += 1
            self._amb3r_lc_next += every
        diagnostics["edges"] = added
        if added and bool(self.amb3r["online_loop_optimize"]) and not final:
            result, numeric_ok = self._amb3r_optimize("long_context", extra_packets)
            if result is not None:
                diagnostics["optimization"] = {
                    "accepted": bool(result.accepted),
                    "reason": str(result.reason),
                    "numeric_ok": bool(numeric_ok),
                    "initial_objective": float(result.initial_objective),
                    "final_objective": float(result.final_objective),
                }
        return diagnostics

    def _amb3r_loop_frames(
        self, submap_id: int, window_id: int, frame_map: dict[int, tuple[int, int]],
        pending: dict[int, LocalGaussianWindowPacket],
    ) -> list[int]:
        packet = self._amb3r_window_packet(window_id, pending)
        if packet is None or not frame_map:
            return []
        center = sum(int(value) for value in packet.frame_ids) / float(len(packet.frame_ids))
        frames = sorted(frame_map, key=lambda frame: (abs(frame - center), frame))
        return sorted(frames[: int(self.amb3r["loop"]["frames_per_end"])])

    def _amb3r_process_loop(
        self,
        result: PanoramaLoopVerification,
        *,
        pending: dict[int, LocalGaussianWindowPacket],
        extra_packets: tuple[LocalGaussianWindowPacket, ...],
        propagator_box: list[Any],
    ) -> bool:
        """AMB3R loop: joint forward over both ends, gates, edge, online PGO."""

        cfg = self.amb3r["loop"]
        source_window = int(result.source_window_id)
        target_window = int(result.target_window_id)
        source = self.window_to_submap.get(source_window)
        target = self.window_to_submap.get(target_window)
        if source is None or target is None:
            self._amb3r_reject(result, "missing_submap")
            return False
        if abs(int(source) - int(target)) < int(cfg["min_submap_gap"]):
            self._amb3r_reject(result, "submaps_too_close", source=source, target=target)
            return False
        pair = (min(int(source), int(target)), max(int(source), int(target)))
        if pair in self._amb3r_loop_seen:
            self._amb3r_reject(result, "duplicate_submap_pair")
            return False
        if (
            bool(cfg["innovation_pre_gate"])
            and self.loop_transaction_enabled
            and self.loop_commit_gate == "innovation"
            and result.factor is not None
        ):
            if not propagator_box:
                propagator_box.append(self._innovation_propagator())
            innovation_ok, innovation_diagnostics = self._loop_innovation_gate(
                result, propagator=propagator_box[0]
            )
            result.metadata["innovation_gate"] = innovation_diagnostics
            if not innovation_ok:
                self._amb3r_reject(result, "innovation")
                return False
        self._amb3r_loop_seen.add(pair)
        source_map = self._amb3r_submap_frames(int(source), pending)
        target_map = self._amb3r_submap_frames(int(target), pending)
        frames_a = self._amb3r_loop_frames(int(source), source_window, source_map, pending)
        frames_b = self._amb3r_loop_frames(int(target), target_window, target_map, pending)
        if len(frames_a) < 3 or len(frames_b) < 3:
            self._amb3r_reject(result, "no_usable_windows")
            return False
        local_a = self._amb3r_submap_geometry(int(source), frames_a, source_map, pending)
        local_b = self._amb3r_submap_geometry(int(target), frames_b, target_map, pending)
        if local_a is None or local_b is None:
            self._amb3r_reject(result, "geometry_unavailable")
            return False
        hw = tuple(int(value) for value in local_a["hw"])
        joint = self._amb3r_joint_forward(frames_a + frames_b, hw)
        if joint is None:
            self._amb3r_reject(result, "joint_forward_failed")
            return False
        rows_a = slice(0, len(frames_a))
        rows_b = slice(len(frames_a), len(frames_a) + len(frames_b))
        keep_a = (local_a["valid"] & joint["valid"][rows_a]).reshape(-1)
        keep_b = (local_b["valid"] & joint["valid"][rows_b]).reshape(-1)
        overlap = amb3r_ops.cloud_overlap(
            joint["points"][rows_a].reshape(-1, 3)[keep_a],
            joint["points"][rows_b].reshape(-1, 3)[keep_b],
            voxel_rel=float(cfg["voxel_rel"]),
        )
        diagnostics: dict[str, Any] = {
            "source_submap": int(source),
            "target_submap": int(target),
            "frames_a": frames_a,
            "frames_b": frames_b,
            "overlap": overlap,
        }
        if overlap < float(cfg["min_overlap"]):
            self._amb3r_reject(result, "low_overlap", **diagnostics)
            return False
        fit_a, info_a = self._amb3r_fit(local_a, joint, rows_a)
        fit_b, info_b = self._amb3r_fit(local_b, joint, rows_b)
        diagnostics.update({"fit_a": info_a, "fit_b": info_b})
        if fit_a is None or fit_b is None:
            self._amb3r_reject(result, "align_failed", **diagnostics)
            return False
        threshold = float(cfg["max_residual_rel"])
        if float(info_a["residual_rel"]) > threshold or float(info_b["residual_rel"]) > threshold:
            self._amb3r_reject(result, "residual", **diagnostics)
            return False
        measurement = fit_a @ sim3_inverse(fit_b)
        drift_ok, drift = amb3r_ops.drift_gate(
            self._amb3r_odometry(),
            int(source),
            int(target),
            measurement,
            max_drift_chi=float(cfg["max_drift_chi"]),
            max_rot_drift_sqrt=float(cfg["max_rot_drift_sqrt"]),
        )
        diagnostics["drift"] = drift
        if not drift_ok:
            self._amb3r_reject(result, str(drift["reason"]).replace(" ", "_"), **diagnostics)
            return False
        edge_start = len(self.submap_graph.edges)
        self.submap_graph.add_edge(
            amb3r_ops.amb3r_edge(
                int(source),
                int(target),
                measurement.float(),
                weight=self.amb3r["loop_weight"],
                config=self.amb3r,
                edge_type="amb3r_loop",
                dcs_phi=cfg["dcs_phi"],
                metadata={
                    "source_window_id": source_window,
                    "target_window_id": target_window,
                    "overlap": overlap,
                },
            )
        )
        graph_result = None
        numeric_ok = True
        if bool(self.amb3r["online_loop_optimize"]):
            graph_result, numeric_ok = self._amb3r_optimize("loop", extra_packets)
        if not numeric_ok:
            del self.submap_graph.edges[edge_start:]
            self._amb3r_reject(result, "numerical_failure", **diagnostics)
            return False
        self._amb3r_stats["loop_edges"] += 1
        self.accepted_loop_pairs.add(self._canonical_loop_pair(result))
        result.metadata["amb3r"] = _json_safe(diagnostics)
        result.metadata["graph_transaction"] = {
            "enabled": True,
            "committed": True,
            "commit_gate": "amb3r",
            "graph_reason": "not_optimized" if graph_result is None else str(graph_result.reason),
            "initial_objective": None if graph_result is None else float(graph_result.initial_objective),
            "final_objective": None if graph_result is None else float(graph_result.final_objective),
            "graph_iterations": 0 if graph_result is None else int(graph_result.iterations),
        }
        return True

    def amb3r_summary(self) -> dict[str, Any]:
        edges: dict[str, int] = {}
        if self.submap_graph is not None:
            for edge in self.submap_graph.edges:
                kind = str(getattr(edge, "edge_type", ""))
                edges[kind] = edges.get(kind, 0) + 1
        return {
            **_json_safe(self._amb3r_stats),
            "submap_nodes": 0 if self.submap_graph is None else len(self.submap_graph.nodes),
            "submap_edges": edges,
        }

    def _loop_innovation_commit_ok(
        self,
        graph_result: Sim3GraphOptimizeResult,
        factors: list[DenseSphericalFactorBlock | Sim3GraphEdge | CoincidentPanoramaFactor],
    ) -> tuple[bool, dict[str, Any]]:
        """Post-optimization sanity only; the statistical test ran before the fit."""

        scales = [
            float(factor.metadata.get("dcs_scale", 1.0))
            for factor in factors
            if factor.dcs_phi is not None
        ]
        minimum_scale = min(scales, default=1.0)
        graph_converged = bool(graph_result.accepted) or graph_result.reason in {
            "converged_gradient",
            "converged_step",
        }
        objective_ok = (
            math.isfinite(graph_result.final_objective)
            and graph_result.final_objective <= graph_result.initial_objective + 1.0e-9
        )
        min_dcs = float(self.loop_innovation_config.get("min_dcs_scale", 0.0))
        accepted = bool(graph_converged and objective_ok and minimum_scale >= min_dcs)
        return accepted, {
            "gate": "innovation",
            "graph_converged": graph_converged,
            "objective_non_increasing": objective_ok,
            "minimum_dcs_scale": minimum_scale,
            "min_dcs_scale": min_dcs,
            "accepted": accepted,
        }

    def _insert_loop_pose_factor(self) -> bool:
        if self.factor_whitener is not None and self.whitening_config.loop_pose_factor == "gate_only":
            return False
        return bool(self.insert_loop_pose_factor)

    def _loop_transaction_commit_ok(
        self,
        graph_result: Sim3GraphOptimizeResult,
        factors: list[DenseSphericalFactorBlock | Sim3GraphEdge | CoincidentPanoramaFactor],
        *,
        nonloop_objective_before: float | None = None,
        nonloop_objective_after: float | None = None,
    ) -> tuple[bool, float, float]:
        scales = [
            float(factor.metadata.get("dcs_scale", 1.0))
            for factor in factors
            if factor.dcs_phi is not None
        ]
        minimum_scale = min(scales, default=1.0)
        graph_converged = bool(graph_result.accepted) or graph_result.reason in {
            "converged_gradient",
            "converged_step",
        }
        nonloop_ratio = 1.0
        nonloop_safe = True
        if nonloop_objective_before is not None and nonloop_objective_after is not None:
            baseline = max(float(nonloop_objective_before), 0.0)
            final = float(nonloop_objective_after)
            nonloop_ratio = final / max(baseline, self.loop_nonloop_objective_tolerance)
            nonloop_safe = (
                math.isfinite(final)
                and final
                <= baseline * self.loop_max_nonloop_objective_ratio
                + self.loop_nonloop_objective_tolerance
            )
        accepted = (
            graph_converged
            and math.isfinite(graph_result.final_objective)
            and graph_result.final_objective <= graph_result.initial_objective + 1.0e-9
            and minimum_scale >= self.loop_min_dcs_scale
            and nonloop_safe
        )
        return accepted, minimum_scale, nonloop_ratio

    def _packet_anchor_median_depth(self, packet: LocalGaussianWindowPacket) -> float:
        depth = packet.observation.refined_depth[0, 0, 0].detach().float()
        valid = (
            torch.isfinite(depth)
            & (depth >= self.fibonacci_min_depth)
            & (depth <= self.fibonacci_max_depth)
            & (packet.sky_prob[0, 0, 0].detach().float() < self.sky_threshold)
        )
        if not bool(valid.any()):
            return float("nan")
        return float(depth[valid].median().cpu())

    def _covisibility_candidates(
        self,
        packet: LocalGaussianWindowPacket,
        *,
        anchor_node: int,
    ) -> tuple[list[dict[str, Any]], float]:
        """Rank earlier non-adjacent windows by graph-predicted anchor overlap."""

        current = self.graph.transform(int(anchor_node))
        current_scale, _, current_center = sim3_components(current)
        local_depth = self._packet_anchor_median_depth(packet)
        reference_depth = local_depth * float(current_scale.detach().cpu())
        if not math.isfinite(reference_depth) or reference_depth <= 0.0:
            return [], reference_depth
        candidates: list[dict[str, Any]] = []
        count = len(self.window_order)
        for index, previous_window in enumerate(self.window_order):
            gap = count - index
            if (
                gap < self.covisibility_min_window_gap
                or gap > self.covisibility_max_window_gap
            ):
                continue
            node = self.window_anchor_nodes.get(int(previous_window))
            if (
                node is None
                or int(node) == int(anchor_node)
                or int(node) not in self.graph.nodes
                or int(previous_window) not in self.packets
            ):
                continue
            _, _, center = sim3_components(self.graph.transform(int(node)))
            ratio = float(
                torch.linalg.norm(center.to(current_center) - current_center)
                .detach()
                .cpu()
            ) / reference_depth
            if ratio > self.covisibility_max_center_distance_ratio:
                continue
            candidates.append(
                {
                    "window_id": int(previous_window),
                    "node": int(node),
                    "window_gap": int(gap),
                    "center_distance_ratio": ratio,
                }
            )
        candidates.sort(
            key=lambda item: (item["center_distance_ratio"], item["window_gap"])
        )
        return candidates[: self.covisibility_max_verified_candidates], reference_depth

    def _covisibility_pose_disagreement(
        self,
        result: PanoramaLoopVerification,
        *,
        source_node: int,
        target_node: int,
        source_packet: LocalGaussianWindowPacket,
    ) -> dict[str, float]:
        """Compare a verified measurement against the current graph relative pose."""

        source = self.graph.transform(int(source_node))
        target = self.graph.transform(int(target_node)).to(source)
        predicted = sim3_inverse(source) @ target
        predicted_scale, predicted_rotation, predicted_translation = sim3_components(
            predicted
        )
        factor = result.factor
        source_depth = self._packet_anchor_median_depth(source_packet)
        if not math.isfinite(source_depth) or source_depth <= 0.0:
            source_depth = 1.0
        if isinstance(factor, LoopPoseMeasurement) and factor.kind == "sim3":
            assert factor.measurement_target_to_source is not None
            measured = factor.measurement_target_to_source.to(predicted)
            scale, rotation, translation = sim3_components(measured)
            return {
                "rotation_deg": self._rotation_error_deg(predicted_rotation, rotation),
                "translation_ratio": float(
                    torch.linalg.norm(translation - predicted_translation)
                    .detach()
                    .cpu()
                )
                / source_depth,
                "log_scale": abs(
                    float(torch.log(scale / predicted_scale).detach().cpu())
                ),
            }
        if isinstance(factor, LoopPoseMeasurement) and factor.kind == "coincident":
            assert factor.measured_source_to_target_rotation is not None
            measured_rotation = factor.measured_source_to_target_rotation.to(
                predicted_rotation
            )
            return {
                "rotation_deg": self._rotation_error_deg(
                    predicted_rotation, measured_rotation
                ),
                "translation_ratio": float(
                    predicted_translation.norm().detach().cpu()
                )
                / source_depth,
                "log_scale": 0.0,
            }
        return {
            "rotation_deg": float("inf"),
            "translation_ratio": float("inf"),
            "log_scale": float("inf"),
        }

    def _add_covisibility_edges(
        self,
        packet: LocalGaussianWindowPacket,
        *,
        anchor_node: int,
    ) -> dict[str, Any]:
        """Insert verified dense S² factors to earlier non-adjacent windows."""

        diagnostics: dict[str, Any] = {
            "enabled": bool(self.covisibility_enabled),
            "inserted": 0,
            "candidates": [],
        }
        if not self.covisibility_enabled or self.covisibility_verifier is None:
            return diagnostics
        candidates, reference_depth = self._covisibility_candidates(
            packet, anchor_node=int(anchor_node)
        )
        diagnostics["reference_depth"] = reference_depth
        inserted = 0
        innovation_propagator: innovation_ops.ChainCovariancePropagator | None = None
        for candidate in candidates:
            if inserted >= self.covisibility_max_edges_per_window:
                break
            record = dict(candidate)
            source_packet = self.packets[int(candidate["window_id"])]
            result = self.covisibility_verifier.verify_pair(
                source_packet,
                packet,
                edge_type="covisibility",
                source_frame_index=0,
                target_frame_index=0,
            )
            record.update(
                {
                    "verified": bool(result.accepted),
                    "reason": str(result.reason),
                    "num_matches": int(result.num_matches),
                }
            )
            if not result.accepted or not result.dense_factors:
                diagnostics["candidates"].append(record)
                continue
            disagreement = self._covisibility_pose_disagreement(
                result,
                source_node=int(candidate["node"]),
                target_node=int(anchor_node),
                source_packet=source_packet,
            )
            record["pose_disagreement"] = disagreement
            if self.covisibility_consistency_gate == "innovation":
                if innovation_propagator is None:
                    innovation_propagator = self._innovation_propagator()
                consistent, innovation_diagnostics = self._innovation_check(
                    result,
                    source_node=int(candidate["node"]),
                    target_node=int(anchor_node),
                    source_transform=self.graph.transform(int(candidate["node"])),
                    target_transform=self.graph.transform(int(anchor_node)),
                    propagator=innovation_propagator,
                )
                self._loop_measurement_covariances.pop(id(result), None)
                record["innovation_gate"] = innovation_diagnostics
            else:
                consistent = (
                    disagreement["rotation_deg"]
                    <= self.covisibility_max_rotation_disagreement_deg
                    and disagreement["translation_ratio"]
                    <= self.covisibility_max_translation_disagreement_ratio
                    and disagreement["log_scale"]
                    <= self.covisibility_max_log_scale_disagreement
                )
            if not consistent:
                record["reason"] = "graph_pose_inconsistent"
                diagnostics["candidates"].append(record)
                continue
            # verify_pair keys factors by window id; re-key onto anchor nodes.
            original_anchor = self.window_anchor_nodes.get(int(packet.window_id))
            self.window_anchor_nodes[int(packet.window_id)] = int(anchor_node)
            try:
                factor = self._merge_loop_dense_factors(
                    result, edge_type="covisibility_dense_spherical"
                )
            finally:
                if original_anchor is None:
                    self.window_anchor_nodes.pop(int(packet.window_id), None)
                else:
                    self.window_anchor_nodes[int(packet.window_id)] = original_anchor
            if factor is None or int(factor.source) == int(factor.target):
                record["reason"] = "covisibility_factor_unavailable"
                diagnostics["candidates"].append(record)
                continue
            factor.use_depth = bool(self.covisibility_use_depth)
            factor.depth_factor_weight = float(self.covisibility_depth_factor_weight)
            factor.optimize_scale = self.periodic_scale_mode == "free"
            factor.metadata.update(
                {
                    "window_gap": int(candidate["window_gap"]),
                    "center_distance_ratio": float(
                        candidate["center_distance_ratio"]
                    ),
                    "verification_kind": str(result.reason),
                    "pose_disagreement": disagreement,
                }
            )
            self.graph.add_edge(factor)
            inserted += 1
            record["inserted"] = True
            diagnostics["candidates"].append(record)
        diagnostics["inserted"] = inserted
        return diagnostics

    # ------------------------------------------------------------------
    # P5b: sparse structure BA and keyframe-level Sim(3) graph
    # ------------------------------------------------------------------

    def _structure_sample_view(
        self,
        packet: LocalGaussianWindowPacket,
        view: int,
        uv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Feed-forward depth and validity of one packet view at ERP pixels."""

        index = int(view)
        uv = uv.to(packet.observation.refined_depth.device)
        depth = sample_erp_with_wrap(
            packet.observation.refined_depth[0, index].float(), uv
        )[..., 0]

        def mask(value: torch.Tensor) -> torch.Tensor:
            return sample_erp_with_wrap(value.float(), uv)[..., 0] >= 0.5

        sky = sample_erp_with_wrap(packet.sky_prob[0, index].float(), uv)[..., 0]
        valid = (
            mask(packet.finite_gaussian_mask[0, index])
            & mask(packet.static_mask[0, index])
            & mask(packet.geometry_consistency[0, index])
            & (sky < self.sky_threshold)
            & torch.isfinite(depth)
            & (depth >= max(self.fibonacci_min_depth, self.structure_ba_config.min_depth))
            & (depth <= min(self.fibonacci_max_depth, self.structure_ba_config.max_depth))
        )
        return depth.detach().cpu(), valid.detach().cpu()

    def _structure_bearing_uv(
        self,
        packet: LocalGaussianWindowPacket,
        bearing: torch.Tensor,
    ) -> torch.Tensor:
        height, width = (int(value) for value in packet.observation.refined_depth.shape[-2:])
        return bearing_to_erp_pixel(bearing.float(), height, width, wrap=True)

    def _structure_new_block(
        self,
        *,
        source_window: int,
        target_window: int,
        source: str,
        flat: dict[str, torch.Tensor],
        confidence: torch.Tensor,
        metadata: dict[str, Any],
    ) -> StructureTrackBlock | None:
        host = flat["host"]
        if int(host.numel()) == 0:
            return None
        host_depth = flat["obs_prior"][host].double()
        block = StructureTrackBlock(
            source_window=int(source_window),
            target_window=int(target_window),
            track_host_obs=host.long().cpu(),
            track_confidence=confidence.double().cpu(),
            log_inv_depth=(-host_depth.clamp_min(1.0e-6).log()).cpu(),
            obs_track=flat["obs_track"].long().cpu(),
            obs_window=flat["obs_window"].long().cpu(),
            obs_view=flat["obs_view"].long().cpu(),
            obs_frame=flat["obs_frame"].long().cpu(),
            obs_bearing=torch.nn.functional.normalize(
                flat["obs_bearing"].double(), dim=-1
            ).cpu(),
            obs_prior_depth=flat["obs_prior"].double().cpu(),
            obs_weight=confidence.double().cpu()[flat["obs_track"]],
            source=source,
            metadata=metadata,
            obs_grid_hw=flat.get("obs_grid_hw"),
            obs_localized=flat.get("obs_localized"),
        )
        block.validate()
        return block

    def _structure_compact_tracks(
        self,
        track_candidates: list[list[tuple[Any, ...]]],
        host_bearing: torch.Tensor,
        score: torch.Tensor,
        budget: int,
    ) -> tuple[list[int], dict[str, torch.Tensor]]:
        """Cap/distribute candidate tracks and flatten them (host first).

        Observations are ``(window, view, frame, bearing, prior)`` optionally
        followed by ``(grid_hw, localized)``: the ``(H, W)`` grid the bearing
        was localized on (``None`` if unknown) and whether it carries
        localization noise (``False`` for exact dense-match queries).
        """

        chosen = structure_ba_ops.select_distributed_tracks(
            host_bearing,
            score,
            int(budget),
            self.structure_ba_config.selection_grid,
        ).tolist()
        windows: list[int] = []
        views: list[int] = []
        frames: list[int] = []
        bearings: list[torch.Tensor] = []
        priors: list[float] = []
        tracks: list[int] = []
        hosts: list[int] = []
        grids: list[tuple[float, float] | None] = []
        localized: list[bool] = []
        for track_index, index in enumerate(chosen):
            hosts.append(len(windows))
            for observation in track_candidates[index]:
                window, view, frame, bearing, prior = observation[:5]
                windows.append(int(window))
                views.append(int(view))
                frames.append(int(frame))
                bearings.append(bearing.detach().double().cpu().reshape(3))
                priors.append(float(prior))
                tracks.append(track_index)
                grid = observation[5] if len(observation) > 5 else None
                grids.append(None if grid is None else (float(grid[0]), float(grid[1])))
                localized.append(bool(observation[6]) if len(observation) > 6 else True)
        extra: dict[str, torch.Tensor] = {
            "obs_localized": torch.tensor(localized, dtype=torch.bool)
        }
        if grids and all(grid is not None for grid in grids):
            extra["obs_grid_hw"] = torch.tensor(grids, dtype=torch.float64)
        return chosen, {
            **extra,
            "host": torch.tensor(hosts, dtype=torch.long),
            "obs_track": torch.tensor(tracks, dtype=torch.long),
            "obs_window": torch.tensor(windows, dtype=torch.long),
            "obs_view": torch.tensor(views, dtype=torch.long),
            "obs_frame": torch.tensor(frames, dtype=torch.long),
            "obs_bearing": torch.stack(bearings),
            "obs_prior": torch.tensor(priors, dtype=torch.float64),
        }

    def _structure_chunk_stride_block(
        self,
        source_packet: LocalGaussianWindowPacket,
        target_packet: LocalGaussianWindowPacket | None,
        budget: int,
    ) -> tuple[StructureTrackBlock | None, dict[str, Any]]:
        """Tracks from the canonical SphereGlue chunk-stride matches.

        Host = source view 0; observations in source view ``t`` and, for
        independent chunk nodes, the same overlap frame in the target window.
        """

        matches = source_packet.chunk_stride_matches
        if matches is None or int(matches.source_index) != 0:
            return None, {"reason": "chunk_stride_matches_unavailable"}
        target_index = int(matches.target_index)
        if target_index >= len(source_packet.frame_ids):
            return None, {"reason": "unexpected_chunk_stride_target_index"}
        source_window = int(source_packet.window_id)
        source_frame = int(source_packet.frame_ids[0])
        target_frame = int(source_packet.frame_ids[target_index])
        host_depth, host_valid = self._structure_sample_view(
            source_packet, 0, matches.source_uv
        )
        same_depth, same_valid = self._structure_sample_view(
            source_packet, target_index, matches.target_uv
        )
        cross_view = None
        cross_depth = torch.full_like(host_depth, float("nan"))
        cross_valid = torch.zeros_like(host_valid)
        if target_packet is not None and target_frame in target_packet.frame_ids:
            cross_view = target_packet.frame_index(target_frame)
            uv = matches.target_uv
            if tuple(target_packet.observation.refined_depth.shape[-2:]) != tuple(
                source_packet.observation.refined_depth.shape[-2:]
            ):
                uv = self._structure_bearing_uv(target_packet, matches.target_bearing)
            cross_depth, cross_valid = self._structure_sample_view(
                target_packet, cross_view, uv
            )
        top1 = matches.top1_cosine.detach().float().cpu()
        entropy = matches.normalized_entropy.detach().float().cpu()
        quality = top1.clamp(0.0, 1.0) * (1.0 - entropy.clamp(0.0, 1.0))
        keep = (
            host_valid
            & (same_valid | cross_valid)
            & (top1 >= self.min_match_cosine)
            & (entropy <= self.max_match_entropy)
            & (quality >= self.structure_ba_config.min_track_confidence)
        )
        source_bearing = matches.source_bearing.detach().double().cpu()
        target_bearing = matches.target_bearing.detach().double().cpu()
        # Both match ends were localized on the source packet's dense
        # descriptor grid; the queried end (query_direction 0: source,
        # 1: target) is an exact Fibonacci sample without localization noise.
        match_grid = tuple(
            int(value) for value in source_packet.observation.refined_depth.shape[-2:]
        )
        direction = matches.query_direction.detach().long().cpu()
        rows = torch.nonzero(keep, as_tuple=False).flatten().tolist()
        candidates: list[list[tuple[Any, ...]]] = []
        nan = float("nan")
        for row in rows:
            source_query = int(direction[row]) == 0
            observations = [
                (
                    source_window,
                    0,
                    source_frame,
                    source_bearing[row],
                    float(host_depth[row]),
                    match_grid,
                    not source_query,
                ),
                (
                    source_window,
                    target_index,
                    target_frame,
                    target_bearing[row],
                    float(same_depth[row]) if bool(same_valid[row]) else nan,
                    match_grid,
                    source_query,
                ),
            ]
            if cross_view is not None and target_packet is not None:
                observations.append(
                    (
                        int(target_packet.window_id),
                        int(cross_view),
                        target_frame,
                        target_bearing[row],
                        float(cross_depth[row]) if bool(cross_valid[row]) else nan,
                        match_grid,
                        source_query,
                    )
                )
            candidates.append(observations)
        diagnostics: dict[str, Any] = {
            "raw_matches": int(matches.count),
            "candidate_tracks": len(candidates),
        }
        if not candidates:
            diagnostics["reason"] = "no_valid_chunk_stride_tracks"
            return None, diagnostics
        chosen, flat = self._structure_compact_tracks(
            candidates, source_bearing[keep], quality[keep], budget
        )
        weights = quality[keep][torch.tensor(chosen, dtype=torch.long)].double().clamp_min(1.0e-3)
        block = self._structure_new_block(
            source_window=source_window,
            target_window=(
                source_window if target_packet is None else int(target_packet.window_id)
            ),
            source="chunk_stride",
            flat=flat,
            confidence=weights,
            metadata={"target_frame": target_frame},
        )
        diagnostics["tracks"] = 0 if block is None else block.num_tracks
        return block, diagnostics

    def _structure_track_ba_v2_block(
        self,
        source_packet: LocalGaussianWindowPacket,
        target_packet: LocalGaussianWindowPacket | None,
        budget: int,
    ) -> tuple[StructureTrackBlock | None, dict[str, Any]]:
        """Tracks published by the frontend track BA v2 (multi-view).

        With independent chunk nodes every observation in an overlap frame is
        duplicated into the target window so the track ties both copies.
        """

        published = source_packet.metadata.get("local_ba_v2_tracks")
        if not isinstance(published, dict):
            raise RuntimeError(
                "structure_ba.track_source requires frontend track BA v2 tracks; "
                "set SphericalSelfiRuntime.local_ba.solver=track_ba_v2 and "
                "local_ba.track_ba_v2.publish_tracks=true"
            )
        obs_track = torch.as_tensor(published["obs_track"]).long().cpu()
        obs_view = torch.as_tensor(published["obs_frame"]).long().cpu()
        obs_bearing = torch.as_tensor(published["obs_bearing"]).double().cpu()
        obs_reference = torch.as_tensor(published["obs_is_reference"]).bool().cpu()
        obs_inlier = torch.as_tensor(published["obs_inlier"]).bool().cpu()
        track_inlier = torch.as_tensor(published["track_inlier"]).bool().cpu()
        confidence = torch.as_tensor(published["track_confidence"]).double().cpu()
        published_grid = published.get("obs_grid_hw")
        obs_grid = (
            None
            if published_grid is None
            else torch.as_tensor(published_grid).double().cpu().reshape(-1, 2)
        )

        def grid_of(row: int) -> tuple[float, float] | None:
            return None if obs_grid is None else (float(obs_grid[row, 0]), float(obs_grid[row, 1]))

        source_window = int(source_packet.window_id)
        count = int(obs_track.shape[0])
        depth = torch.full((count,), float("nan"), dtype=torch.float64)
        valid = torch.zeros(count, dtype=torch.bool)
        cross_view = torch.full((count,), -1, dtype=torch.long)
        cross_depth = torch.full((count,), float("nan"), dtype=torch.float64)
        for view in range(len(source_packet.frame_ids)):
            rows = obs_view == view
            if not bool(rows.any()):
                continue
            uv = self._structure_bearing_uv(source_packet, obs_bearing[rows])
            sampled, ok = self._structure_sample_view(source_packet, view, uv)
            depth[rows] = torch.where(ok, sampled.double(), torch.full_like(sampled.double(), float("nan")))
            valid[rows] = ok
            frame = int(source_packet.frame_ids[view])
            if target_packet is not None and frame in target_packet.frame_ids:
                target_view = target_packet.frame_index(frame)
                uv = self._structure_bearing_uv(target_packet, obs_bearing[rows])
                sampled, ok = self._structure_sample_view(target_packet, target_view, uv)
                cross_view[rows] = int(target_view)
                cross_depth[rows] = torch.where(
                    ok, sampled.double(), torch.full_like(sampled.double(), float("nan"))
                )
        target_window = (
            source_window if target_packet is None else int(target_packet.window_id)
        )
        candidates: list[list[tuple[Any, ...]]] = []
        host_bearings: list[torch.Tensor] = []
        scores: list[float] = []
        order = torch.argsort(obs_track, stable=True)
        tracks_unique, lengths = torch.unique_consecutive(obs_track[order], return_counts=True)
        cursor = 0
        for track, length in zip(tracks_unique.tolist(), lengths.tolist()):
            rows = order[cursor : cursor + length]
            cursor += length
            if not bool(track_inlier[track]):
                continue
            rows = rows[obs_inlier[rows]]
            host_rows = rows[obs_reference[rows] & valid[rows]]
            if int(host_rows.numel()) == 0:
                host_rows = rows[valid[rows]]
            if int(host_rows.numel()) == 0:
                continue
            host_row = int(host_rows[0])
            host_view = int(obs_view[host_row])
            observations = [
                (
                    source_window,
                    host_view,
                    int(source_packet.frame_ids[host_view]),
                    obs_bearing[host_row],
                    float(depth[host_row]),
                    grid_of(host_row),
                    True,
                )
            ]
            cross = 0
            for row in rows.tolist():
                view = int(obs_view[row])
                frame = int(source_packet.frame_ids[view])
                if row != host_row:
                    observations.append(
                        (
                            source_window,
                            view,
                            frame,
                            obs_bearing[row],
                            float(depth[row]),
                            grid_of(row),
                            True,
                        )
                    )
                if int(cross_view[row]) >= 0:
                    observations.append(
                        (
                            target_window,
                            int(cross_view[row]),
                            frame,
                            obs_bearing[row],
                            float(cross_depth[row]),
                            grid_of(row),
                            True,
                        )
                    )
                    cross += 1
            if (target_packet is not None and cross == 0) or len(observations) < 2:
                continue
            candidates.append(observations)
            host_bearings.append(obs_bearing[host_row])
            scores.append(max(float(confidence[track]), 1.0e-3) * len(observations))
        diagnostics: dict[str, Any] = {
            "published_tracks": int(track_inlier.shape[0]),
            "candidate_tracks": len(candidates),
        }
        if not candidates:
            diagnostics["reason"] = "no_cross_window_track_ba_v2_tracks"
            return None, diagnostics
        chosen, flat = self._structure_compact_tracks(
            candidates,
            torch.stack(host_bearings),
            torch.tensor(scores, dtype=torch.float64),
            budget,
        )
        weight = torch.tensor([scores[index] for index in chosen], dtype=torch.float64)
        weight = (weight / weight.max().clamp_min(1.0e-12)).clamp_min(1.0e-3)
        block = self._structure_new_block(
            source_window=source_window,
            target_window=target_window,
            source="track_ba_v2",
            flat=flat,
            confidence=weight,
            metadata={},
        )
        diagnostics["tracks"] = 0 if block is None else block.num_tracks
        return block, diagnostics

    def _structure_shared_frame_links(
        self,
        previous_packet: LocalGaussianWindowPacket,
        packet: LocalGaussianWindowPacket,
    ) -> list[SharedFrameLink]:
        """Robust median depth ratio of every frame shared by two windows."""

        links: list[SharedFrameLink] = []
        rows, columns = 64, 128
        row, column = torch.meshgrid(
            torch.arange(rows, dtype=torch.float32) + 0.5,
            torch.arange(columns, dtype=torch.float32) + 0.5,
            indexing="ij",
        )
        unit_uv = torch.stack([column / columns, row / rows], dim=-1).reshape(-1, 2)
        for source_view, frame in enumerate(previous_packet.frame_ids):
            if int(frame) not in packet.frame_ids:
                continue
            target_view = packet.frame_index(int(frame))
            source_hw = previous_packet.observation.refined_depth.shape[-2:]
            target_hw = packet.observation.refined_depth.shape[-2:]
            source_depth, source_valid = self._structure_sample_view(
                previous_packet,
                source_view,
                unit_uv * unit_uv.new_tensor([float(source_hw[1]), float(source_hw[0])]),
            )
            target_depth, target_valid = self._structure_sample_view(
                packet,
                target_view,
                unit_uv * unit_uv.new_tensor([float(target_hw[1]), float(target_hw[0])]),
            )
            valid = source_valid & target_valid
            support = int(valid.sum())
            if support < self.keyframe_graph_config.shared_frame_min_pixels:
                continue
            log_ratio = (
                source_depth[valid].double().log() - target_depth[valid].double().log()
            ).median()
            links.append(
                SharedFrameLink(
                    source_window=int(previous_packet.window_id),
                    target_window=int(packet.window_id),
                    frame_id=int(frame),
                    source_view=int(source_view),
                    target_view=int(target_view),
                    scale_ratio=float(log_ratio.exp()),
                    support=support,
                )
            )
        return links

    def _structure_register_window(
        self,
        packet: LocalGaussianWindowPacket,
        previous_packet: LocalGaussianWindowPacket | None,
        *,
        independent: bool,
    ) -> dict[str, Any] | None:
        """Record window views, shared-frame links and cross-window tracks."""

        if not self.structure_graph_enabled:
            return None
        window_id = int(packet.window_id)
        local = packet.local_poses_c2w.detach().double().cpu()
        relative = canonicalize_c2w(torch.linalg.inv(local[0]) @ local)
        covariance = {
            str(key): torch.as_tensor(value, dtype=torch.float64).cpu()
            for key, value in dict(
                packet.metadata.get("local_ba_v2_relative_pose_covariance", {}) or {}
            ).items()
        }
        self._structure_window_views[window_id] = {
            "frame_ids": tuple(int(value) for value in packet.frame_ids),
            "local_poses": relative,
            "covariance": covariance,
        }
        diagnostics: dict[str, Any] = {
            "enabled": True,
            "covariance_keys": len(covariance),
        }
        if independent and previous_packet is not None and self.keyframe_sim3_graph:
            links = self._structure_shared_frame_links(previous_packet, packet)
            self._structure_links.extend(links)
            diagnostics["shared_frame_links"] = [
                {
                    "frame_id": link.frame_id,
                    "scale_ratio": link.scale_ratio,
                    "support": link.support,
                }
                for link in links
            ]
        if not self.structure_ba_enabled:
            return diagnostics
        source_packet = previous_packet if independent else packet
        target_packet = packet if independent else None
        if source_packet is None:
            diagnostics["reason"] = "first_window"
            return diagnostics
        source_mode = self.structure_ba_config.track_source
        sources = (
            ("chunk_stride", "track_ba_v2") if source_mode == "both" else (source_mode,)
        )
        budget = max(1, self.structure_ba_config.max_tracks_per_node // len(sources))
        for source in sources:
            if source == "chunk_stride":
                block, block_diagnostics = self._structure_chunk_stride_block(
                    source_packet, target_packet, budget
                )
            else:
                block, block_diagnostics = self._structure_track_ba_v2_block(
                    source_packet, target_packet, budget
                )
            if block is not None:
                block.metadata["source_node"] = self.window_anchor_nodes.get(
                    int(source_packet.window_id)
                )
                block.metadata["target_node"] = (
                    self.window_anchor_nodes.get(int(target_packet.window_id))
                    if target_packet is not None
                    else self.window_end_nodes.get(
                        int(source_packet.window_id),
                        int(source_packet.frame_ids[self.chunk_stride_target_index]),
                    )
                )
                self._structure_blocks.append(block)
            diagnostics[source] = block_diagnostics
        return diagnostics

    def _structure_window_local_pose(
        self, window_id: int, view: int, frame_id: int, node: int
    ) -> torch.Tensor | None:
        if self.frame_pose_owner_node.get(int(frame_id)) == int(node):
            current = self.frame_local_pose_in_owner.get(int(frame_id))
            if current is not None:
                return current.detach().double().cpu()
        record = self._structure_window_views.get(int(window_id))
        if record is None or int(view) >= int(record["local_poses"].shape[0]):
            return None
        return record["local_poses"][int(view)]

    def _structure_resolve(self, window_id: int, view: int, frame_id: int):
        if self.two_frame_chunk_full_sim3_enabled:
            node = self.window_anchor_nodes.get(int(window_id))
            if node is None or int(node) not in self.graph.nodes:
                return None
            local = self._structure_window_local_pose(window_id, view, frame_id, int(node))
            return None if local is None else (int(node), local)
        node = self.frame_pose_owner_node.get(int(frame_id))
        local = self.frame_local_pose_in_owner.get(int(frame_id))
        if node is None or local is None or int(node) not in self.graph.nodes:
            return None
        return int(node), local.detach().double().cpu()

    def _structure_replaced_pairs(self) -> set[tuple[int, int]]:
        pairs: set[tuple[int, int]] = set()
        for block in self._structure_blocks:
            source = block.metadata.get("source_node")
            target = block.metadata.get("target_node")
            if source is None or target is None or block.num_tracks < 8:
                continue
            pairs.add((int(source), int(target)))
        return pairs

    def _structure_pose_factors(self, trainable: set[int]) -> list[Any]:
        replaced_types = set(self.structure_ba_config.replace_edge_types)
        replaced_pairs = (
            self._structure_replaced_pairs() if self.structure_ba_enabled else set()
        )
        factors = []
        for factor in self.graph.edges:
            source, target = int(factor.source), int(factor.target)
            if source not in trainable and target not in trainable:
                continue
            if (
                str(getattr(factor, "edge_type", "")) in replaced_types
                and (source, target) in replaced_pairs
            ):
                continue
            factors.append(factor)
        return factors

    def _structure_optimize(
        self,
        window_id: int,
        *,
        trigger: str,
        seed_nodes: tuple[int, ...] = (),
        lock_scale: bool,
    ) -> Sim3GraphOptimizeResult:
        """Localized structure BA (window or keyframe nodes) on ``self.graph``."""

        assert self.structure_ba_solver is not None
        cfg = self.structure_ba_config
        started = time.perf_counter()
        order = [
            int(node) for node in self.boundary_node_order if int(node) in self.graph.nodes
        ]
        root = self.graph.fixed_node_id
        fixed = [] if root is None else [int(root)]
        boundary: list[int] = []
        if trigger == "loop":
            position = {node: index for index, node in enumerate(order)}
            selected: set[int] = set()
            for node in seed_nodes:
                if int(node) not in position:
                    continue
                index = position[int(node)]
                low = max(0, index - cfg.loop_neighborhood_nodes)
                high = min(len(order), index + cfg.loop_neighborhood_nodes + 1)
                selected.update(order[low:high])
            trainable = [node for node in order if node in selected and node not in fixed]
        else:
            trainable, boundary = structure_ba_ops.select_active_nodes(
                order,
                cfg.active_nodes,
                self.graph.edges,
                max_covisible=cfg.max_covisible_nodes,
                sequential_edge_types=(
                    *cfg.replace_edge_types,
                    "chunk_stride_dense_spherical",
                    "chunk_skip_dense_spherical",
                    "global_map_anchor_sim3",
                    "global_map_anchor_se3",
                ),
                fixed=fixed,
            )
        pose_factors = self._structure_pose_factors(set(trainable))
        old_nodes = {node: self.graph.nodes[node].clone() for node in trainable}
        if self.keyframe_sim3_graph:
            result, extra = self._structure_optimize_keyframes(
                trainable, pose_factors, lock_scale=lock_scale
            )
        else:
            blocks = self._structure_blocks if self.structure_ba_enabled else []
            assembled = structure_ba_ops.assemble_structure_problem(
                blocks, self._structure_resolve, trainable
            )
            result = self.structure_ba_solver.solve(
                self.graph,
                assembled.problem,
                trainable_ids=trainable,
                pose_factors=pose_factors,
                lock_scale=lock_scale,
            )
            if result.accepted:
                structure_ba_ops.write_back_depths(assembled, result.log_inv_depth)
            extra = {"node_kind": "window"}
        if not all(bool(torch.isfinite(self.graph.nodes[node]).all()) for node in old_nodes):
            self.graph.nodes.update(old_nodes)
            result.accepted = False
            result.reason = "non_finite_node"
        record = {
            "window_id": int(window_id),
            "trigger": str(trigger),
            "boundary_node_ids": [int(node) for node in boundary],
            "scale_locked": bool(lock_scale),
            "wall_ms": 1000.0 * (time.perf_counter() - started),
            **result.diagnostics(),
            **extra,
        }
        self._structure_stats.append(record)
        if self.stage_profiler is not None and hasattr(self.stage_profiler, "add_counter"):
            prefix = f"structure_ba_{trigger}"
            for key in ("num_nodes", "num_tracks", "num_residuals", "iterations"):
                self.stage_profiler.add_counter(int(window_id), f"{prefix}_{key}", float(record[key]))
            self.stage_profiler.add_counter(int(window_id), f"{prefix}_final_cost", float(record["final_cost"]))
            self.stage_profiler.add_counter(int(window_id), f"{prefix}_time_ms", float(record["time_ms"]))
        return result.as_graph_result()

    def _structure_optimize_keyframes(
        self,
        trainable_nodes: list[int],
        pose_factors: list[Any],
        *,
        lock_scale: bool,
    ):
        assert self.structure_ba_solver is not None
        node_to_window = {
            int(node): int(window) for window, node in self.window_anchor_nodes.items()
        }
        trainable_windows = {
            node_to_window[node] for node in trainable_nodes if node in node_to_window
        }
        candidate_blocks = [
            block
            for block in (self._structure_blocks if self.structure_ba_enabled else [])
            if int(block.source_window) in trainable_windows
            or int(block.target_window) in trainable_windows
        ]
        referenced = set(trainable_windows)
        for factor in pose_factors:
            for node in (int(factor.source), int(factor.target)):
                if node in node_to_window:
                    referenced.add(node_to_window[node])
        for block in candidate_blocks:
            referenced.update(int(value) for value in block.obs_window.unique().tolist())
        cfg = self.keyframe_graph_config
        specs: list[KeyframeWindowSpec] = []
        for window in sorted(referenced):
            record = self._structure_window_views.get(window)
            node = self.window_anchor_nodes.get(window)
            if record is None or node is None or int(node) not in self.graph.nodes:
                continue
            frame_ids = record["frame_ids"]
            poses = [
                self._structure_window_local_pose(window, view, frame, int(node))
                for view, frame in enumerate(frame_ids)
            ]
            local = torch.stack(
                [
                    record["local_poses"][view] if pose is None else pose
                    for view, pose in enumerate(poses)
                ]
            )
            local[0] = torch.eye(4, dtype=torch.float64)
            specs.append(
                KeyframeWindowSpec(
                    window_id=window,
                    node_id=int(node),
                    trainable=window in trainable_windows,
                    frame_ids=frame_ids,
                    local_poses=local,
                    keyframe_views=structure_ba_ops.keyframe_views_for(
                        len(frame_ids), cfg.keyframe_views, self.chunk_stride_target_index
                    ),
                    relative_covariance=record["covariance"],
                )
            )
        spec_windows = {spec.window_id for spec in specs}
        links = [
            link
            for link in self._structure_links
            if link.source_window in spec_windows and link.target_window in spec_windows
        ]
        usable_factors = [
            factor
            for factor in pose_factors
            if node_to_window.get(int(factor.source)) in spec_windows
            and node_to_window.get(int(factor.target)) in spec_windows
        ]
        build = structure_ba_ops.build_keyframe_graph(
            self.graph, specs, links, usable_factors, cfg
        )

        def resolve(window: int, view: int, frame: int):
            del frame
            node = build.keyframe_node.get((int(window), int(view)))
            if node is not None:
                return node, torch.eye(4, dtype=torch.float64)
            spec = build.windows.get(int(window))
            anchor = build.keyframe_node.get((int(window), 0))
            if spec is None or anchor is None:
                return None
            return anchor, spec.local_poses[int(view)].double()

        assembled = structure_ba_ops.assemble_structure_problem(
            candidate_blocks, resolve, build.trainable_ids
        )
        result = self.structure_ba_solver.solve(
            build.graph,
            assembled.problem,
            trainable_ids=build.trainable_ids,
            pose_factors=build.pose_factors,
            lock_scale=lock_scale,
        )
        extra: dict[str, Any] = {
            "node_kind": "keyframe",
            "keyframe_graph": build.diagnostics,
            "window_nodes": sorted(int(spec.node_id) for spec in specs if spec.trainable),
        }
        if result.accepted:
            structure_ba_ops.write_back_depths(assembled, result.log_inv_depth)
            projected = structure_ba_ops.project_keyframes_to_windows(
                build, iterations=cfg.projection_iterations
            )
            for node, value in projected.items():
                current = self.graph.nodes[int(node)]
                self.graph.nodes[int(node)] = value.to(
                    device=current.device, dtype=current.dtype
                )
            if self.full_sim3["enabled"] and self.full_sim3["persist_keyframe_poses"]:
                extra["persisted_keyframe_poses"] = self._stage_keyframe_frame_locals(
                    build, projected
                )
            result.optimized_node_ids = tuple(sorted(projected))
        else:
            result.optimized_node_ids = tuple(extra["window_nodes"])
        return result, extra

    def _structure_summary(self) -> dict[str, Any]:
        records = list(self._structure_stats)

        def stats(key: str) -> dict[str, float]:
            values = [float(record.get(key, 0.0)) for record in records]
            if not values:
                return {"mean": 0.0, "max": 0.0}
            return {"mean": sum(values) / len(values), "max": max(values)}

        return {
            "enabled": bool(self.structure_ba_enabled),
            "node_mode": self.node_mode,
            "runs": len(records),
            "accepted_runs": sum(1 for record in records if record.get("accepted")),
            "periodic_runs": sum(1 for record in records if record.get("trigger") == "periodic"),
            "loop_runs": sum(1 for record in records if record.get("trigger") == "loop"),
            "time_ms": stats("time_ms"),
            "wall_ms": stats("wall_ms"),
            "linear_solve_ms": stats("linear_solve_ms"),
            "num_nodes": stats("num_nodes"),
            "num_tracks": stats("num_tracks"),
            "num_residuals": stats("num_residuals"),
            "iterations": stats("iterations"),
            "track_blocks": len(self._structure_blocks),
            "total_tracks": sum(block.num_tracks for block in self._structure_blocks),
            "records": records,
        }

    @staticmethod
    def _part_localization(
        part: Any,
        count: int,
        *,
        swapped: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Per-point (source_grid, target_grid, source_noisy, target_noisy) of one part.

        Returns ``None`` when the verifier did not record localization grids;
        unified whitening then falls back to the packet grid and treats both
        ends as noisy (conservative).
        """

        metadata = dict(getattr(part, "metadata", None) or {})
        source_grid = metadata.get("source_localization_grid_hw")
        target_grid = metadata.get("target_localization_grid_hw")
        if source_grid is None or target_grid is None:
            return None
        source_noisy = bool(metadata.get("source_noisy", True))
        target_noisy = bool(metadata.get("target_noisy", True))
        if swapped:
            source_grid, target_grid = target_grid, source_grid
            source_noisy, target_noisy = target_noisy, source_noisy

        def grid(value: Any) -> torch.Tensor:
            return torch.tensor(
                [int(value[0]), int(value[1])], dtype=torch.float32
            ).expand(int(count), 2).clone()

        return (
            grid(source_grid),
            grid(target_grid),
            torch.full((int(count),), source_noisy, dtype=torch.bool),
            torch.full((int(count),), target_noisy, dtype=torch.bool),
        )

    @staticmethod
    def _attach_localization(
        factor: DenseSphericalFactorBlock,
        parts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None],
    ) -> DenseSphericalFactorBlock:
        if not parts or any(part is None for part in parts):
            return factor
        device = factor.source_bearing.device
        factor.source_grid_hw = torch.cat([part[0] for part in parts]).to(device)  # type: ignore[index]
        factor.target_grid_hw = torch.cat([part[1] for part in parts]).to(device)  # type: ignore[index]
        factor.source_noisy = torch.cat([part[2] for part in parts]).to(device)  # type: ignore[index]
        factor.target_noisy = torch.cat([part[3] for part in parts]).to(device)  # type: ignore[index]
        return factor

    def _merge_loop_dense_factors(
        self,
        result: PanoramaLoopVerification,
        *,
        edge_type: str = "loop_dense_spherical",
    ) -> DenseSphericalFactorBlock | None:
        source_window = int(result.source_window_id)
        target_window = int(result.target_window_id)
        if source_window not in self.window_anchor_nodes or target_window not in self.window_anchor_nodes:
            return None
        source_bearing_parts: list[torch.Tensor] = []
        target_bearing_parts: list[torch.Tensor] = []
        source_depth_parts: list[torch.Tensor] = []
        target_depth_parts: list[torch.Tensor] = []
        use_depth = False
        reference: DenseSphericalLoopMeasurement | None = None
        localization_parts: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ] = []
        for factor in result.dense_factors:
            if int(factor.source) == source_window and int(factor.target) == target_window:
                source_bearing_parts.append(factor.source_bearing)
                target_bearing_parts.append(factor.target_bearing)
                source_depth_parts.append(factor.source_depth)
                target_depth_parts.append(factor.target_depth)
                swapped = False
            elif int(factor.source) == target_window and int(factor.target) == source_window:
                # Swap reverse queries into the canonical loop source->target
                # direction so one observation creates one graph factor block.
                source_bearing_parts.append(factor.target_bearing)
                target_bearing_parts.append(factor.source_bearing)
                source_depth_parts.append(factor.target_depth)
                target_depth_parts.append(factor.source_depth)
                swapped = True
            else:
                continue
            localization_parts.append(
                self._part_localization(
                    factor, int(factor.source_depth.numel()), swapped=swapped
                )
            )
            reference = factor
            use_depth = use_depth or bool(factor.use_depth)
        if reference is None or not source_bearing_parts:
            return None
        source_bearing = torch.cat(source_bearing_parts, dim=0)
        target_bearing = torch.cat(
            [value.to(source_bearing) for value in target_bearing_parts], dim=0
        )
        source_depth = torch.cat(
            [value.to(source_bearing) for value in source_depth_parts], dim=0
        )
        target_depth = torch.cat(
            [value.to(source_bearing) for value in target_depth_parts], dim=0
        )
        identity = torch.eye(4, device=source_bearing.device, dtype=source_bearing.dtype)
        metadata = dict(result.metadata)
        metadata.update(
            {
                "source_window_id": source_window,
                "target_window_id": target_window,
                "source_frame_id": int(self.window_anchor_nodes[source_window]),
                "target_frame_id": int(self.window_anchor_nodes[target_window]),
                "num_matches": int(source_depth.numel()),
                "weight_mode": "fibonacci_equal_after_hard_gates",
                "bidirectional_matches_merged": True,
            }
        )
        merged_factor = DenseSphericalFactorBlock(
            source=int(self.window_anchor_nodes[source_window]),
            target=int(self.window_anchor_nodes[target_window]),
            source_local_pose=identity,
            target_local_pose=identity.clone(),
            source_bearing=source_bearing,
            target_bearing=target_bearing,
            source_depth=source_depth,
            target_depth=target_depth,
            factor_weight=torch.ones_like(source_depth),
            depth_factor_weight=reference.depth_factor_weight,
            s2_huber_delta_deg=reference.s2_huber_delta_deg,
            use_depth=use_depth,
            robust_delta=reference.robust_delta,
            edge_type=str(edge_type),
            dcs_phi=reference.dcs_phi,
            **self._dense_factor_information_options(),
            metadata=metadata,
        )
        return self._attach_localization(merged_factor, localization_parts)

    def _process_boundary_packet_impl(
        self,
        packet: LocalGaussianWindowPacket,
    ) -> GlobalWindowBackendResult:
        if not self.enabled:
            raise RuntimeError("SphericalSelfiGlobalBackend is disabled")
        window_id = int(packet.window_id)
        if window_id in self.packets:
            raise ValueError(f"Duplicate local Gaussian window id {window_id}")
        if len(packet.frame_ids) < 2:
            raise ValueError("Boundary-frame graph requires at least two frames per window")
        if (
            self.chunk_first_stride_graph
            and len(packet.frame_ids) <= self.chunk_stride_target_index
        ):
            raise ValueError(
                "chunk_first_stride requires the configured next-anchor frame"
            )
        refined_packet = self._validate_refined_packet(packet)
        refiner_pending = bool(
            packet.metadata.get("voxel_anchor_refiner_pending", False)
        )
        if (
            refined_packet
            and self.map_optimization_strategy
            not in {
                "pfgs360_full_50_50",
                "pfgs360_official_chunkwise",
            }
        ):
            # Keep the frontend-owned packet immutable even for the first
            # chunk or for failures after alignment has succeeded.
            packet = self._rescaled_packet_copy(packet, 1.0)
        fusion_v2_refiner_post = bool(
            self.fusion_v2_config.enabled
            and self.fusion_v2_config.refiner_post_alignment
            and self.two_frame_global_map_full_sim3_enabled
            and self.window_order
        )
        if (
            self.two_frame_chunk_full_sim3_enabled
            and refiner_pending
            and not fusion_v2_refiner_post
        ):
            # This mode aligns final point maps, so the existing Refiner callback
            # must finish before any cross-chunk geometry is sampled.
            packet = self._finalize_pose_canonicalized_refiner_packet(packet)
            refiner_pending = False

        start_frame = int(packet.frame_ids[0])
        end_frame = int(packet.frame_ids[-1])
        alignment_diagnostics: dict[str, Any] = {}
        sequential_overlap_edge: Sim3GraphEdge | None = None
        sequential_overlap_dense: tuple[DenseSphericalFactorBlock, ...] = ()
        sequential_overlap_pose: tuple[CoincidentPanoramaFactor, ...] = ()
        pointmap_overlap_measurement: torch.Tensor | None = None
        pointmap_sim3_start_transform: torch.Tensor | None = None
        global_map_anchor_succeeded = False
        if not self.window_order:
            aligned = True
            start_transform = sim3_identity(device=packet.local_poses_c2w.device)
            if self.two_frame_chunk_full_sim3_enabled:
                pointmap_sim3_start_transform = start_transform.detach().clone()
                alignment_diagnostics = {
                    "reason": "first_window",
                    "mode": self.rendered_overlap_alignment_mode,
                    "alignment_method": "identity_global_anchor",
                    "absolute_scale": 1.0,
                    "s_absolute": 1.0,
                    "chunk_scale_normalization": 1.0,
                    "pose_prior_used": False,
                    "overlap_edge_inserted": False,
                    "accepted": True,
                }
            else:
                alignment_diagnostics = {
                    "reason": "first_window",
                    "mode": (
                        self.rendered_overlap_alignment_mode
                        if self.two_frame_overlap_enabled
                        else (
                            "shared_frame_scale_only"
                            if refined_packet
                            else "legacy_sim3"
                        )
                    ),
                    "shared_scale": 1.0,
                    "s_shared": 1.0,
                    "absolute_scale": 1.0,
                    "s_absolute": 1.0,
                    "chunk_scale_normalization": 1.0,
                    "c": 1.0,
                    "accepted": True,
                }
            if refiner_pending:
                packet = self._finalize_pose_canonicalized_refiner_packet(packet)
        else:
            previous_id = int(self.window_order[-1])
            previous_packet = self._last_full_packet
            if previous_packet is None or int(previous_packet.window_id) != previous_id:
                raise RuntimeError("The previous full-resolution window packet is unavailable")
            if (
                self.chunk_first_stride_graph
                and self.two_frame_chunk_full_sim3_enabled
            ):
                if start_frame in self.graph.nodes:
                    raise RuntimeError(
                        f"Independent chunk-first node {start_frame} already exists"
                    )
                previous_transform = self._window_anchor_transforms()[
                    previous_id
                ].to(packet.local_poses_c2w)
                if self.two_frame_global_map_full_sim3_enabled:
                    with measure_stage(
                        self.stage_profiler, window_id, "cross_window_alignment"
                    ):
                        (
                            start_transform,
                            pointmap_overlap_measurement,
                            global_map_anchor_succeeded,
                            alignment_diagnostics,
                        ) = self._global_map_overlap_alignment(
                            previous_packet,
                            packet,
                            previous_transform,
                        )
                else:
                    with measure_stage(
                        self.stage_profiler, window_id, "cross_window_alignment"
                    ):
                        (
                            pointmap_overlap_measurement,
                            alignment_diagnostics,
                        ) = self._pointmap_overlap_alignment(
                            previous_packet,
                            packet,
                        )
                    start_transform = (
                        None
                        if pointmap_overlap_measurement is None
                        else previous_transform
                        @ pointmap_overlap_measurement.to(previous_transform)
                    )
                if pointmap_overlap_measurement is None or start_transform is None:
                    self._last_overlap_alignment_failure = copy.deepcopy(
                        alignment_diagnostics
                    )
                    alignment_label = (
                        "global-map/point-map Sim(3)"
                        if self.two_frame_global_map_full_sim3_enabled
                        else "point-map Sim(3)"
                    )
                    raise RuntimeError(
                        f"Window {window_id} {alignment_label} alignment failed: "
                        f"{alignment_diagnostics.get('reason', 'unknown')}; "
                        f"diagnostics={alignment_diagnostics!r}"
                    )
                if fusion_v2_refiner_post and refiner_pending:
                    (
                        packet,
                        start_transform,
                        fusion_v2_post_diagnostics,
                    ) = self._fusion_v2_post_alignment_refiner(
                        previous_packet,
                        packet,
                        previous_transform,
                        start_transform,
                    )
                    refiner_pending = False
                    if fusion_v2_post_diagnostics.get("two_stage_used_refined"):
                        pointmap_overlap_measurement = (
                            sim3_inverse(previous_transform)
                            @ start_transform.to(previous_transform)
                        ).detach()
                    alignment_diagnostics.update(fusion_v2_post_diagnostics)
                if self.two_frame_global_map_full_sim3_enabled:
                    pointmap_sim3_start_transform = start_transform.detach().clone()
                else:
                    previous_sim3_transform = (
                        self._pointmap_sim3_window_transforms.get(previous_id)
                    )
                    if previous_sim3_transform is None:
                        raise RuntimeError(
                            f"Previous window {previous_id} has no point-map Sim(3) "
                            "diagnostic transform"
                        )
                    pointmap_sim3_start_transform = (
                        previous_sim3_transform
                        @ pointmap_overlap_measurement.to(previous_sim3_transform)
                    )
                absolute_scale = float(
                    sim3_components(start_transform)[0].detach().cpu()
                )
                alignment_diagnostics.update(
                    {
                        "graph_role": (
                            "absolute_map_scale_anchor"
                            if global_map_anchor_succeeded
                            else "chunk_node_initialization_only"
                        ),
                        "node_initialization_source": (
                            "global_map_render_full_sim3"
                            if global_map_anchor_succeeded
                            else "overlap_pointmap_full_sim3"
                        ),
                        "absolute_scale": absolute_scale,
                        "s_absolute": absolute_scale,
                        "chunk_scale_normalization": 1.0,
                        "overlap_edge_inserted": False,
                    }
                )
                packet.metadata["global_alignment_local_scale"] = 1.0
                aligned = True
            elif self.chunk_first_stride_graph:
                if start_frame not in self.graph.nodes:
                    raise RuntimeError(
                        f"Canonical chunk-first node {start_frame} is missing"
                    )
                previous_transform = self._window_anchor_transforms()[
                    previous_id
                ].to(packet.local_poses_c2w)
                bridge_input_packet = packet
                local_scale, alignment_diagnostics = (
                    self._estimate_canonical_ba_overlap_scale(
                        previous_packet,
                        bridge_input_packet,
                    )
                )
                if local_scale is None:
                    raise RuntimeError(
                        f"Window {window_id} BA-overlap scale failed: "
                        f"{alignment_diagnostics.get('reason', 'unknown')}"
                    )
                normalized_packet = self._rescaled_packet_copy(
                    bridge_input_packet, local_scale
                )
                start_transform = self.graph.transform(start_frame).clone().to(
                    normalized_packet.local_poses_c2w
                )
                overlap = self._overlap_frame_ids(
                    previous_packet,
                    normalized_packet,
                )
                known_global_poses = tuple(
                    self._known_overlap_global_pose(
                        previous_packet,
                        frame_id,
                        previous_transform,
                    )
                    for frame_id in overlap
                )
                predicted_second = apply_sim3_to_c2w(
                    start_transform,
                    normalized_packet.local_poses_c2w[1],
                )
                overlap_rotation_error = self._rotation_error_deg(
                    known_global_poses[1][:3, :3].to(predicted_second),
                    predicted_second[:3, :3],
                )
                overlap_center_error = float(
                    torch.linalg.norm(
                        known_global_poses[1][:3, 3].to(predicted_second)
                        - predicted_second[:3, 3]
                    )
                    .detach()
                    .cpu()
                )
                alignment_diagnostics.update(
                    {
                        "graph_role": "diagnostic_only_no_factor",
                        "existing_node_id": start_frame,
                        "raw_ba_to_canonical_rotation_error_deg": (
                            overlap_rotation_error
                        ),
                        "raw_ba_to_canonical_center_error": overlap_center_error,
                        "node_sim3_scale_updated": False,
                        "quality_gating_enabled": False,
                        "accepted": True,
                        "reason": "accepted_without_overlap_pose_gate",
                    }
                )
                packet = self._canonicalize_packet_from_two_known_poses(
                    normalized_packet,
                    start_transform,
                    (known_global_poses[0], known_global_poses[1]),
                )
                if refined_packet:
                    packet = self._finalize_pose_canonicalized_refiner_packet(
                        packet
                    )
                packet.metadata["global_alignment_local_scale"] = float(
                    local_scale
                )
                aligned = True
            elif self.two_frame_known_pose_bridge_enabled:
                previous_anchor = self.window_anchor_nodes[previous_id]
                previous_transform = self._window_anchor_transforms()[
                    previous_id
                ].to(packet.local_poses_c2w)
                bridge_input_packet = packet
                bridge = self._solve_known_pose_bridge(
                    previous_packet,
                    bridge_input_packet,
                    previous_transform,
                )
                packet = self._finalize_pose_canonicalized_refiner_packet(
                    bridge.packet
                )
                start_transform = bridge.owner_transform.to(
                    packet.local_poses_c2w
                )
                alignment_diagnostics = dict(bridge.diagnostics)
                if (
                    self.two_frame_bridge_depth_scale_enabled
                    and self.post_refiner_scale_recheck_enabled
                ):
                    post_frames = self._collect_known_pose_bridge_frames(
                        previous_packet,
                        packet,
                        previous_transform,
                        exclude_current_target_only=False,
                    )
                    post_scale, _, post_diagnostics = (
                        self._estimate_known_pose_bridge_scale(
                            post_frames,
                            previous_transform,
                            mode="depth",
                        )
                    )
                    post_scale_recheck_accepted = post_scale is not None
                    if post_scale is None:
                        post_scale = float(
                            sim3_components(start_transform)[0].detach().cpu()
                        )
                    alignment_diagnostics.update(
                        {
                            "post_refiner_scale_recheck_accepted": bool(
                                post_scale_recheck_accepted
                            ),
                            "post_refiner_scale_recheck_reason": str(
                                post_diagnostics.get("reason", "unknown")
                            ),
                            "post_refiner_candidate_scale": float(
                                post_diagnostics.get("absolute_scale", post_scale)
                            ),
                        }
                    )
                    pre_scale = float(
                        sim3_components(start_transform)[0].detach().cpu()
                    )
                    relative_change = abs(post_scale / pre_scale - 1.0)
                    alignment_diagnostics.update(
                        {
                            "post_refiner_scale": float(post_scale),
                            "post_refiner_scale_relative_change": float(
                                relative_change
                            ),
                            "post_refiner_scale_rerun": False,
                            **{
                                f"post_refiner_{key}": value
                                for key, value in post_diagnostics.items()
                                if key not in {"accepted", "reason"}
                            },
                        }
                    )
                    if (
                        relative_change
                        > self.post_refiner_scale_max_relative_change
                    ):
                        raise RuntimeError(
                            "Post-Refiner scale changed by "
                            f"{relative_change:.3f}, exceeding "
                            f"{self.post_refiner_scale_max_relative_change:.3f}"
                        )
                    if (
                        relative_change
                        > self.post_refiner_scale_rerun_threshold
                    ):
                        known_global = (
                            post_frames[0].known_global_pose,
                            post_frames[1].known_global_pose,
                        )
                        start_transform = self._bridge_owner_from_first_pose(
                            post_scale,
                            bridge_input_packet.local_poses_c2w[0],
                            known_global[0],
                        ).to(packet.local_poses_c2w)
                        rerun_packet = (
                            self._canonicalize_packet_from_two_known_poses(
                                bridge_input_packet,
                                start_transform,
                                known_global,
                            )
                        )
                        packet = self._finalize_pose_canonicalized_refiner_packet(
                            rerun_packet
                        )
                        alignment_diagnostics[
                            "post_refiner_scale_rerun"
                        ] = True
                        alignment_diagnostics["absolute_scale"] = float(
                            post_scale
                        )
                        alignment_diagnostics["s_absolute"] = float(post_scale)
                        previous_scale = float(
                            sim3_components(previous_transform)[0]
                            .detach()
                            .cpu()
                        )
                        alignment_diagnostics["measurement_scale"] = float(
                            post_scale / previous_scale
                        )
                        final_frames = self._collect_known_pose_bridge_frames(
                            previous_packet,
                            packet,
                            previous_transform,
                            exclude_current_target_only=False,
                        )
                        final_scale, _, final_scale_diagnostics = (
                            self._estimate_known_pose_bridge_scale(
                                final_frames,
                                previous_transform,
                                mode="depth",
                            )
                        )
                        final_scale_recheck_accepted = final_scale is not None
                        if final_scale is None:
                            final_scale = float(post_scale)
                        alignment_diagnostics.update(
                            {
                                "post_refiner_final_scale_recheck_accepted": bool(
                                    final_scale_recheck_accepted
                                ),
                                "post_refiner_final_scale_recheck_reason": str(
                                    final_scale_diagnostics.get(
                                        "reason", "unknown"
                                    )
                                ),
                                "post_refiner_final_candidate_scale": float(
                                    final_scale_diagnostics.get(
                                        "absolute_scale", final_scale
                                    )
                                ),
                            }
                        )
                        final_relative_change = abs(
                            final_scale / float(post_scale) - 1.0
                        )
                        alignment_diagnostics[
                            "post_refiner_final_scale"
                        ] = float(final_scale)
                        alignment_diagnostics[
                            "post_refiner_final_scale_relative_change"
                        ] = float(final_relative_change)
                        if (
                            final_relative_change
                            > self.post_refiner_scale_max_relative_change
                        ):
                            raise RuntimeError(
                                "Final post-Refiner scale remained unstable: "
                                f"{final_relative_change:.3f}"
                            )
                (
                    sequential_overlap_edge,
                    sequential_overlap_dense,
                    sequential_overlap_pose,
                    alignment_diagnostics,
                ) = self._known_pose_bridge_constraints(
                    previous_packet,
                    packet,
                    previous_anchor_node=previous_anchor,
                    current_anchor_node=start_frame,
                    previous_owner_transform=previous_transform,
                    current_owner_transform=start_transform,
                    alignment_diagnostics=alignment_diagnostics,
                )
                packet.metadata["global_alignment_local_scale"] = 1.0
                aligned = True
            elif self.two_frame_overlap_enabled:
                previous_anchor = self.window_anchor_nodes[previous_id]
                with measure_stage(
                    self.stage_profiler, window_id, "cross_window_alignment"
                ):
                    (
                        sequential_overlap_edge,
                        sequential_overlap_dense,
                        sequential_overlap_pose,
                        alignment_diagnostics,
                    ) = self._two_frame_overlap_constraints(
                        previous_packet,
                        packet,
                        previous_anchor_node=previous_anchor,
                        current_anchor_node=start_frame,
                        use_rendered_anchors=refined_packet,
                    )
                if sequential_overlap_edge is None:
                    self._last_overlap_alignment_failure = copy.deepcopy(
                        alignment_diagnostics
                    )
                    raise RuntimeError(
                        f"Window {window_id} two-frame alignment failed: "
                        f"{alignment_diagnostics.get('reason', 'unknown')}"
                    )
                previous_transform = self.graph.transform(previous_anchor)
                start_transform = (
                    previous_transform
                    @ sequential_overlap_edge.measurement_target_to_source.to(
                        previous_transform
                    )
                )
                packet.metadata["global_alignment_local_scale"] = 1.0
                aligned = True
            else:
                if int(previous_packet.frame_ids[-1]) != start_frame:
                    raise RuntimeError(
                        f"Boundary continuity violated: previous end={previous_packet.frame_ids[-1]} "
                        f"current start={start_frame}"
                    )
                if start_frame not in self.graph.nodes:
                    raise RuntimeError(f"Shared boundary node {start_frame} is missing")
            if (
                refined_packet
                and not self.two_frame_overlap_enabled
                and not self.chunk_first_stride_graph
            ):
                start_transform = self.graph.transform(start_frame).clone()
                local_scale, alignment_diagnostics = (
                    self._rendered_shared_frame_alignment(
                        previous_packet,
                        packet,
                        start_transform,
                    )
                )
                if local_scale is None:
                    raise RuntimeError(
                        f"Window {window_id} rendered shared-frame scale alignment failed: "
                        f"{alignment_diagnostics.get('reason', 'unknown')}"
                    )
                packet = self._rescaled_packet_copy(packet, local_scale)
                packet.pre_depth_shift_depth = None
                aligned = True
            elif (
                not refined_packet
                and not self.two_frame_overlap_enabled
                and not self.chunk_first_stride_graph
            ):
                alignment_attempts: list[dict[str, Any]] = []
                measurement, attempt_diagnostics = self._shared_frame_alignment(
                    previous_packet, packet
                )
                alignment_attempts.append(
                    {"stage": "ba_pose_shifted_depth", **attempt_diagnostics}
                )
                recovery_stage = "ba_pose_shifted_depth"
                if measurement is None and self._restore_packet_pre_shift_depth(packet):
                    measurement, attempt_diagnostics = self._shared_frame_alignment(
                        previous_packet, packet
                    )
                    alignment_attempts.append(
                        {"stage": "ba_pose_depth_shift_rollback", **attempt_diagnostics}
                    )
                    recovery_stage = "ba_pose_depth_shift_rollback"
                if measurement is None:
                    self._synchronize_shared_canonical_depth(
                        previous_packet,
                        packet,
                        start_frame,
                    )
                    measurement, attempt_diagnostics = self._shared_frame_alignment(
                        previous_packet, packet
                    )
                    alignment_attempts.append(
                        {"stage": "canonical_depth_retry", **attempt_diagnostics}
                    )
                    recovery_stage = "canonical_depth_retry"
                alignment_diagnostics = dict(attempt_diagnostics)
                alignment_diagnostics.update(
                    {
                        "alignment_attempts": alignment_attempts,
                        "alignment_recovery_stage": recovery_stage,
                        "depth_shift_rollback": bool(
                            packet.metadata.get("depth_shift_rollback", False)
                        ),
                    }
                )
                if measurement is None:
                    if not self.allow_unaligned_fallback:
                        raise RuntimeError(
                            f"Window {window_id} cannot be aligned to previous window {previous_id}: "
                            f"{alignment_diagnostics.get('reason', 'unknown')}"
                        )
                    start_transform = self.graph.transform(start_frame).clone()
                    aligned = False
                else:
                    previous_anchor = self.window_anchor_nodes[previous_id]
                    raw_start_transform = (
                        self.graph.transform(previous_anchor)
                        @ measurement.to(self.graph.transform(previous_anchor))
                    )
                    start_transform = self.graph.transform(start_frame).clone()
                    canonicalization = sim3_inverse(start_transform) @ raw_start_transform
                    scale, rotation, translation = sim3_components(canonicalization)
                    local_scale = float(scale.detach().cpu())
                    self._rescale_packet_geometry(packet, local_scale)
                    self._synchronize_shared_canonical_depth(
                        previous_packet,
                        packet,
                        start_frame,
                    )
                    packet.pre_depth_shift_depth = None
                    rotation_trace = rotation.diagonal().sum()
                    rotation_angle = torch.acos(
                        ((rotation_trace - 1.0) * 0.5).clamp(-1.0, 1.0)
                    )
                    alignment_diagnostics.update(
                        {
                            "chunk_scale_normalization": local_scale,
                            "canonical_rotation_mismatch_deg": float(
                                torch.rad2deg(rotation_angle).detach().cpu()
                            ),
                            "canonical_translation_mismatch": float(
                                translation.norm().detach().cpu()
                            ),
                        }
                    )
                    aligned = True

        # Recovery state is needed only while this packet is the incoming
        # target.  Once admitted it becomes the canonical source for the next
        # boundary and the dense backup can be released.
        packet.pre_depth_shift_depth = None
        skip_factor_added = False

        if (
            self.chunk_first_stride_graph
            and self.two_frame_chunk_full_sim3_enabled
        ):
            if start_frame in self.graph.nodes:
                raise RuntimeError(
                    f"Independent chunk-first node {start_frame} already exists"
                )
            self.graph.add_node(start_frame, start_transform)
            self.boundary_node_order.append(start_frame)
            self._chunk_node_initial_scale[start_frame] = float(
                sim3_components(start_transform)[0].detach().cpu()
            )
            boundary_diagnostics = dict(alignment_diagnostics)
            if self.window_order:
                previous_packet = self._last_full_packet
                if previous_packet is None:
                    raise RuntimeError(
                        "The previous full-resolution chunk packet is unavailable"
                    )
                if pointmap_overlap_measurement is None:
                    raise RuntimeError(
                        "Point-map alignment measurement is unavailable for the "
                        "cross-packet stride factor"
                    )
                (
                    stride_factor,
                    stride_measurement,
                    stride_holdout,
                    stride_diagnostics,
                ) = self._chunk_stride_factor(
                    previous_packet,
                    expected_target_index=self.chunk_stride_target_index,
                    reference_measurement=pointmap_overlap_measurement,
                    allow_pose_fallback=False,
                    target_packet=packet,
                    target_packet_index=0,
                )
                if stride_factor is None or stride_measurement is None:
                    raise RuntimeError(
                        f"Window {window_id} cannot construct a cross-packet "
                        "chunk-first factor: "
                        f"{stride_diagnostics.get('reason', 'unknown')}"
                    )
                chain_anchor_information = (
                    self._chain_scale_anchor_information.pop(int(window_id), None)
                    if getattr(self, "pointmap_chain_scale", False)
                    else None
                )
                if global_map_anchor_succeeded and getattr(
                    self, "pointmap_chain_scale", False
                ):
                    # scale_source=pointmap_chain: the stride factor keeps its
                    # depth residual and scale Jacobian (the chain owns scale);
                    # the map anchor constrains SE(3) only.
                    stride_factor.metadata["pointmap_chain_controls_scale"] = True
                    stride_diagnostics["pointmap_chain_controls_scale"] = True
                    root_node = self.graph.fixed_node_id
                    if root_node is None:
                        raise RuntimeError("Global-map SE(3) anchor requires a fixed root node")
                    anchor_reference = "root"
                    if (
                        self.full_sim3["enabled"]
                        and self.full_sim3["map_anchor_reference"] == "previous"
                        and int(stride_factor.source) in self.graph.nodes
                        and int(stride_factor.source) != int(start_frame)
                    ):
                        # Relative registration: the same SE(3) information
                        # (right perturbation of the new node), measured from
                        # the previous chain node so loop corrections that
                        # move the history are not pulled back to the map
                        # pose this window was registered against.
                        root_node = int(stride_factor.source)
                        anchor_reference = "previous"
                    if chain_anchor_information is not None:
                        root_transform = self.graph.transform(root_node)
                        anchor_sqrt = psd_sqrt_information(
                            chain_anchor_information.to(root_transform)
                        )
                        root_edge = Sim3GraphEdge(
                            source=int(root_node),
                            target=int(start_frame),
                            measurement_target_to_source=(
                                sim3_inverse(root_transform)
                                @ start_transform.to(root_transform)
                            ).detach(),
                            information_diag=chain_anchor_information.diagonal()
                            .to(root_transform)
                            .clone(),
                            edge_type="global_map_anchor_se3",
                            metadata={
                                "valid_points": int(
                                    alignment_diagnostics.get("valid_points", 0)
                                ),
                                "se3_only_information": True,
                                "anchor_reference": anchor_reference,
                                # The sqrt information comes from the fit in
                                # absolute units; the graph's baseline
                                # translation scaling (1/||t_root->node||)
                                # would count it twice, so it is skipped
                                # with or without unified whitening.
                                "unified_whitening": True,
                            },
                            sqrt_information=anchor_sqrt,
                        )
                        self.graph.add_edge(root_edge)
                    boundary_diagnostics["global_map_anchor_edge"] = {
                        "inserted": chain_anchor_information is not None,
                        "source": int(root_node),
                        "target": int(start_frame),
                        "edge_type": "global_map_anchor_se3",
                        "anchor_reference": anchor_reference,
                    }
                elif global_map_anchor_succeeded:
                    if not isinstance(stride_factor, DenseSphericalFactorBlock):
                        raise RuntimeError(
                            "Global-map alignment requires a dense SphereGlue stride factor"
                        )
                    fusion_diagnostics = dict(
                        alignment_diagnostics.get("map_scale_fusion", {}) or {}
                    )
                    soft_scale_fusion = bool(
                        self.factor_whitener is not None
                        and self.whitening_config.map_scale_fusion
                        and fusion_diagnostics.get("fused", False)
                    )
                    if not soft_scale_fusion:
                        stride_factor.use_depth = False
                        stride_factor.optimize_scale = False
                        stride_factor.metadata["map_controls_scale"] = True
                        stride_factor.metadata["depth_residual_disabled"] = True
                        stride_factor.metadata["scale_jacobian_disabled"] = True
                        stride_diagnostics.update(
                            {
                                "factor_representation": "dense_spherical_bearing",
                                "map_controls_scale": True,
                                "depth_residual_disabled": True,
                                "scale_jacobian_disabled": True,
                            }
                        )
                    else:
                        # Section-17 soft fusion: the chain keeps its depth
                        # (point-map scale evidence) and the map anchor below
                        # contributes the render scale with its own variance.
                        stride_factor.metadata["map_scale_soft_fusion"] = True
                        stride_diagnostics["map_scale_soft_fusion"] = True
                    root_node = self.graph.fixed_node_id
                    if root_node is None:
                        raise RuntimeError("Global-map scale anchor requires a fixed root node")
                    root_transform = self.graph.transform(root_node)
                    support = int(alignment_diagnostics.get("valid_points", 0))
                    confidence = min(8.0, max(1.0, math.sqrt(float(support) / 64.0)))
                    map_variance = alignment_diagnostics.get("map_log_scale_variance")
                    anchor_observation = start_transform
                    anchor_sqrt_information = None
                    anchor_metadata: dict[str, Any] = {
                        "valid_points": support,
                        "information_confidence": confidence,
                        "scale_only_information": True,
                    }
                    anchor_information = start_transform.new_tensor(
                        [
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.75
                            * confidence
                            * self.global_map_anchor_scale_information_scale,
                        ]
                    )
                    if (
                        self.factor_whitener is not None
                        and map_variance is not None
                        and math.isfinite(float(map_variance))
                        and float(map_variance) > 0.0
                    ):
                        if soft_scale_fusion:
                            # The anchor observes the map-render scale, not
                            # the fused node initialization.
                            _, anchor_rotation, anchor_translation = sim3_components(
                                start_transform
                            )
                            anchor_observation = sim3_from_components(
                                start_transform.new_tensor(
                                    math.exp(
                                        float(
                                            alignment_diagnostics[
                                                "map_log_scale_observation"
                                            ]
                                        )
                                    )
                                ),
                                anchor_rotation,
                                anchor_translation,
                            )
                        anchor_information = start_transform.new_tensor(
                            [0.0] * 6 + [1.0 / float(map_variance)]
                        )
                        anchor_sqrt_information = torch.diag(
                            anchor_information.sqrt()
                        )
                        anchor_metadata.update(
                            {
                                "unified_whitening": True,
                                "map_log_scale_variance": float(map_variance),
                                "map_scale_soft_fusion": soft_scale_fusion,
                            }
                        )
                    root_edge = Sim3GraphEdge(
                        source=int(root_node),
                        target=int(start_frame),
                        measurement_target_to_source=(
                            sim3_inverse(root_transform)
                            @ anchor_observation.to(root_transform)
                        ).detach(),
                        information_diag=anchor_information,
                        edge_type="global_map_anchor_sim3",
                        metadata=anchor_metadata,
                        sqrt_information=anchor_sqrt_information,
                    )
                    self.graph.add_edge(root_edge)
                    boundary_diagnostics["global_map_anchor_edge"] = {
                        "inserted": True,
                        "source": int(root_node),
                        "target": int(start_frame),
                        "information_confidence": confidence,
                    }
                self.graph.add_edge(stride_factor)
                if stride_holdout is not None:
                    self._chunk_stride_holdouts[
                        (
                            int(stride_factor.source),
                            int(stride_factor.target),
                            stride_holdout.edge_type,
                        )
                    ] = stride_holdout
                self._sequential_edges_since_optimization += 1
                boundary_diagnostics["chunk_stride_factor"] = stride_diagnostics
                boundary_diagnostics["covisibility_edges"] = (
                    self._add_covisibility_edges(
                        packet, anchor_node=int(start_frame)
                    )
                )
            else:
                boundary_diagnostics["chunk_stride_factor"] = {
                    "accepted": False,
                    "reason": "first_window_no_predecessor",
                    "edge_inserted": False,
                }
            boundary_diagnostics["skip_edge"] = {
                "enabled": False,
                "reason": "disabled_for_pointmap_chunk_first_mode",
            }
            self.window_anchor_nodes[window_id] = start_frame
            ownership_diagnostics = self._register_independent_chunk_ownership(
                packet,
                owner_node=start_frame,
            )
            boundary_diagnostics.update(ownership_diagnostics)
            if pointmap_sim3_start_transform is None:
                raise RuntimeError(
                    f"Window {window_id} has no point-map Sim(3) diagnostic "
                    "transform"
                )
            self._record_pointmap_sim3_alignment(
                packet,
                pointmap_sim3_start_transform,
            )
            self._register_hierarchical_window(
                window_id, start_frame, start_frame
            )
            structure_track_diagnostics = self._structure_register_window(
                packet,
                self._last_full_packet if self.window_order else None,
                independent=True,
            )
            if structure_track_diagnostics is not None:
                boundary_diagnostics["structure_tracks"] = (
                    structure_track_diagnostics
                )
        elif self.chunk_first_stride_graph:
            (
                stride_factor,
                stride_measurement,
                stride_holdout,
                boundary_diagnostics,
            ) = self._chunk_stride_factor(
                packet,
                expected_target_index=self.chunk_stride_target_index,
            )
            if (
                stride_factor is None
                or stride_measurement is None
            ):
                raise RuntimeError(
                    f"Window {window_id} cannot construct a finite stride edge: "
                    f"{boundary_diagnostics.get('reason', 'unknown')}"
                )
            next_frame = int(packet.frame_ids[self.chunk_stride_target_index])
            if not self.window_order:
                self.graph.add_node(start_frame, start_transform)
                self.boundary_node_order.append(start_frame)
                self._chunk_node_initial_scale[start_frame] = float(
                    sim3_components(start_transform)[0].detach().cpu()
                )
            elif start_frame not in self.graph.nodes:
                raise RuntimeError(
                    f"Expected existing chunk-first node {start_frame}"
                )
            if next_frame in self.graph.nodes:
                raise RuntimeError(
                    f"Next chunk-first node {next_frame} already exists before "
                    f"window {window_id}"
                )
            start_node_transform = self.graph.transform(start_frame)
            stride_ba_pose = canonicalize_c2w(
                invert_c2w(packet.local_poses_c2w[0])
                @ packet.local_poses_c2w[self.chunk_stride_target_index]
            ).to(start_node_transform)
            # Packet-to-packet overlap depth has already canonicalized the
            # packet.  Pure-chain initialization therefore uses the
            # canonical BA (0 -> stride) SE(3) motion and inherits the parent
            # node scale exactly.  Umeyama s/R/t remains a correspondence
            # quality, direction and holdout diagnostic only.
            next_transform = (
                start_node_transform
                @ stride_ba_pose
            )
            boundary_diagnostics["node_initialization_source"] = (
                "canonical_ba_stride_pose"
            )
            boundary_diagnostics["umeyama_used_for_node_initialization"] = False
            self.graph.add_node(next_frame, next_transform)
            self.boundary_node_order.append(next_frame)
            self._chunk_node_initial_scale[next_frame] = float(
                sim3_components(next_transform)[0].detach().cpu()
            )
            self.graph.add_edge(stride_factor)
            if stride_holdout is not None:
                self._chunk_stride_holdouts[
                    (start_frame, next_frame, stride_holdout.edge_type)
                ] = stride_holdout
            if self.window_order:
                boundary_diagnostics["covisibility_edges"] = (
                    self._add_covisibility_edges(
                        packet, anchor_node=int(start_frame)
                    )
                )
            skip_diagnostics: dict[str, Any] = {
                "enabled": bool(self.chunk_skip_enabled),
                "reason": "first_window",
            }
            skip_source_packet = (
                self._penultimate_full_packet
                if self.full_sim3_span2
                else self._last_full_packet
            )
            if self.window_order and skip_source_packet is not None:
                skip_factor, skip_holdout, skip_diagnostics = (
                    self._independent_chunk_skip_factor(
                        skip_source_packet,
                        packet,
                        target_index=0 if self.full_sim3_span2 else None,
                    )
                )
                if skip_factor is not None and skip_holdout is not None:
                    self.graph.add_edge(skip_factor)
                    self._chunk_stride_holdouts[
                        (
                            skip_holdout.source,
                            skip_holdout.target,
                            skip_holdout.edge_type,
                        )
                    ] = skip_holdout
                    # Span-2 edges are left to the periodic / global
                    # optimizations instead of a per-window cycle LM.
                    skip_factor_added = not self.full_sim3_span2
            boundary_diagnostics["skip_edge"] = skip_diagnostics
            self.window_anchor_nodes[window_id] = start_frame
            self.frame_owner_window.setdefault(start_frame, window_id)
            self.frame_depth_owner_window.setdefault(start_frame, window_id)
            self.frame_owner_window.setdefault(next_frame, window_id)
            self.frame_depth_owner_window.setdefault(next_frame, window_id)
            segment_diagnostics = self._register_chunk_stride_segments(
                packet,
                source_node=start_frame,
                target_node=next_frame,
            )
            boundary_diagnostics.update(segment_diagnostics)
            self._sequential_edges_since_optimization += 1
            self._register_hierarchical_window(
                window_id, start_frame, next_frame
            )
            structure_track_diagnostics = self._structure_register_window(
                packet, None, independent=False
            )
            if structure_track_diagnostics is not None:
                boundary_diagnostics["structure_tracks"] = (
                    structure_track_diagnostics
                )
        else:
            boundary_factor, boundary_diagnostics = self._boundary_factor(packet)
            boundary_pose_fallback: Sim3GraphEdge | None = None
            if boundary_factor is None:
                if self.two_frame_known_pose_bridge_enabled:
                    boundary_pose_fallback = self._boundary_local_pose_fallback_edge(
                        packet,
                        boundary_diagnostics,
                    )
                    boundary_diagnostics = dict(boundary_pose_fallback.metadata)
                elif not self.allow_unaligned_fallback:
                    raise RuntimeError(
                        f"Window {window_id} has no valid first/last spherical factor: "
                        f"{boundary_diagnostics.get('reason', 'unknown')}"
                    )

            if (
                self.two_frame_overlap_enabled
                and self.window_order
                and start_frame in self.graph.nodes
            ):
                raise ValueError(
                    f"Independent overlap-2 anchor node {start_frame} already exists "
                    f"before window {window_id}"
                )
            if not self.window_order:
                self.graph.add_node(start_frame, start_transform)
                self.boundary_node_order.append(start_frame)
            elif start_frame not in self.graph.nodes:
                self.graph.add_node(start_frame, start_transform)
                self.boundary_node_order.append(start_frame)
            self.window_anchor_nodes[window_id] = start_frame
            if self.two_frame_overlap_enabled:
                self.frame_owner_window[start_frame] = window_id
                self.frame_depth_owner_window[start_frame] = window_id
            else:
                self.frame_owner_window.setdefault(start_frame, window_id)
                self.frame_depth_owner_window.setdefault(start_frame, window_id)

            if end_frame in self.graph.nodes and end_frame != start_frame:
                raise ValueError(
                    f"Boundary frame node {end_frame} already exists before window {window_id}"
                )
            if end_frame not in self.graph.nodes:
                end_transform = self._node_from_local_pose(
                    self.graph.transform(start_frame), packet.local_poses_c2w[-1]
                )
                self.graph.add_node(end_frame, end_transform)
                self.boundary_node_order.append(end_frame)
            self.window_end_nodes[window_id] = end_frame
            self.frame_owner_window.setdefault(end_frame, window_id)
            self.frame_depth_owner_window.setdefault(end_frame, window_id)
            if sequential_overlap_edge is not None:
                self.graph.add_edge(sequential_overlap_edge)
            for factor in sequential_overlap_dense:
                self.graph.add_edge(factor)
            for factor in sequential_overlap_pose:
                self.graph.add_edge(factor)
            if boundary_factor is not None:
                self.graph.add_edge(boundary_factor)
            elif boundary_pose_fallback is not None:
                self.graph.add_edge(boundary_pose_fallback)
            if (
                boundary_factor is not None
                or boundary_pose_fallback is not None
                or sequential_overlap_edge is not None
            ):
                self._sequential_edges_since_optimization += 1
            self._register_hierarchical_window(window_id, start_frame, end_frame)

        # Loop retrieval operates on window packets. Verified pose and dense
        # spherical measurements are both re-keyed to boundary/submap nodes;
        # count normalization prevents the correlated blocks from being
        # over-weighted merely because they contain many correspondences.
        self.loop_detector.last_detection_stats = {}
        loop_results = self.loop_detector.detect(packet) if self.loop_closure_enabled else []
        loop_detection_stats = dict(
            getattr(self.loop_detector, "last_detection_stats", {}) or {}
        )
        submap_loops = bool(
            self.hierarchical_submaps_enabled and not self.full_sim3_boundary_loops
        )
        loop_graph = self.submap_graph if submap_loops else self.graph
        assert loop_graph is not None
        accepted_loops: list[PanoramaLoopVerification] = []
        pending_loop_factors: list[
            DenseSphericalFactorBlock | Sim3GraphEdge | CoincidentPanoramaFactor
        ] = []
        loop_commit_records: list[dict[str, Any]] = []
        # ``None`` until the first loop is admitted; afterwards every loop of
        # this window must use the same graph (submap graph vs boundary graph).
        intra_submap_loop_mode: bool | None = None
        loop_edge_start = len(loop_graph.edges)
        innovation_propagator: innovation_ops.ChainCovariancePropagator | None = None
        self._loop_measurement_covariances = {}
        amb3r_committed: list[PanoramaLoopVerification] = []
        amb3r_pending_cache: dict[int, LocalGaussianWindowPacket] = {}

        def amb3r_pending() -> dict[int, LocalGaussianWindowPacket]:
            # The current window's compact record (stored in self.packets only
            # after fusion) for the AMB3R submap geometry / covisibility.
            if not amb3r_pending_cache:
                amb3r_pending_cache[int(window_id)] = packet.compact_for_memory()
            return amb3r_pending_cache

        amb3r_propagator: list[Any] = []
        for loop_result in loop_results:
            if not loop_result.accepted or not loop_result.dense_factors:
                continue
            pair = self._canonical_loop_pair(loop_result)
            if pair in self.accepted_loop_pairs:
                self._reject_loop_result(loop_result, "duplicate_loop_pair")
                continue
            if self.amb3r_enabled:
                with measure_stage(self.stage_profiler, window_id, "graph_loop"):
                    if self._amb3r_process_loop(
                        loop_result,
                        pending=amb3r_pending(),
                        extra_packets=(packet,),
                        propagator_box=amb3r_propagator,
                    ):
                        amb3r_committed.append(loop_result)
                continue
            intra_submap = False
            if submap_loops:
                loop_measurement = self._loop_measurement_for_submaps(loop_result)
                if (
                    loop_measurement is None
                    and self.loop_allow_intra_submap
                    and self._loop_is_intra_active_submap(loop_result)
                ):
                    intra_submap = True
                    loop_measurement = self._loop_measurement_for_boundary_nodes(
                        loop_result
                    )
            else:
                loop_measurement = self._loop_measurement_for_boundary_nodes(loop_result)
            if loop_measurement is None:
                self._reject_loop_result(loop_result, "intra_submap_or_missing_loop_measurement")
                continue
            if intra_submap_loop_mode is not None and intra_submap != intra_submap_loop_mode:
                self._reject_loop_result(loop_result, "loop_graph_mode_conflict")
                continue
            candidate_graph = self.graph if intra_submap else loop_graph
            if submap_loops:
                source_node = int(loop_measurement.source)
                target_node = int(loop_measurement.target)
            else:
                source_node = self.window_anchor_nodes.get(int(loop_result.source_window_id))
                target_node = self.window_anchor_nodes.get(int(loop_result.target_window_id))
            depth_reference = self._loop_depth_reference(
                loop_result,
                submap_frame=bool(submap_loops and not intra_submap),
            )
            if self.loop_transaction_enabled:
                if source_node is None or target_node is None:
                    self._reject_loop_result(loop_result, "missing_loop_graph_endpoint")
                    continue
                if self.loop_commit_gate == "innovation":
                    # Pre-fit innovation test on the boundary chain; replaces
                    # the path pre-gate and the post-fit chi2 gate.
                    if innovation_propagator is None:
                        innovation_propagator = self._innovation_propagator()
                    innovation_ok, innovation_diagnostics = self._loop_innovation_gate(
                        loop_result, propagator=innovation_propagator
                    )
                    loop_result.metadata["innovation_gate"] = innovation_diagnostics
                    if not innovation_ok:
                        self._reject_loop_result(loop_result, "innovation_rejected")
                        continue
                else:
                    path_ok, path_diagnostics = self._loop_path_consistency(
                        loop_result,
                        source_node=int(source_node),
                        target_node=int(target_node),
                        graph=candidate_graph,
                        measurement=loop_measurement,
                        depth_reference=depth_reference,
                    )
                    loop_result.metadata["path_consistency"] = path_diagnostics
                    if not path_ok:
                        self._reject_loop_result(loop_result, "path_inconsistent")
                        continue
            merged = (
                self._merge_loop_submap_dense_factors(loop_result)
                if submap_loops and not intra_submap
                else self._merge_loop_dense_factors(loop_result)
            )
            if merged is not None and merged.source != merged.target:
                if intra_submap_loop_mode is None:
                    intra_submap_loop_mode = intra_submap
                    if intra_submap:
                        loop_graph = self.graph
                        loop_edge_start = len(loop_graph.edges)
                pose_factor = (
                    self._materialize_loop_pose_factor(loop_measurement)
                    if self._insert_loop_pose_factor()
                    else None
                )
                if pose_factor is not None:
                    if self.factor_whitener is not None:
                        pose_factor = self._whitened_loop_pose_factor(
                            loop_result,
                            loop_measurement,
                            pose_factor,
                            submap_frame=bool(submap_loops and not intra_submap),
                        )
                    loop_graph.add_edge(pose_factor)
                loop_graph.add_edge(merged)
                accepted_loops.append(loop_result)
                if pose_factor is not None:
                    pending_loop_factors.append(pose_factor)
                pending_loop_factors.append(merged)
                loop_result.metadata["intra_submap_loop"] = bool(intra_submap)
                loop_commit_records.append(
                    {
                        "pose_factor": (
                            pose_factor
                            if pose_factor is not None
                            else self._materialize_loop_pose_factor(loop_measurement)
                        ),
                        "dense_factors": [merged],
                        "depth_reference": depth_reference,
                        "window_gap": abs(
                            int(loop_result.target_window_id)
                            - int(loop_result.source_window_id)
                        ),
                        "source_window_id": int(loop_result.source_window_id),
                        "target_window_id": int(loop_result.target_window_id),
                    }
                )

        old_window_transforms = self._window_anchor_transforms()
        chunk_sequence_factors = tuple(
            factor
            for factor in self.graph.edges
            if getattr(factor, "edge_type", "")
            == "chunk_stride_dense_spherical"
        )
        chunk_sequence_objective_before = (
            float(
                self.graph.objective(factors=chunk_sequence_factors)
                .detach()
                .cpu()
            )
            if self.chunk_first_stride_graph and chunk_sequence_factors
            else 0.0
        )
        pre_loop_nodes = {node: value.clone() for node, value in loop_graph.nodes.items()}
        pre_boundary_graph_state = self._snapshot_graph_state(self.graph)
        pre_submap_graph_state = self._snapshot_graph_state(self.submap_graph)
        graph_result: Sim3GraphOptimizeResult | None = None
        seam_diagnostics: dict[str, Any] = {
            "enabled": bool(
                self.chunk_first_stride_graph
                or self.post_optimization_seam_check_enabled
            ),
            "mode": (
                "canonical_pose_state_consistency"
                if self.chunk_first_stride_graph
                else "legacy_overlap_seam"
            ),
            "enforced": bool(self.chunk_first_stride_graph),
            "quality_gating_enabled": False,
            "accepted": True,
            "factor_count": 0,
            "candidate_revision": int(self._pose_state_revision),
            "committed_revision": int(self._pose_state_revision),
        }
        recent_window_count = len(self.window_order) + 1
        periodic_start_ready = (
            len(self.boundary_node_order) >= self.global_ba_start_nodes
            if self.chunk_first_stride_graph
            else (
                recent_window_count >= self.global_ba_start_nodes
                if self.two_frame_overlap_enabled
                else len(self.boundary_node_order) >= self.global_ba_start_nodes
            )
        )
        should_optimize_recent = (
            self.global_graph_optimization_enabled
            and self.graph_optimization_trigger == "periodic_and_loop"
            and periodic_start_ready
            and (
                not self._has_run_global_ba
                or self._sequential_edges_since_optimization >= self.global_ba_interval_edges
            )
        )

        # P5b: periodic structure-BA results always carry boundary-graph node
        # ids, also in hierarchical mode where ``loop_graph`` is the submap
        # graph (the pose-only path keeps its existing interpretation).
        structure_periodic_result = {"node_ids": False}

        def optimize_recent_periodic_graph() -> Sim3GraphOptimizeResult:
            active = (
                self._recent_boundary_window_nodes(
                    include_window_id=window_id
                )
                if self.two_frame_overlap_enabled
                or self.chunk_first_stride_graph
                else self.boundary_node_order[-self.global_ba_active_nodes :]
            )
            periodic_scale_lock = bool(self.graph.lock_scale_updates)
            try:
                if (
                    self.chunk_first_stride_graph
                    and self.periodic_scale_mode == "locked"
                ):
                    # Adjacent stride edges do not make per-node scale
                    # independently observable.  Periodic local BA therefore
                    # refines only R/t; accepted loop transactions retain their
                    # separate log-scale path.  ``free`` is intended only with
                    # depth-carrying covisibility edges.
                    self.graph.lock_scale_updates = True
                elif self.periodic_scale_mode == "free":
                    # The graph may be constructed scale-locked
                    # (hierarchical se3_shared_scale); ``free`` must actually
                    # release log-scale steps, as the loop and skip-edge
                    # transactions already do.
                    self.graph.lock_scale_updates = False
                effective_scale_lock = bool(self.graph.lock_scale_updates)
                with measure_stage(
                    self.stage_profiler, window_id, "graph_periodic"
                ):
                    if not self.structure_graph_enabled:
                        result = self.graph.optimize(
                            active,
                            fixed_node_ids={active[0]},
                        )
                        if self.periodic_submap_node_fix:
                            # The periodic result carries boundary-graph node
                            # ids even when ``loop_graph`` is the submap graph.
                            structure_periodic_result["node_ids"] = True
                    else:
                        # P5b: localized sparse structure BA / keyframe graph
                        # (Schur + direct solve) instead of, or after, the
                        # pose-only block-Jacobi PCG step.
                        pose_result = None
                        if self.structure_ba_config.periodic_mode == "after":
                            pose_result = self.graph.optimize(
                                active,
                                fixed_node_ids={active[0]},
                            )
                        result = self._structure_optimize(
                            window_id,
                            trigger="periodic",
                            lock_scale=effective_scale_lock,
                        )
                        if pose_result is not None and pose_result.accepted:
                            result = replace(
                                result,
                                accepted=True,
                                optimized_node_ids=tuple(
                                    sorted(
                                        set(pose_result.optimized_node_ids)
                                        | set(result.optimized_node_ids)
                                    )
                                ),
                                reason=(
                                    "accepted"
                                    if result.accepted
                                    else f"pose_only_accepted;{result.reason}"
                                ),
                            )
                        boundary_diagnostics["structure_ba"] = dict(
                            self._structure_stats[-1]
                        )
                        structure_periodic_result["node_ids"] = True
            finally:
                self.graph.lock_scale_updates = periodic_scale_lock
            boundary_diagnostics["periodic_optimization"] = {
                "trigger": "recent_chunk_cadence",
                "active_node_ids": [int(node) for node in active],
                "fixed_node_id": int(active[0]),
                "scale_locked": effective_scale_lock,
                "attempted": True,
                "accepted": bool(result.accepted),
                "reason": str(result.reason),
            }
            self._has_run_global_ba = True
            self._sequential_edges_since_optimization = 0
            return result

        structure_loop_nodes: set[int] = set()
        if accepted_loops and not self.global_graph_optimization_enabled:
            for loop_result in accepted_loops:
                self.accepted_loop_pairs.add(
                    self._canonical_loop_pair(loop_result)
                )
                loop_result.metadata["graph_transaction"] = {
                    "enabled": False,
                    "committed": False,
                    "reason": "global_graph_optimization_disabled",
                }
        elif accepted_loops:
            loop_transaction_start = time.perf_counter()
            chi2_gate = self.loop_commit_gate == "chi2"
            innovation_gate = self.loop_commit_gate == "innovation"
            nonloop_factors = tuple(loop_graph.edges[:loop_edge_start])
            nonloop_before = (
                None
                if chi2_gate or innovation_gate
                else float(
                    loop_graph.objective(factors=nonloop_factors).detach().cpu()
                )
            )
            loop_scale_lock = bool(loop_graph.lock_scale_updates)
            try:
                if self.chunk_first_stride_graph and not intra_submap_loop_mode:
                    loop_graph.lock_scale_updates = False
                if self.loop_se3_only:
                    # The rendered map owns window scale: a loop may only
                    # correct rotation and translation.
                    loop_graph.lock_scale_updates = True
                with measure_stage(
                    self.stage_profiler, window_id, "graph_loop"
                ):
                    if intra_submap_loop_mode:
                        # Same-submap loop: optimize only the active submap's
                        # boundary nodes on the boundary graph, submap anchor fixed,
                        # so the submap graph and frozen submaps stay consistent.
                        assert self._active_submap_id is not None
                        active_record = self.submaps[self._active_submap_id]
                        graph_result = loop_graph.optimize(
                            [int(node) for node in active_record.boundary_node_ids],
                            fixed_node_ids={int(active_record.anchor_node_id)},
                        )
                    elif self.full_sim3_boundary_loops:
                        # Global LM over every window node with the loop
                        # factor; submaps are synchronized only on commit.
                        graph_result = self._full_sim3_global_optimize(
                            sync_submaps=False
                        )
                    else:
                        graph_result = loop_graph.optimize()
            finally:
                loop_graph.lock_scale_updates = loop_scale_lock
            commit = True
            minimum_dcs_scale = 1.0
            nonloop_objective_ratio = 1.0
            cumulative_scale_ratio = 1.0
            chi2_diagnostics: dict[str, Any] | None = None
            innovation_commit_diagnostics: dict[str, Any] | None = None
            if self.loop_transaction_enabled and innovation_gate:
                commit, innovation_commit_diagnostics = self._loop_innovation_commit_ok(
                    graph_result, list(pending_loop_factors)
                )
                minimum_dcs_scale = float(
                    innovation_commit_diagnostics["minimum_dcs_scale"]
                )
                nonloop_objective_ratio = float("nan")
            elif self.loop_transaction_enabled and chi2_gate:
                commit, chi2_diagnostics = self._loop_chi2_commit_ok(
                    graph_result,
                    list(pending_loop_factors),
                    loop_commit_records,
                    graph=loop_graph,
                    pre_nodes=pre_loop_nodes,
                )
                minimum_dcs_scale = float(chi2_diagnostics["minimum_dcs_scale"])
                nonloop_objective_ratio = float("nan")
            elif self.loop_transaction_enabled:
                nonloop_after = float(
                    loop_graph.objective(factors=nonloop_factors).detach().cpu()
                )
                (
                    commit,
                    minimum_dcs_scale,
                    nonloop_objective_ratio,
                ) = self._loop_transaction_commit_ok(
                    graph_result,
                    list(pending_loop_factors),
                    nonloop_objective_before=nonloop_before,
                    nonloop_objective_after=nonloop_after,
                )
            if self.chunk_first_stride_graph and loop_graph is self.graph:
                for node, initial_scale in self._chunk_node_initial_scale.items():
                    if int(node) not in self.graph.nodes:
                        continue
                    current_scale = float(
                        sim3_components(self.graph.transform(int(node)))[0]
                        .detach()
                        .cpu()
                    )
                    ratio = max(
                        current_scale / max(initial_scale, 1.0e-12),
                        initial_scale / max(current_scale, 1.0e-12),
                    )
                    cumulative_scale_ratio = max(
                        cumulative_scale_ratio, ratio
                    )
            for loop_result in accepted_loops:
                loop_result.metadata["graph_transaction"] = {
                    "enabled": self.loop_transaction_enabled,
                    "committed": bool(commit),
                    "minimum_dcs_scale": float(minimum_dcs_scale),
                    "nonloop_objective_ratio": float(nonloop_objective_ratio),
                    "max_cumulative_scale_ratio": float(
                        cumulative_scale_ratio
                    ),
                    "cumulative_scale_gating_enabled": False,
                    "initial_objective": float(graph_result.initial_objective),
                    "final_objective": float(graph_result.final_objective),
                    "graph_reason": str(graph_result.reason),
                    "graph_iterations": int(graph_result.iterations),
                }
                if chi2_diagnostics is not None:
                    loop_result.metadata["graph_transaction"]["commit_gate"] = "chi2"
                    loop_result.metadata["graph_transaction"]["chi2"] = chi2_diagnostics
                if innovation_commit_diagnostics is not None:
                    loop_result.metadata["graph_transaction"]["commit_gate"] = "innovation"
                    loop_result.metadata["graph_transaction"]["innovation_commit"] = (
                        innovation_commit_diagnostics
                    )
                if intra_submap_loop_mode:
                    loop_result.metadata["graph_transaction"]["intra_submap_loop"] = True
            loop_detection_stats["transaction_ms"] = 1000.0 * (
                time.perf_counter() - loop_transaction_start
            )
            if commit:
                for loop_result in accepted_loops:
                    self.accepted_loop_pairs.add(self._canonical_loop_pair(loop_result))
                self._has_run_global_ba = True
                self._sequential_edges_since_optimization = 0
                if self.hierarchical_submaps_enabled and not intra_submap_loop_mode:
                    if self.full_sim3_boundary_loops:
                        self._sync_submap_graph_from_boundary_graph()
                    else:
                        self._apply_submap_graph_to_boundary_graph()
            else:
                loop_graph.nodes = pre_loop_nodes
                del loop_graph.edges[loop_edge_start:]
                for loop_result in accepted_loops:
                    self._reject_loop_result(loop_result, "loop_transaction_rejected")
                accepted_loops = []
                graph_result = replace(
                    graph_result,
                    accepted=False,
                    final_objective=graph_result.initial_objective,
                    max_update_norm=0.0,
                    reason="loop_transaction_rejected",
                )
                if should_optimize_recent:
                    graph_result = optimize_recent_periodic_graph()
            if (
                commit
                and accepted_loops
                and self.structure_graph_enabled
                and self.structure_ba_config.loop_pass
            ):
                # P5b hierarchical correction: the pose-graph Sim(3) loop step
                # above stays first; a localized structure pass then refines
                # the loop neighbourhood on the window/keyframe nodes.
                if loop_graph is self.graph:
                    loop_seed_nodes = tuple(
                        sorted(
                            {
                                int(node)
                                for factor in loop_graph.edges[loop_edge_start:]
                                for node in (factor.source, factor.target)
                            }
                        )
                    )
                else:
                    loop_seed_nodes = tuple(
                        sorted(
                            {
                                int(self.window_anchor_nodes[int(window)])
                                for loop_result in accepted_loops
                                for window in (
                                    loop_result.source_window_id,
                                    loop_result.target_window_id,
                                )
                                if int(window) in self.window_anchor_nodes
                            }
                        )
                    )
                with measure_stage(
                    self.stage_profiler, window_id, "graph_loop"
                ):
                    loop_structure = self._structure_optimize(
                        window_id,
                        trigger="loop",
                        seed_nodes=loop_seed_nodes,
                        lock_scale=bool(self.loop_se3_only),
                    )
                boundary_diagnostics["structure_ba_loop"] = dict(
                    self._structure_stats[-1]
                )
                if loop_structure.accepted:
                    if loop_graph is self.graph:
                        graph_result = replace(
                            graph_result,
                            optimized_node_ids=tuple(
                                sorted(
                                    set(graph_result.optimized_node_ids)
                                    | set(loop_structure.optimized_node_ids)
                                )
                            ),
                        )
                    else:
                        structure_loop_nodes.update(
                            int(node) for node in loop_structure.optimized_node_ids
                        )
        elif (
            skip_factor_added
            and self.chunk_first_stride_graph
            and self.global_graph_optimization_enabled
        ):
            active = self._recent_boundary_window_nodes(
                include_window_id=window_id
            )
            for node in (start_frame, next_frame):
                if int(node) not in active:
                    active.append(int(node))
            sequence_factors = tuple(
                factor
                for factor in self.graph.edges
                if getattr(factor, "edge_type", "")
                == "chunk_stride_dense_spherical"
            )
            sequence_before = float(
                self.graph.objective(factors=sequence_factors).detach().cpu()
            )
            scale_lock = bool(self.graph.lock_scale_updates)
            try:
                # A pure chain never enters this branch. The independent skip
                # edge creates the first observable cycle, at which point R/t
                # and unconstrained log-scale steps may be optimized together.
                self.graph.lock_scale_updates = False
                graph_result = self.graph.optimize(
                    active,
                    fixed_node_ids={active[0]},
                )
            finally:
                self.graph.lock_scale_updates = scale_lock
            sequence_after = float(
                self.graph.objective(factors=sequence_factors).detach().cpu()
            )
            sequence_ratio = sequence_after / max(sequence_before, 1.0e-12)
            cumulative_scale_ratio = 1.0
            for node in active:
                initial_scale = self._chunk_node_initial_scale.get(int(node))
                if initial_scale is None:
                    continue
                current_scale = float(
                    sim3_components(self.graph.transform(int(node)))[0]
                    .detach()
                    .cpu()
                )
                ratio = max(
                    current_scale / max(initial_scale, 1.0e-12),
                    initial_scale / max(current_scale, 1.0e-12),
                )
                cumulative_scale_ratio = max(cumulative_scale_ratio, ratio)
            cycle_commit = bool(graph_result.accepted)
            boundary_diagnostics["cycle_optimization"] = {
                "trigger": "independent_skip_edge",
                "committed": bool(cycle_commit),
                "quality_gating_enabled": False,
                "sequence_objective_before": sequence_before,
                "sequence_objective_after": sequence_after,
                "sequence_objective_ratio": sequence_ratio,
                "max_cumulative_scale_ratio": cumulative_scale_ratio,
            }
            if cycle_commit:
                self._has_run_global_ba = True
                self._sequential_edges_since_optimization = 0
            else:
                self._restore_graph_state(
                    self.graph, pre_boundary_graph_state
                )
                self._pending_keyframe_frame_locals.clear()
                graph_result = replace(
                    graph_result,
                    accepted=False,
                    final_objective=graph_result.initial_objective,
                    max_update_norm=0.0,
                    reason="chunk_cycle_transaction_rejected",
                )
        elif should_optimize_recent:
            graph_result = optimize_recent_periodic_graph()
        if amb3r_committed:
            # AMB3R loops were optimized (and committed) when admitted; they
            # count as accepted loops for map steps and diagnostics only.
            accepted_loops = list(amb3r_committed)
        chunk_scale_diagnostics: dict[str, Any] = {
            "enabled": bool(self.chunk_first_stride_graph),
            "accepted": True,
            "max_cumulative_scale_ratio": 1.0,
        }
        if graph_result is not None and self.chunk_first_stride_graph:
            maximum_ratio = 1.0
            for node, initial_scale in self._chunk_node_initial_scale.items():
                if int(node) not in self.graph.nodes:
                    continue
                current_scale = float(
                    sim3_components(self.graph.transform(int(node)))[0]
                    .detach()
                    .cpu()
                )
                ratio = max(
                    current_scale / max(initial_scale, 1.0e-12),
                    initial_scale / max(current_scale, 1.0e-12),
                )
                maximum_ratio = max(maximum_ratio, ratio)
            chunk_scale_diagnostics = {
                "enabled": True,
                "accepted": True,
                "quality_gating_enabled": False,
                "max_cumulative_scale_ratio": maximum_ratio,
            }
        chunk_sequence_diagnostics: dict[str, Any] = {
            "enabled": bool(self.chunk_first_stride_graph),
            "enforced": False,
            "quality_gating_enabled": False,
            "accepted": True,
            "factor_count": len(chunk_sequence_factors),
            "objective_before": chunk_sequence_objective_before,
            "objective_after": chunk_sequence_objective_before,
            "objective_ratio": 1.0,
        }
        if graph_result is not None and self.chunk_first_stride_graph:
            sequence_after = (
                float(
                    self.graph.objective(factors=chunk_sequence_factors)
                    .detach()
                    .cpu()
                )
                if chunk_sequence_factors
                else 0.0
            )
            sequence_ratio = sequence_after / max(
                chunk_sequence_objective_before, 1.0e-12
            )
            chunk_sequence_diagnostics = {
                "enabled": True,
                "enforced": False,
                "quality_gating_enabled": False,
                "accepted": True,
                "factor_count": len(chunk_sequence_factors),
                "objective_before": chunk_sequence_objective_before,
                "objective_after": sequence_after,
                "objective_ratio": sequence_ratio,
                "objective_finite": math.isfinite(sequence_after),
            }
        if (
            graph_result is not None
            and not self.chunk_first_stride_graph
            and self.post_optimization_seam_check_enabled
        ):
            seam_diagnostics = self._overlap_seam_diagnostics()
            seam_diagnostics["enforced"] = False
        stride_holdout_diagnostics: dict[str, Any] = {
            "enabled": bool(self.chunk_first_stride_graph),
            "enforced": False,
            "quality_gating_enabled": False,
            "accepted": True,
            "factor_count": 0,
        }
        if graph_result is not None and self.chunk_first_stride_graph:
            affected_holdout_nodes = {
                int(node) for node in graph_result.optimized_node_ids
            }
            if (
                self.hierarchical_submaps_enabled
                and loop_graph is self.submap_graph
                and not structure_periodic_result["node_ids"]
            ):
                affected_holdout_nodes = {
                    int(node)
                    for submap_id in graph_result.optimized_node_ids
                    if int(submap_id) in self.submaps
                    for node in self.submaps[int(submap_id)].boundary_node_ids
                }
            stride_holdout_diagnostics = (
                self._chunk_stride_holdout_diagnostics(
                    affected_node_ids=affected_holdout_nodes
                )
            )
            stride_holdout_diagnostics["enforced"] = False
        correction: dict[str, int] = {"moved": 0, "deduplicated": 0}
        if (
            graph_result is not None
            and bool(graph_result.accepted)
            and self.chunk_first_stride_graph
        ):
            affected_submap_ids: set[int] = set()
            if (
                self.hierarchical_submaps_enabled
                and loop_graph is self.submap_graph
                and not structure_periodic_result["node_ids"]
            ):
                affected_submap_ids = {
                    int(value) for value in graph_result.optimized_node_ids
                }
                affected_pose_nodes = {
                    int(node)
                    for submap_id in affected_submap_ids
                    if submap_id in self.submaps
                    for node in self.submaps[submap_id].boundary_node_ids
                } | structure_loop_nodes
            else:
                affected_pose_nodes = {
                    int(value) for value in graph_result.optimized_node_ids
                }
            if affected_pose_nodes:
                _, state_report, correction = (
                    self._materialize_pose_state_candidate(
                        affected_node_ids=affected_pose_nodes,
                        affected_submap_ids=affected_submap_ids,
                        old_window_transforms=old_window_transforms,
                        reason="chunk_graph_optimization_candidate",
                        extra_packets=(packet,),
                    )
                )
                seam_diagnostics = state_report.as_diagnostics()
                seam_diagnostics["enforced"] = True
                seam_diagnostics["transaction_committed"] = True
        if self.hierarchical_submaps_enabled and self._active_submap_id is not None:
            self._update_submap_local_geometry(self._active_submap_id)
        submap_frozen = self._freeze_active_submap_if_ready()
        if self.amb3r_enabled and submap_frozen:
            with measure_stage(self.stage_profiler, window_id, "graph_loop"):  # long-context counted with loops
                boundary_diagnostics["amb3r_long_context"] = self._amb3r_long_context_step(
                    final=False, pending=amb3r_pending(), extra_packets=(packet,)
                )
        new_window_transforms = self._window_anchor_transforms()
        if not self.chunk_first_stride_graph:
            correction = (
                self.fusion.apply_owner_corrections(
                    old_window_transforms,
                    new_window_transforms,
                )
                if graph_result is not None
                and self._owner_transforms_changed(
                    old_window_transforms, new_window_transforms
                )
                else {"moved": 0, "deduplicated": 0}
            )

        window_transform = self._window_anchor_transforms()[window_id]
        if self.map_optimization_strategy in {
            "pfgs360_full_50_50",
            "pfgs360_official_chunkwise",
        }:
            # Strict PFGS360 owns both bootstrap and subsequent DIA-gated
            # refined-anchor growth.  Committing the packet through the
            # legacy fusion path here would populate the map before CAMERA/DIA,
            # turning the first four-view packet into an invalid growth event
            # and allowing later anchors to bypass DIA admission entirely.
            if hasattr(self.map, "set_lazy_owner_transform"):
                self.map.set_lazy_owner_transform(
                    int(window_id), window_transform, set_reference=True
                )
            fusion_stats = {
                "pfgs360_strict_fusion_bypass": 1,
                "legacy_commit_calls": 0,
                "chunk_anchor_delta": 0,
            }
        elif refined_packet:
            prepare_start = time.perf_counter()
            prepared = self.fusion.prepare_packet_batch(packet, window_transform)
            prepare_seconds = float(time.perf_counter() - prepare_start)
            support_requested = len(prepared.batch)
            support_kept = support_requested
            if (
                self.insertion_dedup_require_new_frame_support
            ):
                source_view_mask = packet.metadata.get(
                    "voxel_anchor_source_view_mask"
                )
                if not torch.is_tensor(source_view_mask):
                    raise RuntimeError(
                        "New-frame-supported fusion requires the Refiner "
                        "source-view support mask"
                    )
                if prepared.source_anchor_indices is None:
                    raise RuntimeError(
                        "New-frame-supported fusion requires source anchor indices"
                    )
                previous_packet = self._last_full_packet
                overlap_ids = (
                    set()
                    if previous_packet is None
                    else set(self._overlap_frame_ids(previous_packet, packet))
                )
                new_indices = [
                    index
                    for index, frame_id in enumerate(packet.frame_ids)
                    if int(frame_id) not in overlap_ids
                ]
                if not new_indices:
                    raise RuntimeError(
                        "The incoming packet has no non-overlap frame support"
                    )
                new_bits = sum(1 << int(index) for index in new_indices)
                support = source_view_mask.to(
                    device=prepared.source_anchor_indices.device,
                    dtype=torch.long,
                )
                source_rows = prepared.source_anchor_indices.to(support.device)
                keep_support = (
                    support.index_select(0, source_rows) & int(new_bits)
                ) != 0
                selected = torch.nonzero(
                    keep_support, as_tuple=False
                ).flatten().to(prepared.batch.xyz.device)
                prepared = prepared.index(selected)
                support_kept = len(prepared.batch)
            hash_stats: dict[str, int | float] = {
                "hash_requested": int(prepared.requested),
                "hash_candidates": len(prepared.batch),
                "hash_visible_incoming": 0,
                "hash_visible_existing": 0,
                "hash_hits": 0,
                "hash_kept": len(prepared.batch),
                "hash_radius_voxels": self.insertion_dedup_radius_voxels,
                "hash_visibility_views": 0,
                "new_frame_support_requested": support_requested,
                "new_frame_support_kept": support_kept,
                "new_frame_support_dropped": (
                    support_requested - support_kept
                ),
            }
            for level in range(len(self.fusion.voxel_sizes)):
                level_incoming = int(
                    (prepared.batch.level == level).sum().detach().cpu()
                )
                hash_stats[f"hash_level_{level}_incoming"] = level_incoming
                hash_stats[f"hash_level_{level}_visible"] = 0
                hash_stats[f"hash_level_{level}_hits"] = 0
                hash_stats[f"hash_level_{level}_kept"] = level_incoming
            evidence_update = None
            insertion_render_seconds = 0.0
            hash_seconds = 0.0
            hash_visibility_views = 0
            posthash_coverage_context: tuple[
                tuple[int, ...],
                torch.Tensor,
                set[int],
                tuple[int, int],
            ] | None = None
            has_existing_map = self.map.anchor_count() > 0
            if self.insertion_depth_gate_enabled:
                hash_stats.update(
                    {
                        "depth_gate_enabled": 1,
                        "depth_gate_applied": int(has_existing_map),
                        "depth_gate_first_window_passthrough": int(
                            not has_existing_map
                        ),
                        "depth_gate_incoming_render_views": 0,
                        "depth_gate_global_render_views": (
                            2 if has_existing_map else 0
                        ),
                    }
                )
                if not has_existing_map:
                    passthrough_count = len(prepared.batch)
                    hash_stats.update(
                        {
                            "depth_gate_requested": passthrough_count,
                            "depth_gate_kept": passthrough_count,
                            "depth_gate_dropped": 0,
                            "depth_gate_keep_rate": 1.0,
                            "depth_gate_hole": 0,
                            "depth_gate_front": 0,
                            "depth_gate_consistent": 0,
                            "depth_gate_behind": 0,
                            "depth_gate_no_valid": 0,
                            "depth_gate_two_view_comparable": 0,
                            "depth_gate_two_view_agreement": 0,
                            "depth_gate_two_view_agreement_rate": 0.0,
                            "hash_hit_rate": 0.0,
                        }
                    )
                if has_existing_map:
                    if len(new_indices) != 2:
                        raise RuntimeError(
                            "Insertion depth gate requires exactly two "
                            "non-overlap frames after the first window"
                        )
                    gate_start = time.perf_counter()
                    precomputed_views = None
                    precomputed_global_poses = None
                    if self.error_gaussian_prune_enabled:
                        (
                            precomputed_global_poses,
                            precomputed_views,
                            initial_depth_seconds,
                        ) = self._render_two_new_frame_global_views(
                            packet,
                            window_transform,
                            new_frame_indices=(
                                int(new_indices[0]), int(new_indices[1])
                            ),
                        )
                        prune_stats, deleted, query_seconds = (
                            self._accumulate_and_prune_error_gaussians(
                                packet,
                                window_transform,
                                new_frame_indices=(
                                    int(new_indices[0]), int(new_indices[1])
                                ),
                                global_poses=precomputed_global_poses,
                                rendered_views=precomputed_views,
                            )
                        )
                        insertion_render_seconds += (
                            initial_depth_seconds + query_seconds
                        )
                        if deleted > 0:
                            (
                                precomputed_global_poses,
                                precomputed_views,
                                rerender_seconds,
                            ) = self._render_two_new_frame_global_views(
                                packet,
                                window_transform,
                                new_frame_indices=(
                                    int(new_indices[0]), int(new_indices[1])
                                ),
                            )
                            insertion_render_seconds += rerender_seconds
                            prune_stats["error_prune_rerender_views"] = 2
                            prune_stats["error_prune_rerender_seconds"] = float(
                                rerender_seconds
                            )
                        hash_stats.update(prune_stats)
                    (
                        prepared,
                        incoming_visibility,
                        existing_visibility,
                        depth_gate_stats,
                        gate_render_seconds,
                        global_poses,
                    ) = self._apply_two_new_frame_depth_gate(
                        packet,
                        prepared,
                        window_transform,
                        new_frame_indices=(
                            int(new_indices[0]), int(new_indices[1])
                        ),
                        rendered_views=precomputed_views,
                        global_poses=precomputed_global_poses,
                    )
                    insertion_render_seconds += gate_render_seconds
                    hash_stats.update(depth_gate_stats)
                    hash_visibility_views = 2
                    if self.insertion_dedup_log_posthash_coverage:
                        posthash_coverage_context = (
                            tuple(
                                int(packet.frame_ids[index])
                                for index in new_indices
                            ),
                            global_poses.detach().clone(),
                            set(),
                            tuple(
                                int(value)
                                for value in packet.anchor_observation.image_size
                            ),
                        )
                    hash_start = time.perf_counter()
                    prehash_diagnostics = dict(hash_stats)
                    prepared, filtered_hash_stats, evidence_update = (
                        self.fusion.filter_against_visible_map(
                            prepared,
                            incoming_anchor_visibility=incoming_visibility,
                            existing_anchor_visibility=existing_visibility,
                            radius_voxels=self.insertion_dedup_radius_voxels,
                            update_existing_statistics=(
                                self.insertion_dedup_update_existing_statistics
                            ),
                        )
                    )
                    hash_stats = {
                        **prehash_diagnostics,
                        **filtered_hash_stats,
                    }
                    hash_stats["hash_visibility_views"] = 2
                    hash_stats["hash_hit_rate"] = float(
                        int(hash_stats.get("hash_hits", 0))
                        / max(1, int(hash_stats.get("hash_candidates", 0)))
                    )
                    hash_seconds = float(time.perf_counter() - hash_start)
                    hash_stats["depth_gate_and_hash_seconds"] = float(
                        time.perf_counter() - gate_start
                    )
            legacy_four_view_admission = bool(
                not self.insertion_depth_gate_enabled
                and self.insertion_dedup_require_new_frame_support
                and len(packet.frame_ids) == 4
            )
            render_insertion_visibility = bool(
                not self.insertion_depth_gate_enabled
                and (
                    legacy_four_view_admission
                    or (self.insertion_dedup_enabled and has_existing_map)
                )
            )
            if render_insertion_visibility:
                assert packet.anchor_observation is not None
                use_all_packet_views = bool(
                    legacy_four_view_admission
                    or self.chunk_first_stride_graph
                )
                if legacy_four_view_admission or self.two_frame_overlap_enabled:
                    if use_all_packet_views:
                        visibility_frame_ids = tuple(
                            int(value) for value in packet.frame_ids
                        )
                    else:
                        previous_packet = self._last_full_packet
                        if previous_packet is None:
                            raise RuntimeError(
                                "Two-frame insertion dedup requires the previous packet"
                            )
                        visibility_frame_ids = self._overlap_frame_ids(
                            previous_packet, packet
                        )
                    global_poses = packet.global_poses(window_transform)
                    incoming_visibility = torch.zeros(
                        packet.anchor_observation.num_anchors,
                        device=packet.anchor_observation.xyz.device,
                        dtype=torch.bool,
                    )
                    existing_visibility = torch.zeros(
                        self.map.anchor_count(),
                        device=self.map.xyz.device,
                        dtype=torch.bool,
                    )
                    diagnostic_overlap_ids = (
                        set(
                            self._overlap_frame_ids(
                                previous_packet, packet
                            )
                        )
                        if self.chunk_first_stride_graph
                        and previous_packet is not None
                        else set()
                    )
                    if (
                        self.insertion_dedup_log_posthash_coverage
                        and has_existing_map
                    ):
                        posthash_coverage_context = (
                            tuple(int(value) for value in visibility_frame_ids),
                            global_poses.detach().clone(),
                            set(diagnostic_overlap_ids),
                            tuple(
                                int(value)
                                for value in packet.anchor_observation.image_size
                            ),
                        )
                    diagnostic_rows: list[dict[str, torch.Tensor]] = []
                    coverage_by_group: dict[str, list[tuple[float, ...]]] = {
                        "overlap": [],
                        "new_frame": [],
                    }
                    owner_scale = sim3_components(window_transform)[0]
                    for frame_id in visibility_frame_ids:
                        incoming_render = self._render_refined_anchor_frame(
                            packet, frame_id
                        )
                        existing_render = (
                            self._render_global_pose_frame(
                                global_poses[packet.frame_index(frame_id)],
                                image_size=packet.anchor_observation.image_size,
                            )
                            if has_existing_map
                            else None
                        )
                        incoming_visibility |= (
                            incoming_render.anchor_visibility.to(
                                incoming_visibility.device
                            )
                        )
                        if existing_render is not None:
                            existing_visibility |= (
                                existing_render.anchor_visibility.to(
                                    existing_visibility.device
                                )
                            )
                        insertion_render_seconds += incoming_render.render_seconds
                        if existing_render is not None:
                            insertion_render_seconds += existing_render.render_seconds
                        incoming_depth_valid = (
                            torch.isfinite(incoming_render.depth)
                            & (incoming_render.depth > 0.0)
                        )
                        incoming_alpha_valid = (
                            torch.isfinite(incoming_render.alpha)
                            & (
                                incoming_render.alpha
                                >= self.rendered_alignment_alpha_threshold
                            )
                        )
                        existing_depth_valid = (
                            torch.isfinite(existing_render.depth)
                            & (existing_render.depth > 0.0)
                            if existing_render is not None
                            else torch.zeros_like(incoming_depth_valid)
                        )
                        existing_alpha_valid = (
                            torch.isfinite(existing_render.alpha)
                            & (
                                existing_render.alpha
                                >= self.rendered_alignment_alpha_threshold
                            )
                            if existing_render is not None
                            else torch.zeros_like(incoming_alpha_valid)
                        )
                        coverage_values = (
                            float(incoming_depth_valid.float().mean().detach().cpu()),
                            float(incoming_alpha_valid.float().mean().detach().cpu()),
                            float(
                                (incoming_depth_valid & incoming_alpha_valid)
                                .float()
                                .mean()
                                .detach()
                                .cpu()
                            ),
                            float(existing_depth_valid.float().mean().detach().cpu()),
                            float(existing_alpha_valid.float().mean().detach().cpu()),
                            float(
                                (existing_depth_valid & existing_alpha_valid)
                                .float()
                                .mean()
                                .detach()
                                .cpu()
                            ),
                        )
                        coverage_group = (
                            "overlap"
                            if int(frame_id) in diagnostic_overlap_ids
                            else "new_frame"
                        )
                        coverage_by_group[coverage_group].append(coverage_values)
                        coverage_names = (
                            "incoming_depth",
                            "incoming_alpha",
                            "incoming_valid",
                            "existing_depth",
                            "existing_alpha",
                            "existing_valid",
                        )
                        for name, value in zip(coverage_names, coverage_values):
                            hash_stats[
                                f"prehash_view_{int(frame_id)}_{name}_coverage"
                            ] = value
                        if (
                            int(frame_id) in diagnostic_overlap_ids
                            and existing_render is not None
                            and previous_packet is not None
                        ):
                            frame_index = packet.frame_index(int(frame_id))
                            previous_index = previous_packet.frame_index(
                                int(frame_id)
                            )
                            local_depth = incoming_render.depth
                            aligned_local_depth = (
                                local_depth * owner_scale.to(local_depth)
                            )
                            global_depth = existing_render.depth.to(local_depth)
                            local_alpha = incoming_render.alpha.to(local_depth)
                            global_alpha = existing_render.alpha.to(local_depth)
                            sky = (
                                packet.sky_mask[0, frame_index]
                                | previous_packet.sky_mask[
                                    0, previous_index
                                ].to(packet.sky_mask.device)
                            ).to(local_depth.device)
                            semantic_valid = (
                                packet.finite_gaussian_mask[0, frame_index]
                                & packet.static_mask[0, frame_index]
                                & packet.geometry_consistency[0, frame_index]
                                & previous_packet.finite_gaussian_mask[
                                    0, previous_index
                                ].to(packet.finite_gaussian_mask.device)
                                & previous_packet.static_mask[
                                    0, previous_index
                                ].to(packet.static_mask.device)
                                & previous_packet.geometry_consistency[
                                    0, previous_index
                                ].to(packet.geometry_consistency.device)
                            ).to(local_depth.device)
                            valid = (
                                semantic_valid
                                & ~sky
                                & torch.isfinite(aligned_local_depth)
                                & torch.isfinite(global_depth)
                                & (aligned_local_depth > 0.0)
                                & (global_depth > 0.0)
                                & torch.isfinite(local_alpha)
                                & torch.isfinite(global_alpha)
                                & (
                                    local_alpha
                                    >= self.rendered_alignment_alpha_threshold
                                )
                                & (
                                    global_alpha
                                    >= self.rendered_alignment_alpha_threshold
                                )
                            )
                            relative_error = torch.where(
                                valid,
                                (aligned_local_depth - global_depth).abs()
                                / global_depth.abs().clamp_min(1.0e-6),
                                torch.full_like(global_depth, torch.nan),
                            )
                            diagnostic_rows.append(
                                {
                                    "frame_id": torch.tensor(
                                        int(frame_id), dtype=torch.long
                                    ),
                                    "local_depth": local_depth.detach(),
                                    "aligned_local_depth": (
                                        aligned_local_depth.detach()
                                    ),
                                    "global_depth": global_depth.detach(),
                                    "relative_error": relative_error.detach(),
                                    "local_alpha": local_alpha.detach(),
                                    "global_alpha": global_alpha.detach(),
                                    "sky_mask": sky.detach(),
                                    "valid_mask": valid.detach(),
                                    "inlier_mask": (
                                        valid
                                        & (
                                            relative_error
                                            <= self.rendered_alignment_global_map_consistency_error
                                        )
                                    ).detach(),
                                }
                            )
                    hash_visibility_views = len(visibility_frame_ids)
                    if diagnostic_rows:
                        valid_errors = torch.cat(
                            [
                                row["relative_error"][row["valid_mask"]]
                                for row in diagnostic_rows
                                if bool(row["valid_mask"].any())
                            ],
                            dim=0,
                        ) if any(
                            bool(row["valid_mask"].any())
                            for row in diagnostic_rows
                        ) else window_transform.new_empty(0)
                        diagnostic_inlier_ratio = (
                            float(
                                (
                                    valid_errors
                                    <= self.rendered_alignment_global_map_consistency_error
                                )
                                .float()
                                .mean()
                                .detach()
                                .cpu()
                            )
                            if int(valid_errors.numel()) > 0
                            else 0.0
                        )
                        diagnostic_median = (
                            float(valid_errors.median().detach().cpu())
                            if int(valid_errors.numel()) > 0
                            else float("nan")
                        )
                        self._last_rendered_overlap_diagnostic = {
                            name: torch.stack(
                                [row[name].detach().cpu() for row in diagnostic_rows]
                            )
                            for name in (
                                "local_depth",
                                "aligned_local_depth",
                                "global_depth",
                                "relative_error",
                                "local_alpha",
                                "global_alpha",
                                "sky_mask",
                                "valid_mask",
                                "inlier_mask",
                            )
                        }
                        self._last_rendered_overlap_diagnostic["frame_ids"] = (
                            torch.stack(
                                [row["frame_id"] for row in diagnostic_rows]
                            )
                        )
                        alignment_diagnostics.update(
                            {
                                "global_render_used_for_scale": False,
                                "global_render_diagnostic_only": True,
                                "global_render_diagnostic_valid_points": int(
                                    valid_errors.numel()
                                ),
                                "global_render_diagnostic_inlier_ratio": (
                                    diagnostic_inlier_ratio
                                ),
                                "global_render_diagnostic_median_relative_error": (
                                    diagnostic_median
                                ),
                            }
                        )
                    coverage_names = (
                        "incoming_depth",
                        "incoming_alpha",
                        "incoming_valid",
                        "existing_depth",
                        "existing_alpha",
                        "existing_valid",
                    )
                    for group, rows in coverage_by_group.items():
                        hash_stats[f"prehash_{group}_view_count"] = len(rows)
                        if not rows:
                            continue
                        for index, name in enumerate(coverage_names):
                            hash_stats[
                                f"prehash_{group}_{name}_coverage"
                            ] = sum(row[index] for row in rows) / len(rows)
                    if legacy_four_view_admission:
                        if prepared.source_anchor_indices is None:
                            raise RuntimeError(
                                "Four-view incoming admission requires source anchor indices"
                            )
                        admission_requested = len(prepared.batch)
                        source_rows = prepared.source_anchor_indices.to(
                            incoming_visibility.device
                        )
                        admitted = incoming_visibility.index_select(
                            0, source_rows
                        )
                        selected = torch.nonzero(
                            admitted, as_tuple=False
                        ).flatten().to(prepared.batch.xyz.device)
                        prepared = prepared.index(selected)
                        admission_kept = len(prepared.batch)
                        hash_stats.update(
                            {
                                "incoming_visibility_admission_requested": (
                                    admission_requested
                                ),
                                "incoming_visibility_admission_kept": (
                                    admission_kept
                                ),
                                "incoming_visibility_admission_dropped": (
                                    admission_requested - admission_kept
                                ),
                                "incoming_visibility_admission_views": (
                                    len(visibility_frame_ids)
                                ),
                                "hash_candidates": admission_kept,
                                "hash_visible_incoming": admission_kept,
                                "hash_kept": admission_kept,
                            }
                        )
                        for level in range(len(self.fusion.voxel_sizes)):
                            level_incoming = int(
                                (prepared.batch.level == level)
                                .sum()
                                .detach()
                                .cpu()
                            )
                            hash_stats[f"hash_level_{level}_incoming"] = (
                                level_incoming
                            )
                            hash_stats[f"hash_level_{level}_visible"] = (
                                level_incoming
                            )
                            hash_stats[f"hash_level_{level}_kept"] = (
                                level_incoming
                            )
                else:
                    incoming_render = self._render_refined_anchor_shared_frame(
                        packet
                    )
                    existing_render = self._render_global_shared_frame(
                        self.graph.transform(start_frame),
                        image_size=packet.anchor_observation.image_size,
                    )
                    incoming_visibility = incoming_render.anchor_visibility
                    existing_visibility = existing_render.anchor_visibility
                    insertion_render_seconds = (
                        incoming_render.render_seconds
                        + existing_render.render_seconds
                    )
                    hash_visibility_views = 1
                hash_stats["hash_visibility_views"] = hash_visibility_views
                if self.insertion_dedup_enabled and has_existing_map:
                    hash_start = time.perf_counter()
                    prehash_diagnostics = dict(hash_stats)
                    prepared, filtered_hash_stats, evidence_update = (
                        self.fusion.filter_against_visible_map(
                            prepared,
                            incoming_anchor_visibility=incoming_visibility,
                            existing_anchor_visibility=existing_visibility,
                            radius_voxels=self.insertion_dedup_radius_voxels,
                            update_existing_statistics=(
                                self.insertion_dedup_update_existing_statistics
                            ),
                        )
                    )
                    hash_stats = {
                        **prehash_diagnostics,
                        **filtered_hash_stats,
                    }
                    hash_stats["hash_visibility_views"] = hash_visibility_views
                    hash_seconds = float(time.perf_counter() - hash_start)
            prepared, incoming_budget_stats = (
                self.fusion.limit_prepared_incoming_by_coverage(
                    prepared,
                    max_new_gaussians=(
                        self.insertion_dedup_max_new_gaussians_per_chunk
                    ),
                    coarse_cell_size=(
                        self.insertion_dedup_coverage_coarse_cell_size
                    ),
                )
            )
            hash_stats.update(incoming_budget_stats)
            anchors_before_commit = self.map.anchor_count()
            commit_start = time.perf_counter()
            fusion_stats = self.fusion.commit_prepared_packet(
                packet,
                window_transform,
                prepared,
                evidence_update=evidence_update,
                extra_stats={
                    **hash_stats,
                    "fusion_prepare_seconds": prepare_seconds,
                    "insertion_render_seconds": insertion_render_seconds,
                    "insertion_hash_seconds": hash_seconds,
                    "refiner_seconds": float(
                        packet.metadata.get("voxel_anchor_refiner_seconds", 0.0)
                    ),
                },
            )
            fusion_stats["fusion_commit_seconds"] = float(
                time.perf_counter() - commit_start
            )
            fusion_stats["chunk_anchor_delta"] = (
                self.map.anchor_count() - anchors_before_commit
            )
            if posthash_coverage_context is not None:
                (
                    coverage_frame_ids,
                    coverage_global_poses,
                    coverage_overlap_ids,
                    coverage_image_size,
                ) = posthash_coverage_context
                posthash_render_start = time.perf_counter()
                posthash_by_group: dict[str, list[tuple[float, float, float]]] = {
                    "overlap": [],
                    "new_frame": [],
                }
                for frame_id in coverage_frame_ids:
                    frame_index = packet.frame_index(frame_id)
                    rendered = self._render_global_pose_frame(
                        coverage_global_poses[frame_index],
                        image_size=coverage_image_size,
                    )
                    depth_valid = torch.isfinite(rendered.depth) & (
                        rendered.depth > 0.0
                    )
                    alpha_valid = torch.isfinite(rendered.alpha) & (
                        rendered.alpha
                        >= self.rendered_alignment_alpha_threshold
                    )
                    coverage_values = (
                        float(depth_valid.float().mean().detach().cpu()),
                        float(alpha_valid.float().mean().detach().cpu()),
                        float(
                            (depth_valid & alpha_valid)
                            .float()
                            .mean()
                            .detach()
                            .cpu()
                        ),
                    )
                    group = (
                        "overlap"
                        if frame_id in coverage_overlap_ids
                        else "new_frame"
                    )
                    posthash_by_group[group].append(coverage_values)
                    for name, value in zip(
                        ("global_depth", "global_alpha", "global_valid"),
                        coverage_values,
                    ):
                        fusion_stats[
                            f"posthash_view_{frame_id}_{name}_coverage"
                        ] = value
                    prehash_valid = fusion_stats.get(
                        f"prehash_view_{frame_id}_existing_valid_coverage"
                    )
                    if prehash_valid is not None:
                        fusion_stats[
                            f"posthash_view_{frame_id}_valid_coverage_delta"
                        ] = coverage_values[2] - float(prehash_valid)
                for group, rows in posthash_by_group.items():
                    fusion_stats[f"posthash_{group}_view_count"] = len(rows)
                    if not rows:
                        continue
                    for index, name in enumerate(
                        ("global_depth", "global_alpha", "global_valid")
                    ):
                        fusion_stats[
                            f"posthash_{group}_{name}_coverage"
                        ] = sum(row[index] for row in rows) / len(rows)
                    prehash_group_valid = fusion_stats.get(
                        f"prehash_{group}_existing_valid_coverage"
                    )
                    if prehash_group_valid is not None:
                        fusion_stats[
                            f"posthash_{group}_valid_coverage_delta"
                        ] = (
                            fusion_stats[
                                f"posthash_{group}_global_valid_coverage"
                            ]
                            - float(prehash_group_valid)
                        )
                fusion_stats["posthash_coverage_views"] = len(
                    coverage_frame_ids
                )
                fusion_stats["posthash_coverage_render_seconds"] = float(
                    time.perf_counter() - posthash_render_start
                )
        else:
            fusion_stats = self.fusion.fuse_packet(
                packet,
                window_transform,
            )

        fusion_stats["pose_state_candidate_revision"] = int(
            seam_diagnostics.get(
                "candidate_revision", self._pose_state_revision
            )
        )
        fusion_stats["pose_state_committed_revision"] = int(
            self._pose_state_revision
        )

        compact_packet = packet.compact_for_memory()
        self.packets[window_id] = compact_packet
        self._penultimate_full_packet = self._last_full_packet
        self._last_full_packet = packet
        self.window_order.append(window_id)
        for frame_id in packet.frame_ids:
            frame = int(frame_id)
            self.frame_windows.setdefault(frame, set()).add(window_id)
            self.frame_owner_window.setdefault(frame, window_id)
            self.frame_depth_owner_window.setdefault(frame, window_id)

        self.loop_detector.add(compact_packet)
        if self.chunk_first_stride_graph:
            graph_changed_history = bool(
                graph_result is not None and graph_result.accepted
            )
            if graph_changed_history:
                geometry_nodes = set(self.graph.nodes)
            elif self.two_frame_chunk_full_sim3_enabled:
                # Point-map alignment admits exactly the current chunk-first
                # node.  Unlike the legacy stride path there is no eagerly
                # created node for the next chunk.
                geometry_nodes = {int(start_frame)}
            else:
                geometry_nodes = (
                    {int(start_frame), int(next_frame)}
                    if len(self.window_order) == 1
                    else {int(next_frame)}
                )
            self._refresh_geometry_updates(
                complete_snapshot=graph_changed_history,
                affected_node_ids=geometry_nodes,
                reason=(
                    "chunk_graph_optimization_commit"
                    if graph_changed_history
                    else "chunk_pure_chain_append"
                ),
            )
        else:
            self._refresh_geometry_updates()

        if self.map_optimization_strategy in {
            "gaussian_only_staged",
            "gaussian_only_joint_3dgs",
            "pfgs360_full_50_50",
            "pfgs360_official_chunkwise",
        }:
            if self.map_steps_per_window > 0:
                self._enqueue_map_optimization(
                    window_id, packet.frame_ids, self.map_steps_per_window
                )
                self._optimization_packets[window_id] = packet
        elif self.loop_neighborhood_refinement_enabled and accepted_loops:
            self._enqueue_map_optimization(
                window_id, packet.frame_ids, self.map_steps_per_window
            )
            refinement_frames: list[int] = []
            refinement_windows = self._loop_neighborhood_windows(accepted_loops)
            self._pending_seam_owner_windows.update(refinement_windows)
            for refinement_window in refinement_windows:
                refinement_packet = self.packets.get(int(refinement_window))
                if refinement_packet is not None:
                    refinement_frames.extend(
                        int(value) for value in refinement_packet.frame_ids
                    )
            self._enqueue_map_optimization(
                window_id,
                tuple(dict.fromkeys(refinement_frames)),
                self.map_steps_on_loop,
            )
            if self.map_steps_per_window > 0 or self.map_steps_on_loop > 0:
                self._optimization_packets[window_id] = packet
        else:
            map_steps = self.map_steps_per_window + (
                self.map_steps_on_loop if accepted_loops else 0
            )
            if map_steps > 0:
                self._enqueue_map_optimization(window_id, packet.frame_ids, map_steps)
                self._optimization_packets[window_id] = packet
        if self.mapper is not None:
            self.mapper.optimizer = self.map.make_optimizer(
                lr=float(self.config.get("map_optimization", {}).get("lr", 2.0e-3))
            )
            self.mapper.stats.n_anchors = self.map.anchor_count()

        result = GlobalWindowBackendResult(
            window_id=window_id,
            aligned=aligned,
            loop_accepted=len(accepted_loops),
            graph=graph_result,
            fusion=fusion_stats,
            correction=correction,
            map_optimization={},
            diagnostics={
                "alignment": alignment_diagnostics,
                "boundary_factor": boundary_diagnostics,
                "loops": [self._loop_summary(value) for value in loop_results],
                "loop_statistics": self._loop_statistics(
                    loop_detection_stats, loop_results, len(accepted_loops)
                ),
                "whitening_statistics": self._whitening_window_statistics(),
                "graph_node_mode": self.node_mode,
                "global_graph_optimization_enabled": (
                    self.global_graph_optimization_enabled
                ),
                "post_optimization_validation_enforced": (
                    False
                ),
                "global_ba_scheduled": graph_result is not None,
                "hierarchical_submaps_enabled": self.hierarchical_submaps_enabled,
                "local_camera_model": self.local_camera_model,
                "submap_id": self.window_to_submap.get(window_id),
                "submap_frozen": bool(submap_frozen),
                "submap_count": len(self.submaps),
                "compressed_dense_factors": (
                    self.submaps[self.window_to_submap[window_id]].compressed_dense_factors
                    if window_id in self.window_to_submap
                    else 0
                ),
                "post_optimization_seam_check": seam_diagnostics,
                "pose_state_consistency": seam_diagnostics,
                "chunk_stride_holdout_check": stride_holdout_diagnostics,
                "chunk_scale_check": chunk_scale_diagnostics,
                "chunk_sequence_objective_check": (
                    chunk_sequence_diagnostics
                ),
            },
        )
        self.results.append(result)
        return result

    def _process_boundary_packet(
        self,
        packet: LocalGaussianWindowPacket,
    ) -> GlobalWindowBackendResult:
        if (
            not self._packet_uses_voxel_refiner(packet)
            and not self.two_frame_overlap_enabled
            and not self.chunk_first_stride_graph
        ):
            return self._process_boundary_packet_impl(packet)
        transaction = self._snapshot_boundary_transaction(
            extra_packets=(packet,),
        )
        try:
            return self._process_boundary_packet_impl(packet)
        except Exception as exc:
            failure_diagnostic = self._last_rendered_overlap_diagnostic
            failure_alignment = self._last_overlap_alignment_failure
            failure_pose_state = self._last_pose_state_diagnostic
            if (
                failure_alignment is None
                and self.two_frame_known_pose_bridge_enabled
            ):
                failure_alignment = {
                    "mode": self.rendered_overlap_alignment_mode,
                    "window_id": int(packet.window_id),
                    "accepted": False,
                    "reason": "known_pose_bridge_exception",
                    "error": repr(exc),
                }
            self._restore_boundary_transaction(transaction)
            self._last_rendered_overlap_diagnostic = failure_diagnostic
            self._last_overlap_alignment_failure = failure_alignment
            if failure_pose_state is not None:
                failure_pose_state = dict(failure_pose_state)
                failure_pose_state["consistency_accepted"] = bool(
                    failure_pose_state.get("accepted", False)
                )
                failure_pose_state["accepted"] = False
                failure_pose_state["transaction_committed"] = False
                failure_pose_state["committed_revision"] = int(
                    self._pose_state_revision
                )
                failure_pose_state["reason"] = (
                    "pose_candidate_transaction_rolled_back"
                )
            self._last_pose_state_diagnostic = failure_pose_state
            raise
        finally:
            if (
                self._packet_uses_voxel_refiner(packet)
                and self.packet_refiner_release is not None
            ):
                self.packet_refiner_release(int(packet.window_id))

    def _graph_optimize_seconds_total(self) -> float:
        total = float(getattr(self.graph, "optimize_seconds_total", 0.0))
        submap_graph = getattr(self, "submap_graph", None)
        if submap_graph is not None:
            total += float(getattr(submap_graph, "optimize_seconds_total", 0.0))
        return total

    def process_packet(self, packet: LocalGaussianWindowPacket) -> GlobalWindowBackendResult:
        profiler = self.stage_profiler
        if profiler is None:
            return self._process_packet_dispatch(packet)
        window_id = int(packet.window_id)
        graph_seconds_before = self._graph_optimize_seconds_total()
        try:
            with measure_stage(profiler, window_id, "backend_window_total"):
                return self._process_packet_dispatch(packet)
        finally:
            profiler.add(
                window_id,
                "graph_total",
                self._graph_optimize_seconds_total() - graph_seconds_before,
            )

    def _process_packet_dispatch(
        self, packet: LocalGaussianWindowPacket
    ) -> GlobalWindowBackendResult:
        if self.factor_whitener is not None and self.factor_whitener.default_grid_hw is None:
            # Dense chunk-stride / overlap correspondences are localized on the
            # packet observation grid (descriptor maps share the depth H x W).
            self.factor_whitener.set_default_grid(packet.observation.image_size)
        if self.boundary_frame_graph:
            return self._process_boundary_packet(packet)
        return self._process_window_anchor_packet(packet)

    def _process_window_anchor_packet(self, packet: LocalGaussianWindowPacket) -> GlobalWindowBackendResult:
        if not self.enabled:
            raise RuntimeError("SphericalSelfiGlobalBackend is disabled")
        window_id = int(packet.window_id)
        if window_id in self.packets or window_id in self.graph.nodes:
            raise ValueError(f"Duplicate local Gaussian window id {window_id}")

        sequential_edge = None
        sequential_dense_factor = None
        shared_pose_factor = None
        sequential_extra_factors: tuple[DenseSphericalFactorBlock, ...] = ()
        alignment_diagnostics: dict[str, Any] = {}
        if not self.window_order:
            initial = sim3_identity(device=packet.local_poses_c2w.device)
            aligned = True
        else:
            previous_id = self.window_order[-1]
            previous_packet = self._last_full_packet
            if previous_packet is None or int(previous_packet.window_id) != int(previous_id):
                raise RuntimeError("The previous full-resolution window packet is unavailable")
            with measure_stage(
                self.stage_profiler, window_id, "cross_window_alignment"
            ):
                sequential_edge, sequential_dense_factor, shared_pose_factor, alignment_diagnostics = self._overlap_edge(previous_packet, packet)
            if sequential_edge is None:
                fallback = self.loop_detector.verify_pair(
                    previous_packet,
                    packet,
                    retrieval_score=1.0,
                    edge_type="sequential",
                )
                if (
                    fallback.factor is not None
                    and fallback.factor.kind == "sim3"
                    and fallback.accepted
                ):
                    sequential_edge = self._materialize_loop_pose_factor(fallback.factor)
                    assert isinstance(sequential_edge, Sim3GraphEdge)
                    sequential_extra_factors = tuple(
                        self._materialize_dense_loop_factor(value)
                        for value in fallback.dense_factors
                    )
                    alignment_diagnostics["fallback"] = fallback.reason
                elif not self.allow_unaligned_fallback:
                    raise RuntimeError(
                        f"Window {window_id} cannot be aligned to previous window {previous_id}: "
                        f"{alignment_diagnostics.get('reason', fallback.reason)}"
                    )
            initial = self._initial_transform(previous_id, sequential_edge)
            aligned = sequential_edge is not None

        self.graph.add_node(window_id, initial)
        if sequential_edge is not None:
            self.graph.add_edge(sequential_edge)
        if sequential_dense_factor is not None:
            self.graph.add_edge(sequential_dense_factor)
        if shared_pose_factor is not None:
            self.graph.add_edge(shared_pose_factor)
        for factor in sequential_extra_factors:
            self.graph.add_edge(factor)

        self.loop_detector.last_detection_stats = {}
        loop_results = self.loop_detector.detect(packet) if self.loop_closure_enabled else []
        loop_detection_stats = dict(
            getattr(self.loop_detector, "last_detection_stats", {}) or {}
        )
        accepted_loops: list[PanoramaLoopVerification] = []
        pending_loop_factors: list[
            DenseSphericalFactorBlock | Sim3GraphEdge | CoincidentPanoramaFactor
        ] = []
        loop_commit_records: list[dict[str, Any]] = []
        loop_edge_start = len(self.graph.edges)
        innovation_propagator: innovation_ops.ChainCovariancePropagator | None = None
        self._loop_measurement_covariances = {}
        for result in loop_results:
            if not result.accepted or result.factor is None:
                continue
            pair = self._canonical_loop_pair(result)
            if pair in self.accepted_loop_pairs:
                self._reject_loop_result(result, "duplicate_loop_pair")
                continue
            depth_reference = self._loop_depth_reference(result, submap_frame=False)
            if self.loop_transaction_enabled and self.loop_commit_gate == "innovation":
                if innovation_propagator is None:
                    innovation_propagator = self._innovation_propagator()
                innovation_ok, innovation_diagnostics = self._loop_innovation_gate(
                    result, propagator=innovation_propagator
                )
                result.metadata["innovation_gate"] = innovation_diagnostics
                if not innovation_ok:
                    self._reject_loop_result(result, "innovation_rejected")
                    continue
            elif self.loop_transaction_enabled:
                path_ok, path_diagnostics = self._loop_path_consistency(
                    result,
                    source_node=int(result.source_window_id),
                    target_node=int(result.target_window_id),
                    depth_reference=depth_reference,
                )
                result.metadata["path_consistency"] = path_diagnostics
                if not path_ok:
                    self._reject_loop_result(result, "path_inconsistent")
                    continue
            pose_factor = self._materialize_loop_pose_factor(result.factor)
            if self.factor_whitener is not None:
                pose_factor = self._whitened_loop_pose_factor(
                    result, result.factor, pose_factor, submap_frame=False
                )
            # Window-anchor mode always inserted the pose factor; unified
            # whitening with loop_pose_factor=gate_only keeps it out of the
            # graph (the dense inlier blocks carry the same evidence).
            if (
                self.factor_whitener is None
                or self.whitening_config.loop_pose_factor == "insert"
            ):
                self.graph.add_edge(pose_factor)
                pending_loop_factors.append(pose_factor)
            dense_record: list[DenseSphericalFactorBlock] = []
            for dense_measurement in result.dense_factors:
                dense_factor = self._materialize_dense_loop_factor(dense_measurement)
                self.graph.add_edge(dense_factor)
                pending_loop_factors.append(dense_factor)
                dense_record.append(dense_factor)
            accepted_loops.append(result)
            loop_commit_records.append(
                {
                    "pose_factor": pose_factor,
                    "dense_factors": dense_record,
                    "depth_reference": depth_reference,
                    "window_gap": abs(
                        int(result.target_window_id) - int(result.source_window_id)
                    ),
                    "source_window_id": int(result.source_window_id),
                    "target_window_id": int(result.target_window_id),
                }
            )

        old_transforms = {node: value.clone() for node, value in self.graph.nodes.items()}
        pre_loop_nodes = {node: value.clone() for node, value in self.graph.nodes.items()}
        if accepted_loops:
            loop_transaction_start = time.perf_counter()
            chi2_gate = self.loop_commit_gate == "chi2"
            innovation_gate = self.loop_commit_gate == "innovation"
            nonloop_factors = tuple(self.graph.edges[:loop_edge_start])
            nonloop_before = (
                None
                if chi2_gate or innovation_gate
                else float(
                    self.graph.objective(factors=nonloop_factors).detach().cpu()
                )
            )
            with measure_stage(self.stage_profiler, window_id, "graph_loop"):
                graph_result = self.graph.optimize()
            commit = True
            minimum_dcs_scale = 1.0
            nonloop_objective_ratio = 1.0
            chi2_diagnostics: dict[str, Any] | None = None
            innovation_commit_diagnostics: dict[str, Any] | None = None
            if self.loop_transaction_enabled and innovation_gate:
                commit, innovation_commit_diagnostics = self._loop_innovation_commit_ok(
                    graph_result, pending_loop_factors
                )
                minimum_dcs_scale = float(
                    innovation_commit_diagnostics["minimum_dcs_scale"]
                )
                nonloop_objective_ratio = float("nan")
            elif self.loop_transaction_enabled and chi2_gate:
                commit, chi2_diagnostics = self._loop_chi2_commit_ok(
                    graph_result,
                    pending_loop_factors,
                    loop_commit_records,
                    graph=self.graph,
                    pre_nodes=pre_loop_nodes,
                )
                minimum_dcs_scale = float(chi2_diagnostics["minimum_dcs_scale"])
                nonloop_objective_ratio = float("nan")
            elif self.loop_transaction_enabled:
                nonloop_after = float(
                    self.graph.objective(factors=nonloop_factors).detach().cpu()
                )
                (
                    commit,
                    minimum_dcs_scale,
                    nonloop_objective_ratio,
                ) = self._loop_transaction_commit_ok(
                    graph_result,
                    pending_loop_factors,
                    nonloop_objective_before=nonloop_before,
                    nonloop_objective_after=nonloop_after,
                )
            for loop_result in accepted_loops:
                loop_result.metadata["graph_transaction"] = {
                    "enabled": self.loop_transaction_enabled,
                    "committed": bool(commit),
                    "minimum_dcs_scale": float(minimum_dcs_scale),
                    "nonloop_objective_ratio": float(nonloop_objective_ratio),
                    "initial_objective": float(graph_result.initial_objective),
                    "final_objective": float(graph_result.final_objective),
                    "graph_reason": str(graph_result.reason),
                    "graph_iterations": int(graph_result.iterations),
                }
                if chi2_diagnostics is not None:
                    loop_result.metadata["graph_transaction"]["commit_gate"] = "chi2"
                    loop_result.metadata["graph_transaction"]["chi2"] = chi2_diagnostics
                if innovation_commit_diagnostics is not None:
                    loop_result.metadata["graph_transaction"]["commit_gate"] = "innovation"
                    loop_result.metadata["graph_transaction"]["innovation_commit"] = (
                        innovation_commit_diagnostics
                    )
            loop_detection_stats["transaction_ms"] = 1000.0 * (
                time.perf_counter() - loop_transaction_start
            )
            if commit:
                for loop_result in accepted_loops:
                    self.accepted_loop_pairs.add(self._canonical_loop_pair(loop_result))
            else:
                self.graph.nodes = pre_loop_nodes
                del self.graph.edges[loop_edge_start:]
                for loop_result in accepted_loops:
                    self._reject_loop_result(loop_result, "loop_transaction_rejected")
                accepted_loops = []
                graph_result = self.graph.optimize(
                    self.window_order[-self.recent_optimization_windows :] + [window_id]
                )
        else:
            graph_result = self.graph.optimize(self.window_order[-self.recent_optimization_windows :] + [window_id])
        new_transforms = {node: value.clone() for node, value in self.graph.nodes.items()}
        correction = (
            self.fusion.apply_owner_corrections(old_transforms, new_transforms)
            if self._owner_transforms_changed(old_transforms, new_transforms)
            else {"moved": 0, "deduplicated": 0}
        )

        compact_packet = packet.compact_for_memory()
        self.packets[window_id] = compact_packet
        self._penultimate_full_packet = self._last_full_packet
        self._last_full_packet = packet
        self.window_order.append(window_id)
        for frame_id in packet.frame_ids:
            self.frame_windows.setdefault(int(frame_id), set()).add(int(window_id))
            self.frame_depth_owner_window.setdefault(int(frame_id), int(window_id))
        if self.map_optimization_strategy in {
            "pfgs360_full_50_50",
            "pfgs360_official_chunkwise",
        }:
            transform = self.graph.transform(window_id)
            if hasattr(self.map, "set_lazy_owner_transform"):
                self.map.set_lazy_owner_transform(
                    int(window_id), transform, set_reference=True
                )
            fusion_stats = {
                "pfgs360_strict_fusion_bypass": 1,
                "legacy_commit_calls": 0,
                "chunk_anchor_delta": 0,
            }
        else:
            fusion_stats = self.fusion.fuse_packet(
                packet, self.graph.transform(window_id)
            )
        self.loop_detector.add(compact_packet)
        self._refresh_pose_updates()
        if self.map_optimization_strategy in {
            "gaussian_only_staged",
            "gaussian_only_joint_3dgs",
            "pfgs360_full_50_50",
            "pfgs360_official_chunkwise",
        }:
            if self.map_steps_per_window > 0:
                self._enqueue_map_optimization(
                    window_id, packet.frame_ids, self.map_steps_per_window
                )
                self._optimization_packets[window_id] = packet
        elif self.loop_neighborhood_refinement_enabled and accepted_loops:
            self._enqueue_map_optimization(
                window_id, packet.frame_ids, self.map_steps_per_window
            )
            refinement_frames: list[int] = []
            refinement_windows = self._loop_neighborhood_windows(accepted_loops)
            self._pending_seam_owner_windows.update(refinement_windows)
            for refinement_window in refinement_windows:
                refinement_packet = self.packets.get(int(refinement_window))
                if refinement_packet is not None:
                    refinement_frames.extend(
                        int(value) for value in refinement_packet.frame_ids
                    )
            self._enqueue_map_optimization(
                window_id,
                tuple(dict.fromkeys(refinement_frames)),
                self.map_steps_on_loop,
            )
            if self.map_steps_per_window > 0 or self.map_steps_on_loop > 0:
                self._optimization_packets[window_id] = packet
        else:
            map_steps = self.map_steps_per_window + (
                self.map_steps_on_loop if accepted_loops else 0
            )
            if map_steps > 0:
                self._enqueue_map_optimization(window_id, packet.frame_ids, map_steps)
                self._optimization_packets[window_id] = packet
        map_metrics: dict[str, float] = {}
        if self.mapper is not None:
            self.mapper.optimizer = self.map.make_optimizer(
                lr=float(self.config.get("map_optimization", {}).get("lr", 2.0e-3))
            )
            self.mapper.stats.n_anchors = self.map.anchor_count()

        result = GlobalWindowBackendResult(
            window_id=window_id,
            aligned=aligned,
            loop_accepted=len(accepted_loops),
            graph=graph_result,
            fusion=fusion_stats,
            correction=correction,
            map_optimization=map_metrics,
            diagnostics={
                "alignment": alignment_diagnostics,
                "loops": [self._loop_summary(value) for value in loop_results],
                "loop_statistics": self._loop_statistics(
                    loop_detection_stats, loop_results, len(accepted_loops)
                ),
                "whitening_statistics": self._whitening_window_statistics(),
            },
        )
        self.results.append(result)
        return result

    @staticmethod
    def _loop_summary(result: PanoramaLoopVerification) -> dict[str, Any]:
        summary = {
            "source_window_id": result.source_window_id,
            "target_window_id": result.target_window_id,
            "accepted": result.accepted,
            "reason": result.reason,
            "retrieval_score": result.retrieval_score,
            "yaw_shift_columns": result.yaw_shift_columns,
            "num_matches": result.num_matches,
            "inlier_ratio": result.inlier_ratio,
            "residual": result.residual,
        }
        diagnostic_keys = (
            "source_frame_index",
            "target_frame_index",
            "source_frame_id",
            "target_frame_id",
            "rotation_inlier_ratio",
            "rotation_ransac_residual",
            "rotation_inlier_count",
            "spherical_coverage_bins",
            "source_spherical_coverage_bins",
            "target_spherical_coverage_bins",
            "rotation_consistency_deg",
            "normalized_alignment_residual",
            "alignment_scale",
            "verified_num_matches",
            "path_consistency",
            "graph_transaction",
            # BoW retrieval / verification (present only on that path).
            "retrieval_method",
            "verification_method",
            "bow_raw_score",
            "bow_normalized_score",
            "bow_island",
            "bow_temporal_consistency",
            "bow_yaw_peak_fraction",
            "num_putative_matches",
            "solid_angle_inlier_ratio",
            "median_relative_residual",
            "median_match_depth",
            "intra_submap_loop",
        )
        summary["verification"] = {
            key: result.metadata[key]
            for key in diagnostic_keys
            if key in result.metadata
        }
        return summary

    def _loop_is_intra_active_submap(self, result: PanoramaLoopVerification) -> bool:
        source_submap = self.window_to_submap.get(int(result.source_window_id))
        target_submap = self.window_to_submap.get(int(result.target_window_id))
        return (
            source_submap is not None
            and source_submap == target_submap
            and source_submap == self._active_submap_id
            and int(result.source_window_id) in self.window_anchor_nodes
            and int(result.target_window_id) in self.window_anchor_nodes
            and int(self.window_anchor_nodes[int(result.source_window_id)])
            != int(self.window_anchor_nodes[int(result.target_window_id)])
        )

    def _whitening_window_statistics(self) -> dict[str, Any] | None:
        """Variance components of dense blocks not yet reported (bounded cost)."""

        if self.factor_whitener is None or not self.whitening_config.statistics:
            return None
        fresh = [
            factor
            for factor in self.graph.edges
            if isinstance(factor, DenseSphericalFactorBlock)
            and factor.whitened
            and not factor.metadata.get("whitening_statistics_reported", False)
        ]
        statistics = whitened_point_statistics(self.graph, fresh)
        for factor in fresh:
            factor.metadata["whitening_statistics_reported"] = True
        return {
            "edge_types": statistics,
            "new_whitened_blocks": len(fresh),
            "whitened_blocks_total": int(self.factor_whitener.whitened_blocks),
        }

    def whitening_link_records(self) -> list[dict[str, Any]]:
        """Odometry-link measurements for the GT NEES calibration.

        For every consecutive chain pair the link factors are linearized on
        the later node; one Gauss-Newton step ``delta* = -H^-1 g`` gives the
        relative pose implied by the link alone, and ``H^-1`` its covariance
        (left, global-frame perturbation of the later node).  Requires
        ``global_graph.whitening.dump_link_covariances``.
        """

        if self.factor_whitener is None or not self.whitening_config.dump_link_covariances:
            return []
        order = self._innovation_chain_order()
        excluded = set(self.loop_innovation_config["excluded_edge_types"])
        pairs: dict[tuple[int, int], list[Any]] = {}
        for factor in self.graph.edges:
            if getattr(factor, "edge_type", "") in excluded:
                continue
            a, b = int(factor.source), int(factor.target)
            pairs.setdefault((min(a, b), max(a, b)), []).append(factor)
        frame_of_node = (
            {int(node): int(node) for node in order}
            if self.boundary_frame_graph
            else {
                int(window_id): int(self.packets[int(window_id)].anchor_frame_id)
                for window_id in order
                if int(window_id) in self.packets
            }
        )
        records: list[dict[str, Any]] = []
        for first, second in zip(order, order[1:]):
            factors = pairs.get((min(first, second), max(first, second)), [])
            if not factors or first not in self.graph.nodes or second not in self.graph.nodes:
                continue
            information = torch.zeros(7, 7, dtype=torch.float64)
            gradient = torch.zeros(7, dtype=torch.float64)
            for factor in factors:
                trainable = {int(second): 0}
                if (
                    isinstance(factor, DenseSphericalFactorBlock)
                    and self.graph.analytic_dense_linearization
                ):
                    ids, hessian, grad = self.graph._dense_factor_normal_equations(
                        factor, trainable
                    )
                else:
                    ids, hessian, grad = self.graph._linearize_normal_factor(
                        factor, trainable
                    )
                if not ids:
                    continue
                information += hessian[0, 0].detach().double().cpu()
                gradient += grad[0].detach().double().cpu()
            if float(information.diagonal().abs().sum()) <= 0.0:
                continue
            regularized = information + 1.0e-9 * torch.eye(7, dtype=torch.float64) * max(
                float(information.diagonal().abs().max()), 1.0
            )
            covariance = torch.linalg.inv(regularized)
            step = -(covariance @ gradient)
            target = self.graph.transform(int(second)).double().cpu()
            implied = sim3_exp(step) @ target
            records.append(
                {
                    "source_node": int(first),
                    "target_node": int(second),
                    "source_frame_id": frame_of_node.get(int(first)),
                    "target_frame_id": frame_of_node.get(int(second)),
                    "edge_types": sorted({str(getattr(f, "edge_type", "")) for f in factors}),
                    "source_transform": self.graph.transform(int(first)).double().cpu().tolist(),
                    "target_transform": target.tolist(),
                    "target_implied_transform": implied.tolist(),
                    # Gauss-Newton step [t, omega, log s] (left, global frame).
                    "step": step.tolist(),
                    "covariance": covariance.tolist(),
                }
            )
        return records

    def _loop_statistics(
        self,
        detection: dict[str, Any],
        results: list[PanoramaLoopVerification],
        committed: int,
    ) -> dict[str, Any]:
        """Per-window loop counters for recall / false-positive reporting."""

        verified = sum(
            1
            for value in results
            if value.accepted
            or value.reason
            in {
                "duplicate_loop_pair",
                "path_inconsistent",
                "loop_transaction_rejected",
                "intra_submap_or_missing_loop_measurement",
                "loop_graph_mode_conflict",
                "missing_loop_graph_endpoint",
                "innovation_rejected",
            }
        )
        innovation_rejected = sum(
            1 for value in results if value.reason == "innovation_rejected"
        )
        bow = dict(detection.get("bow", {}) or {})
        return {
            "method": str(detection.get("method", self.loop_retrieval_method)),
            "commit_gate": self.loop_commit_gate,
            "innovation_rejected": int(innovation_rejected),
            "retrieved": int(detection.get("retrieved", len(results))),
            "attempted": int(detection.get("attempted", len(results))),
            "verified": int(verified),
            "committed": int(committed),
            "retrieval_ms": float(detection.get("retrieval_ms", 0.0)),
            "verification_ms": float(detection.get("verification_ms", 0.0)),
            "transaction_ms": float(detection.get("transaction_ms", 0.0)),
            "database_windows": int(detection.get("database_windows", len(self.loop_detector.memory))),
            "bow_query_words": bow.get("query_words"),
            "bow_postings_visited": bow.get("postings_visited"),
            "bow_reference_score": bow.get("reference_score"),
            "bow_islands": bow.get("islands"),
            "bow_skipped": bow.get("skipped"),
            "pairs": [
                {
                    "source_window_id": int(value.source_window_id),
                    "target_window_id": int(value.target_window_id),
                    "source_frame_id": value.metadata.get("source_frame_id"),
                    "target_frame_id": value.metadata.get("target_frame_id"),
                    "retrieval_method": value.metadata.get("retrieval_method", "descriptor"),
                    "accepted": bool(value.accepted),
                    "reason": str(value.reason),
                    **{
                        key: value.metadata.get(key)
                        for key in (
                            "alignment_scale",
                            "reference_scale",
                            "scale_change",
                            "inlier_count",
                            "solid_angle_inlier_ratio",
                            "median_relative_residual",
                            "alignment_rotation_deg",
                            "alignment_translation_depth_ratio",
                        )
                        if key in value.metadata
                    },
                    **(
                        {"innovation_gate": _json_safe(value.metadata["innovation_gate"])}
                        if isinstance(value.metadata.get("innovation_gate"), dict)
                        else {}
                    ),
                    # amb3r_backend loop gates (overlap / fits / drift).
                    **(
                        {"amb3r": _json_safe(value.metadata["amb3r"])}
                        if isinstance(value.metadata.get("amb3r"), dict)
                        else {}
                    ),
                    # Post-optimization commit check (convergence, objective,
                    # DCS scale) of the loop transaction; diagnostics only.
                    **(
                        {"graph_transaction": _json_safe(value.metadata["graph_transaction"])}
                        if isinstance(value.metadata.get("graph_transaction"), dict)
                        else {}
                    ),
                }
                for value in results
            ],
        }

    def finalize(self) -> dict[str, Any]:
        if not self.window_order:
            return {}
        if (
            self.map_optimization_strategy
            == "pfgs360_official_chunkwise"
        ):
            pending_metrics = self.run_pending_map_optimization()
            if self.mapper is None:
                raise RuntimeError(
                    "PFGS360 official FINETUNE requires the mapper"
                )
            settings = self._pfgs360_runtime_settings()
            frame_ids = tuple(
                sorted(int(value) for value in self.mapper.observations)
            )
            if self._heldout_eval_enabled():
                frame_ids = self.heldout_selector.filter_train(frame_ids)
            map_metrics = self.mapper.finalize_pfgs360_official(
                frame_ids=frame_ids,
                settings=settings,
            )
            map_metrics.update(
                self._writeback_pfgs360_owner_poses(
                    optimized_frame_ids=frame_ids,
                )
            )
            objective = float(self.graph.objective().detach().cpu())
            return {
                "graph_initial_objective": objective,
                "graph_final_objective": objective,
                "graph_iterations": 0,
                "graph_reason": "pfgs360_official_finetune_no_final_lm",
                "global_graph_optimization_enabled": (
                    self.global_graph_optimization_enabled
                ),
                "graph_node_mode": self.node_mode,
                "moved_gaussians": 0,
                "deduplicated_gaussians": 0,
                "anchors": self.map.anchor_count(),
                "map_saturated": int(
                    any(
                        int(result.fusion.get("map_saturated", 0)) > 0
                        for result in self.results
                    )
                ),
                "pending_map_optimization": pending_metrics,
                "map_optimization": map_metrics,
                **(
                    {"structure_ba": self._structure_summary()}
                    if self.structure_graph_enabled
                    else {}
                ),
            }
        if self.boundary_frame_graph:
            pending_metrics = self.run_pending_map_optimization()
            old_transforms = self._window_anchor_transforms()
            full_sim3_final = bool(
                self.chunk_first_stride_graph
                and self.full_sim3["enabled"]
                and self.full_sim3["global_optimize_at_finalize"]
                and self.global_graph_optimization_enabled
            )
            if full_sim3_final:
                # Full-Sim(3) backend: one global LM over every window node
                # (whitened chain, Span-2, covisibility, loops and the frozen
                # submaps' whitened summaries), committed through the
                # canonical pose state (owners, frames, packets, mapper).
                graph_result = self._full_sim3_global_optimize()
                if graph_result.accepted:
                    self._materialize_pose_state_candidate(
                        affected_node_ids=set(int(node) for node in self.graph.nodes),
                        old_window_transforms=old_transforms,
                        reason="full_sim3_finalize",
                        affected_submap_ids=set(int(value) for value in self.submaps),
                    )
                    # Owner corrections were applied by the commit above.
                    old_transforms = self._window_anchor_transforms()
            elif self.amb3r_enabled and self.global_graph_optimization_enabled:
                # AMB3R finish(): the remaining long-context windows (tail
                # submaps included), then one PGO over the submap graph.
                long_context = self._amb3r_long_context_step(
                    final=True, pending={}, extra_packets=()
                )
                graph_result = None
                if bool(self.amb3r["final_optimize"]):
                    graph_result, _ = self._amb3r_optimize("finalize", ())
                if graph_result is None:
                    objective = float(self.submap_graph.objective().detach().cpu())
                    graph_result = Sim3GraphOptimizeResult(
                        accepted=False,
                        iterations=0,
                        initial_objective=objective,
                        final_objective=objective,
                        max_update_norm=0.0,
                        optimized_node_ids=(),
                        reason="amb3r_no_final_optimization",
                        final_damping=float(self.submap_graph.damping),
                    )
                self._amb3r_stats["final_long_context"] = long_context
                old_transforms = self._window_anchor_transforms()
            elif self.chunk_first_stride_graph:
                # Every admitted skip/loop cycle has already passed the
                # sequential-objective and holdout transaction at insertion
                # time.  Re-running an unconditional legacy final LM here
                # would bypass those gates and can move the complete history
                # after the last observable cycle.  Publish the accepted graph
                # as-is instead.
                objective = float(self.graph.objective().detach().cpu())
                graph_result = Sim3GraphOptimizeResult(
                    accepted=False,
                    iterations=0,
                    initial_objective=objective,
                    final_objective=objective,
                    max_update_norm=0.0,
                    optimized_node_ids=(),
                    reason="chunk_first_stride_no_unvalidated_finalize_lm",
                    final_damping=float(self.graph.damping),
                )
            elif self.hierarchical_submaps_enabled:
                assert self.submap_graph is not None
                if self._active_submap_id is not None:
                    self._update_submap_local_geometry(self._active_submap_id)
                graph_result = self.submap_graph.optimize()
                if self.global_graph_optimization_enabled:
                    self._apply_submap_graph_to_boundary_graph()
            else:
                graph_result = self.graph.optimize()
            new_transforms = self._window_anchor_transforms()
            correction = (
                self.fusion.apply_owner_corrections(
                    old_transforms,
                    new_transforms,
                )
                if self._owner_transforms_changed(old_transforms, new_transforms)
                else {"moved": 0, "deduplicated": 0}
            )
            self._refresh_geometry_updates()
            map_metrics = self._run_final_map_refinement()
            if not map_metrics:
                map_metrics = pending_metrics
            return {
                "graph_initial_objective": graph_result.initial_objective,
                "graph_final_objective": graph_result.final_objective,
                "graph_iterations": graph_result.iterations,
                "graph_reason": graph_result.reason,
                "global_graph_optimization_enabled": (
                    self.global_graph_optimization_enabled
                ),
                "graph_node_mode": self.node_mode,
                "hierarchical_submaps_enabled": self.hierarchical_submaps_enabled,
                "local_camera_model": self.local_camera_model,
                "submap_nodes": (
                    len(self.submap_graph.nodes)
                    if self.submap_graph is not None
                    else 0
                ),
                "compressed_dense_factors": sum(
                    record.compressed_dense_factors
                    for record in self.submaps.values()
                ),
                **({"amb3r_backend": self.amb3r_summary()} if self.amb3r_enabled else {}),
                "pcg_iterations": graph_result.pcg_iterations,
                "pcg_relative_residual": graph_result.pcg_relative_residual,
                "normal_condition_estimate": graph_result.normal_condition_estimate,
                "rejected_lm_trials": graph_result.rejected_trials,
                "moved_gaussians": correction.get("moved", 0),
                "deduplicated_gaussians": correction.get("deduplicated", 0),
                "anchors": self.map.anchor_count(),
                "map_saturated": int(
                    any(int(result.fusion.get("map_saturated", 0)) > 0 for result in self.results)
                ),
                "map_optimization": map_metrics,
                **(
                    {"structure_ba": self._structure_summary()}
                    if self.structure_graph_enabled
                    else {}
                ),
            }
        pending_metrics = self.run_pending_map_optimization()
        old_transforms = {node: value.clone() for node, value in self.graph.nodes.items()}
        graph_result = self.graph.optimize()
        correction = (
            self.fusion.apply_owner_corrections(old_transforms, self.graph.nodes)
            if self._owner_transforms_changed(old_transforms, self.graph.nodes)
            else {"moved": 0, "deduplicated": 0}
        )
        self._refresh_pose_updates()
        map_metrics = self._run_final_map_refinement()
        if not map_metrics:
            map_metrics = pending_metrics
        return {
            "graph_initial_objective": graph_result.initial_objective,
            "graph_final_objective": graph_result.final_objective,
            "graph_iterations": graph_result.iterations,
            "moved_gaussians": correction.get("moved", 0),
            "deduplicated_gaussians": correction.get("deduplicated", 0),
            "anchors": self.map.anchor_count(),
            "map_saturated": int(
                any(int(result.fusion.get("map_saturated", 0)) > 0 for result in self.results)
            ),
            "map_optimization": map_metrics,
        }
