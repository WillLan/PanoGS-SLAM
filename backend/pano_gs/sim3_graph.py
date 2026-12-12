"""Block-sparse Sim(3) factor graph for spherical-Selfi window anchors."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Iterable

import torch

from geometry import functorch_guard
from geometry.sim3 import (
    apply_sim3,
    canonicalize_sim3,
    sim3_components,
    sim3_exp,
    sim3_identity,
    sim3_inverse,
    sim3_log,
)


@dataclass
class Sim3GraphEdge:
    """Relative measurement mapping ``target`` anchor coordinates to ``source``."""

    source: int
    target: int
    measurement_target_to_source: torch.Tensor
    information_diag: torch.Tensor
    edge_type: str = "sequential"
    robust_delta: float = 2.5
    dcs_phi: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Multiplier on the translation block (tangent rows 0:3) of the Sim(3)
    # log residual.  ``1.0`` is the unwhitened legacy residual; the graph sets
    # ``1 / max(||t_measured||, d_min)`` when baseline whitening is enabled.
    translation_residual_scale: float = 1.0
    # Optional full 7x7 square-root information ``L`` (``L^T L`` = information)
    # applied to the (whitened) log residual.  ``None`` keeps the diagonal
    # ``information_diag`` path; used only by the P5b keyframe graph.
    sqrt_information: torch.Tensor | None = None


TRANSLATION_WHITENING_MODES = ("none", "baseline")


def baseline_translation_whitening_scale(
    measurement_target_to_source: torch.Tensor,
    min_baseline: float,
) -> float:
    """Return ``1 / max(||t_ij||, d_min)`` for one Sim(3) measurement."""

    baseline = float(
        torch.linalg.norm(
            measurement_target_to_source.detach()[:3, 3].double()
        ).cpu()
    )
    floor = float(min_baseline)
    if not math.isfinite(floor) or floor <= 0.0:
        raise ValueError("Translation whitening min_baseline must be positive")
    if not math.isfinite(baseline):
        raise ValueError("Sim3GraphEdge measurement translation must be finite")
    return 1.0 / max(baseline, floor)


@dataclass
class CoincidentPanoramaFactor:
    """Same-center panorama constraint that intentionally leaves scale unobserved."""

    source: int
    target: int
    source_local_pose: torch.Tensor
    target_local_pose: torch.Tensor
    measured_source_to_target_rotation: torch.Tensor
    center_weight: float = 1.0
    rotation_weight: float = 1.0
    robust_delta: float = 2.5
    edge_type: str = "coincident_panorama"
    dcs_phi: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DenseSphericalFactorBlock:
    """Correspondence-level spherical/depth constraints between two windows."""

    source: int
    target: int
    source_local_pose: torch.Tensor
    target_local_pose: torch.Tensor
    source_bearing: torch.Tensor
    target_bearing: torch.Tensor
    source_depth: torch.Tensor
    target_depth: torch.Tensor
    factor_weight: torch.Tensor
    depth_factor_weight: float = 0.1
    s2_huber_delta_deg: float = 1.0
    use_depth: bool = True
    optimize_scale: bool = True
    robust_delta: float = float("inf")
    edge_type: str = "dense_spherical"
    dcs_phi: float | None = None
    normalize_information_by_count: bool = False
    information_reference_count: float = 64.0
    s2_information_scale: float = 1.0
    depth_information_scale: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)
    # Unified whitening (``global_graph.whitening``; see
    # backend/pano_gs/factor_whitening.py).  When ``s2_information_diag`` is
    # set the block is whitened: the S^2 residual (radians, in the basis of
    # :func:`s2_log_tangent_coordinates`) is rotated by ``s2_rotation`` into
    # the eigenbasis of its covariance, whose inverse eigenvalues are
    # ``s2_information_diag``; ``depth_information`` is the inverse log-depth
    # variance.  Both already include the block's correlation design effect.
    # ``factor_weight``, the count normalization and ``s2/depth_information_scale``
    # are then ignored, per-point Huber widths are ``whitened_robust_k`` sigmas,
    # and DCS sees the block chi-square normalized to seven pose dof by
    # ``chi_square_expectation``.
    s2_rotation: torch.Tensor | None = None
    s2_information_diag: torch.Tensor | None = None
    depth_information: torch.Tensor | None = None
    whitened_robust_k: float = 3.0
    chi_square_expectation: float | None = None
    # Optional per-point localization metadata for whitening: grid ``(H, W)``
    # of each side (``Nx2``) and whether that side was localized by matching
    # (``False`` for an exact Fibonacci query end).  ``None`` means "use the
    # block/default grid" and "noisy" (conservative).
    source_grid_hw: torch.Tensor | None = None
    target_grid_hw: torch.Tensor | None = None
    source_noisy: torch.Tensor | None = None
    target_noisy: torch.Tensor | None = None

    @property
    def whitened(self) -> bool:
        return self.s2_information_diag is not None


GraphFactor = Sim3GraphEdge | CoincidentPanoramaFactor | DenseSphericalFactorBlock


def dense_chi_square_scale(factor: GraphFactor) -> float:
    """DCS chi-square multiplier mapping a whitened dense block to 7 pose dof."""

    if not isinstance(factor, DenseSphericalFactorBlock) or not factor.whitened:
        return 1.0
    expectation = factor.chi_square_expectation
    if expectation is None or not math.isfinite(float(expectation)) or float(expectation) <= 0.0:
        return 1.0
    return 7.0 / float(expectation)


def _whitened_dense_rows(
    factor: DenseSphericalFactorBlock,
    s2_residual: torch.Tensor,
    depth_residual: torch.Tensor | None,
    rows: slice,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Rotate/whiten one chunk of a whitened dense block.

    Returns the rotated S^2 residual (radians), its per-axis information with
    the per-point Huber weight applied, and the same for the depth row.
    """

    assert factor.s2_rotation is not None and factor.s2_information_diag is not None
    rotation = factor.s2_rotation[rows].to(s2_residual)
    s2_information = factor.s2_information_diag[rows].to(s2_residual)
    rotated = torch.einsum("nij,nj->ni", rotation, s2_residual)
    k = max(float(factor.whitened_robust_k), 1.0e-6)
    s2_norm = torch.sqrt((s2_information * rotated.square()).sum(dim=-1)).detach()
    s2_robust = torch.minimum(torch.ones_like(s2_norm), k / s2_norm.clamp_min(1.0e-12))
    s2_rows = s2_information * s2_robust[:, None]
    depth_rows = None
    if depth_residual is not None:
        if factor.depth_information is None:
            raise ValueError("Whitened dense factor with use_depth requires depth_information")
        depth_information = factor.depth_information[rows].to(depth_residual)
        depth_norm = (depth_residual.abs() * depth_information.clamp_min(0.0).sqrt()).detach()
        depth_robust = torch.minimum(torch.ones_like(depth_norm), k / depth_norm.clamp_min(1.0e-12))
        depth_rows = depth_information * depth_robust
    return rotated, s2_rows, depth_residual, depth_rows


@dataclass
class Sim3GraphOptimizeResult:
    accepted: bool
    iterations: int
    initial_objective: float
    final_objective: float
    max_update_norm: float
    optimized_node_ids: tuple[int, ...]
    reason: str
    pcg_iterations: int = 0
    pcg_relative_residual: float = 0.0
    final_damping: float = 0.0
    gain_ratio: float = 0.0
    rejected_trials: int = 0
    normal_condition_estimate: float = 0.0
    max_factor_gradient_norm: float = 0.0


def _so3_residual(rotation: torch.Tensor) -> torch.Tensor:
    transform = sim3_identity(device=rotation.device, dtype=rotation.dtype)
    transform[:3, :3] = rotation
    return sim3_log(transform)[3:6]


def s2_log_tangent_basis(base: torch.Tensor) -> torch.Tensor:
    """The ``[..., 3, 2]`` tangent basis used by :func:`s2_log_tangent_coordinates`."""

    b = base / torch.linalg.norm(base, dim=-1, keepdim=True).clamp_min(1.0e-8)
    x_axis = torch.zeros_like(b)
    x_axis[..., 0] = 1.0
    y_axis = torch.zeros_like(b)
    y_axis[..., 1] = 1.0
    reference = torch.where((b[..., 0].abs() < 0.9)[..., None], x_axis, y_axis)
    basis_1 = torch.cross(reference, b, dim=-1)
    basis_1 = basis_1 / torch.linalg.norm(basis_1, dim=-1, keepdim=True).clamp_min(1.0e-8)
    basis_2 = torch.cross(b, basis_1, dim=-1)
    return torch.stack([basis_1, basis_2], dim=-1)


def s2_log_tangent_coordinates(base: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    """Return ``Log_base(point)`` in a deterministic two-vector tangent basis."""

    b = base / torch.linalg.norm(base, dim=-1, keepdim=True).clamp_min(1.0e-8)
    p = point / torch.linalg.norm(point, dim=-1, keepdim=True).clamp_min(1.0e-8)
    dot = (b * p).sum(dim=-1).clamp(-1.0, 1.0)
    orthogonal = p - dot[..., None] * b
    sine = torch.linalg.norm(orthogonal, dim=-1)
    angle = torch.atan2(sine, dot)
    # angle / sin(angle) -> 1 at the identity.  Keeping ``orthogonal`` in both
    # branches preserves the exact derivative (the tangent projector) for
    # forward-mode linearization of an exactly zero residual; the antipode is
    # handled separately below.
    ratio = torch.where(
        sine > 1.0e-7,
        angle / sine.clamp_min(1.0e-8),
        torch.ones_like(sine) + sine.square() / 6.0,
    )
    tangent = orthogonal * ratio[..., None]

    x_axis = torch.zeros_like(b)
    x_axis[..., 0] = 1.0
    y_axis = torch.zeros_like(b)
    y_axis[..., 1] = 1.0
    reference = torch.where((b[..., 0].abs() < 0.9)[..., None], x_axis, y_axis)
    basis_1 = torch.cross(reference, b, dim=-1)
    basis_1 = basis_1 / torch.linalg.norm(basis_1, dim=-1, keepdim=True).clamp_min(1.0e-8)
    basis_2 = torch.cross(b, basis_1, dim=-1)
    coordinates = torch.stack(
        [(tangent * basis_1).sum(dim=-1), (tangent * basis_2).sum(dim=-1)], dim=-1
    )
    # Log is not unique at the antipode.  Returning zero would make a 180°
    # mismatch look perfect, so choose the deterministic first tangent basis
    # and retain the correct geodesic magnitude pi.
    antipodal = (sine <= 1.0e-7) & (dot < 0.0)
    antipodal_value = torch.stack(
        [torch.full_like(angle, math.pi), torch.zeros_like(angle)], dim=-1
    )
    return torch.where(antipodal[..., None], antipodal_value, coordinates)


def _skew_matrix(vector: torch.Tensor) -> torch.Tensor:
    """Return matrices satisfying ``skew(v) @ x == v cross x``."""

    x, y, z = vector.unbind(dim=-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        [
            torch.stack([zero, -z, y], dim=-1),
            torch.stack([z, zero, -x], dim=-1),
            torch.stack([-y, x, zero], dim=-1),
        ],
        dim=-2,
    )


def _sim3_adjoint(transform: torch.Tensor) -> torch.Tensor:
    """Adjoint of Sim(3) in the ``[t, omega, log_scale]`` tangent convention.

    ``T exp(xi) T^-1 == exp(Ad_T xi)`` for the algebra
    ``[[omega^ + sigma I, t], [0, 0]]`` used by :func:`sim3_exp`.
    """

    scale, rotation, translation = sim3_components(transform)
    out = transform.new_zeros(*transform.shape[:-2], 7, 7)
    out[..., :3, :3] = scale[..., None, None] * rotation
    out[..., :3, 3:6] = _skew_matrix(translation) @ rotation
    out[..., :3, 6] = -translation
    out[..., 3:6, 3:6] = rotation
    out[..., 6, 6] = 1.0
    return out


def _sim3_ad(tangent: torch.Tensor) -> torch.Tensor:
    """Lie-algebra adjoint ``ad(xi)`` (``[xi, .]``) for the same convention."""

    rho, omega, sigma = tangent[..., :3], tangent[..., 3:6], tangent[..., 6]
    eye = torch.eye(3, device=tangent.device, dtype=tangent.dtype)
    out = tangent.new_zeros(*tangent.shape[:-1], 7, 7)
    out[..., :3, :3] = _skew_matrix(omega) + sigma[..., None, None] * eye
    out[..., :3, 3:6] = _skew_matrix(rho)
    out[..., :3, 6] = -rho
    out[..., 3:6, 3:6] = _skew_matrix(omega)
    return out


def _sim3_left_jacobian_inverse(tangent: torch.Tensor) -> torch.Tensor:
    """Exact ``J_l(xi)^-1`` with ``J_l = sum_k ad^k / (k+1)!``.

    ``J_l`` is the upper-right block of ``exp([[ad, I], [0, 0]])`` (no
    small-angle approximation), so ``d log(exp(d) exp(xi)) / dd = J_l^-1``.
    """

    ad = _sim3_ad(tangent)
    augmented = tangent.new_zeros(*tangent.shape[:-1], 14, 14)
    augmented[..., :7, :7] = ad
    augmented[..., :7, 7:] = torch.eye(7, device=tangent.device, dtype=tangent.dtype)
    left = torch.matrix_exp(augmented)[..., :7, 7:]
    return torch.linalg.inv(left)


def _dense_factor_weight(
    factor: DenseSphericalFactorBlock,
    reference: torch.Tensor,
) -> torch.Tensor:
    weight = factor.factor_weight.to(reference).reshape(-1).clamp_min(0.0)
    if factor.normalize_information_by_count:
        reference_count = max(float(factor.information_reference_count), 1.0)
        weight = weight * (
            weight.new_tensor(reference_count) / weight.sum().clamp_min(1.0e-8)
        )
    return weight


def s2_log_tangent_jacobian(base: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    """Analytic ``d Log_base(point) / d point`` in the same 2D basis."""

    b = base / torch.linalg.norm(base, dim=-1, keepdim=True).clamp_min(1.0e-8)
    p = point / torch.linalg.norm(point, dim=-1, keepdim=True).clamp_min(1.0e-8)
    dot = (b * p).sum(dim=-1).clamp(-1.0, 1.0)
    orthogonal = p - dot[..., None] * b
    sine = torch.linalg.norm(orthogonal, dim=-1)
    angle = torch.atan2(sine, dot)

    x_axis = torch.zeros_like(b)
    x_axis[..., 0] = 1.0
    y_axis = torch.zeros_like(b)
    y_axis[..., 1] = 1.0
    reference = torch.where((b[..., 0].abs() < 0.9)[..., None], x_axis, y_axis)
    basis_1 = torch.cross(reference, b, dim=-1)
    basis_1 = basis_1 / torch.linalg.norm(basis_1, dim=-1, keepdim=True).clamp_min(1.0e-8)
    basis_2 = torch.cross(b, basis_1, dim=-1)
    tangent_basis = torch.stack([basis_1, basis_2], dim=-2)

    identity = torch.eye(3, device=b.device, dtype=b.dtype).expand(*b.shape[:-1], 3, 3)
    projector = identity - b[..., :, None] * b[..., None, :]
    safe_sine = sine.clamp_min(1.0e-8)
    coefficient = angle / safe_sine
    grad_coefficient = (
        dot[..., None] * orthogonal / safe_sine.square()[..., None]
        - b
        - angle[..., None] * orthogonal / safe_sine.pow(3)[..., None]
    )
    tangent_jacobian = (
        coefficient[..., None, None] * projector
        + orthogonal[..., :, None] * grad_coefficient[..., None, :]
    )
    jacobian = tangent_basis @ tangent_jacobian
    near_identity = (sine <= 1.0e-5) & (dot >= 0.0)
    jacobian = torch.where(near_identity[..., None, None], tangent_basis, jacobian)
    antipodal = (sine <= 1.0e-5) & (dot < 0.0)
    return torch.where(antipodal[..., None, None], torch.zeros_like(jacobian), jacobian)


class GlobalSim3FactorGraph:
    """Window-anchor graph with a matrix-free block-Jacobi PCG solver."""

    def __init__(
        self,
        *,
        damping: float = 1.0e-4,
        max_iterations: int = 8,
        pcg_iterations: int = 64,
        pcg_tolerance: float = 1.0e-6,
        lm_max_trials: int = 6,
        lm_acceptance_eta: float = 1.0e-4,
        lm_damping_min: float = 1.0e-8,
        lm_damping_max: float = 1.0e8,
        lm_diagonal_floor: float = 1.0e-6,
        dense_linearization_chunk_size: int = 512,
        lock_scale_updates: bool = False,
        analytic_dense_linearization: bool = False,
        restrict_objective_to_active_factors: bool = False,
        optimization_enabled: bool = True,
        translation_whitening: str = "none",
        translation_whitening_min_baseline: float = 0.05,
        analytic_sim3_linearization: bool = False,
    ) -> None:
        self.nodes: dict[int, torch.Tensor] = {}
        # Closed-form, batched linearization / objective of Sim3GraphEdge
        # factors (default off: per-edge jacfwd, the legacy path).
        self.analytic_sim3_linearization = bool(analytic_sim3_linearization)
        # With the analytic path, graphs up to this many unknowns use a dense
        # Cholesky solve of the damped normal equations instead of PCG.
        self.dense_solve_max_unknowns = 2048
        self.edges: list[GraphFactor] = []
        self.damping = float(damping)
        self.max_iterations = max(1, int(max_iterations))
        self.pcg_iterations = max(1, int(pcg_iterations))
        self.pcg_tolerance = float(pcg_tolerance)
        self.lm_max_trials = max(1, int(lm_max_trials))
        self.lm_acceptance_eta = float(lm_acceptance_eta)
        self.lm_damping_min = float(lm_damping_min)
        self.lm_damping_max = float(lm_damping_max)
        self.lm_diagonal_floor = float(lm_diagonal_floor)
        self.dense_linearization_chunk_size = max(16, int(dense_linearization_chunk_size))
        self.lock_scale_updates = bool(lock_scale_updates)
        self.analytic_dense_linearization = bool(analytic_dense_linearization)
        self.restrict_objective_to_active_factors = bool(
            restrict_objective_to_active_factors
        )
        self.optimization_enabled = bool(optimization_enabled)
        whitening = str(translation_whitening or "none").strip().lower()
        if whitening not in TRANSLATION_WHITENING_MODES:
            raise ValueError(
                "translation_whitening must be one of "
                f"{TRANSLATION_WHITENING_MODES}, got {translation_whitening!r}"
            )
        min_baseline = float(translation_whitening_min_baseline)
        if not math.isfinite(min_baseline) or min_baseline <= 0.0:
            raise ValueError("translation_whitening_min_baseline must be positive")
        self.translation_whitening = whitening
        self.translation_whitening_min_baseline = min_baseline
        # Optional callable applied to every factor in :meth:`add_edge` (unified
        # whitening).  It must be deep-copyable: loop transactions snapshot
        # graphs.
        self.factor_hook: Any = None
        # Wall-clock seconds spent inside optimize(); instrumentation only.
        self.optimize_seconds_total = 0.0
        self.fixed_node_id: int | None = None
        self._last_pcg_iterations = 0
        self._last_pcg_relative_residual = 0.0
        self._last_normal_condition_estimate = 0.0

    def add_node(self, node_id: int, transform_anchor_to_global: torch.Tensor) -> None:
        node = int(node_id)
        with torch.inference_mode(False):
            value = transform_anchor_to_global.detach().clone().float()
        if value.shape != (4, 4) or not bool(torch.isfinite(value).all()):
            raise ValueError("Sim(3) graph node must be a finite 4x4 transform")
        scale, rotation, _ = sim3_components(value)
        if float(scale) <= 0.0 or float(torch.linalg.det(rotation)) <= 0.0:
            raise ValueError("Sim(3) graph node must have positive scale and proper rotation")
        self.nodes[node] = canonicalize_sim3(value)
        if self.fixed_node_id is None:
            self.fixed_node_id = node

    def add_edge(self, edge: GraphFactor) -> None:
        if int(edge.source) not in self.nodes or int(edge.target) not in self.nodes:
            raise KeyError("Both factor endpoints must be added before the edge")
        hook = getattr(self, "factor_hook", None)
        if hook is not None:
            edge = hook(edge, self) or edge
        if isinstance(edge, Sim3GraphEdge):
            if edge.measurement_target_to_source.shape != (4, 4):
                raise ValueError("Sim3GraphEdge measurement must be 4x4")
            if edge.information_diag.numel() != 7:
                raise ValueError("Sim3GraphEdge information_diag must have seven entries")
            if edge.sqrt_information is not None and (
                tuple(edge.sqrt_information.shape) != (7, 7)
                or not bool(torch.isfinite(edge.sqrt_information).all())
            ):
                raise ValueError("Sim3GraphEdge sqrt_information must be a finite 7x7 matrix")
            if getattr(self, "translation_whitening", "none") == "baseline" and not bool(
                edge.metadata.get("unified_whitening", False)
            ):
                # AMB3R-style baseline whitening: the translation residual of
                # a relative Sim(3) factor is divided by the measured baseline
                # so long and short edges carry comparable relative error.
                # Skipped for unified-whitening edges, whose sqrt_information
                # already models baseline-proportional translation noise.
                scale = baseline_translation_whitening_scale(
                    edge.measurement_target_to_source,
                    self.translation_whitening_min_baseline,
                )
                edge.translation_residual_scale = scale
                edge.metadata["translation_whitening_scale"] = scale
        if isinstance(edge, DenseSphericalFactorBlock):
            count = int(edge.source_depth.numel())
            if count < 1:
                raise ValueError("DenseSphericalFactorBlock must contain at least one correspondence")
            if tuple(edge.source_bearing.shape) != (count, 3) or tuple(edge.target_bearing.shape) != (count, 3):
                raise ValueError("Dense spherical bearings must have shape Nx3")
            for value in (edge.target_depth, edge.factor_weight):
                if int(value.numel()) != count:
                    raise ValueError("Dense spherical depth/weight arrays must share correspondence count")
            if edge.source_local_pose.shape != (4, 4) or edge.target_local_pose.shape != (4, 4):
                raise ValueError("Dense spherical local poses must be 4x4")
            for name, value in (
                ("s2_information_scale", edge.s2_information_scale),
                ("depth_information_scale", edge.depth_information_scale),
            ):
                if not math.isfinite(float(value)) or float(value) < 0.0:
                    raise ValueError(
                        f"Dense spherical {name} must be finite and non-negative"
                    )
        # Materialize all factor constants as ordinary tensors. This keeps the
        # graph independent from the frontend's inference-mode tensor lifetime.
        with torch.inference_mode(False):
            for name, value in vars(edge).items():
                if torch.is_tensor(value):
                    setattr(edge, name, value.detach().clone())
        self.edges.append(edge)

    def transform(self, node_id: int) -> torch.Tensor:
        return self.nodes[int(node_id)]

    def factors_for_nodes(self, node_ids: Iterable[int]) -> list[GraphFactor]:
        selected = {int(node_id) for node_id in node_ids}
        return [edge for edge in self.edges if int(edge.source) in selected or int(edge.target) in selected]

    @staticmethod
    def _factor_residual(
        factor: GraphFactor,
        source_transform: torch.Tensor,
        target_transform: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(factor, Sim3GraphEdge):
            predicted = sim3_inverse(source_transform) @ target_transform
            error = sim3_inverse(factor.measurement_target_to_source.to(predicted)) @ predicted
            residual = sim3_log(error)
            translation_scale = float(factor.translation_residual_scale)
            if translation_scale != 1.0:
                # Constant per-edge whitening; the Jacobian (jacfwd through
                # this function) and objective therefore stay consistent.
                residual = torch.cat(
                    [residual[:3] * translation_scale, residual[3:]], dim=0
                )
            sqrt_information = getattr(factor, "sqrt_information", None)
            if sqrt_information is not None:
                residual = (
                    sqrt_information.to(dtype=residual.dtype, device=residual.device)
                    * residual.unsqueeze(0)
                ).sum(dim=-1)
                return residual, torch.ones_like(residual)
            information = factor.information_diag.to(device=residual.device, dtype=residual.dtype).clamp_min(0.0)
            return residual, information

        if isinstance(factor, DenseSphericalFactorBlock):
            source_pose = factor.source_local_pose.to(source_transform)
            target_pose = factor.target_local_pose.to(target_transform)
            source_bearing = factor.source_bearing.to(source_transform)
            target_bearing = factor.target_bearing.to(source_transform)
            source_depth = factor.source_depth.to(source_transform).reshape(-1)
            target_depth = factor.target_depth.to(source_transform).reshape(-1)
            weight = _dense_factor_weight(factor, source_transform)

            source_camera = source_bearing * source_depth[:, None]
            source_anchor = source_camera @ source_pose[:3, :3].transpose(0, 1) + source_pose[:3, 3]
            global_points = apply_sim3(source_transform, source_anchor)
            target_anchor = apply_sim3(sim3_inverse(target_transform), global_points)
            target_camera = (target_anchor - target_pose[:3, 3]) @ target_pose[:3, :3]
            predicted_depth = torch.linalg.norm(target_camera, dim=-1).clamp_min(1.0e-8)
            predicted_bearing = target_camera / predicted_depth[:, None]
            s2 = s2_log_tangent_coordinates(target_bearing, predicted_bearing)

            if factor.whitened:
                depth_residual = (
                    torch.log(predicted_depth / target_depth.clamp_min(1.0e-8))
                    if factor.use_depth
                    else None
                )
                rotated, s2_rows, depth_residual, depth_rows = _whitened_dense_rows(
                    factor, s2, depth_residual, slice(None)
                )
                residual_parts = [rotated.reshape(-1)]
                information_parts = [s2_rows.reshape(-1)]
                if depth_residual is not None and depth_rows is not None:
                    residual_parts.append(depth_residual)
                    information_parts.append(depth_rows)
                return torch.cat(residual_parts), torch.cat(information_parts).clamp_min(0.0)

            s2_norm = torch.linalg.norm(s2, dim=-1)
            s2_delta = math.radians(max(float(factor.s2_huber_delta_deg), 1.0e-6))
            s2_robust = torch.minimum(
                torch.ones_like(s2_norm),
                s2_norm.new_tensor(s2_delta) / s2_norm.clamp_min(1.0e-8),
            ).detach()
            residual_parts = [s2.reshape(-1)]
            s2_information_scale = max(
                float(factor.s2_information_scale), 0.0
            )
            depth_information_scale = max(
                float(factor.depth_information_scale), 0.0
            )
            information_parts = [
                (weight * s2_robust * s2_information_scale).repeat_interleave(2)
            ]
            if factor.use_depth:
                depth_residual = torch.log(predicted_depth / target_depth.clamp_min(1.0e-8))
                depth_delta = 0.25
                depth_robust = torch.minimum(
                    torch.ones_like(depth_residual),
                    depth_residual.new_tensor(depth_delta) / depth_residual.abs().clamp_min(1.0e-8),
                ).detach()
                residual_parts.append(depth_residual)
                information_parts.append(
                    weight
                    * depth_robust
                    * max(float(factor.depth_factor_weight), 0.0)
                    * depth_information_scale
                )
            return torch.cat(residual_parts), torch.cat(information_parts).clamp_min(0.0)

        source_pose = factor.source_local_pose.to(source_transform)
        target_pose = factor.target_local_pose.to(target_transform)
        source_center = apply_sim3(source_transform, source_pose[:3, 3])
        target_center = apply_sim3(target_transform, target_pose[:3, 3])
        _, source_rotation, _ = sim3_components(source_transform)
        _, target_rotation, _ = sim3_components(target_transform)
        source_camera_rotation = source_rotation @ source_pose[:3, :3]
        target_camera_rotation = target_rotation @ target_pose[:3, :3]
        predicted_relative = source_camera_rotation.transpose(0, 1) @ target_camera_rotation
        measured = factor.measured_source_to_target_rotation.to(predicted_relative)
        rotation_error = _so3_residual(measured.transpose(0, 1) @ predicted_relative)
        residual = torch.cat([target_center - source_center, rotation_error], dim=0)
        information = residual.new_tensor(
            [factor.center_weight] * 3 + [factor.rotation_weight] * 3
        ).clamp_min(0.0)
        return residual, information

    @staticmethod
    def _robust_cost(residual: torch.Tensor, information: torch.Tensor, delta: float) -> torch.Tensor:
        norm = (information.sqrt() * residual).norm()
        threshold = residual.new_tensor(max(float(delta), 1.0e-8))
        return torch.where(
            norm <= threshold,
            0.5 * norm.square(),
            threshold * (norm - 0.5 * threshold),
        )

    @staticmethod
    def _dcs_scale(
        residual: torch.Tensor,
        information: torch.Tensor,
        phi: float | None,
        chi_square_scale: float = 1.0,
    ) -> torch.Tensor:
        """Dynamic Covariance Scaling multiplier for one factor block."""

        if phi is None or not math.isfinite(float(phi)) or float(phi) <= 0.0:
            return residual.new_tensor(1.0)
        chi_square = (information * residual.square()).sum().detach().clamp_min(0.0)
        chi_square = chi_square * float(chi_square_scale)
        threshold = residual.new_tensor(float(phi))
        return torch.minimum(
            residual.new_tensor(1.0),
            2.0 * threshold / (threshold + chi_square).clamp_min(1.0e-12),
        )

    def _objective_for_factors(
        self,
        factors: Iterable[GraphFactor],
        *,
        node_overrides: dict[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        overrides = node_overrides or {}
        selected_factors = list(factors)
        if not selected_factors:
            device = next(iter(self.nodes.values())).device if self.nodes else torch.device("cpu")
            return torch.zeros((), device=device)
        costs = []
        if self.analytic_sim3_linearization:
            batched = [factor for factor in selected_factors if self._batchable_sim3_edge(factor)]
            if batched:
                costs.append(self._sim3_edge_batch_cost(batched, overrides).sum())
                selected_factors = [
                    factor for factor in selected_factors if not self._batchable_sim3_edge(factor)
                ]
        for factor in selected_factors:
            source = overrides.get(int(factor.source), self.nodes[int(factor.source)])
            target = overrides.get(int(factor.target), self.nodes[int(factor.target)])
            residual, information = self._factor_residual(factor, source, target)
            dcs = self._dcs_scale(
                residual,
                information,
                factor.dcs_phi,
                dense_chi_square_scale(factor),
            )
            costs.append(
                self._robust_cost(
                    residual,
                    information * dcs.square(),
                    factor.robust_delta,
                )
            )
        return torch.stack(costs).sum()

    def objective(
        self,
        *,
        node_overrides: dict[int, torch.Tensor] | None = None,
        factors: Iterable[GraphFactor] | None = None,
    ) -> torch.Tensor:
        selected = self.edges if factors is None else factors
        return self._objective_for_factors(selected, node_overrides=node_overrides)

    @staticmethod
    def _batchable_sim3_edge(factor: GraphFactor) -> bool:
        return isinstance(factor, Sim3GraphEdge) and getattr(factor, "sqrt_information", None) is None

    def _sim3_edge_batch_terms(
        self,
        edges: list[Sim3GraphEdge],
        overrides: dict[int, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Batched residual pieces of plain Sim3GraphEdge factors.

        Same residual as :meth:`_factor_residual`: ``r = W log(Z^-1 Ts^-1 Tt)``
        with ``W = diag(s,s,s,1,1,1,1)`` the translation whitening, information
        ``information_diag``, DCS on the whitened residual and Huber on its norm.
        """

        overrides = overrides or {}
        reference = next(iter(self.nodes.values()))
        source = torch.stack(
            [overrides.get(int(e.source), self.nodes[int(e.source)]) for e in edges]
        ).to(reference)
        target = torch.stack(
            [overrides.get(int(e.target), self.nodes[int(e.target)]) for e in edges]
        ).to(reference)
        measurement_inverse = sim3_inverse(
            torch.stack([e.measurement_target_to_source.to(reference) for e in edges])
        )
        relative_inverse = measurement_inverse @ sim3_inverse(source)
        error = relative_inverse @ target
        log_error = sim3_log(error)
        whitening = reference.new_ones(len(edges), 7)
        whitening[:, :3] = torch.tensor(
            [float(e.translation_residual_scale) for e in edges],
            dtype=reference.dtype,
            device=reference.device,
        )[:, None]
        information = torch.stack(
            [e.information_diag.to(reference).clamp_min(0.0) for e in edges]
        )
        weighted = information.sqrt() * whitening * log_error
        phi = torch.tensor(
            [
                float(e.dcs_phi)
                if e.dcs_phi is not None and math.isfinite(float(e.dcs_phi)) and float(e.dcs_phi) > 0.0
                else float("nan")
                for e in edges
            ],
            dtype=reference.dtype,
            device=reference.device,
        )
        chi_square = weighted.square().sum(-1).clamp_min(0.0)
        dcs = torch.where(
            torch.isnan(phi),
            torch.ones_like(chi_square),
            torch.minimum(
                torch.ones_like(chi_square),
                2.0 * phi / (phi + chi_square).clamp_min(1.0e-12),
            ),
        )
        delta = torch.tensor(
            [max(float(e.robust_delta), 1.0e-8) for e in edges],
            dtype=reference.dtype,
            device=reference.device,
        )
        return {
            "relative_inverse": relative_inverse,
            "log_error": log_error,
            "whitening": whitening,
            "information": information,
            "weighted": weighted,
            "dcs": dcs,
            "delta": delta,
        }

    def _sim3_edge_batch_cost(
        self,
        edges: list[Sim3GraphEdge],
        overrides: dict[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        terms = self._sim3_edge_batch_terms(edges, overrides)
        norm = (terms["weighted"] * terms["dcs"][:, None]).norm(dim=-1)
        delta = terms["delta"]
        return torch.where(norm <= delta, 0.5 * norm.square(), delta * (norm - 0.5 * delta))

    def _sim3_edge_batch_normal(
        self,
        edges: list[Sim3GraphEdge],
        trainable: dict[int, int],
    ) -> list[tuple[list[int], torch.Tensor, torch.Tensor]]:
        """Closed-form normal equations of Sim3GraphEdge factors.

        Left perturbations ``T <- exp(d) T`` give
        ``d log(E) / d d_target = J_l(log E)^-1 Ad(Z^-1 Ts^-1)`` and the
        negative for ``d_source`` (exact; no small-residual approximation).
        """

        terms = self._sim3_edge_batch_terms(edges)
        jl_inverse = _sim3_left_jacobian_inverse(terms["log_error"])
        target_jacobian = jl_inverse @ _sim3_adjoint(terms["relative_inverse"])
        row_scale = terms["information"].sqrt() * terms["whitening"]
        target_jacobian = row_scale[:, :, None] * target_jacobian
        weighted = terms["weighted"]
        dcs = terms["dcs"]
        weighted = weighted * dcs[:, None]
        target_jacobian = target_jacobian * dcs[:, None, None]
        norm = weighted.norm(dim=-1)
        delta = terms["delta"]
        robust = torch.where(norm <= delta, torch.ones_like(norm), delta / norm.clamp_min(1.0e-8))
        scale = robust.sqrt()
        weighted = weighted * scale[:, None]
        target_jacobian = target_jacobian * scale[:, None, None]
        jt_j = target_jacobian.transpose(-1, -2) @ target_jacobian
        jt_r = (target_jacobian.transpose(-1, -2) @ weighted[:, :, None])[..., 0]
        dcs_values = dcs.detach().cpu().tolist()
        out: list[tuple[list[int], torch.Tensor, torch.Tensor]] = []
        for index, edge in enumerate(edges):
            edge.metadata["dcs_scale"] = float(dcs_values[index])
            # d r / d d_source = -J_target (same block, opposite sign).
            endpoints = [
                (node, sign)
                for node, sign in ((int(edge.source), -1.0), (int(edge.target), 1.0))
                if node in trainable
            ]
            count = len(endpoints)
            hessian = weighted.new_zeros(count, count, 7, 7)
            gradient = weighted.new_zeros(count, 7)
            for first, (_, first_sign) in enumerate(endpoints):
                gradient[first] = first_sign * jt_r[index]
                for second, (_, second_sign) in enumerate(endpoints):
                    hessian[first, second] = first_sign * second_sign * jt_j[index]
            out.append(([node for node, _ in endpoints], hessian, gradient))
        return out

    def _linearize_factor(
        self,
        factor: GraphFactor,
        trainable: dict[int, int],
    ) -> tuple[list[int], list[torch.Tensor], torch.Tensor]:
        source_id, target_id = int(factor.source), int(factor.target)
        source = self.nodes[source_id]
        target = self.nodes[target_id]
        endpoint_ids = [node for node in (source_id, target_id) if node in trainable]
        if not endpoint_ids:
            residual, information = self._factor_residual(factor, source, target)
            return [], [], residual.new_zeros(0)

        def residual_from_delta(delta: torch.Tensor) -> torch.Tensor:
            cursor = 0
            updated_source = source
            updated_target = target
            if source_id in trainable:
                updated_source = sim3_exp(delta[cursor : cursor + 7]) @ source
                cursor += 7
            if target_id in trainable:
                updated_target = sim3_exp(delta[cursor : cursor + 7]) @ target
            residual_value, information_value = self._factor_residual(factor, updated_source, updated_target)
            return information_value.sqrt() * residual_value

        zero = source.new_zeros(7 * len(endpoint_ids))
        weighted_residual = residual_from_delta(zero)
        # Each factor has at most fourteen tangent inputs.  Forward-mode is
        # both inexpensive at this block size and remains finite for exact
        # zero-residual Sim(3)/SO(3) factors.  Reverse-mode previously exposed
        # the singular derivative of an identity-angle ``acos`` and caused an
        # entire graph update to terminate with ``non_finite_gradient``.
        jacobian = functorch_guard.jacfwd(residual_from_delta)(zero).to(weighted_residual)
        if isinstance(factor, CoincidentPanoramaFactor) or (
            isinstance(factor, DenseSphericalFactorBlock)
            and not factor.optimize_scale
        ):
            # A same-center panorama observation contains no scale evidence.
            # Under left-multiplicative Sim(3) perturbations the scale column
            # can otherwise spuriously reduce a non-zero center residual by
            # rescaling translation, so remove that parameter direction from
            # this factor explicitly.
            jacobian = jacobian.clone()
            for endpoint in range(len(endpoint_ids)):
                jacobian[:, endpoint * 7 + 6] = 0.0
        dcs = self._dcs_scale(
            weighted_residual,
            torch.ones_like(weighted_residual),
            factor.dcs_phi,
            dense_chi_square_scale(factor),
        )
        factor.metadata["dcs_scale"] = float(dcs.detach().cpu())
        weighted_residual = weighted_residual * dcs
        jacobian = jacobian * dcs
        norm = weighted_residual.norm().detach()
        delta = max(float(factor.robust_delta), 1.0e-8)
        robust = torch.where(norm <= delta, norm.new_tensor(1.0), norm.new_tensor(delta) / norm.clamp_min(1.0e-8))
        scale = robust.sqrt()
        weighted_residual = weighted_residual * scale
        jacobian = jacobian * scale
        blocks = [jacobian[:, idx * 7 : (idx + 1) * 7] for idx in range(len(endpoint_ids))]
        return endpoint_ids, blocks, weighted_residual

    def _dense_factor_normal_equations(
        self,
        factor: DenseSphericalFactorBlock,
        trainable: dict[int, int],
    ) -> tuple[list[int], torch.Tensor, torch.Tensor]:
        """Analytically accumulate one dense factor into 7x7 normal blocks."""

        source_id, target_id = int(factor.source), int(factor.target)
        endpoint_ids = [node for node in (source_id, target_id) if node in trainable]
        source_transform = self.nodes[source_id]
        target_transform = self.nodes[target_id].to(source_transform)
        block_count = len(endpoint_ids)
        hessian = source_transform.new_zeros(block_count, block_count, 7, 7)
        gradient = source_transform.new_zeros(block_count, 7)
        if block_count == 0:
            return endpoint_ids, hessian, gradient

        residual_all, information_all = self._factor_residual(
            factor, source_transform, target_transform
        )
        weighted_all = information_all.sqrt() * residual_all
        dcs = self._dcs_scale(
            weighted_all,
            torch.ones_like(weighted_all),
            factor.dcs_phi,
            dense_chi_square_scale(factor),
        )
        factor.metadata["dcs_scale"] = float(dcs.detach().cpu())
        scaled_norm = (dcs * weighted_all).norm().detach()
        delta = max(float(factor.robust_delta), 1.0e-8)
        robust = torch.where(
            scaled_norm <= delta,
            scaled_norm.new_tensor(1.0),
            scaled_norm.new_tensor(delta) / scaled_norm.clamp_min(1.0e-8),
        )
        common_scale = dcs * robust.sqrt()

        source_pose = factor.source_local_pose.to(source_transform)
        target_pose = factor.target_local_pose.to(source_transform)
        source_bearing = factor.source_bearing.to(source_transform)
        target_bearing = factor.target_bearing.to(source_transform)
        source_depth = factor.source_depth.to(source_transform).reshape(-1)
        target_depth = factor.target_depth.to(source_transform).reshape(-1)
        factor_weight = _dense_factor_weight(factor, source_transform)
        s2_information_scale = max(float(factor.s2_information_scale), 0.0)
        depth_information_scale = max(
            float(factor.depth_information_scale), 0.0
        )
        target_scale, target_rotation, _ = sim3_components(target_transform)
        camera_from_global = (
            target_pose[:3, :3].transpose(0, 1)
            @ target_rotation.transpose(0, 1)
        ) / target_scale.clamp_min(1.0e-8)
        identity = torch.eye(3, device=source_transform.device, dtype=source_transform.dtype)
        s2_delta = math.radians(max(float(factor.s2_huber_delta_deg), 1.0e-6))
        chunk_size = self.dense_linearization_chunk_size

        id_to_local = {node_id: index for index, node_id in enumerate(endpoint_ids)}
        for start in range(0, int(source_depth.numel()), chunk_size):
            stop = min(int(source_depth.numel()), start + chunk_size)
            source_camera = source_bearing[start:stop] * source_depth[start:stop, None]
            source_anchor = (
                source_camera @ source_pose[:3, :3].transpose(0, 1)
                + source_pose[:3, 3]
            )
            global_point = apply_sim3(source_transform, source_anchor)
            target_anchor = apply_sim3(sim3_inverse(target_transform), global_point)
            target_camera = (
                target_anchor - target_pose[:3, 3]
            ) @ target_pose[:3, :3]
            predicted_depth = torch.linalg.norm(target_camera, dim=-1).clamp_min(1.0e-8)
            predicted_bearing = target_camera / predicted_depth[:, None]
            target_chunk = target_bearing[start:stop]
            s2_residual = s2_log_tangent_coordinates(target_chunk, predicted_bearing)
            s2_norm = torch.linalg.norm(s2_residual, dim=-1)
            s2_robust = torch.minimum(
                torch.ones_like(s2_norm),
                s2_norm.new_tensor(s2_delta) / s2_norm.clamp_min(1.0e-8),
            ).detach()
            s2_information = (
                factor_weight[start:stop]
                * s2_robust
                * s2_information_scale
            )

            bearing_projection = (
                identity.unsqueeze(0)
                - predicted_bearing[:, :, None] * predicted_bearing[:, None, :]
            ) / predicted_depth[:, None, None]
            log_jacobian = s2_log_tangent_jacobian(target_chunk, predicted_bearing)
            s2_from_camera = log_jacobian @ bearing_projection

            skew_global = _skew_matrix(global_point)
            translation_jacobian = camera_from_global.expand(stop - start, -1, -1)
            rotation_jacobian = -torch.einsum(
                "ij,njk->nik", camera_from_global, skew_global
            )
            scale_jacobian = torch.einsum(
                "ij,nj->ni", camera_from_global, global_point
            )[..., None]
            source_camera_jacobian = torch.cat(
                [translation_jacobian, rotation_jacobian, scale_jacobian], dim=-1
            )
            if not factor.optimize_scale:
                source_camera_jacobian = source_camera_jacobian.clone()
                source_camera_jacobian[..., 6] = 0.0
            target_camera_jacobian = -source_camera_jacobian
            camera_jacobians = {
                source_id: source_camera_jacobian,
                target_id: target_camera_jacobian,
            }

            if factor.whitened:
                whitened_depth = (
                    torch.log(
                        predicted_depth / target_depth[start:stop].clamp_min(1.0e-8)
                    )
                    if factor.use_depth
                    else None
                )
                (
                    s2_residual,
                    whitened_s2_information,
                    whitened_depth,
                    whitened_depth_information,
                ) = _whitened_dense_rows(
                    factor, s2_residual, whitened_depth, slice(start, stop)
                )
                s2_from_camera = (
                    factor.s2_rotation[start:stop].to(s2_from_camera) @ s2_from_camera
                )
            residual_rows = [s2_residual]
            information_rows = [
                whitened_s2_information
                if factor.whitened
                else s2_information[:, None].expand(-1, 2)
            ]
            node_rows: dict[int, list[torch.Tensor]] = {
                node_id: [s2_from_camera @ camera_jacobians[node_id]]
                for node_id in endpoint_ids
            }
            if factor.use_depth:
                depth_residual = torch.log(
                    predicted_depth / target_depth[start:stop].clamp_min(1.0e-8)
                )
                depth_robust = torch.minimum(
                    torch.ones_like(depth_residual),
                    depth_residual.new_tensor(0.25)
                    / depth_residual.abs().clamp_min(1.0e-8),
                ).detach()
                depth_information = (
                    factor_weight[start:stop]
                    * depth_robust
                    * max(float(factor.depth_factor_weight), 0.0)
                    * depth_information_scale
                )
                if factor.whitened:
                    assert whitened_depth_information is not None
                    depth_information = whitened_depth_information
                depth_from_camera = predicted_bearing[:, None, :] / predicted_depth[:, None, None]
                residual_rows.append(depth_residual[:, None])
                information_rows.append(depth_information[:, None])
                for node_id in endpoint_ids:
                    node_rows[node_id].append(
                        depth_from_camera @ camera_jacobians[node_id]
                    )

            residual = torch.cat(residual_rows, dim=1)
            sqrt_information = torch.cat(information_rows, dim=1).clamp_min(0.0).sqrt()
            weighted_residual = common_scale * sqrt_information * residual
            weighted_jacobians = {
                node_id: common_scale
                * sqrt_information[..., None]
                * torch.cat(node_rows[node_id], dim=1)
                for node_id in endpoint_ids
            }
            for node_id, jacobian in weighted_jacobians.items():
                local_index = id_to_local[node_id]
                gradient[local_index] += torch.einsum(
                    "nri,nr->i", jacobian, weighted_residual
                )
                for other_id, other_jacobian in weighted_jacobians.items():
                    other_index = id_to_local[other_id]
                    hessian[local_index, other_index] += torch.einsum(
                        "nri,nrj->ij", jacobian, other_jacobian
                    )
        return endpoint_ids, hessian, gradient

    def _linearize_normal_factor(
        self,
        factor: GraphFactor,
        trainable: dict[int, int],
    ) -> tuple[list[int], torch.Tensor, torch.Tensor]:
        if isinstance(factor, DenseSphericalFactorBlock) and self.analytic_dense_linearization:
            return self._dense_factor_normal_equations(factor, trainable)
        endpoint_ids, blocks, residual = self._linearize_factor(factor, trainable)
        count = len(endpoint_ids)
        hessian = residual.new_zeros(count, count, 7, 7)
        gradient = residual.new_zeros(count, 7)
        for first, jacobian in enumerate(blocks):
            gradient[first] = jacobian.transpose(0, 1) @ residual
            for second, other in enumerate(blocks):
                hessian[first, second] = jacobian.transpose(0, 1) @ other
        return endpoint_ids, hessian, gradient

    def _dense_normal_solve(
        self,
        linearized: list[tuple[list[int], torch.Tensor, torch.Tensor]],
        trainable_ids: list[int],
        gradient: torch.Tensor,
        damping: float,
    ) -> torch.Tensor | None:
        """Direct solve of the same damped normal equations as :meth:`_pcg_normal`.

        Used only by the analytic path for small graphs; returns ``None`` (PCG
        fallback) when the system is not positive definite.
        """

        count = len(trainable_ids)
        id_to_slot = {node_id: idx for idx, node_id in enumerate(trainable_ids)}
        hessian = gradient.new_zeros(count * 7, count * 7)
        for ids, block, _ in linearized:
            slots = [id_to_slot[node_id] for node_id in ids]
            for first, a in enumerate(slots):
                for second, b in enumerate(slots):
                    hessian[a * 7 : a * 7 + 7, b * 7 : b * 7 + 7] += block[first, second]
        diagonal = hessian.diagonal().clamp_min(self.lm_diagonal_floor)
        self._last_normal_condition_estimate = float(
            ((hessian.diagonal() + damping * diagonal).abs().max()
             / (hessian.diagonal() + damping * diagonal).abs().clamp_min(1.0e-12).min()).detach().cpu()
        )
        hessian = hessian + torch.diag(damping * diagonal)
        factor, info = torch.linalg.cholesky_ex(hessian.double())
        if int(info) != 0:
            return None
        solution = torch.cholesky_solve(-gradient.reshape(-1, 1).double(), factor)
        self._last_pcg_iterations = 0
        self._last_pcg_relative_residual = 0.0
        return solution.reshape(count, 7).to(gradient)

    def _pcg_normal(
        self,
        linearized: list[tuple[list[int], torch.Tensor, torch.Tensor]],
        trainable_ids: list[int],
        gradient: torch.Tensor,
        damping: float | None = None,
    ) -> torch.Tensor:
        if (
            self.analytic_sim3_linearization
            and len(trainable_ids) * 7 <= self.dense_solve_max_unknowns
        ):
            solved = self._dense_normal_solve(
                linearized,
                trainable_ids,
                gradient,
                self.damping if damping is None else float(damping),
            )
            if solved is not None:
                return solved
        count = len(trainable_ids)
        id_to_slot = {node_id: idx for idx, node_id in enumerate(trainable_ids)}
        lm_damping = self.damping if damping is None else float(damping)
        normal_diag = torch.zeros(count, 7, device=gradient.device, dtype=gradient.dtype)
        block_diag = torch.zeros(count, 7, 7, device=gradient.device, dtype=gradient.dtype)
        for ids, hessian, _ in linearized:
            for local, node_id in enumerate(ids):
                slot = id_to_slot[node_id]
                block_diag[slot] += hessian[local, local]
                normal_diag[slot] += hessian[local, local].diagonal()
        damping_diag = normal_diag.clamp_min(self.lm_diagonal_floor)
        block_diag += torch.diag_embed(lm_damping * damping_diag)
        diagonal = block_diag.diagonal(dim1=-2, dim2=-1).abs().clamp_min(1.0e-12)
        self._last_normal_condition_estimate = float(
            (diagonal.max() / diagonal.min()).detach().cpu()
        )

        def matvec(vector: torch.Tensor) -> torch.Tensor:
            value = lm_damping * damping_diag * vector
            for ids, hessian, _ in linearized:
                for first, node_id in enumerate(ids):
                    slot = id_to_slot[node_id]
                    for second, other_id in enumerate(ids):
                        value[slot] += hessian[first, second] @ vector[id_to_slot[other_id]]
            return value

        rhs = -gradient
        solution = torch.zeros_like(rhs)
        residual = rhs - matvec(solution)
        try:
            preconditioned = torch.linalg.solve(block_diag, residual.unsqueeze(-1)).squeeze(-1)
        except RuntimeError:
            preconditioned = residual / block_diag.diagonal(dim1=-2, dim2=-1).clamp_min(1.0e-8)
        direction = preconditioned.clone()
        rz = (residual * preconditioned).sum()
        rhs_norm = rhs.norm().clamp_min(1.0e-12)
        iterations = 0
        for iteration in range(self.pcg_iterations):
            iterations = iteration + 1
            product = matvec(direction)
            alpha = rz / (direction * product).sum().clamp_min(1.0e-12)
            solution = solution + alpha * direction
            residual = residual - alpha * product
            if float(residual.norm() / rhs_norm) <= self.pcg_tolerance:
                break
            try:
                next_preconditioned = torch.linalg.solve(
                    block_diag, residual.unsqueeze(-1)
                ).squeeze(-1)
            except RuntimeError:
                next_preconditioned = residual / block_diag.diagonal(
                    dim1=-2, dim2=-1
                ).clamp_min(1.0e-8)
            next_rz = (residual * next_preconditioned).sum()
            beta = next_rz / rz.clamp_min(1.0e-12)
            direction = next_preconditioned + beta * direction
            preconditioned = next_preconditioned
            rz = next_rz
        self._last_pcg_iterations = iterations
        self._last_pcg_relative_residual = float(
            (residual.norm() / rhs_norm).detach().cpu()
        )
        return solution

    def _pcg(
        self,
        linearized: list[tuple[list[int], list[torch.Tensor], torch.Tensor]],
        trainable_ids: list[int],
        gradient: torch.Tensor,
        damping: float | None = None,
    ) -> torch.Tensor:
        count = len(trainable_ids)
        id_to_slot = {node_id: idx for idx, node_id in enumerate(trainable_ids)}
        lm_damping = self.damping if damping is None else float(damping)
        normal_diag = torch.zeros(count, 7, device=gradient.device, dtype=gradient.dtype)
        block_diag = torch.zeros(count, 7, 7, device=gradient.device, dtype=gradient.dtype)
        for ids, blocks, _ in linearized:
            for node_id, jacobian in zip(ids, blocks):
                slot = id_to_slot[node_id]
                normal = jacobian.T @ jacobian
                block_diag[slot] += normal
                normal_diag[slot] += normal.diagonal()
        damping_diag = normal_diag.clamp_min(self.lm_diagonal_floor)
        block_diag += torch.diag_embed(lm_damping * damping_diag)

        def matvec(vector: torch.Tensor) -> torch.Tensor:
            value = lm_damping * damping_diag * vector
            for ids, blocks, _ in linearized:
                projected = None
                for node_id, jacobian in zip(ids, blocks):
                    term = jacobian @ vector[id_to_slot[node_id]]
                    projected = term if projected is None else projected + term
                if projected is None:
                    continue
                for node_id, jacobian in zip(ids, blocks):
                    value[id_to_slot[node_id]] += jacobian.T @ projected
            return value

        rhs = -gradient
        solution = torch.zeros_like(rhs)
        residual = rhs - matvec(solution)
        try:
            preconditioned = torch.linalg.solve(block_diag, residual.unsqueeze(-1)).squeeze(-1)
        except RuntimeError:
            preconditioned = residual / block_diag.diagonal(dim1=-2, dim2=-1).clamp_min(1.0e-8)
        direction = preconditioned.clone()
        rz = (residual * preconditioned).sum()
        rhs_norm = rhs.norm().clamp_min(1.0e-12)
        iterations = 0
        for iteration in range(self.pcg_iterations):
            iterations = iteration + 1
            product = matvec(direction)
            alpha = rz / (direction * product).sum().clamp_min(1.0e-12)
            solution = solution + alpha * direction
            residual = residual - alpha * product
            if float(residual.norm() / rhs_norm) <= self.pcg_tolerance:
                break
            try:
                next_preconditioned = torch.linalg.solve(block_diag, residual.unsqueeze(-1)).squeeze(-1)
            except RuntimeError:
                next_preconditioned = residual / block_diag.diagonal(dim1=-2, dim2=-1).clamp_min(1.0e-8)
            next_rz = (residual * next_preconditioned).sum()
            beta = next_rz / rz.clamp_min(1.0e-12)
            direction = next_preconditioned + beta * direction
            preconditioned = next_preconditioned
            rz = next_rz
        self._last_pcg_iterations = iterations
        self._last_pcg_relative_residual = float((residual.norm() / rhs_norm).detach().cpu())
        return solution

    def optimize(
        self,
        active_node_ids: Iterable[int] | None = None,
        *,
        fixed_node_ids: Iterable[int] | None = None,
    ) -> Sim3GraphOptimizeResult:
        if not self.optimization_enabled:
            with torch.no_grad():
                value = float(self.objective().detach().cpu())
            return Sim3GraphOptimizeResult(
                accepted=False,
                iterations=0,
                initial_objective=value,
                final_objective=value,
                max_update_norm=0.0,
                optimized_node_ids=(),
                reason="optimization_disabled",
                final_damping=float(self.damping),
            )
        # Explicitly leave any caller inference context. Factor constants are
        # ordinary cloned tensors, while jacfwd owns the local differentiable
        # tangent variables used for each block linearization.
        started = time.perf_counter()
        try:
            with torch.inference_mode(False), torch.enable_grad():
                return self._optimize_impl(
                    active_node_ids,
                    fixed_node_ids=fixed_node_ids,
                )
        finally:
            self.optimize_seconds_total = float(
                getattr(self, "optimize_seconds_total", 0.0)
            ) + float(time.perf_counter() - started)

    def _optimize_impl(
        self,
        active_node_ids: Iterable[int] | None,
        *,
        fixed_node_ids: Iterable[int] | None,
    ) -> Sim3GraphOptimizeResult:
        if len(self.nodes) <= 1 or not self.edges:
            value = float(self.objective().detach().cpu())
            return Sim3GraphOptimizeResult(
                False, 0, value, value, 0.0, (), "insufficient_graph",
                final_damping=float(self.damping),
            )
        selected = set(self.nodes) if active_node_ids is None else {int(node) for node in active_node_ids}
        selected &= set(self.nodes)
        fixed = {int(node) for node in (fixed_node_ids or ())}
        if self.fixed_node_id is not None:
            fixed.add(int(self.fixed_node_id))
        trainable_ids = sorted(node for node in selected if node not in fixed)
        if not trainable_ids:
            value = float(self.objective().detach().cpu())
            return Sim3GraphOptimizeResult(
                False, 0, value, value, 0.0, (), "no_trainable_nodes",
                final_damping=float(self.damping),
            )

        active_edges = (
            [
                edge
                for edge in self.edges
                if int(edge.source) in trainable_ids
                or int(edge.target) in trainable_ids
            ]
            if self.restrict_objective_to_active_factors
            else list(self.edges)
        )
        if not active_edges:
            value = float(self.objective().detach().cpu())
            return Sim3GraphOptimizeResult(
                False,
                0,
                value,
                value,
                0.0,
                tuple(trainable_ids),
                "no_active_factors",
                final_damping=float(self.damping),
            )

        snapshot = {node_id: self.nodes[node_id].clone() for node_id in trainable_ids}
        initial = float(self._objective_for_factors(active_edges).detach().cpu())
        last = initial
        accepted_any = False
        max_update = 0.0
        actual_iterations = 0
        termination_reason = "max_iterations"
        trainable = {node_id: idx for idx, node_id in enumerate(trainable_ids)}
        damping = min(max(float(self.damping), self.lm_damping_min), self.lm_damping_max)
        gain_ratio = 0.0
        rejected_trials = 0
        max_factor_gradient_norm = 0.0

        def failure(reason: str) -> Sim3GraphOptimizeResult:
            self.nodes.update({node_id: value.clone() for node_id, value in snapshot.items()})
            return Sim3GraphOptimizeResult(
                False,
                0,
                initial,
                initial,
                0.0,
                tuple(trainable_ids),
                reason,
                pcg_iterations=int(self._last_pcg_iterations),
                pcg_relative_residual=float(self._last_pcg_relative_residual),
                final_damping=float(damping),
                gain_ratio=0.0,
                rejected_trials=int(rejected_trials),
                normal_condition_estimate=float(self._last_normal_condition_estimate),
                max_factor_gradient_norm=float(max_factor_gradient_norm),
            )

        if not math.isfinite(initial):
            return failure("non_finite_initial_objective")

        batched_edges = (
            [edge for edge in active_edges if self._batchable_sim3_edge(edge)]
            if self.analytic_sim3_linearization
            else []
        )
        batched_ids = {id(edge) for edge in batched_edges}
        for iteration in range(self.max_iterations):
            linearized = []
            batched = (
                dict(zip((id(edge) for edge in batched_edges),
                         self._sim3_edge_batch_normal(batched_edges, trainable)))
                if batched_edges
                else {}
            )
            for edge in active_edges:
                if id(edge) in batched_ids:
                    ids, hessian, factor_gradient = batched[id(edge)]
                else:
                    ids, hessian, factor_gradient = self._linearize_normal_factor(
                        edge, trainable
                    )
                if self.lock_scale_updates and ids:
                    hessian = hessian.clone()
                    factor_gradient = factor_gradient.clone()
                    hessian[..., 6, :] = 0.0
                    hessian[..., :, 6] = 0.0
                    factor_gradient[..., 6] = 0.0
                finite = bool(torch.isfinite(hessian).all()) and bool(
                    torch.isfinite(factor_gradient).all()
                )
                if not finite:
                    return failure(
                        f"non_finite_linearization:{edge.edge_type}:{int(edge.source)}->{int(edge.target)}"
                    )
                linearized.append((ids, hessian, factor_gradient))
                if int(factor_gradient.numel()) > 0:
                    max_factor_gradient_norm = max(
                        max_factor_gradient_norm,
                        float(factor_gradient.norm(dim=-1).max().detach().cpu()),
                    )
            gradient = next(iter(self.nodes.values())).new_zeros(len(trainable_ids), 7)
            for ids, _, factor_gradient in linearized:
                for local, node_id in enumerate(ids):
                    gradient[trainable[node_id]] += factor_gradient[local]
            if not bool(torch.isfinite(gradient).all()):
                return failure("non_finite_gradient")
            if float(gradient.norm()) < 1.0e-9:
                termination_reason = "converged_gradient"
                break

            accepted = False
            for _ in range(self.lm_max_trials):
                update = self._pcg_normal(
                    linearized,
                    trainable_ids,
                    gradient,
                    damping=damping,
                )
                if not bool(torch.isfinite(update).all()):
                    return failure("non_finite_step")
                update_norm = float(update.norm())
                if update_norm < 1.0e-9:
                    termination_reason = "converged_step"
                    accepted = False
                    break
                proposal = {
                    node_id: sim3_exp(update[idx]) @ self.nodes[node_id]
                    for idx, node_id in enumerate(trainable_ids)
                }
                objective = float(
                    self._objective_for_factors(
                        active_edges,
                        node_overrides=proposal,
                    )
                    .detach()
                    .cpu()
                )
                actual_reduction = last - objective
                predicted_reduction = max(
                    float((-0.5 * (gradient * update).sum()).detach().cpu()),
                    1.0e-12,
                )
                trial_gain = actual_reduction / predicted_reduction
                if (
                    math.isfinite(objective)
                    and actual_reduction > 1.0e-10
                    and trial_gain >= self.lm_acceptance_eta
                ):
                    self.nodes.update(
                        {
                            node_id: canonicalize_sim3(value.detach())
                            for node_id, value in proposal.items()
                        }
                    )
                    last = objective
                    gain_ratio = float(trial_gain)
                    max_update = max(
                        max_update,
                        float(update.norm(dim=-1).max().detach().cpu()),
                    )
                    damping = max(
                        self.lm_damping_min,
                        damping * max(1.0 / 3.0, 1.0 - (2.0 * trial_gain - 1.0) ** 3),
                    )
                    accepted = True
                    accepted_any = True
                    actual_iterations = iteration + 1
                    break
                rejected_trials += 1
                damping = min(self.lm_damping_max, damping * 10.0)
            if termination_reason == "converged_step":
                break
            if not accepted:
                termination_reason = "lm_no_acceptable_step"
                break

        self.damping = float(damping)
        return Sim3GraphOptimizeResult(
            accepted_any,
            actual_iterations,
            initial,
            last,
            max_update,
            tuple(trainable_ids),
            "accepted" if accepted_any else termination_reason,
            pcg_iterations=int(self._last_pcg_iterations),
            pcg_relative_residual=float(self._last_pcg_relative_residual),
            final_damping=float(damping),
            gain_ratio=float(gain_ratio),
            rejected_trials=int(rejected_trials),
            normal_condition_estimate=float(self._last_normal_condition_estimate),
            max_factor_gradient_norm=float(max_factor_gradient_norm),
        )

    def corrected_camera_poses(self, local_poses_by_node: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
        from geometry.sim3 import apply_sim3_to_pose

        output: dict[int, torch.Tensor] = {}
        for node_id, poses in local_poses_by_node.items():
            transform = self.nodes[int(node_id)].to(device=poses.device, dtype=poses.dtype)
            expanded = transform.view(1, 4, 4).expand(int(poses.shape[0]), -1, -1)
            output[int(node_id)] = apply_sim3_to_pose(expanded, poses)
        return output
