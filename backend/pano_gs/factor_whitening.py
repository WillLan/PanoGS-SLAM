"""Unified whitening of global factor-graph factors (``global_graph.whitening``).

Every factor is expressed in the same unit, standard deviations of its own
noise model, so that factor types can be summed (MAP), robust widths and
chi-square gates are dataset independent, and the information of a factor is
a real inverse covariance that downstream consumers (loop innovation gate,
compressed frozen-submap summaries) can propagate.

Noise model of an edge: ``Sigma = Sigma_stat + Sigma_sys``.

* Dense S^2/depth blocks: per-point ``Sigma_stat`` from the localization grid
  of each correspondence (:mod:`geometry.bearing_noise`, detection-domain by
  default) plus the source-side noise transferred to the target
  (``(d_source / d_target)^2`` times the source variance; conservative because
  only one side of a query/match pair is noisy), and a per-side log-depth
  variance.  Points of a block share systematic error, modelled by the
  equicorrelation design effect ``1 / (1 + (n_eff - 1) rho)``; this replaces
  the fixed ``normalize_information_by_count`` budget, which also inflated
  weak blocks.
* Sim(3) measurements from point-set alignment (map anchor, loop): the WLS
  covariance ``sigma^2 (J^T W J)^-1`` of the Umeyama fit, multiplied by the
  same design effect, plus a diagonal systematic floor
  ``diag((alpha_t d)^2 I, alpha_R^2 I, alpha_s^2)`` (baseline-proportional
  translation noise; AMB3R's baseline whitening is the alpha-only special case).
* Frozen-submap summaries: the exact Gauss-Newton information of the dense
  block on the relative pose at the compression state (linear-Gaussian
  marginalization), instead of hand-set diagonal weights.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Any, Mapping

import torch

from geometry import functorch_guard
from geometry.bearing_noise import (
    BEARING_NOISE_DEFAULTS,
    BearingNoiseModel,
    bearing_noise_model_from_config,
    design_effect_scale,
    effective_count,
    isotropic_variance,
    tangent_covariance,
    observation_sigmas,
)
from geometry.sim3 import apply_sim3, sim3_components, sim3_exp, sim3_inverse, sim3_log

from .sim3_graph import (
    DenseSphericalFactorBlock,
    GlobalSim3FactorGraph,
    Sim3GraphEdge,
    _skew_matrix,
    s2_log_tangent_basis,
)


WHITENING_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "bearing_noise": {**BEARING_NOISE_DEFAULTS, "mode": "detection_domain"},
    "transfer_source_noise": True,
    # Per-side log-depth std of the feed-forward depth (both sides add).
    "depth_sigma": 0.05,
    # Equicorrelation of point errors inside one dense block (1/64 keeps the
    # asymptotic per-block budget of the legacy 64-count normalization).
    "intra_block_correlation": 0.015625,
    "robust_k": 3.0,
    # relative: factor_weight / mean(factor_weight) redistributes information
    # inside a block (IRLS/descriptor weights) without changing its total;
    # none: only factor_weight > 0 is used as a validity mask.
    "confidence_weighting": "relative",
    # Restrict whitening to these dense edge types (None: every dense block).
    "edge_types": None,
    "sim3_systematic": {
        "translation_depth_ratio": 0.01,
        "rotation_deg": 0.2,
        "log_scale": 0.01,
    },
    "alignment_correlation": 0.015625,
    # Frozen-submap compression uses the dense block's relative information.
    "compress_with_information": True,
    # Section 17 soft scale fusion of the global-map render scale and the
    # point-map/chain scale (both kept, each with its own variance).
    "map_scale_fusion": {
        "enabled": False,
        "map_systematic_log_scale": 0.05,
        "pointmap_systematic_log_scale": 0.01,
    },
    # Loop Sim(3) pose summary: gate_only uses it only for the innovation
    # gate (the dense inlier block already carries the same evidence);
    # insert adds it to the graph as well (double counts the loop matches).
    "loop_pose_factor": "gate_only",
    # Per-window whitened residual statistics (variance components per edge
    # type) in the backend diagnostics, and an end-of-run dump of the
    # odometry links' implied relative poses and covariances for the GT NEES
    # calibration (tools/calibrate_graph_whitening.py).
    "statistics": True,
    "dump_link_covariances": False,
}

CONFIDENCE_WEIGHTING_MODES = ("relative", "none")
LOOP_POSE_FACTOR_MODES = ("gate_only", "insert")


def _merge(base: Mapping[str, Any], update: Mapping[str, Any], path: str) -> dict[str, Any]:
    output = copy.deepcopy(dict(base))
    for key, value in dict(update or {}).items():
        if key not in output:
            raise ValueError(f"Unknown {path} config key: {key!r}")
        if isinstance(output[key], dict) and key != "bearing_noise":
            output[key] = _merge(output[key], dict(value or {}), f"{path}.{key}")
        elif key == "bearing_noise":
            merged = dict(output[key])
            merged.update(dict(value or {}))
            output[key] = merged
        else:
            output[key] = copy.deepcopy(value)
    return output


@dataclass(frozen=True)
class WhiteningConfig:
    enabled: bool
    bearing_noise: BearingNoiseModel
    transfer_source_noise: bool
    depth_sigma: float
    intra_block_correlation: float
    robust_k: float
    confidence_weighting: str
    edge_types: tuple[str, ...] | None
    translation_depth_ratio: float
    rotation_sigma: float
    log_scale_sigma: float
    alignment_correlation: float
    compress_with_information: bool
    map_scale_fusion: bool
    map_systematic_log_scale: float
    pointmap_systematic_log_scale: float
    loop_pose_factor: str
    statistics: bool = True
    dump_link_covariances: bool = False

    @staticmethod
    def from_config(config: Mapping[str, Any] | None) -> "WhiteningConfig":
        merged = _merge(WHITENING_DEFAULTS, dict(config or {}), "global_graph.whitening")
        systematic = merged["sim3_systematic"]
        fusion = merged["map_scale_fusion"]
        output = WhiteningConfig(
            enabled=bool(merged["enabled"]),
            bearing_noise=bearing_noise_model_from_config(merged["bearing_noise"]),
            transfer_source_noise=bool(merged["transfer_source_noise"]),
            depth_sigma=float(merged["depth_sigma"]),
            intra_block_correlation=float(merged["intra_block_correlation"]),
            robust_k=float(merged["robust_k"]),
            confidence_weighting=str(merged["confidence_weighting"]).strip().lower(),
            edge_types=(
                None
                if merged["edge_types"] is None
                else tuple(str(value) for value in merged["edge_types"])
            ),
            translation_depth_ratio=float(systematic["translation_depth_ratio"]),
            rotation_sigma=math.radians(float(systematic["rotation_deg"])),
            log_scale_sigma=float(systematic["log_scale"]),
            alignment_correlation=float(merged["alignment_correlation"]),
            compress_with_information=bool(merged["compress_with_information"]),
            map_scale_fusion=bool(fusion["enabled"]),
            map_systematic_log_scale=float(fusion["map_systematic_log_scale"]),
            pointmap_systematic_log_scale=float(fusion["pointmap_systematic_log_scale"]),
            loop_pose_factor=str(merged["loop_pose_factor"]).strip().lower(),
            statistics=bool(merged["statistics"]),
            dump_link_covariances=bool(merged["dump_link_covariances"]),
        )
        output.validate()
        return output

    def validate(self) -> None:
        if not self.depth_sigma > 0.0:
            raise ValueError("global_graph.whitening.depth_sigma must be positive")
        for name in ("intra_block_correlation", "alignment_correlation"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"global_graph.whitening.{name} must be in [0, 1]")
        if not self.robust_k > 0.0:
            raise ValueError("global_graph.whitening.robust_k must be positive")
        if self.confidence_weighting not in CONFIDENCE_WEIGHTING_MODES:
            raise ValueError(
                f"global_graph.whitening.confidence_weighting must be one of {CONFIDENCE_WEIGHTING_MODES}"
            )
        for name in (
            "translation_depth_ratio",
            "rotation_sigma",
            "log_scale_sigma",
            "map_systematic_log_scale",
            "pointmap_systematic_log_scale",
        ):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"global_graph.whitening {name} must be finite and non-negative")
        if self.loop_pose_factor not in LOOP_POSE_FACTOR_MODES:
            raise ValueError(f"global_graph.whitening.loop_pose_factor must be one of {LOOP_POSE_FACTOR_MODES}")


# ---------------------------------------------------------------------------
# Sim(3) alignment covariance
# ---------------------------------------------------------------------------


def sim3_fit_covariance(
    source_points: torch.Tensor,
    target_points: torch.Tensor,
    transform: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    perturbation: str = "left",
    correlation: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """WLS covariance of ``target ~ T source`` in ``[t, omega, log s]`` tangent coords.

    ``perturbation='left'``: ``Exp(delta) T`` (target-frame parameters, the
    graph-node convention); ``'right'``: ``T Exp(delta)`` (source-frame
    parameters, the convention of a relative measurement inside
    ``Log(M^-1 T_s^-1 T_t)``).  ``sigma^2`` is the weighted residual variance
    per axis with ``3 n_eff - 7`` degrees of freedom; the result is multiplied
    by the equicorrelation design effect ``1 + (n_eff - 1) rho``.
    """

    source = source_points.reshape(-1, 3).double()
    target = target_points.reshape(-1, 3).double().to(source)
    transform_d = transform.double().to(source)
    count = int(source.shape[0])
    if count < 3:
        raise ValueError("sim3_fit_covariance requires at least three points")
    w = (
        torch.ones(count, dtype=source.dtype, device=source.device)
        if weights is None
        else weights.reshape(-1).double().to(source).clamp_min(0.0)
    )
    if float(w.sum()) <= 0.0:
        raise ValueError("sim3_fit_covariance requires positive weights")
    predicted = apply_sim3(transform_d, source)
    residual = predicted - target
    n_eff = float(effective_count(w))
    redundancy = max(3.0 * n_eff - 7.0, 1.0)
    sigma2 = float((w * residual.square().sum(dim=-1)).sum() / w.sum()) * (3.0 * n_eff) / redundancy / 3.0
    sigma2 = max(sigma2, 1.0e-24)
    eye = torch.eye(3, dtype=source.dtype, device=source.device).expand(count, 3, 3)
    if perturbation == "left":
        jacobian = torch.cat([eye, -_skew_matrix(predicted), predicted[:, :, None]], dim=-1)
    elif perturbation == "right":
        scale, rotation, _ = sim3_components(transform_d)
        linear = scale * rotation
        local = torch.cat([eye, -_skew_matrix(source), source[:, :, None]], dim=-1)
        jacobian = torch.einsum("ij,njk->nik", linear, local)
    else:
        raise ValueError("perturbation must be 'left' or 'right'")
    # Normalize weights to n_eff total so (J^T W J) scales with the evidence.
    w_norm = w * (n_eff / float(w.sum()))
    hessian = torch.einsum("n,nri,nrj->ij", w_norm, jacobian, jacobian) / sigma2
    hessian = 0.5 * (hessian + hessian.T)
    covariance = torch.linalg.pinv(hessian, hermitian=True)
    deff = 1.0 + (max(n_eff, 1.0) - 1.0) * float(correlation)
    covariance = covariance * deff
    stats = {
        "fit_points": float(count),
        "fit_effective_points": n_eff,
        "fit_residual_sigma": math.sqrt(sigma2),
        "fit_design_effect": deff,
    }
    return covariance.to(transform.dtype), stats


def systematic_sim3_covariance(
    config: WhiteningConfig,
    depth_reference: float,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    depth = float(depth_reference) if math.isfinite(float(depth_reference)) and float(depth_reference) > 0.0 else 1.0
    values = [(config.translation_depth_ratio * depth) ** 2] * 3
    values += [config.rotation_sigma**2] * 3
    values += [config.log_scale_sigma**2]
    return torch.diag(torch.tensor(values, dtype=dtype, device=device))


def psd_sqrt_information(information: torch.Tensor, *, floor: float = 0.0) -> torch.Tensor:
    """``L`` with ``L^T L = information`` for a PSD matrix (eigen square root)."""

    symmetric = 0.5 * (information + information.transpose(-1, -2))
    values, vectors = torch.linalg.eigh(symmetric.double())
    values = values.clamp_min(float(floor))
    return (torch.sqrt(values)[..., :, None] * vectors.transpose(-1, -2)).to(information.dtype)


def covariance_sqrt_information(covariance: torch.Tensor) -> torch.Tensor:
    """``L`` with ``L^T L = covariance^-1`` for an SPD covariance."""

    symmetric = 0.5 * (covariance + covariance.transpose(-1, -2)).double()
    values, vectors = torch.linalg.eigh(symmetric)
    values = values.clamp_min(1.0e-30)
    return ((1.0 / torch.sqrt(values))[..., :, None] * vectors.transpose(-1, -2)).to(covariance.dtype)


def sim3_adjoint(transform: torch.Tensor) -> torch.Tensor:
    """``Ad(T)`` with ``T Exp(delta) T^-1 = Exp(Ad(T) delta)`` in this repo's Sim(3) coords."""

    value = transform.double()

    def conjugated(delta: torch.Tensor) -> torch.Tensor:
        return sim3_log(value @ sim3_exp(delta) @ sim3_inverse(value))

    zero = torch.zeros(7, dtype=value.dtype, device=value.device)
    return functorch_guard.jacfwd(conjugated)(zero).to(transform.dtype)


def edge_residual_jacobian_wrt_target(
    measurement_target_to_source: torch.Tensor,
    source_transform: torch.Tensor,
    target_transform: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``nu = Log(M^-1 T_s^-1 T_t)`` and ``d nu / d delta_t`` (left node perturbation)."""

    measurement = measurement_target_to_source.double()
    source = source_transform.double().to(measurement)
    target = target_transform.double().to(measurement)

    def residual(delta: torch.Tensor) -> torch.Tensor:
        updated = sim3_exp(delta) @ target
        return sim3_log(sim3_inverse(measurement) @ sim3_inverse(source) @ updated)

    zero = torch.zeros(7, dtype=measurement.dtype, device=measurement.device)
    value = residual(zero)
    jacobian = functorch_guard.jacfwd(residual)(zero)
    return value, jacobian


def link_information(
    graph: GlobalSim3FactorGraph,
    factor: Any,
    node: int,
) -> torch.Tensor:
    """Gauss-Newton information of one binary factor on ``delta_node`` (other end fixed)."""

    trainable = {int(node): 0}
    if isinstance(factor, DenseSphericalFactorBlock) and graph.analytic_dense_linearization:
        endpoint_ids, hessian, _ = graph._dense_factor_normal_equations(factor, trainable)
    else:
        endpoint_ids, hessian, _ = graph._linearize_normal_factor(factor, trainable)
    if not endpoint_ids:
        return graph.nodes[int(node)].new_zeros(7, 7)
    return hessian[0, 0].detach()


def compressed_summary_sqrt_information(
    graph: GlobalSim3FactorGraph,
    factor: DenseSphericalFactorBlock,
) -> torch.Tensor:
    """Square-root information of a relative Sim(3) summary of a dense block.

    The summary residual is ``Log(M^-1 T_s^-1 T_t)`` with ``M`` the current
    relative pose; its Jacobian w.r.t. the target node is ``A``, so the block's
    information ``H_tt`` maps to ``A^-T H_tt A^-1`` in residual coordinates.
    """

    source_transform = graph.transform(int(factor.source))
    target_transform = graph.transform(int(factor.target)).to(source_transform)
    information = link_information(graph, factor, int(factor.target)).double()
    measurement = sim3_inverse(source_transform) @ target_transform
    _, jacobian = edge_residual_jacobian_wrt_target(measurement, source_transform, target_transform)
    inverse = torch.linalg.inv(jacobian)
    residual_information = inverse.T @ information @ inverse
    return psd_sqrt_information(residual_information).to(source_transform.dtype)


# ---------------------------------------------------------------------------
# Dense block whitening hook
# ---------------------------------------------------------------------------


class FactorWhitener:
    """Deep-copyable ``GlobalSim3FactorGraph.factor_hook`` for dense blocks."""

    def __init__(self, config: WhiteningConfig, *, default_grid_hw: tuple[int, int] | None = None) -> None:
        self.config = config
        self.default_grid_hw = None if default_grid_hw is None else (int(default_grid_hw[0]), int(default_grid_hw[1]))
        self.whitened_blocks = 0

    def set_default_grid(self, grid_hw: tuple[int, int] | list[int]) -> None:
        grid = (int(grid_hw[0]), int(grid_hw[1]))
        if grid[0] <= 0 or grid[1] <= 0:
            raise ValueError(f"localization grid must be positive, got {grid}")
        self.default_grid_hw = grid

    def __call__(self, edge: Any, graph: GlobalSim3FactorGraph | None = None) -> Any:
        if isinstance(edge, DenseSphericalFactorBlock) and not edge.whitened:
            if self.config.edge_types is None or edge.edge_type in self.config.edge_types:
                self.whiten_dense(edge)
        return edge

    def _grid(self, factor: DenseSphericalFactorBlock, key: str) -> tuple[int, int] | torch.Tensor:
        """Localization grid ``(H, W)``, or a per-point ``[N, 2]`` tensor."""

        field_value = getattr(factor, key.replace("_localization", ""), None)
        if field_value is not None:
            grid = field_value
        else:
            grid = factor.metadata.get(key, factor.metadata.get("localization_grid_hw"))
        if grid is None:
            grid = self.default_grid_hw
        if grid is None:
            raise ValueError(
                "Unified whitening needs the localization grid (H, W) of dense correspondences; "
                f"edge_type={factor.edge_type!r} carries none and no default grid was set"
            )
        if isinstance(grid, torch.Tensor) and grid.ndim == 2:
            if int(grid.shape[0]) != int(factor.source_depth.numel()) or int(grid.shape[1]) != 2:
                raise ValueError("per-point localization grid must have shape Nx2")
            return grid.detach().double()
        return int(grid[0]), int(grid[1])

    def whiten_dense(self, factor: DenseSphericalFactorBlock) -> DenseSphericalFactorBlock:
        cfg = self.config
        model = cfg.bearing_noise
        target_bearing = factor.target_bearing.detach().double()
        source_bearing = factor.source_bearing.detach().double().to(target_bearing)
        source_depth = factor.source_depth.detach().double().reshape(-1).to(target_bearing)
        target_depth = factor.target_depth.detach().double().reshape(-1).to(target_bearing)
        target_grid = self._grid(factor, "target_localization_grid_hw")
        source_grid = self._grid(factor, "source_localization_grid_hw")
        basis = s2_log_tangent_basis(target_bearing)
        count = int(target_bearing.shape[0])

        def noisy_mask(value: torch.Tensor | None) -> torch.Tensor:
            if value is None:
                return torch.ones(count, dtype=torch.bool, device=target_bearing.device)
            mask = value.detach().reshape(-1).to(device=target_bearing.device).bool()
            if int(mask.numel()) != count:
                raise ValueError("per-point noisy flags must have one entry per correspondence")
            return mask

        target_noisy = noisy_mask(factor.target_noisy)
        source_noisy = noisy_mask(factor.source_noisy)
        if not cfg.transfer_source_noise:
            # Without source transfer every point keeps its target noise.
            target_noisy = torch.ones_like(target_noisy)
        neither = ~(target_noisy | source_noisy)
        target_noisy = target_noisy | neither
        sigma_east, sigma_north = observation_sigmas(model, target_bearing, target_grid)
        sigma_east = torch.where(target_noisy, sigma_east, torch.zeros_like(sigma_east))
        sigma_north = torch.where(target_noisy, sigma_north, torch.zeros_like(sigma_north))
        extra = None
        if cfg.transfer_source_noise:
            ratio = (source_depth / target_depth.clamp_min(1.0e-8)).clamp(1.0e-3, 1.0e3)
            extra = isotropic_variance(model, source_bearing, source_grid) * ratio.square()
            extra = torch.where(source_noisy, extra, torch.zeros_like(extra))
        covariance = tangent_covariance(
            target_bearing,
            basis,
            sigma_east,
            sigma_north,
            extra_isotropic_variance=extra,
        )
        eigenvalues, eigenvectors = torch.linalg.eigh(0.5 * (covariance + covariance.transpose(-1, -2)))
        eigenvalues = eigenvalues.clamp_min(1.0e-24)
        weight = factor.factor_weight.detach().double().reshape(-1).to(target_bearing)
        valid = torch.isfinite(weight) & (weight > 0.0)
        if cfg.confidence_weighting == "relative" and bool(valid.any()):
            relative = torch.where(valid, weight / weight[valid].mean().clamp_min(1.0e-12), torch.zeros_like(weight))
        else:
            relative = valid.to(weight)
        n_eff = float(effective_count(relative)) if bool(valid.any()) else 0.0
        deff = float(design_effect_scale(max(n_eff, 1.0), cfg.intra_block_correlation))
        point_scale = relative * deff
        s2_information = (1.0 / eigenvalues) * point_scale[:, None]
        depth_variance = 2.0 * cfg.depth_sigma**2
        depth_information = point_scale / depth_variance
        rows_per_point = 2.0 + (1.0 if factor.use_depth else 0.0)
        expectation = float((point_scale * rows_per_point).sum())
        dtype = factor.target_bearing.dtype
        factor.s2_rotation = eigenvectors.transpose(-1, -2).to(dtype)
        factor.s2_information_diag = s2_information.to(dtype)
        factor.depth_information = depth_information.to(dtype)
        factor.whitened_robust_k = float(cfg.robust_k)
        factor.chi_square_expectation = max(expectation, 1.0e-12)
        def grid_summary(grid: tuple[int, int] | torch.Tensor) -> list[float]:
            if isinstance(grid, torch.Tensor):
                return [float(value) for value in grid.median(dim=0).values]
            return [float(grid[0]), float(grid[1])]

        factor.metadata["unified_whitening"] = {
            "target_grid_hw": grid_summary(target_grid),
            "source_grid_hw": grid_summary(source_grid),
            "effective_points": n_eff,
            "design_effect": deff,
            "median_sigma_deg": float(torch.rad2deg(eigenvalues.sqrt().mean(dim=-1)).median()),
            "depth_sigma_log": math.sqrt(depth_variance),
            "chi_square_expectation": factor.chi_square_expectation,
        }
        self.whitened_blocks += 1
        return factor

    def sim3_measurement_sqrt_information(
        self,
        source_points: torch.Tensor,
        target_points: torch.Tensor,
        measurement_target_to_source: torch.Tensor,
        weights: torch.Tensor | None,
        *,
        depth_reference: float,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Covariance and sqrt information of a relative ``M`` with ``x_src ~ M x_tgt``.

        Returned in the residual coordinates of ``Log(M^-1 T_s^-1 T_t)``
        (right perturbation of ``M``, first order at the fit).
        """

        covariance, stats = sim3_fit_covariance(
            target_points,
            source_points,
            measurement_target_to_source,
            weights,
            perturbation="right",
            correlation=self.config.alignment_correlation,
        )
        covariance = covariance + systematic_sim3_covariance(
            self.config,
            depth_reference,
            dtype=covariance.dtype,
            device=covariance.device,
        )
        return covariance, covariance_sqrt_information(covariance), stats

    def fit_log_scale_variance(
        self,
        source_points: torch.Tensor,
        target_points: torch.Tensor,
        transform: torch.Tensor,
        weights: torch.Tensor | None,
        *,
        systematic_log_scale: float,
    ) -> tuple[float, dict[str, float]]:
        """Marginal log-scale variance of an alignment ``target ~ T source``."""

        covariance, stats = sim3_fit_covariance(
            source_points,
            target_points,
            transform,
            weights,
            perturbation="left",
            correlation=self.config.alignment_correlation,
        )
        variance = float(covariance[6, 6]) + float(systematic_log_scale) ** 2
        stats = dict(stats)
        stats["log_scale_variance"] = variance
        return variance, stats


def fuse_log_scales(estimates: list[tuple[float, float]]) -> tuple[float, float]:
    """Inverse-variance fusion of ``(log_scale, variance)`` estimates."""

    information = 0.0
    weighted = 0.0
    for value, variance in estimates:
        if not (math.isfinite(value) and math.isfinite(variance) and variance > 0.0):
            continue
        information += 1.0 / variance
        weighted += value / variance
    if information <= 0.0:
        raise ValueError("no finite log-scale estimate to fuse")
    return weighted / information, 1.0 / information


def whitened_point_statistics(
    graph: GlobalSim3FactorGraph,
    factors: list[Any],
) -> dict[str, dict[str, float]]:
    """Robust per-edge-type variance components of whitened point residuals.

    For each whitened dense block the per-point marginal residuals are
    whitened without the design effect (``z^2 = r^T Sigma^-1 r``; expected 2
    for S^2 and 1 for depth).  Reported: robust variance factors
    ``median(z^2) / median(chi2_dof)``; ``> 1`` means the configured noise is
    too small (raise ``pixel_sigma`` / ``depth_sigma``).
    """

    groups: dict[str, dict[str, list[torch.Tensor]]] = {}
    for factor in factors:
        if not isinstance(factor, DenseSphericalFactorBlock) or not factor.whitened:
            continue
        source = graph.transform(int(factor.source))
        target = graph.transform(int(factor.target)).to(source)
        with torch.no_grad():
            residual, _ = graph._factor_residual(factor, source, target)
        count = int(factor.source_depth.numel())
        deff = float(factor.metadata.get("unified_whitening", {}).get("design_effect", 1.0)) or 1.0
        weight_scale = factor.s2_information_diag.detach().double().cpu() / max(deff, 1.0e-12)
        s2 = residual[: 2 * count].detach().double().cpu().reshape(count, 2)
        s2_z = (weight_scale * s2.square()).sum(dim=-1)
        entry = groups.setdefault(str(factor.edge_type), {"s2": [], "depth": []})
        valid = weight_scale.sum(dim=-1) > 0.0
        entry["s2"].append(s2_z[valid])
        if factor.use_depth and factor.depth_information is not None:
            depth = residual[2 * count :].detach().double().cpu()
            depth_information = factor.depth_information.detach().double().cpu() / max(deff, 1.0e-12)
            depth_z = depth.square() * depth_information
            entry["depth"].append(depth_z[depth_information > 0.0])
    output: dict[str, dict[str, float]] = {}
    for edge_type, entry in groups.items():
        record: dict[str, float] = {}
        for name, dof in (("s2", 2), ("depth", 1)):
            values = torch.cat(entry[name]) if entry[name] else torch.zeros(0, dtype=torch.float64)
            values = values[torch.isfinite(values)]
            if int(values.numel()) == 0:
                continue
            median_reference = 2.0 * math.log(2.0) if dof == 2 else 0.4549364231195724
            record[f"{name}_points"] = float(values.numel())
            record[f"{name}_variance_factor"] = float(values.median()) / median_reference
        output[edge_type] = record
    return output
