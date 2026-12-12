"""Pre-fit innovation chi-square gate for loop and covisibility edges.

For a relative measurement ``Z`` between nodes ``a`` and ``b`` the innovation
``nu = Log(Z^-1 T_a^-1 T_b)`` is tested *before* the edge enters the graph::

    nu^T (J Sigma_pred J^T + Sigma_meas)^-1 nu  <=  chi2_dof(p)

``J = d nu / d delta_b`` (left node perturbation) and ``Sigma_pred`` is the
covariance of ``delta_b`` given ``delta_a``, propagated along the odometry
chain ``a = n_0, ..., n_L = b``.  Each binary factor between consecutive chain
nodes depends only on their relative pose, so with left (global-frame)
perturbations ``delta_{k+1} = delta_k + eps_k`` and, to first order,
``Sigma_pred = sum_k H_k^-1`` with ``H_k`` the Gauss-Newton information of the
link's factors on ``delta_{k+1}`` (other end fixed).  Ignoring redundant
non-chain edges only overestimates ``Sigma_pred`` (conservative).  When every
link has the same covariance this reduces to the familiar ``sqrt(L)`` drift
budget.

The post-fit residual test it replaces is too lenient exactly when drift is
large: a fitted loop residual has covariance ``R (P + R)^-1 R`` (scalar:
``R^2 / (P + R)``), so a wrong loop is absorbed by a weakly constrained chain.

Requires whitened (calibrated) factor information; the backend refuses this
gate without ``global_graph.whitening.enabled``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from statistics import NormalDist
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch

from geometry import functorch_guard
from geometry.sim3 import sim3_exp

from .factor_whitening import link_information
from .sim3_graph import GlobalSim3FactorGraph


INNOVATION_DEFAULTS: dict[str, Any] = {
    "probability": 0.99,
    # Links without any binary factor between consecutive chain nodes get
    # this (deliberately weak) covariance; translation in units of the loop
    # depth reference.
    "missing_link_translation_depth_ratio": 1.0,
    "missing_link_rotation_deg": 10.0,
    "missing_link_log_scale": 0.3,
    # Weak prior per link keeping unobservable directions (e.g. scale of a
    # bearing-only link) finite instead of singular.
    "max_link_translation_depth_ratio": 2.0,
    "max_link_rotation_deg": 30.0,
    "max_link_log_scale": 1.0,
    # Measurement noise of coincident-centre loops (no point fit available).
    "coincident_translation_depth_ratio": 0.05,
    "coincident_rotation_deg": 2.0,
    # Edge types excluded from chain links (unary-like anchors and the
    # candidate loop/covisibility edges themselves).
    "excluded_edge_types": [
        "global_map_anchor_sim3",
        "global_map_anchor_se3",
        "covisibility",
        "covisibility_dense_spherical",
        "loop",
        "loop_dense_spherical",
        "loop_coincident_dense_spherical",
        "submap_loop_dense_spherical",
    ],
    # Optional post-fit sanity check (not a statistical test).
    "min_dcs_scale": 0.0,
    # Optional per-link systematic floor added to every factor-derived link
    # covariance: {"translation_depth_ratio", "rotation_deg", "log_scale"}.
    # Dense links are otherwise as over-confident as their whitening
    # (calibrated link NEES ~28 per dof without a floor).
    "link_systematic": None,
}


def merge_innovation_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    merged = dict(INNOVATION_DEFAULTS)
    for key, value in dict(config or {}).items():
        if key not in merged:
            raise ValueError(f"Unknown robust_loop.innovation config key: {key!r}")
        merged[key] = value
    probability = float(merged["probability"])
    if not 0.0 < probability < 1.0:
        raise ValueError("robust_loop.innovation.probability must be in (0, 1)")
    for key in (
        "missing_link_translation_depth_ratio",
        "missing_link_rotation_deg",
        "missing_link_log_scale",
        "max_link_translation_depth_ratio",
        "max_link_rotation_deg",
        "max_link_log_scale",
        "coincident_translation_depth_ratio",
        "coincident_rotation_deg",
    ):
        if not float(merged[key]) > 0.0:
            raise ValueError(f"robust_loop.innovation.{key} must be positive")
    merged["excluded_edge_types"] = [str(value) for value in merged["excluded_edge_types"]]
    if merged["link_systematic"] is not None:
        floor = dict(merged["link_systematic"])
        keys = {"translation_depth_ratio", "rotation_deg", "log_scale"}
        if set(floor) != keys or not all(float(floor[key]) >= 0.0 for key in keys):
            raise ValueError(
                "robust_loop.innovation.link_systematic needs non-negative "
                "translation_depth_ratio, rotation_deg and log_scale"
            )
        merged["link_systematic"] = {key: float(floor[key]) for key in keys}
    return merged


def chi_square_quantile(probability: float, dof: int) -> float:
    """Wilson-Hilferty chi-square quantile (no SciPy dependency)."""

    p = min(max(float(probability), 1.0e-6), 1.0 - 1.0e-9)
    k = max(1, int(dof))
    z = NormalDist().inv_cdf(p)
    term = 1.0 - 2.0 / (9.0 * k) + z * math.sqrt(2.0 / (9.0 * k))
    return float(k * max(term, 0.0) ** 3)


def _diag_covariance(translation: float, rotation_rad: float, log_scale: float, *, like: torch.Tensor) -> torch.Tensor:
    return torch.diag(
        like.new_tensor([translation**2] * 3 + [rotation_rad**2] * 3 + [log_scale**2])
    )


@dataclass
class ChainCovariance:
    covariance: torch.Tensor
    links: int
    missing_links: int
    nodes: list[int] = field(default_factory=list)

    def diagnostics(self) -> dict[str, Any]:
        diag = self.covariance.diagonal()
        return {
            "chain_links": int(self.links),
            "chain_missing_links": int(self.missing_links),
            "chain_translation_sigma": float(diag[:3].sum().clamp_min(0.0).sqrt()),
            "chain_rotation_sigma_deg": math.degrees(float(diag[3:6].sum().clamp_min(0.0).sqrt())),
            "chain_log_scale_sigma": float(diag[6].clamp_min(0.0).sqrt()),
        }


class ChainCovariancePropagator:
    """Odometry-chain covariance ``Sigma_pred`` for one graph state."""

    def __init__(
        self,
        graph: GlobalSim3FactorGraph,
        config: Mapping[str, Any],
        *,
        node_order: Sequence[int],
    ) -> None:
        self.graph = graph
        self.config = dict(config)
        self.node_order = [int(node) for node in node_order if int(node) in graph.nodes]
        self.position = {node: index for index, node in enumerate(self.node_order)}
        excluded = set(self.config["excluded_edge_types"])
        self.pair_factors: dict[tuple[int, int], list[Any]] = {}
        for factor in graph.edges:
            if getattr(factor, "edge_type", "") in excluded:
                continue
            a, b = int(factor.source), int(factor.target)
            if a == b:
                continue
            self.pair_factors.setdefault((min(a, b), max(a, b)), []).append(factor)
        self._link_cache: dict[tuple[int, int, float], tuple[torch.Tensor, bool]] = {}

    def _link_covariance(self, first: int, second: int, depth_reference: float) -> tuple[torch.Tensor, bool]:
        key = (int(first), int(second), round(float(depth_reference), 9))
        if key in self._link_cache:
            return self._link_cache[key]
        like = self.graph.nodes[int(second)].double()
        factors = self.pair_factors.get((min(first, second), max(first, second)), [])
        cfg = self.config
        if not factors:
            result = (
                _diag_covariance(
                    cfg["missing_link_translation_depth_ratio"] * depth_reference,
                    math.radians(cfg["missing_link_rotation_deg"]),
                    cfg["missing_link_log_scale"],
                    like=like,
                ),
                True,
            )
            self._link_cache[key] = result
            return result
        information = like.new_zeros(7, 7)
        for factor in factors:
            information = information + link_information(self.graph, factor, int(second)).double()
        prior = torch.linalg.inv(
            _diag_covariance(
                cfg["max_link_translation_depth_ratio"] * depth_reference,
                math.radians(cfg["max_link_rotation_deg"]),
                cfg["max_link_log_scale"],
                like=like,
            )
        )
        information = 0.5 * (information + information.T) + prior
        covariance = torch.linalg.inv(information)
        floor = cfg.get("link_systematic")
        if floor is not None:
            covariance = covariance + _diag_covariance(
                floor["translation_depth_ratio"] * depth_reference,
                math.radians(floor["rotation_deg"]),
                floor["log_scale"],
                like=like,
            )
        result = (0.5 * (covariance + covariance.T), False)
        self._link_cache[key] = result
        return result

    def covariance(self, source: int, target: int, *, depth_reference: float) -> ChainCovariance:
        """Covariance of ``delta_target`` given ``delta_source`` along the chain."""

        if int(source) not in self.position or int(target) not in self.position:
            raise KeyError("loop endpoints must be chain nodes")
        first, second = self.position[int(source)], self.position[int(target)]
        step = 1 if second >= first else -1
        nodes = self.node_order[first : second + step : step] if step > 0 else self.node_order[second : first + 1][::-1]
        like = self.graph.nodes[int(target)].double()
        total = like.new_zeros(7, 7)
        missing = 0
        for a, b in zip(nodes, nodes[1:]):
            covariance, was_missing = self._link_covariance(int(a), int(b), float(depth_reference))
            total = total + covariance
            missing += int(was_missing)
        return ChainCovariance(covariance=total, links=max(0, len(nodes) - 1), missing_links=missing, nodes=list(nodes))


@dataclass
class InnovationResult:
    accepted: bool
    chi_square: float
    threshold: float
    dof: int
    probability: float
    chain: dict[str, Any]
    reason: str

    def diagnostics(self) -> dict[str, Any]:
        output = {
            "accepted": bool(self.accepted),
            "chi_square": float(self.chi_square),
            "threshold": float(self.threshold),
            "dof": int(self.dof),
            "probability": float(self.probability),
            "normalized_chi_square": float(self.chi_square) / max(int(self.dof), 1),
            "reason": self.reason,
        }
        output.update(self.chain)
        return output


def innovation_test(
    residual_fn: Callable[[torch.Tensor], torch.Tensor],
    predicted_covariance: torch.Tensor,
    measurement_covariance: torch.Tensor,
    *,
    probability: float,
    chain_diagnostics: Mapping[str, Any] | None = None,
    components: Sequence[int] | None = None,
) -> InnovationResult:
    """Generic ``nu^T (J P J^T + R)^-1 nu`` with ``J = d nu / d delta_target``.

    ``components`` restricts the test to a subset of the residual (the
    marginal of a Gaussian keeps the corresponding rows/columns), e.g. the
    six SE(3) components when the loop may not change scale.
    """

    zero = predicted_covariance.new_zeros(7, dtype=torch.float64)
    nu = residual_fn(zero).double()
    jacobian = functorch_guard.jacfwd(lambda delta: residual_fn(delta).double())(zero).to(nu)
    predicted = predicted_covariance.double().to(nu)
    measurement = measurement_covariance.double().to(nu)
    covariance = jacobian @ predicted @ jacobian.T + measurement
    covariance = 0.5 * (covariance + covariance.T)
    if components is not None:
        index = torch.tensor([int(value) for value in components], device=nu.device, dtype=torch.long)
        nu = nu.index_select(0, index)
        covariance = covariance.index_select(0, index).index_select(1, index)
    dof = int(nu.numel())
    threshold = chi_square_quantile(probability, dof)
    if not bool(torch.isfinite(nu).all()) or not bool(torch.isfinite(covariance).all()):
        return InnovationResult(False, float("inf"), threshold, dof, float(probability), dict(chain_diagnostics or {}), "non_finite_innovation")
    try:
        chi_square = float(nu @ torch.linalg.solve(covariance, nu))
    except RuntimeError:
        return InnovationResult(False, float("inf"), threshold, dof, float(probability), dict(chain_diagnostics or {}), "singular_innovation_covariance")
    accepted = math.isfinite(chi_square) and chi_square <= threshold
    return InnovationResult(
        bool(accepted),
        chi_square,
        threshold,
        dof,
        float(probability),
        dict(chain_diagnostics or {}),
        "accepted" if accepted else "innovation_chi_square_exceeded",
    )


def sim3_innovation_test(
    measurement_target_to_source: torch.Tensor,
    measurement_covariance: torch.Tensor,
    source_transform: torch.Tensor,
    target_transform: torch.Tensor,
    chain: ChainCovariance,
    *,
    probability: float,
    se3_only: bool = False,
) -> InnovationResult:
    measurement = measurement_target_to_source.double()
    source = source_transform.double().to(measurement)
    target = target_transform.double().to(measurement)
    from geometry.sim3 import sim3_inverse, sim3_log

    def residual(delta: torch.Tensor) -> torch.Tensor:
        # ``delta`` is created on the chain covariance's device (CPU); the
        # poses may live on the GPU.
        delta = delta.to(measurement)
        return sim3_log(sim3_inverse(measurement) @ sim3_inverse(source) @ (sim3_exp(delta) @ target))

    return innovation_test(
        residual,
        chain.covariance,
        measurement_covariance,
        probability=probability,
        chain_diagnostics=chain.diagnostics(),
        components=range(6) if se3_only else None,
    )


def factor_innovation_test(
    graph: GlobalSim3FactorGraph,
    factor: Any,
    measurement_covariance: torch.Tensor,
    chain: ChainCovariance,
    *,
    source_transform: torch.Tensor,
    target_transform: torch.Tensor,
    probability: float,
) -> InnovationResult:
    """Innovation of any graph factor's raw residual (used for coincident loops)."""

    source = source_transform.double()
    target = target_transform.double().to(source)

    def residual(delta: torch.Tensor) -> torch.Tensor:
        delta = delta.to(source)
        value, _ = graph._factor_residual(factor, source, sim3_exp(delta) @ target)
        return value

    return innovation_test(
        residual,
        chain.covariance,
        measurement_covariance,
        probability=probability,
        chain_diagnostics=chain.diagnostics(),
    )
