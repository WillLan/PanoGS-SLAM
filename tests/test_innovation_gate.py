import math

import pytest
import torch

from backend.pano_gs.factor_whitening import covariance_sqrt_information
from backend.pano_gs.innovation_gate import (
    ChainCovariancePropagator,
    chi_square_quantile,
    merge_innovation_config,
    sim3_innovation_test,
)
from backend.pano_gs.sim3_graph import GlobalSim3FactorGraph, Sim3GraphEdge
from geometry.sim3 import sim3_exp, sim3_inverse, sim3_log


def _covariance(translation: float, rotation_deg: float, log_scale: float) -> torch.Tensor:
    rotation = math.radians(rotation_deg)
    return torch.diag(torch.tensor([translation**2] * 3 + [rotation**2] * 3 + [log_scale**2], dtype=torch.float64))


def _sample(covariance: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    return torch.linalg.cholesky(covariance) @ torch.randn(7, generator=generator, dtype=torch.float64)


def _dead_reckoning_chain(
    links: int,
    edge_covariance: torch.Tensor,
    generator: torch.Generator,
) -> tuple[GlobalSim3FactorGraph, list[torch.Tensor]]:
    """True poses on a curved path; graph nodes integrate noisy odometry edges."""

    truth = [sim3_exp(torch.zeros(7, dtype=torch.float64))]
    step = torch.tensor([0.5, 0.0, 0.1, 0.0, 0.15, 0.02, 0.01], dtype=torch.float64)
    for _ in range(links):
        truth.append(truth[-1] @ sim3_exp(step))
    graph = GlobalSim3FactorGraph()
    estimate = truth[0].clone()
    graph.add_node(0, estimate.float())
    sqrt_information = covariance_sqrt_information(edge_covariance).float()
    for index in range(links):
        relative = sim3_inverse(truth[index]) @ truth[index + 1]
        noisy = relative @ sim3_exp(_sample(edge_covariance, generator))
        estimate = estimate @ noisy
        graph.add_node(index + 1, estimate.float())
        graph.add_edge(
            Sim3GraphEdge(
                source=index,
                target=index + 1,
                measurement_target_to_source=noisy.float(),
                information_diag=torch.ones(7),
                sqrt_information=sqrt_information,
                robust_delta=float("inf"),
                edge_type="chunk_stride_dense_spherical",
                metadata={"unified_whitening": True},
            )
        )
    return graph, truth


def test_chain_covariance_equals_sum_of_link_covariances():
    generator = torch.Generator().manual_seed(0)
    covariance = _covariance(0.01, 0.2, 0.01)
    graph, _ = _dead_reckoning_chain(6, covariance, generator)
    config = merge_innovation_config({"max_link_translation_depth_ratio": 1.0e6, "max_link_rotation_deg": 1.0e6, "max_link_log_scale": 1.0e6})
    propagator = ChainCovariancePropagator(graph, config, node_order=sorted(graph.nodes))
    chain = propagator.covariance(0, 6, depth_reference=1.0)
    assert chain.links == 6 and chain.missing_links == 0
    # Per-link covariance of delta_{k+1} is A_k^-1 C A_k^-T with A_k = d nu / d delta_{k+1};
    # its trace in rotation/scale is invariant, so compare those blocks.
    expected_rotation = 6 * covariance[3:6, 3:6].trace()
    assert float(chain.covariance[3:6, 3:6].trace()) == pytest.approx(float(expected_rotation), rel=0.05)
    assert float(chain.covariance[6, 6]) == pytest.approx(6 * float(covariance[6, 6]), rel=0.05)


def test_innovation_false_alarm_rate_matches_probability_under_h0():
    generator = torch.Generator().manual_seed(1)
    edge_covariance = _covariance(0.01, 0.3, 0.01)
    loop_covariance = _covariance(0.02, 0.5, 0.02)
    config = merge_innovation_config({})
    probability = 0.95
    passes = 0
    trials = 150
    for _ in range(trials):
        graph, truth = _dead_reckoning_chain(8, edge_covariance, generator)
        measurement = sim3_inverse(truth[0]) @ truth[8] @ sim3_exp(_sample(loop_covariance, generator))
        propagator = ChainCovariancePropagator(graph, config, node_order=sorted(graph.nodes))
        chain = propagator.covariance(0, 8, depth_reference=5.0)
        result = sim3_innovation_test(
            measurement,
            loop_covariance,
            graph.transform(0),
            graph.transform(8),
            chain,
            probability=probability,
        )
        passes += int(result.accepted)
    rate = passes / trials
    assert 0.88 <= rate <= 1.0


def test_innovation_rejects_a_wrong_loop():
    generator = torch.Generator().manual_seed(2)
    edge_covariance = _covariance(0.01, 0.3, 0.01)
    loop_covariance = _covariance(0.02, 0.5, 0.02)
    graph, truth = _dead_reckoning_chain(8, edge_covariance, generator)
    wrong = sim3_inverse(truth[0]) @ truth[8] @ sim3_exp(torch.tensor([0.8, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0], dtype=torch.float64))
    chain = ChainCovariancePropagator(graph, merge_innovation_config({}), node_order=sorted(graph.nodes)).covariance(0, 8, depth_reference=5.0)
    result = sim3_innovation_test(wrong, loop_covariance, graph.transform(0), graph.transform(8), chain, probability=0.99)
    assert not result.accepted
    assert result.chi_square > result.threshold


def test_post_fit_gate_absorbs_a_wrong_loop_that_the_innovation_gate_rejects():
    """A weak chain absorbs a wrong loop: post-fit residual / R is ~R/(P+R) chi2."""

    generator = torch.Generator().manual_seed(3)
    edge_covariance = _covariance(0.05, 1.0, 0.03)  # drift per link >> loop noise
    loop_covariance = _covariance(0.01, 0.1, 0.005)  # precise loop measurement
    graph, truth = _dead_reckoning_chain(10, edge_covariance, generator)
    chain = ChainCovariancePropagator(graph, merge_innovation_config({}), node_order=sorted(graph.nodes)).covariance(0, 10, depth_reference=5.0)
    offset = torch.tensor([0.0, 0.0, 0.0, 0.0, math.radians(25.0), 0.0, 0.0], dtype=torch.float64)
    wrong = sim3_inverse(graph.transform(0).double()) @ graph.transform(10).double() @ sim3_exp(offset)
    innovation = sim3_innovation_test(wrong, loop_covariance, graph.transform(0), graph.transform(10), chain, probability=0.99)

    loop_edge = Sim3GraphEdge(
        source=0,
        target=10,
        measurement_target_to_source=wrong.float(),
        information_diag=torch.ones(7),
        sqrt_information=covariance_sqrt_information(loop_covariance).float(),
        robust_delta=float("inf"),
        edge_type="loop",
        metadata={"unified_whitening": True},
    )
    graph.add_edge(loop_edge)
    graph.max_iterations = 20
    graph.optimize()
    post_fit = sim3_log(
        sim3_inverse(wrong) @ sim3_inverse(graph.transform(0).double()) @ graph.transform(10).double()
    )
    post_fit_chi_square = float(post_fit @ torch.linalg.solve(loop_covariance, post_fit))
    threshold = chi_square_quantile(0.99, 7)
    assert innovation.chi_square > threshold  # innovation rejects the 25 degree error
    assert post_fit_chi_square < threshold  # the old post-fit test would accept it


def test_missing_link_uses_weak_fallback_covariance():
    graph = GlobalSim3FactorGraph()
    graph.add_node(0, sim3_exp(torch.zeros(7)))
    graph.add_node(1, sim3_exp(torch.tensor([1.0, 0, 0, 0, 0, 0, 0])))
    chain = ChainCovariancePropagator(graph, merge_innovation_config({}), node_order=[0, 1]).covariance(0, 1, depth_reference=2.0)
    assert chain.missing_links == 1
    assert float(chain.covariance[0, 0]) == pytest.approx(4.0)


def test_innovation_config_validation():
    with pytest.raises(ValueError):
        merge_innovation_config({"probability": 1.5})
    with pytest.raises(ValueError):
        merge_innovation_config({"unknown": 1})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_sim3_innovation_test_accepts_cuda_poses_with_a_cpu_chain_covariance() -> None:
    from backend.pano_gs.innovation_gate import ChainCovariance, sim3_innovation_test
    from geometry.sim3 import sim3_identity

    device = torch.device("cuda")
    chain = ChainCovariance(covariance=torch.eye(7, dtype=torch.float64) * 1.0e-4, links=1, missing_links=0)
    result = sim3_innovation_test(
        sim3_identity(device=device),
        torch.eye(7, device=device) * 1.0e-4,
        sim3_identity(device=device),
        sim3_identity(device=device),
        chain,
        probability=0.99,
    )
    assert result.accepted
