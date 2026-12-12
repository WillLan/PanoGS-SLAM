"""Detection-domain bearing whitening of the P5b structure BA (synthetic only)."""

from __future__ import annotations

import pytest
import torch

from backend.pano_gs.sim3_graph import s2_log_tangent_coordinates
from backend.pano_gs.structure_ba import (
    StructureBASolver,
    assemble_structure_problem,
)
from geometry.spherical_erp import erp_pixel_to_unit_ray, unit_ray_to_erp_pixel
from tests.test_structure_ba import _anchor_edges, _config, _errors, _resolver, _window_graph, make_scene


GRID = (96, 192)
DETECTION = {"bearing_noise": {"mode": "detection_domain", "pixel_sigma": 1.0}}


def _pixel_noisy_scene(windows: int, seed: int, *, sigma_px: float = 1.0, exact_hosts: bool = False):
    """make_scene with exact bearings, then ERP pixel noise per physical detection.

    In every block observation 0 of a track is the host (source anchor view),
    observations 1 and 2 are the same detection in the shared frame.  With
    ``exact_hosts`` the hosts play the role of exact dense-match queries.
    """

    scene = make_scene(windows, seed=seed, bearing_noise_deg=0.0)
    generator = torch.Generator().manual_seed(1000 + seed)
    truths = []
    for block in scene.blocks:
        exact = block.obs_bearing.clone()
        truths.append(exact)
        pixel = unit_ray_to_erp_pixel(exact, *GRID, wrap_horizontal=False, clamp_vertical=False)
        noise = torch.randn(block.num_tracks, 2, 2, generator=generator, dtype=torch.float64) * sigma_px
        per_obs = torch.empty_like(pixel)
        per_obs[0::3] = 0.0 if exact_hosts else noise[:, 0]
        per_obs[1::3] = noise[:, 1]
        per_obs[2::3] = noise[:, 1]
        block.obs_bearing = erp_pixel_to_unit_ray(pixel + per_obs, *GRID, clamp_vertical=False).double()
        block.obs_grid_hw = torch.tensor(GRID, dtype=torch.float64).repeat(block.num_observations, 1)
        if exact_hosts:
            localized = torch.ones(block.num_observations, dtype=torch.bool)
            localized[0::3] = False
            block.obs_localized = localized
        block.validate()
    return scene, truths


def _solve(scene, overrides):
    graph = _window_graph(scene)
    anchors = _anchor_edges(scene, graph)
    for edge in anchors:
        graph.add_edge(edge)
    trainable = list(range(1, scene.windows))
    assembled = assemble_structure_problem(scene.blocks, _resolver(scene), trainable)
    result = StructureBASolver(_config(**overrides)).solve(
        graph, assembled.problem, trainable_ids=trainable, pose_factors=anchors
    )
    return result, graph


def _whitened_chi2_at_truth(scene, truths, overrides) -> float:
    trainable = list(range(1, scene.windows))
    problem = assemble_structure_problem(scene.blocks, _resolver(scene), trainable).problem
    solver = StructureBASolver(_config(**overrides))
    prepared = solver._prepare(problem)
    noisy = torch.cat([block.obs_bearing for block in scene.blocks])
    exact = torch.cat(truths)
    # Exact predicted bearing of a track from its noisy host ray: emulate by
    # the noise-free target bearing plus the host error propagated at the
    # depth ratio; checking the target-only part keeps the test analytic.
    residual = s2_log_tangent_coordinates(noisy, exact)
    whitened = torch.einsum("nij,nj->ni", prepared["sqrt_information"], residual)
    observer = ~prepared["is_host"]
    return float(whitened[observer].square().sum(dim=-1).mean() / 2.0)


def test_isotropic_mode_reproduces_default_structure_ba():
    scene, _ = _pixel_noisy_scene(5, seed=0)
    default, default_graph = _solve(scene, {})
    scene_b, _ = _pixel_noisy_scene(5, seed=0)
    explicit, explicit_graph = _solve(scene_b, {"bearing_noise": {"mode": "isotropic", "pixel_sigma": 5.0}})
    assert default.accepted and explicit.accepted
    assert default.final_cost == explicit.final_cost
    for node in default_graph.nodes:
        assert torch.equal(default_graph.nodes[node], explicit_graph.nodes[node])


def test_detection_domain_requires_grid():
    scene = make_scene(3, seed=1)
    trainable = [1, 2]
    problem = assemble_structure_problem(scene.blocks, _resolver(scene), trainable).problem
    assert problem.obs_grid_hw is None
    with pytest.raises(ValueError, match="localization grid"):
        StructureBASolver(_config(**DETECTION))._prepare(problem)


def test_observer_noise_model_matches_pixel_noise():
    # Hosts exact: the observer covariance is then the observer grid term only
    # (plus a negligible floor), so whitened residuals against the noise-free
    # bearing are standard normal.
    scene, truths = _pixel_noisy_scene(6, seed=2, exact_hosts=True)
    chi2 = _whitened_chi2_at_truth(scene, truths, DETECTION)
    assert 0.85 < chi2 < 1.15


def test_host_noise_is_propagated_to_observers():
    scene, _ = _pixel_noisy_scene(4, seed=3)
    exact_scene, _ = _pixel_noisy_scene(4, seed=3, exact_hosts=True)
    trainable = [1, 2, 3]
    solver = StructureBASolver(_config(**DETECTION))
    noisy_host = solver._prepare(assemble_structure_problem(scene.blocks, _resolver(scene), trainable).problem)
    exact_host = solver._prepare(
        assemble_structure_problem(exact_scene.blocks, _resolver(exact_scene), trainable).problem
    )
    observer = ~noisy_host["is_host"]

    def information(prepared):
        sqrt = prepared["sqrt_information"][observer]
        return (sqrt.transpose(-1, -2) @ sqrt).diagonal(dim1=-2, dim2=-1).sum(dim=-1)

    # Propagated host noise lowers every observer's information.
    assert bool((information(noisy_host) < information(exact_host)).all())


def test_detection_domain_is_not_worse_than_isotropic_on_pixel_noise():
    isotropic_ate, detection_ate = [], []
    for seed in range(6):
        scene, _ = _pixel_noisy_scene(6, seed=10 + seed, sigma_px=1.5)
        iso, iso_graph = _solve(scene, {"bearing_sigma_deg": 1.5 * 360.0 / GRID[1]})
        scene_b, _ = _pixel_noisy_scene(6, seed=10 + seed, sigma_px=1.5)
        det, det_graph = _solve(scene_b, {"bearing_noise": {"mode": "detection_domain", "pixel_sigma": 1.5}})
        assert iso.accepted and det.accepted
        isotropic_ate.append(_errors(scene, iso_graph.nodes)[0])
        detection_ate.append(_errors(scene_b, det_graph.nodes)[0])
    assert sum(detection_ate) <= 1.02 * sum(isotropic_ate), (detection_ate, isotropic_ate)
