import math

import pytest
import torch

from frontend.pano_droid.spherical_camera import spherical_log_residual, tangent_basis
from geometry.bearing_noise import (
    BearingNoiseModel,
    adaptive_variance_factor,
    bearing_noise_model_from_config,
    design_effect_scale,
    east_north_basis,
    effective_count,
    match_sigma_rad,
    observation_sigmas,
    sqrt_information_from_covariance,
    tangent_sqrt_information,
)
from geometry.spherical_erp import erp_pixel_to_unit_ray


def _random_pixels(count: int, height: int, width: int, *, lat_limit_deg: float, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    u = torch.rand(count, generator=generator, dtype=torch.float64) * width
    lat = (torch.rand(count, generator=generator, dtype=torch.float64) * 2.0 - 1.0) * math.radians(lat_limit_deg)
    v = height * (lat / math.pi + 0.5)
    return torch.stack([u, v], dim=-1)


def test_east_north_basis_matches_erp_pixel_derivatives():
    height, width = 64, 128
    pixels = _random_pixels(200, height, width, lat_limit_deg=80.0)
    bearing = erp_pixel_to_unit_ray(pixels, height, width).double()
    basis = east_north_basis(bearing)
    step = 1.0e-4
    du = erp_pixel_to_unit_ray(pixels + torch.tensor([step, 0.0], dtype=torch.float64), height, width).double() - bearing
    dv = erp_pixel_to_unit_ray(pixels + torch.tensor([0.0, step], dtype=torch.float64), height, width).double() - bearing
    east = torch.nn.functional.normalize(du, dim=-1)
    north = torch.nn.functional.normalize(dv, dim=-1)
    assert torch.allclose(basis[..., 0], east, atol=1.0e-5)
    assert torch.allclose(basis[..., 1], north, atol=1.0e-5)
    gram = basis.transpose(-1, -2) @ basis
    assert torch.allclose(gram, torch.eye(2, dtype=torch.float64).expand_as(gram), atol=1.0e-10)
    assert torch.allclose((basis * bearing[..., None]).sum(dim=-2), torch.zeros(200, 2, dtype=torch.float64), atol=1.0e-10)


@pytest.mark.parametrize("height,width", [(64, 128), (504, 1008), (1440, 2880)])
def test_whitened_s2_residual_equals_erp_pixel_residual_away_from_poles(height, width):
    pixel_sigma = 0.7
    model = BearingNoiseModel(mode="detection_domain", pixel_sigma=pixel_sigma, min_cos_latitude=0.05)
    pixels = _random_pixels(300, height, width, lat_limit_deg=70.0, seed=1)
    generator = torch.Generator().manual_seed(2)
    offset = (torch.rand(300, 2, generator=generator, dtype=torch.float64) - 0.5) * 0.02
    target = erp_pixel_to_unit_ray(pixels, height, width).double()
    predicted = erp_pixel_to_unit_ray(pixels + offset, height, width).double()
    basis = tangent_basis(target)
    residual = spherical_log_residual(target, predicted)
    sqrt_info = tangent_sqrt_information(model, target, basis, (height, width))
    whitened = torch.einsum("nij,nj->ni", sqrt_info, residual)
    expected = offset.norm(dim=-1) / pixel_sigma
    assert torch.allclose(whitened.norm(dim=-1), expected, rtol=2.0e-3, atol=1.0e-9)


def test_detection_domain_sigmas_are_finite_and_floored_at_the_poles():
    model = BearingNoiseModel(mode="detection_domain", pixel_sigma=1.0, min_cos_latitude=0.1)
    bearing = torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    east, north = observation_sigmas(model, bearing, (100, 200))
    assert torch.isfinite(east).all() and torch.isfinite(north).all()
    assert torch.allclose(east[:2], torch.full((2,), 0.1 * 2.0 * math.pi / 200.0, dtype=torch.float64))
    assert torch.allclose(north, torch.full((3,), math.pi / 100.0, dtype=torch.float64))
    sqrt_info = tangent_sqrt_information(model, bearing, tangent_basis(bearing), (100, 200))
    assert torch.isfinite(sqrt_info).all()


def test_isotropic_mode_ignores_grid_and_uses_variance_factor():
    model = BearingNoiseModel(mode="isotropic", isotropic_sigma_deg=0.5, variance_factor=4.0)
    bearing = torch.nn.functional.normalize(torch.randn(10, 3, dtype=torch.float64), dim=-1)
    east, north = observation_sigmas(model, bearing, None)
    assert torch.allclose(east, torch.full((10,), 2.0 * math.radians(0.5), dtype=torch.float64))
    assert torch.allclose(north, east)
    with pytest.raises(ValueError):
        observation_sigmas(BearingNoiseModel(mode="detection_domain"), bearing, None)


def test_score_sigma_table_is_piecewise_linear_and_clamped():
    model = BearingNoiseModel(mode="detection_domain", score_sigma_table=((0.2, 1.0), (0.6, 0.2), (1.0, 0.1)))
    like = torch.zeros(5, 3, dtype=torch.float64)
    score = torch.tensor([0.0, 0.2, 0.4, 0.8, 2.0], dtype=torch.float64)
    sigma = torch.rad2deg(match_sigma_rad(model, score, like=like))
    assert torch.allclose(sigma, torch.tensor([1.0, 1.0, 0.6, 0.15, 0.1], dtype=torch.float64))
    with pytest.raises(ValueError):
        BearingNoiseModel(score_sigma_table=((0.5, 1.0), (0.5, 0.2)))


def test_config_rejects_unknown_keys_and_parses_table():
    model = bearing_noise_model_from_config({"mode": "detection_domain", "score_sigma_table": [[0.0, 1.0], [1.0, 0.1]]})
    assert model.enabled and model.score_sigma_table == ((0.0, 1.0), (1.0, 0.1))
    with pytest.raises(ValueError):
        bearing_noise_model_from_config({"pixel_sigmaa": 1.0})


def test_sqrt_information_inverts_covariance():
    generator = torch.Generator().manual_seed(3)
    a = torch.randn(20, 2, 2, generator=generator, dtype=torch.float64)
    covariance = a @ a.transpose(-1, -2) + 0.1 * torch.eye(2, dtype=torch.float64)
    sqrt_info = sqrt_information_from_covariance(covariance)
    assert torch.allclose(sqrt_info.transpose(-1, -2) @ sqrt_info, torch.linalg.inv(covariance), atol=1.0e-8)


def test_design_effect_caps_block_information_without_inflating_weak_blocks():
    rho = 1.0 / 64.0
    for count in (4.0, 64.0, 4096.0, 1.0e6):
        total = count * float(design_effect_scale(count, rho))
        assert total <= min(count, 1.0 / rho) + 1.0e-9
    assert abs(1.0e6 * float(design_effect_scale(1.0e6, rho)) - 64.0) < 0.01
    assert float(design_effect_scale(1.0, rho)) == 1.0
    assert float(effective_count(torch.ones(10))) == pytest.approx(10.0)
    assert float(effective_count(torch.tensor([1.0, 0.0, 0.0]))) == pytest.approx(1.0)


def test_adaptive_variance_factor_recovers_true_scale():
    generator = torch.Generator().manual_seed(4)
    true_scale = 2.5
    residual = true_scale * torch.randn(200000, 2, generator=generator, dtype=torch.float64)
    factor = adaptive_variance_factor(residual.norm(dim=-1))
    assert factor == pytest.approx(true_scale**2, rel=0.02)
