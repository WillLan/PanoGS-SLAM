"""The vectorized lazy-owner slot table matches the per-owner reference loop."""

from __future__ import annotations

import math

import torch

from backend.pano_gs.mapper import PanoGaussianMap
from geometry.sim3 import apply_sim3, sim3_components
from models.per_pixel_gaussian_observation import (
    matrix_to_quaternion,
    normalize_quaternion,
    quaternion_multiply,
)


def _sim3(angle: float, scale: float, translation: tuple[float, float, float]) -> torch.Tensor:
    c, s = math.cos(angle), math.sin(angle)
    rotation = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    rotation = rotation @ torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    transform = torch.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = torch.tensor(translation)
    return transform


def _map() -> PanoGaussianMap:
    gaussian_map = PanoGaussianMap(
        config={
            "MapRepresentation": {"gaussian_parameterization": "traditional_3dgs"},
            "BackendOptimization": {"sh_degree": 2},
        },
        device="cpu",
    )
    gaussian_map.configure_lazy_owner_transforms(True)
    generator = torch.Generator().manual_seed(0)
    # owner 0..3 get transforms; owner 7 has none (stays identity).
    for owner in (0, 1, 2, 3, 7):
        if owner != 7:
            gaussian_map.set_lazy_owner_transform(owner, torch.eye(4), set_reference=True)
        xyz = torch.rand(40, 3, generator=generator) * 4.0 - 2.0
        rgb = torch.rand(40, 3, generator=generator)
        gaussian_map.append_pfgs360_points(
            xyz, rgb, owner_window_id=owner, frame_id=owner, voxel_size=0.01,
            min_raw_points=1, min_unique_voxels=1,
        )
    with torch.no_grad():
        gaussian_map.rotation.copy_(torch.randn(gaussian_map.rotation.shape, generator=generator))
        gaussian_map.sh_rest.copy_(torch.randn(gaussian_map.sh_rest.shape, generator=generator))
    gaussian_map.set_lazy_owner_transform(0, _sim3(0.3, 1.7, (1.0, -2.0, 0.5)))
    gaussian_map.set_lazy_owner_transform(1, _sim3(-1.1, 0.4, (0.0, 3.0, -1.0)))
    gaussian_map.set_lazy_owner_transform(2, _sim3(2.5, 1.0, (-4.0, 0.0, 2.0)))
    # owner 3 keeps current == reference (rebased owner).
    return gaussian_map


def _reference(gaussian_map: PanoGaussianMap) -> dict[str, torch.Tensor]:
    """The previous per-owner loop, restricted to owners whose delta is not identity."""

    xyz = gaussian_map.xyz.clone()
    rotation = gaussian_map._base_rotation().clone()
    scaling = gaussian_map._base_scaling().clone()
    sh = gaussian_map._base_sh_coefficients().clone()
    voxel = gaussian_map._anchor_voxel_size.to(xyz, copy=True)
    owners = gaussian_map._anchor_owner_window_id.long()
    for owner in torch.unique(owners).tolist():
        reference = gaussian_map._lazy_owner_reference_transforms.get(owner)
        current = gaussian_map._lazy_owner_current_transforms.get(owner)
        if owner < 0 or reference is None or current is None or torch.equal(reference, current):
            continue
        mask = owners == owner
        delta = gaussian_map._lazy_owner_delta(owner, device=xyz.device, dtype=xyz.dtype)
        scale, delta_rotation, _ = sim3_components(delta)
        xyz[mask] = apply_sim3(delta, gaussian_map.xyz[mask])
        quaternion = matrix_to_quaternion(delta_rotation).view(1, 4)
        rotation[mask] = normalize_quaternion(quaternion_multiply(quaternion, rotation[mask]))
        scaling[mask] = scale * scaling[mask]
        matrix = gaussian_map._lazy_sh_rotation_matrix(owner, device=xyz.device, dtype=xyz.dtype)
        sh[mask] = torch.einsum("ij,njc->nic", matrix, sh[mask])
        voxel[mask] = voxel[mask] * scale
    return {"xyz": xyz, "rotation": rotation, "scaling": scaling, "sh": sh, "voxel": voxel}


def _assert_matches(gaussian_map: PanoGaussianMap) -> None:
    expected = _reference(gaussian_map)
    torch.testing.assert_close(gaussian_map.get_xyz, expected["xyz"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gaussian_map.get_rotation, expected["rotation"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(gaussian_map.get_scaling, expected["scaling"], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(gaussian_map.get_sh_coefficients, expected["sh"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(gaussian_map.materialized_anchor_voxel_size(), expected["voxel"])


def test_slot_table_matches_the_per_owner_loop_for_every_accessor() -> None:
    gaussian_map = _map()
    _assert_matches(gaussian_map)
    table = gaussian_map._owner_transform_table(torch.device("cpu"), torch.float32)
    # Owners 0,1,2 moved; owner 3 is rebased (identity) and owner 7 has no transform.
    assert table is not None and int(table.linear.shape[0]) == 4
    assert table.nonidentity_rows == 120
    owners = gaussian_map._anchor_owner_window_id.long()
    identity_rows = (owners == 3) | (owners == 7)
    assert torch.equal(gaussian_map.get_xyz[identity_rows], gaussian_map.xyz[identity_rows])
    assert torch.equal(
        gaussian_map.get_rotation[identity_rows], gaussian_map._base_rotation()[identity_rows]
    )


def test_row_view_and_materialized_rows_equal_full_map_rows() -> None:
    gaussian_map = _map()
    rows = torch.tensor([3, 41, 85, 199, 120, 0, 150])
    view = gaussian_map.row_view(rows)
    for name in ("get_xyz", "get_rotation", "get_scaling", "get_sh_coefficients", "get_opacity"):
        torch.testing.assert_close(getattr(view, name), getattr(gaussian_map, name)[rows])
    xyz, voxel = gaussian_map.materialized_anchor_geometry_rows(rows)
    torch.testing.assert_close(xyz, gaussian_map.get_xyz[rows].detach())
    torch.testing.assert_close(voxel, gaussian_map.materialized_anchor_voxel_size()[rows])


def test_gradients_match_the_per_owner_loop() -> None:
    gaussian_map = _map()
    weights = {
        "xyz": torch.randn(200, 3),
        "rotation": torch.randn(200, 4),
        "scaling": torch.randn(200, 3),
        "sh": torch.randn(200, 9, 3),
    }

    def grads(values: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        loss = sum((values[key] * weight).sum() for key, weight in weights.items())
        parameters = [gaussian_map.xyz, gaussian_map.rotation, gaussian_map.scaling, gaussian_map.features, gaussian_map.sh_rest]
        return list(torch.autograd.grad(loss, parameters))

    actual = grads(
        {
            "xyz": gaussian_map.get_xyz,
            "rotation": gaussian_map.get_rotation,
            "scaling": gaussian_map.get_scaling,
            "sh": gaussian_map.get_sh_coefficients,
        }
    )
    expected = grads(_reference(gaussian_map))
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)


def test_table_is_rebuilt_after_every_kind_of_mutation() -> None:
    gaussian_map = _map()
    _assert_matches(gaussian_map)
    first = gaussian_map._owner_transform_table(torch.device("cpu"), torch.float32)
    assert gaussian_map._owner_transform_table(torch.device("cpu"), torch.float32) is first

    gaussian_map.set_lazy_owner_transform(3, _sim3(0.7, 2.0, (0.0, 0.0, 1.0)))
    _assert_matches(gaussian_map)

    gaussian_map._lazy_owner_current_transforms[1].mul_(1.0)  # in-place: version bump
    assert gaussian_map._owner_transform_table(torch.device("cpu"), torch.float32) is not first

    gaussian_map._anchor_owner_window_id[:5] = 2  # in-place owner column edit
    _assert_matches(gaussian_map)

    gaussian_map.append_pfgs360_points(
        torch.rand(10, 3) + 5.0, torch.rand(10, 3), owner_window_id=0, frame_id=9,
        voxel_size=0.01, min_raw_points=1, min_unique_voxels=1,
    )
    assert gaussian_map.anchor_count() == 210
    _assert_matches(gaussian_map)

    state = gaussian_map.lazy_owner_transform_state()
    gaussian_map._lazy_owner_current_transforms = dict(state["current"])  # restore path
    _assert_matches(gaussian_map)

    gaussian_map.configure_lazy_owner_transforms(False)
    assert gaussian_map.get_xyz is gaussian_map.xyz


def test_no_moved_owner_returns_the_base_tensors() -> None:
    gaussian_map = PanoGaussianMap(
        config={"MapRepresentation": {"gaussian_parameterization": "traditional_3dgs"}}, device="cpu"
    )
    gaussian_map.configure_lazy_owner_transforms(True)
    gaussian_map.set_lazy_owner_transform(0, _sim3(0.2, 1.0, (1.0, 0.0, 0.0)), set_reference=True)
    gaussian_map.append_pfgs360_points(
        torch.rand(8, 3), torch.rand(8, 3), owner_window_id=0, frame_id=0,
        voxel_size=0.01, min_raw_points=1, min_unique_voxels=1,
    )
    assert gaussian_map._owner_transform_table(torch.device("cpu"), torch.float32) is None
    assert gaussian_map.get_xyz is gaussian_map.xyz


def test_owner_corrections_keep_registered_owners_without_rows_in_sync() -> None:
    from backend.pano_gs.stage2_global_fusion import Stage2GlobalMapFusion

    gaussian_map = _map()
    fusion = Stage2GlobalMapFusion(
        gaussian_map, voxel_sizes=(0.5,), min_confidence=0.0, min_opacity=0.0, lazy_owner_transforms=True
    )
    gaussian_map._anchor_owner_window_id[gaussian_map._anchor_owner_window_id == 1] = 2  # owner 1 re-owned away
    old = {owner: gaussian_map._lazy_owner_current_transforms[owner].clone() for owner in (0, 1, 2)}
    new = {owner: _sim3(0.1 * owner, 1.2, (0.5, 0.0, float(owner))) for owner in (0, 1, 2, 5)}
    old[5] = torch.eye(4)  # never registered and row-less: stays unregistered
    stats = fusion.apply_owner_corrections(old, new)
    for owner in (0, 1, 2):
        torch.testing.assert_close(gaussian_map._lazy_owner_current_transforms[owner], new[owner])
    assert 5 not in gaussian_map._lazy_owner_current_transforms
    assert stats["moved"] == 120
    _assert_matches(gaussian_map)
