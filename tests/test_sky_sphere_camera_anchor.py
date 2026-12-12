"""Direction-only (camera-anchored) SkySphere and its formal policy mode."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from backend.pano_gs.sky_sphere import PanoLOGSkySphere

ROOT = Path(__file__).parents[1]


def _sphere(anchor: str) -> PanoLOGSkySphere:
    return PanoLOGSkySphere(
        config={"enabled": True, "num_gaussians": 256, "anchor": anchor, "sh_degree": 0},
        scene_config={},
        device="cpu",
    )


def _pose(x: float) -> torch.Tensor:
    pose = torch.eye(4)
    pose[0, 3] = x
    return pose


def _initialized(anchor: str) -> PanoLOGSkySphere:
    sphere = _sphere(anchor)
    image = torch.rand(3, 16, 32)
    probability = torch.ones(1, 16, 32)
    assert sphere.initialize(
        observations=[(image, _pose(0.0), probability)],
        scene_xyz=torch.randn(64, 3),
        camera_centers=torch.zeros(1, 3),
    )
    return sphere


def test_camera_anchor_recenters_on_the_viewing_camera_only_inside_view_from() -> None:
    sphere = _initialized("camera")
    world = sphere.get_xyz.clone()
    with sphere.view_from(_pose(123.0)):
        moved = sphere.get_xyz
        assert torch.allclose(moved - world, torch.tensor([123.0, 0.0, 0.0]).expand_as(world))
    assert torch.equal(sphere.get_xyz, world)
    # Arbitrarily far cameras never hit the frozen-boundary abort.
    assert sphere.camera_radius_ratio(_pose(1.0e6)) == 0.0
    ratio, warning = sphere.validate_camera(_pose(1.0e6))
    assert ratio == 0.0 and warning is False
    assert sphere.metadata()["anchor"] == "camera"


def test_camera_anchor_sampling_has_no_translation_parallax() -> None:
    sphere = _initialized("camera")
    image = torch.rand(3, 16, 32)
    probability = torch.ones(1, 16, 32)
    near, _ = sphere._sample_observation(image, _pose(0.0), probability)
    far, _ = sphere._sample_observation(image, _pose(50.0), probability)
    # Identical up to float32 rounding of the re-centred positions.
    assert torch.allclose(near, far, atol=1.0e-4)
    world = _initialized("world")
    near_world, _ = world._sample_observation(image, _pose(0.0), probability)
    far_world, _ = world._sample_observation(image, _pose(50.0), probability)
    assert not torch.allclose(near_world, far_world, atol=1.0e-4)


def test_world_anchor_is_the_default_and_unknown_anchor_is_rejected() -> None:
    sphere = PanoLOGSkySphere(config={"enabled": True, "num_gaussians": 16}, scene_config={}, device="cpu")
    assert sphere.anchor == "world" and not sphere.camera_anchored
    with pytest.raises(ValueError, match="anchor"):
        _sphere("sky")




def _enable_camera_sky(config: dict, *, anchor: str = "camera") -> None:
    config["SphericalSelfiRuntime"]["sky"].update(
        {"enabled": True, "required": True, "threshold": 0.6, "geometry_only": False}
    )
    config["Mapping"].update({"sky_mask_enable": True, "sky_mask_source": "panovggt_head"})
    config["SkySphere"] = {
        "enabled": True,
        "anchor": anchor,
        "sky_threshold": 0.6,
        "optimize_all_chunks": True,
    }
    config["SphericalSelfiGlobalBackend"]["global_graph"]["sky_threshold"] = 0.6
    pfgs = config["SphericalSelfiGlobalBackend"]["map_optimization"]["pfgs360"]
    pfgs.update({"validity_gate": "pfgs360_official_sky_only", "filter_sky": True})






def test_sky_sphere_initialisation_and_supervision_skip_heldout_frames(monkeypatch) -> None:
    from backend.pano_gs.mapper import PanoGaussianMap, PanoGaussianMapper

    config = {
        "MapRepresentation": {"gaussian_parameterization": "traditional_3dgs"},
        "SkySphere": {
            "enabled": True,
            "num_gaussians": 32,
            "anchor": "camera",
            "optimize_steps_per_chunk": 0,
        },
    }
    gaussian_map = PanoGaussianMap(config=config, device="cpu")
    class _BlankRenderer:
        def render(self, camera, gaussians, *, compose_background=True, **kwargs):
            height, width = int(camera.image_height), int(camera.image_width)
            return {"render": torch.zeros(3, height, width), "alpha": torch.zeros(1, height, width)}

    mapper = PanoGaussianMapper(gaussian_map, renderer=_BlankRenderer())
    for frame_id in range(6):
        mapper.register_observation_values(
            frame_id=frame_id,
            image=torch.rand(3, 8, 16),
            c2w=_pose(0.1 * frame_id),
            inverse_depth=torch.ones(1, 8, 16),
            depth_confidence=torch.ones(1, 8, 16),
            sky_probability=torch.ones(1, 8, 16),
        )
    seen: list[int] = []
    original = gaussian_map.sky_sphere.initialize

    def spy(*, observations, scene_xyz, camera_centers):
        seen.extend(int(round(float(pose[0, 3]) * 10)) for _, pose, _ in observations)
        return original(observations=observations, scene_xyz=scene_xyz, camera_centers=camera_centers)

    monkeypatch.setattr(gaussian_map.sky_sphere, "initialize", spy)
    metrics = mapper.optimize_sky_sphere(
        window_id=0, recent_frame_ids=(4, 5), seed=1, excluded_frame_ids=(1, 3)
    )
    assert sorted(seen) == [0, 2, 4, 5]
    assert metrics["sky_sphere_initialized"] == 1.0


def test_sky_sphere_warmup_schedule_overrides_the_first_chunks() -> None:
    from backend.pano_gs.mapper import PanoGaussianMap, PanoGaussianMapper

    config = {
        "MapRepresentation": {"gaussian_parameterization": "traditional_3dgs"},
        "SkySphere": {
            "enabled": True,
            "num_gaussians": 32,
            "anchor": "camera",
            "optimize_all_chunks": True,
            "optimize_steps_per_chunk": 2,
            "warmup_steps_per_chunk": [5, 3],
        },
    }
    gaussian_map = PanoGaussianMap(config=config, device="cpu")
    calls: list[int] = []

    class _CountingRenderer:
        def render(self, camera, gaussians, *, compose_background=True, **kwargs):
            calls.append(1)
            height, width = int(camera.image_height), int(camera.image_width)
            count = int(gaussians.get_xyz.shape[0])
            value = gaussians.get_features.mean() * 0.0 + 0.5 if count else torch.tensor(0.5)
            return {
                "render": value.expand(3, height, width).clone(),
                "alpha": (gaussians.get_opacity.mean() if count else torch.tensor(0.0)).expand(1, height, width).clone(),
            }

    mapper = PanoGaussianMapper(gaussian_map, renderer=_CountingRenderer())
    mapper.register_observation_values(
        frame_id=0,
        image=torch.rand(3, 8, 16),
        c2w=_pose(0.0),
        inverse_depth=torch.ones(1, 8, 16),
        depth_confidence=torch.ones(1, 8, 16),
        sky_probability=torch.ones(1, 8, 16),
    )
    sphere = gaussian_map.sky_sphere
    steps = []
    for window in range(4):
        steps.append(sphere.steps_for_current_chunk() if sphere.initialized else None)
        mapper.optimize_sky_sphere(window_id=window, recent_frame_ids=(0,), seed=1)
    assert sphere.steps_for_current_chunk() == 2
    assert steps[1:] == [3, 2, 2]
    assert int(sphere.chunks_completed.item()) == 4
    assert sphere.metadata()["warmup_steps_per_chunk"] == [5, 3]
    with pytest.raises(ValueError, match="warmup"):
        PanoLOGSkySphere(
            config={"enabled": True, "num_gaussians": 8, "warmup_steps_per_chunk": [-1]},
            scene_config={},
            device="cpu",
        )
