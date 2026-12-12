from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import frontend.spherical_selfi.runtime as runtime_module
from frontend.spherical_selfi.runtime import SphericalSelfiWindowFrontend
from models.spherical_voxel_anchor_refiner import VoxelAnchorConfig
from system.heldout_eval import HeldoutFrameSelector, split_image_metrics
from system.runtime_stage_profile import WindowStageProfiler
from tests.test_spherical_selfi_global_backend import (
    _SyntheticSharedDepthRenderer,
    _attach_identity_stride_matches,
    _packet,
    _pointmap_chunk_backend,
)


def test_selector_rule_default_off_and_validation() -> None:
    assert HeldoutFrameSelector.from_config({}).enabled is False
    assert HeldoutFrameSelector.from_config({}).is_heldout(4) is False
    selector = HeldoutFrameSelector.from_config(
        {"Results": {"heldout_eval": {"enabled": True}}}
    )
    assert (selector.every_n, selector.offset) == (8, 4)
    assert [frame for frame in range(30) if selector.is_heldout(frame)] == [4, 12, 20, 28]
    assert selector.filter_train(range(6)) == (0, 1, 2, 3, 5)
    with pytest.raises(ValueError, match="every_n"):
        HeldoutFrameSelector(enabled=True, every_n=1, offset=0)
    with pytest.raises(ValueError, match="offset"):
        HeldoutFrameSelector(enabled=True, every_n=8, offset=8)


def test_selector_uses_processing_order_index() -> None:
    selector = HeldoutFrameSelector(enabled=True, every_n=4, offset=1)
    for frame_id in (10, 20, 30, 40, 50, 60):
        selector.register(frame_id)
    selector.register(20)  # idempotent
    assert [frame for frame in (10, 20, 30, 40, 50, 60) if selector.is_heldout(frame)] == [20, 60]


def test_split_image_metrics_reports_heldout_and_train_separately() -> None:
    selector = HeldoutFrameSelector(enabled=True, every_n=4, offset=0)
    per_frame = [
        {"frame_id": frame, "psnr": float(20 + frame), "ssim": 0.5, "lpips": 0.1 * frame}
        for frame in range(8)
    ]
    payload = split_image_metrics(per_frame, selector)
    assert payload["heldout"]["frame_ids"] == [0, 4]
    assert payload["heldout"]["mean_psnr"] == pytest.approx(22.0)
    assert payload["train"]["count"] == 6
    assert payload["train"]["mean_psnr"] == pytest.approx((21 + 22 + 23 + 25 + 26 + 27) / 6.0)
    assert payload["train"]["mean_lpips"] == pytest.approx(0.1 * 24 / 6.0)
    assert payload["pose_source"] == "final_graph_pose_without_test_time_optimization"


class _CapturingMapper:
    def __init__(self, frame_ids) -> None:
        self.observations = {int(frame): object() for frame in frame_ids}
        self.full_calls: list[dict] = []
        self.sky_calls: list[dict] = []
        self.stats = SimpleNamespace(notes=[], n_anchors=0)
        self.optimizer = None

    def prepare_spherical_selfi_window(self, frame_ids) -> int:
        return len(tuple(frame_ids))

    def optimize_pfgs360_full_50_50(self, **kwargs):
        self.full_calls.append(kwargs)
        return {"camera_seconds": 0.25, "dia_seconds": 0.5, "joint_seconds": 0.75}

    def optimize_sky_sphere(self, **kwargs):
        self.sky_calls.append(kwargs)
        return {}

    def commit_spherical_selfi_window(self) -> None:
        pass

    def rollback_spherical_selfi_window(self) -> None:
        pass


def _pfgs_backend(selector: HeldoutFrameSelector | None):
    height, width = 16, 32
    poses = torch.eye(4).repeat(4, 1, 1)
    previous = _packet(0, poses, (0, 1, 2, 3), height=height, width=width)
    current = _packet(1, poses, (2, 3, 4, 5), height=height, width=width)
    _attach_identity_stride_matches(previous)
    backend = _pointmap_chunk_backend(
        renderer=_SyntheticSharedDepthRenderer(local_depth=2.0, global_depth=2.0),
    )
    backend.process_packet(previous)
    backend.process_packet(current)
    backend.map_optimization_strategy = "pfgs360_full_50_50"
    backend.map_optimize_config = {
        "camera_steps": 50,
        "joint_steps": 50,
        "pfgs360": {"frame_scope": "all_visited", "growth_source": "raw_depth"},
    }
    mapper = _CapturingMapper(range(6))
    backend.mapper = mapper
    backend._optimization_packets[1] = current
    backend.heldout_selector = selector
    backend.stage_profiler = WindowStageProfiler()
    backend._pending_map_optimization = [(1, (2, 3, 4, 5), 10)]
    return backend, mapper


def test_backend_default_keeps_all_frames_in_photometric_optimization() -> None:
    backend, mapper = _pfgs_backend(None)
    metrics = backend.run_pending_map_optimization()
    [call] = mapper.full_calls
    assert tuple(call["frame_ids"]) == (0, 1, 2, 3, 4, 5)
    assert tuple(call["new_frame_ids"]) == (4, 5)
    assert "heldout_excluded_frame_count" not in metrics
    [record] = backend.stage_profiler.pop_records_through(None)
    assert record["photometric_camera_ms"] == pytest.approx(250.0)
    assert record["photometric_dia_ms"] == pytest.approx(500.0)
    assert record["photometric_joint_ms"] == pytest.approx(750.0)
    assert record["photometric_total_ms"] > 0.0


def test_backend_excludes_heldout_frames_from_sampling_and_growth() -> None:
    selector = HeldoutFrameSelector(enabled=True, every_n=8, offset=4)
    backend, mapper = _pfgs_backend(selector)
    metrics = backend.run_pending_map_optimization()
    [call] = mapper.full_calls
    assert tuple(call["frame_ids"]) == (0, 1, 2, 3, 5)
    assert tuple(call["new_frame_ids"]) == (5,)
    [sky] = mapper.sky_calls
    assert 4 not in tuple(sky["recent_frame_ids"])
    assert metrics["heldout_excluded_frame_count"] == 1.0
    assert backend._pfgs360_growth_frame_count_ok(1) is True
    backend.heldout_selector = None
    assert backend._pfgs360_growth_frame_count_ok(1) is False


class _IdentityRefinerModel:
    def __init__(self) -> None:
        self.target_valid: list[torch.Tensor] = []

    def encode_references(self, images):
        return None

    def forward_step(self, current, feedback, reference, target_valid, *, iteration_index, hidden):
        self.target_valid.append(target_valid.detach().clone())
        return SimpleNamespace(observation=current, hidden=torch.zeros(1))


def _refiner_frontend(selector):
    height, width = 16, 32
    packet = _packet(3, torch.eye(4).repeat(4, 1, 1), (8, 9, 10, 11), height=height, width=width)
    frontend = SphericalSelfiWindowFrontend.__new__(SphericalSelfiWindowFrontend)
    frontend.voxel_anchor_enabled = True
    frontend.voxel_anchor_config = VoxelAnchorConfig(
        use_resnet_error=False, pretrained_resnet=False
    )
    frontend.voxel_anchor_model = _IdentityRefinerModel()
    frontend.voxel_anchor_renderer = object()
    frontend.head_device = torch.device("cpu")
    frontend.sky_geometry_only = True
    frontend.sky_threshold = 0.5
    frontend.voxel_anchor_last_seconds = 0.0
    frontend.heldout_selector = selector
    frontend.stage_profiler = WindowStageProfiler()
    images = torch.rand(1, 4, 3, height, width)
    frontend._voxel_anchor_refiner_sidecars = {
        3: (packet.adapter_features, images, None)
    }
    return frontend, packet


def test_refiner_excludes_heldout_view_pixels_from_anchors(monkeypatch) -> None:
    monkeypatch.setattr(
        runtime_module, "render_voxel_anchor_group", lambda renderer, current: None
    )
    # Frame 10 is the held-out view (index 2 within the window).
    selector = HeldoutFrameSelector(enabled=True, every_n=8, offset=2)
    frontend, packet = _refiner_frontend(selector)
    refined = frontend.refine_pose_canonicalized_packet(packet)
    mask = refined.metadata["voxel_anchor_source_view_mask"]
    assert int(mask.numel()) > 0
    assert not bool(((mask & (1 << 2)) != 0).any())
    for view in (0, 1, 3):
        assert bool(((mask & (1 << view)) != 0).any())
    assert refined.metadata["heldout_excluded_view_indices"] == (2,)
    assert all(not bool(valid[:, 2].any()) for valid in frontend.voxel_anchor_model.target_valid)
    [record] = frontend.stage_profiler.pop_records_through(None)
    assert record["voxel_refiner_ms"] >= 0.0

    default_frontend, default_packet = _refiner_frontend(None)
    default = default_frontend.refine_pose_canonicalized_packet(default_packet)
    default_mask = default.metadata["voxel_anchor_source_view_mask"]
    assert bool(((default_mask & (1 << 2)) != 0).any())
    assert "heldout_excluded_view_indices" not in default.metadata


def _system_with_stubs():
    from system.pano_droid_gs_slam import PanoDroidGSSlamSystem

    system = PanoDroidGSSlamSystem.__new__(PanoDroidGSSlamSystem)
    system.spherical_selfi_global_backend = SimpleNamespace(
        enabled=True, stage_profiler=None, heldout_selector=None
    )
    system.frontend = SimpleNamespace(stage_profiler=None, heldout_selector=None)
    return system


def _heldout_config(**extra) -> dict:
    config = {
        "SphericalSelfiGlobalBackend": {
            "enabled": True,
            "map_optimization": {"strategy": "pfgs360_full_50_50"},
        },
        "Results": {
            "render_final_all_frames": True,
            "heldout_eval": {"enabled": True, "every_n": 8, "offset": 4},
        },
    }
    config.update(extra)
    return config


def test_system_instrumentation_is_inert_by_default() -> None:
    system = _system_with_stubs()
    system._configure_runtime_instrumentation(
        {"SphericalSelfiGlobalBackend": {"enabled": True}}
    )
    assert system.stage_profiler is None
    assert system.heldout_selector.enabled is False
    assert system.spherical_selfi_global_backend.stage_profiler is None
    assert system.spherical_selfi_global_backend.heldout_selector is None
    assert system.frontend.heldout_selector is None


def test_system_injects_profiler_and_heldout_selector() -> None:
    system = _system_with_stubs()
    system._configure_runtime_instrumentation(
        _heldout_config(
            RuntimeProfiling={"enabled": True},
            Runtime={"profile_sync_cuda": True},
        )
    )
    assert isinstance(system.stage_profiler, WindowStageProfiler)
    assert system.stage_profiler.sync_cuda is True
    assert system.frontend.stage_profiler is system.stage_profiler
    backend = system.spherical_selfi_global_backend
    assert backend.stage_profiler is system.stage_profiler
    assert backend.heldout_selector is system.heldout_selector
    assert system.frontend.heldout_selector is system.heldout_selector


@pytest.mark.parametrize(
    "extra",
    [
        {"SkyBox": {"enabled": True}},
        {
            "SphericalSelfiGlobalBackend": {
                "enabled": True,
                "map_optimization": {"strategy": "gaussian_only_staged"},
            }
        },
        {"Results": {"heldout_eval": {"enabled": True}}},
    ],
)
def test_system_rejects_unsupported_heldout_configurations(extra: dict) -> None:
    system = _system_with_stubs()
    with pytest.raises(ValueError, match="heldout_eval"):
        system._configure_runtime_instrumentation(_heldout_config(**extra))


def test_system_accepts_heldout_eval_with_the_sky_sphere() -> None:
    # The SkySphere excludes held-out frames itself (optimize_sky_sphere
    # excluded_frame_ids), so held-out evaluation may run with it.
    system = _system_with_stubs()
    system._configure_runtime_instrumentation(
        _heldout_config(SkySphere={"enabled": True})
    )
