"""Synthetic tests for the config-gated ``Dataset.invalid_mask`` path.

Camera-attached occluders (Holo360D operator / rig) must never produce
keypoints, matches, Gaussians or photometric evidence, and final image metrics
report valid-pixel numbers under separate ``masked_*`` keys.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from backend.pano_gs.fusion_v2 import CODE_UNSUPPORTED, FusionV2Config, classify_candidates
from backend.pano_gs.mapper import PanoGaussianMap, PanoGaussianMapper
from backend.pano_gs.pfgs360_full import PFGS360FullBackend
from frontend.pano_droid.dataset import (
    InvalidRegionMaskConfig,
    dilate_erp_mask,
    invalid_mask_for_image,
    invalid_mask_path_for_image,
    load_invalid_region_mask,
)
from frontend.pano_droid.interfaces import PanoFrame
from frontend.spherical_selfi.runtime import SphericalSelfiWindowFrontend
from frontend.spherical_selfi.window_packet import LocalGaussianWindowPacket
from models.sphereglue_local_ba import SphereGlueLocalBAMatcher
from models.spherical_voxel_anchor_refiner import VoxelAnchorConfig, voxelize_per_pixel_gaussians
from system.heldout_eval import (
    HeldoutFrameSelector,
    masked_psnr,
    masked_ssim,
    split_image_metrics,
    zero_invalid_pixels,
)
from system.pano_droid_gs_slam import iter_sequence_frames
from tests.test_holo360d_dataset import _project_poses, _write_scene
from tests.test_pfgs360_full_backend import _DifferentiableFakeRenderer, _config
from tests.test_sphereglue_local_ba import _DummySphereGlue
from tests.test_stage3_voxel_anchor_refiner import _observation


# ---------------------------------------------------------------------------
# Config + loader
# ---------------------------------------------------------------------------


def test_invalid_mask_config_defaults_off_and_validates() -> None:
    assert InvalidRegionMaskConfig.from_config({}).enabled is False
    assert InvalidRegionMaskConfig.from_config({"Dataset": {}}).enabled is False
    cfg = InvalidRegionMaskConfig.from_config({"Dataset": {"invalid_mask": {"enabled": True}}})
    assert (cfg.source, cfg.threshold, cfg.dilate_px, cfg.required) == (
        "holo360d_mask",
        128,
        8,
        True,
    )
    with pytest.raises(ValueError, match="source"):
        InvalidRegionMaskConfig.from_config({"Dataset": {"invalid_mask": {"source": "nope"}}})
    with pytest.raises(ValueError, match="pattern"):
        InvalidRegionMaskConfig.from_config(
            {"Dataset": {"invalid_mask": {"enabled": True, "source": "file_pattern"}}}
        )
    with pytest.raises(ValueError, match="Unknown"):
        InvalidRegionMaskConfig.from_config({"Dataset": {"invalid_mask": {"thresh": 1}}})


def _write_valid_high_mask(path: Path, height: int, width: int, invalid_rows: int) -> None:
    """Valid=255, operator=0 at the bottom, a JPEG-ringing value 100 above it."""

    array = np.full((height, width), 255, dtype=np.uint8)
    array[height - invalid_rows :, :] = 0
    array[height - invalid_rows - 1, :] = 100  # < 128 -> invalid
    array[height - invalid_rows - 2, :] = 200  # >= 128 -> valid
    Image.fromarray(array).save(path)


def test_mask_threshold_nearest_resize_and_no_dilation(tmp_path: Path) -> None:
    path = tmp_path / "mask.png"
    _write_valid_high_mask(path, height=40, width=80, invalid_rows=8)
    native = load_invalid_region_mask(path, size=None, threshold=128, dilate_px=0)
    assert native.dtype == torch.bool and tuple(native.shape) == (40, 80)
    assert native[31:].all() and not native[:31].any()
    resized = load_invalid_region_mask(path, size=(20, 40), threshold=128, dilate_px=0)
    assert tuple(resized.shape) == (20, 40)
    # 9 invalid source rows of 40 -> ~4.5 rows of 20 (nearest).
    assert resized[16:].all() and not resized[:15].any()


def test_mask_dilation_wraps_in_longitude_only() -> None:
    mask = torch.zeros(10, 20, dtype=torch.bool)
    mask[5, 0] = True
    dilated = dilate_erp_mask(mask, 2)
    assert dilated[3:8, :3].all()
    assert dilated[3:8, 18:].all()  # wraps across the seam
    assert not dilated[:3].any() and not dilated[8:].any()
    assert not dilated[:, 3:18].any()
    assert torch.equal(dilate_erp_mask(mask, 0), mask)


def test_holo360d_frames_carry_resized_dilated_invalid_mask(tmp_path: Path) -> None:
    scene = _write_scene(tmp_path, _project_poses())
    (scene / "mask").mkdir()
    for image_path in (scene / "rgb").iterdir():
        _write_valid_high_mask(scene / "mask" / f"{image_path.stem}.jpg", 16, 32, 4)
    config = {
        "Dataset": {
            "type": "holo360d",
            "dataset_path": str(tmp_path),
            "scene": "Indoor_000",
            "split": "test",
            "erp_resize_height": 8,
            "erp_resize_width": 16,
            "invalid_mask": {"enabled": True, "dilate_px": 1},
        }
    }
    frames = list(iter_sequence_frames(config))
    assert len(frames) == 3
    for frame in frames:
        mask = frame.meta["invalid_mask"]
        assert mask.dtype == torch.bool and tuple(mask.shape) == (8, 16)
        assert mask[-1].all() and not mask[:4].any()
        assert Path(frame.meta["invalid_mask_path"]).parent.name == "mask"
        assert 0.0 < frame.meta["invalid_mask_fraction"] <= 0.5
    # Default off: no mask is loaded and the meta is unchanged.
    config["Dataset"].pop("invalid_mask")
    assert all("invalid_mask" not in frame.meta for frame in iter_sequence_frames(config))
    # Missing masks raise when required.
    for path in (scene / "mask").iterdir():
        path.unlink()
    config["Dataset"]["invalid_mask"] = {"enabled": True}
    with pytest.raises(FileNotFoundError, match="mask"):
        list(iter_sequence_frames(config))


def test_file_pattern_source_resolves_paths(tmp_path: Path) -> None:
    image = tmp_path / "seq" / "images" / "000001.png"
    cfg = InvalidRegionMaskConfig(
        enabled=True, source="file_pattern", pattern="{sequence_dir}/masks/{stem}_mask.png"
    )
    assert invalid_mask_path_for_image(image, cfg) == tmp_path / "seq" / "masks" / "000001_mask.png"
    optional = replace(cfg, required=False)
    mask, path = invalid_mask_for_image(image, optional, size=(4, 8))
    assert mask is None and path.name == "000001_mask.png"


# ---------------------------------------------------------------------------
# Frontend: keypoints / matches / anchors / PaGeR / packet validity
# ---------------------------------------------------------------------------


class _GridSuperPoint(torch.nn.Module):
    """Keypoints on every row (top and bottom halves) of the ERP image."""

    def extract(self, image: torch.Tensor, *, resize=None):
        height, width = int(image.shape[-2]), int(image.shape[-1])
        points = [[float(2 * column + 1), float(row)] for row in range(height) for column in range(width // 2)]
        keypoints = image.new_tensor(points)
        count = int(keypoints.shape[0])
        descriptors = torch.nn.functional.normalize(
            torch.randn(count, 256, generator=torch.Generator().manual_seed(0)).to(image), dim=-1
        )
        scores = torch.linspace(1.0, 0.5, count).to(image)
        return {
            "keypoints": keypoints.unsqueeze(0),
            "descriptors": descriptors.unsqueeze(0),
            "keypoint_scores": scores.unsqueeze(0),
        }


def _frontend_stub(enabled: bool = True) -> SphericalSelfiWindowFrontend:
    frontend = SphericalSelfiWindowFrontend.__new__(SphericalSelfiWindowFrontend)
    frontend.invalid_mask_enabled = enabled
    frontend.head_device = torch.device("cpu")
    frontend.sky_geometry_only = True
    frontend.sky_threshold = 0.5
    frontend.voxel_anchor_config = VoxelAnchorConfig(use_resnet_error=False, pretrained_resnet=False)
    return frontend


def _frames_with_bottom_mask(views: int, height: int, width: int, rows: int) -> list[PanoFrame]:
    frames = []
    for index in range(views):
        mask = torch.zeros(height, width, dtype=torch.bool)
        mask[height - rows :] = True
        frames.append(
            PanoFrame(
                image=torch.rand(3, height, width),
                timestamp=float(index),
                frame_id=index,
                meta={"path": f"{index}.jpg", "invalid_mask": mask, "invalid_mask_path": "m"},
            )
        )
    return frames


def test_window_invalid_mask_is_none_when_disabled_and_stacks_when_enabled() -> None:
    frames = _frames_with_bottom_mask(3, 8, 16, 3)
    assert _frontend_stub(enabled=False)._window_invalid_mask(frames, (8, 16)) is None
    mask = _frontend_stub()._window_invalid_mask(frames, (4, 8))
    assert tuple(mask.shape) == (1, 3, 1, 4, 8)
    assert mask[..., -1, :].all() and not mask[..., :2, :].any()
    bare = [PanoFrame(image=torch.rand(3, 8, 16), timestamp=0.0, frame_id=0, meta={})]
    with pytest.raises(RuntimeError, match="invalid_mask"):
        _frontend_stub()._window_invalid_mask(bare, (8, 16))


def test_masked_pixels_yield_no_keypoints_or_matches() -> None:
    views, height, width, rows = 3, 8, 16, 3
    frames = _frames_with_bottom_mask(views, height, width, rows)
    invalid = _frontend_stub()._window_invalid_mask(frames, (height, width))
    images = torch.stack([frame.image for frame in frames]).unsqueeze(0)
    depth = torch.full((1, views, 1, height, width), 2.0)
    matcher = SphereGlueLocalBAMatcher(
        {"num_queries": 256, "extractor_max_keypoints": 256, "knn": 2, "min_factor_weight": 0.0},
        device="cpu",
        superpoint=_GridSuperPoint(),
        sphereglue=_DummySphereGlue(),
        provenance={"test_double": True},
    )
    unmasked = matcher.build_cache(images, depth)
    assert any(float(frame.uv[:, 1].max()) > height - rows for frame in matcher.last_frame_features)
    cache = matcher.build_cache(images, depth, static_valid_mask=~invalid)
    assert cache.num_factors > 0 and cache.num_factors < unmasked.num_factors
    for frame in matcher.last_frame_features:
        assert frame.count > 0
        assert float(frame.uv[:, 1].max()) < height - rows  # no keypoint in the mask
    source_rows = cache.source_uv[..., 1][cache.source_valid]
    assert float(source_rows.max()) < height - rows
    target_rows = cache.target_uv[..., 1][cache.valid_mask]
    assert float(target_rows.max()) < height - rows




def test_masked_pixels_create_no_anchors_and_packet_excludes_them() -> None:
    observation, features, images = _observation(views=2, height=8, width=16)
    frames = _frames_with_bottom_mask(2, 8, 16, 3)
    frontend = _frontend_stub()
    invalid = frontend._window_invalid_mask(frames, (8, 16))
    _, legacy_valid = frontend._prepare_voxel_anchor_inputs(observation, features, images, None)
    assert torch.equal(legacy_valid, observation.valid_mask.bool())
    _, target_valid = frontend._prepare_voxel_anchor_inputs(
        observation, features, images, None, invalid_mask=invalid
    )
    assert not target_valid[..., 5:, :].any()
    anchors = voxelize_per_pixel_gaussians(
        observation, features, images, frontend.voxel_anchor_config, valid_mask=target_valid
    )
    assert anchors.num_anchors > 0
    assert float(anchors.membership.source_pixel_uv[:, 1].max()) < 5.0
    packet = LocalGaussianWindowPacket.from_observation(
        window_id=0,
        observation=observation,
        adapter_features=features,
        static_mask=~invalid,
    )
    assert not packet.finite_gaussian_mask[..., 5:, :].any()
    assert torch.equal(packet.static_mask, ~invalid)


# ---------------------------------------------------------------------------
# Backend: no growth / no photometric evidence from masked pixels
# ---------------------------------------------------------------------------


def _masked_mapper(invalid_rows: int = 2) -> PanoGaussianMapper:
    gaussian_map = PanoGaussianMap(config=_config(), device="cpu")
    gaussian_map.configure_lazy_owner_transforms(True)
    gaussian_map.set_lazy_owner_transform(0, torch.eye(4), set_reference=True)
    mapper = PanoGaussianMapper(gaussian_map, renderer=_DifferentiableFakeRenderer())
    invalid = torch.zeros(1, 4, 8, dtype=torch.bool)
    invalid[:, 4 - invalid_rows :] = True
    for frame_id in range(4):
        pose = torch.eye(4)
        pose[0, 3] = 0.01 * frame_id
        mapper.register_observation_values(
            frame_id=frame_id,
            image=torch.full((3, 4, 8), 0.2 + 0.05 * frame_id),
            c2w=pose,
            inverse_depth=torch.ones(1, 4, 8),
            depth_confidence=torch.ones(1, 4, 8),
            sky_mask=torch.zeros(1, 4, 8, dtype=torch.bool),
            invalid_mask=invalid,
        )
    assert mapper.prepare_spherical_selfi_window((0, 1, 2, 3)) == 4
    return mapper


def test_mapper_observation_keeps_invalid_mask_and_default_is_none() -> None:
    mapper = _masked_mapper()
    assert mapper.observations[0].invalid_mask.shape == (1, 4, 8)
    assert int(mapper.observations[0].invalid_mask.sum()) == 16
    gaussian_map = PanoGaussianMap(config=_config(), device="cpu")
    plain = PanoGaussianMapper(gaussian_map, renderer=_DifferentiableFakeRenderer())
    plain.register_observation_values(
        frame_id=0, image=torch.rand(3, 4, 8), c2w=torch.eye(4), inverse_depth=torch.ones(1, 4, 8)
    )
    assert plain.observations[0].invalid_mask is None


def test_raw_depth_bootstrap_creates_no_gaussians_in_masked_rows() -> None:
    mapper = _masked_mapper(invalid_rows=2)
    engine = PFGS360FullBackend(
        mapper, {"min_unique_growth_voxels": 1, "min_raw_growth_points": 1}
    )
    observations = engine._observations((0, 1, 2, 3))
    result = engine._bootstrap(observations, owner_window_id=0)
    assert result["inserted"] > 0
    # Project ERP convention: +Y down, so the top (valid) rows have y < 0.
    assert bool((mapper.map.get_xyz[:, 1] < 0.0).all())


def test_photometric_and_dia_masks_exclude_invalid_pixels() -> None:
    mapper = _masked_mapper(invalid_rows=2)
    engine = PFGS360FullBackend(mapper, {"validity_gate": "pfgs360_official_no_semantic_gate"})
    observation = engine._observations((0,))[0]
    combined = engine._photometric_mask(observation, None)
    assert tuple(combined.shape) == (1, 4, 8)
    assert combined[:, :2].all() and not combined[:, 2:].any()
    dia = engine._dia_valid_mask(observation, torch.full((1, 4, 8), 2.0), None)
    assert dia[:, :2].all() and not dia[:, 2:].any()
    plain = replace(observation, invalid_mask=None)
    assert engine._photometric_mask(plain, None) is None
    assert engine._dia_valid_mask(plain, torch.full((1, 4, 8), 2.0), None).all()


def test_fusion_v2_candidates_on_invalid_pixels_are_unsupported() -> None:
    maps = {
        "depth": torch.ones(1, 4, 8),
        "alpha": torch.zeros(1, 4, 8),  # map does not cover -> "missing" admits
        "p_new": torch.zeros(1, 4, 8),
    }
    pixel = torch.tensor([[1.5, 0.5], [1.5, 3.5]])
    kwargs = dict(
        candidate_depth=torch.ones(2),
        pixel=pixel,
        supported=torch.ones(2, dtype=torch.bool),
        candidate_opacity=torch.ones(2),
        dia_selected=None,
        config=FusionV2Config(enabled=True),
    )
    codes, _ = classify_candidates(maps=maps, **kwargs)
    assert bool((codes != CODE_UNSUPPORTED).all())
    invalid = torch.zeros(1, 4, 8, dtype=torch.bool)
    invalid[:, 2:] = True
    codes, _ = classify_candidates(maps={**maps, "invalid": invalid}, **kwargs)
    assert int(codes[0]) != CODE_UNSUPPORTED and int(codes[1]) == CODE_UNSUPPORTED


# ---------------------------------------------------------------------------
# Masked metrics
# ---------------------------------------------------------------------------


def test_masked_psnr_ignores_invalid_pixels() -> None:
    target = torch.full((3, 16, 32), 0.5)
    render = target.clone()
    render[:, 12:] = 0.0  # garbage only in the operator region
    valid = torch.ones(16, 32, dtype=torch.bool)
    valid[12:] = False
    assert masked_psnr(render, target, valid) == pytest.approx(120.0)  # mse clamp 1e-12
    render[:, :12] += 0.1
    assert masked_psnr(render, target, valid) == pytest.approx(20.0, abs=1.0e-4)
    assert masked_psnr(render, target, torch.zeros(16, 32, dtype=torch.bool)) is None
    zeroed = zero_invalid_pixels(render, valid)
    assert float(zeroed[:, 12:].abs().sum()) == 0.0


def test_masked_ssim_matches_unmasked_reference_when_all_valid() -> None:
    generator = torch.Generator().manual_seed(0)
    target = torch.rand(3, 24, 48, generator=generator)
    render = (target + 0.05 * torch.randn(3, 24, 48, generator=generator)).clamp(0, 1)
    full = masked_ssim(render, target, torch.ones(24, 48, dtype=torch.bool))
    try:
        from pytorch_msssim import ssim as reference_ssim
    except ImportError:
        reference_ssim = None
    if reference_ssim is not None:
        reference = float(
            reference_ssim(render[None], target[None], data_range=1.0, size_average=True)
        )
        assert full == pytest.approx(reference, abs=1.0e-5)
    assert masked_ssim(target, target, torch.ones(24, 48, dtype=torch.bool)) == pytest.approx(1.0)
    corrupted = target.clone()
    corrupted[:, 16:] = 0.0
    valid = torch.ones(24, 48, dtype=torch.bool)
    valid[16:] = False
    # Window centres within 5 px of the invalid rows still see them; the
    # masked SSIM must strictly improve over the unmasked SSIM.
    assert masked_ssim(corrupted, target, valid) > masked_ssim(
        corrupted, target, torch.ones(24, 48, dtype=torch.bool)
    )


def test_heldout_split_reports_masked_keys_only_when_present() -> None:
    selector = HeldoutFrameSelector(enabled=True, every_n=2, offset=1)
    plain = [{"frame_id": index, "psnr": 10.0 + index, "ssim": 0.5, "lpips": 0.3} for index in range(4)]
    payload = split_image_metrics(plain, selector)
    assert "mean_masked_psnr" not in payload["train"]
    assert "masked_metric_protocol" not in payload
    masked = [
        {**record, "masked_psnr": 20.0 + record["frame_id"], "masked_ssim": 0.8, "masked_lpips": 0.1,
         "invalid_pixel_ratio": 0.2}
        for record in plain
    ]
    payload = split_image_metrics(masked, selector)
    assert payload["heldout"]["mean_masked_psnr"] == pytest.approx(22.0)
    assert payload["train"]["mean_masked_psnr"] == pytest.approx(21.0)
    assert payload["heldout"]["mean_psnr"] == pytest.approx(12.0)  # unmasked unchanged
    assert payload["train"]["mean_invalid_pixel_ratio"] == pytest.approx(0.2)
    assert "masked_metric_protocol" in payload
