"""Unit tests for panoramic bag-of-words loop closure and the chi-square gate.

Everything uses tiny random vocabularies and synthetic keypoints: no dataset,
no SuperPoint/SphereGlue checkpoint.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from backend.pano_gs.mapper import PanoGaussianMap
from backend.pano_gs.spherical_selfi_global import (
    SphericalSelfiGlobalBackend,
    chi_square_quantile,
)
from frontend.spherical_selfi.bow_place_recognition import (
    BowVerificationConfig,
    BowVocabulary,
    InvertedIndex,
    PanoramaBowPlaceRecognizer,
    bow_vector,
    l1_score,
    sim3_ransac,
    verify_bow_keyframes,
    yaw_consistency,
)
from frontend.spherical_selfi.panorama_loop import (
    PanoramaLoopDetector,
    spherical_coverage_bins,
)
from frontend.spherical_selfi.window_packet import LoopKeypointSet
from geometry.panorama_loop_contracts import (
    DenseSphericalLoopMeasurement,
    LoopPoseMeasurement,
    PanoramaLoopVerification,
)
from geometry.sim3 import sim3_components, sim3_exp, sim3_from_components, sim3_inverse
from geometry.spherical_erp import unit_ray_to_erp_pixel

HEIGHT, WIDTH = 64, 128
DIM = 16


def _clustered_descriptors(centers: torch.Tensor, per_center: int, noise: float, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    value = centers.repeat_interleave(per_center, dim=0)
    value = value + noise * torch.randn(value.shape, generator=generator)
    return F.normalize(value, dim=-1)


@pytest.fixture(scope="module")
def word_centers() -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return F.normalize(torch.randn(64, DIM, generator=generator), dim=-1)


@pytest.fixture(scope="module")
def vocabulary(word_centers: torch.Tensor) -> BowVocabulary:
    training = _clustered_descriptors(word_centers, 20, 0.02, seed=1)
    image_index = torch.arange(training.shape[0]) % 32
    return BowVocabulary.train(
        training,
        branching=4,
        depth=3,
        iterations=8,
        seed=0,
        idf_descriptors=training,
        idf_image_index=image_index,
    )


def test_vocabulary_round_trip_and_quantization(vocabulary: BowVocabulary, word_centers, tmp_path: Path) -> None:
    assert vocabulary.num_words <= 4**3
    assert vocabulary.descriptor_dim == DIM
    assert torch.isfinite(vocabulary.word_idf).all()
    words = vocabulary.transform(word_centers)
    # Distinct, well-separated clusters map to (mostly) distinct words.
    assert int(torch.unique(words).numel()) >= 48
    path = vocabulary.save(tmp_path / "vocabulary.npz")
    loaded = BowVocabulary.load(path)
    torch.testing.assert_close(loaded.centers, vocabulary.centers)
    torch.testing.assert_close(loaded.word_idf, vocabulary.word_idf)
    assert torch.equal(loaded.transform(word_centers), words)
    with pytest.raises(FileNotFoundError, match="train_bow_vocabulary"):
        BowVocabulary.load(tmp_path / "missing.npz")


def test_l1_score_inverted_index_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    idf = rng.uniform(0.5, 2.0, size=200)
    vectors = [bow_vector(rng.integers(0, 200, size=60), idf) for _ in range(30)]
    index = InvertedIndex(200)
    for vector in vectors:
        index.add(vector)
    query = bow_vector(rng.integers(0, 200, size=60), idf)
    scores, visited = index.score(query)
    dense_query = np.zeros(200)
    dense_query[query[0]] = query[1]
    for document, vector in enumerate(vectors):
        dense = np.zeros(200)
        dense[vector[0]] = vector[1]
        expected = 1.0 - 0.5 * np.abs(dense - dense_query).sum()
        assert scores[document] == pytest.approx(expected, abs=1.0e-6)
        assert l1_score(query, vector) == pytest.approx(expected, abs=1.0e-6)
    assert 0 < visited < 30 * 60
    index.truncate(10)
    truncated, _ = index.score(query)
    assert truncated.shape == (10,)
    np.testing.assert_allclose(truncated, scores[:10], atol=1.0e-6)


def test_solid_angle_term_frequency_downweights_polar_keypoints() -> None:
    idf = np.ones(2)
    words = np.array([0, 1])
    equator, pole = 1.0, math.cos(math.radians(80.0))
    plain = bow_vector(words, idf)
    weighted = bow_vector(words, idf, np.array([equator, pole]))
    assert plain[1].tolist() == pytest.approx([0.5, 0.5])
    assert weighted[1][0] / weighted[1][1] == pytest.approx(equator / pole, rel=1.0e-5)


def _place_keyframe_inputs(
    word_centers, place: int, *, yaw_columns: int = 0, count: int = 160, seed: int = 0, word_band: int = 10
):
    """Keypoints of a synthetic place: fixed word/bearing layout, yaw-rotatable."""

    generator = torch.Generator().manual_seed(1000 + place)
    # Each place uses its own band of 10 words; places >= 2 apart share none.
    words = (6 * place + torch.randint(0, word_band, (count,), generator=generator)) % word_centers.shape[0]
    xy = torch.stack(
        [
            torch.rand(count, generator=generator) * (WIDTH - 1),
            8.0 + torch.rand(count, generator=generator) * (HEIGHT - 17),
        ],
        dim=-1,
    )
    xy[:, 0] = torch.remainder(xy[:, 0] + float(yaw_columns), float(WIDTH))
    noise = torch.Generator().manual_seed(seed)
    descriptors = F.normalize(word_centers[words] + 0.01 * torch.randn(count, DIM, generator=noise), dim=-1)
    return xy, descriptors, torch.rand(count, generator=noise) + 0.5


def _encode(recognizer, word_centers, window_id: int, place: int, *, yaw_columns: int = 0, seed: int = 0, **kwargs):
    xy, descriptors, scores = _place_keyframe_inputs(
        word_centers, place, yaw_columns=yaw_columns, seed=seed, **kwargs
    )
    return recognizer.encode(
        window_id=window_id,
        frame_index=0,
        frame_id=2 * window_id,
        keypoints_xy=xy,
        descriptors=descriptors,
        scores=scores,
        image_size=(HEIGHT, WIDTH),
        depth_map=torch.full((HEIGHT, WIDTH), 3.0),
        local_pose=torch.eye(4),
    )


def test_panoramic_bow_vector_is_yaw_invariant(vocabulary, word_centers) -> None:
    recognizer = PanoramaBowPlaceRecognizer(vocabulary, yaw_check=True)
    original = _encode(recognizer, word_centers, 0, place=3, count=40, word_band=64)
    rotated = _encode(recognizer, word_centers, 1, place=3, yaw_columns=40, count=40, word_band=64)
    assert l1_score(original.vector, rotated.vector) == pytest.approx(1.0, abs=1.0e-6)
    fraction, offset = yaw_consistency(rotated, original, bins=32)
    # Repeated words add cross-pair noise; chance level is ~3/32.
    assert fraction > 0.5
    expected = 2.0 * math.pi * 40.0 / WIDTH
    assert abs((offset - expected + math.pi) % (2.0 * math.pi) - math.pi) < 2.0 * math.pi / 32 * 1.5


def test_recognizer_islands_eta_normalization_and_temporal_consistency(vocabulary, word_centers) -> None:
    recognizer = PanoramaBowPlaceRecognizer(
        vocabulary,
        min_normalized_score=0.3,
        min_reference_score=0.1,
        temporal_consistency=1,
        island_max_gap=2,
    )
    # Trajectory: places 0..9 (two windows per place), then revisit place 2.
    places = [value // 2 for value in range(20)] + [2, 2, 2, 3]
    returned = []
    for window_id, place in enumerate(places):
        record = _encode(recognizer, word_centers, window_id, place, yaw_columns=7 * window_id, seed=window_id)
        candidates, stats = recognizer.query(record, eligible_documents=max(0, window_id - 5), max_candidates=3)
        returned.append((window_id, candidates, stats))
        recognizer.add(record)
    # Before the revisit no old island is consistent / similar enough.
    assert all(not candidates for window_id, candidates, _ in returned[:20])
    # Jump into the revisit: the previous keyframe (place 9) shares no words,
    # so DBoW2's eta normalisation has no reference and the query is skipped.
    assert returned[20][2]["skipped"] == "reference_score_too_small"
    # Next window: island found but temporal consistency not yet met.
    assert returned[21][2]["islands"] >= 1
    assert not returned[21][1]
    assert returned[21][2]["rejected_temporal_consistency"] >= 1
    # Third revisit window: consistent island at the place-2 windows.
    candidates = returned[22][1]
    assert candidates and candidates[0].window_id in {4, 5}
    assert candidates[0].island[0] <= 4 and candidates[0].island[1] >= 5
    assert candidates[0].normalized_score >= 0.3
    assert candidates[0].temporal_consistency == 1
    state = recognizer.state()
    recognizer.add(_encode(recognizer, word_centers, 99, 7))
    recognizer.restore(state)
    assert len(recognizer.keyframes) == state["num_documents"]
    assert recognizer.index.num_documents == state["num_documents"]


def test_sim3_ransac_recovers_transform_with_outliers() -> None:
    generator = torch.Generator().manual_seed(3)
    target = torch.randn(200, 3, generator=generator, dtype=torch.float64) * 2.0
    truth = sim3_from_components(
        torch.tensor(1.3, dtype=torch.float64),
        sim3_exp(torch.tensor([0, 0, 0, 0.2, -0.4, 0.3, 0.0], dtype=torch.float64))[:3, :3],
        torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64),
    )
    scale, rotation, translation = sim3_components(truth)
    source = scale * target @ rotation.T + translation
    outliers = torch.arange(0, 200, 3)
    source[outliers] += torch.randn(outliers.numel(), 3, generator=generator, dtype=torch.float64) * 3.0
    depth = source.norm(dim=-1)
    transform, inliers, _ = sim3_ransac(
        target, source, torch.ones(200, dtype=torch.float64), depth,
        threshold_ratio=0.02, iterations=128, seed=1,
    )
    torch.testing.assert_close(transform, truth, atol=1.0e-6, rtol=1.0e-6)
    expected = torch.ones(200, dtype=torch.bool)
    expected[outliers] = False
    assert int((inliers == expected).sum()) >= 195


def _scene_keyframes(recognizer: PanoramaBowPlaceRecognizer, relative: torch.Tensor, *, shuffle_target: bool = False):
    """Two panoramas of one 3-D point set related by ``relative`` (target->source)."""

    generator = torch.Generator().manual_seed(5)
    count = 300
    direction = F.normalize(torch.randn(count, 3, generator=generator), dim=-1)
    direction[:, 1] = direction[:, 1].clamp(-0.8, 0.8)
    direction = F.normalize(direction, dim=-1)
    distance = 2.0 + 3.0 * torch.rand(count, generator=generator)
    source_points = direction * distance[:, None]
    descriptors = F.normalize(torch.randn(count, DIM, generator=generator), dim=-1)
    scale, rotation, translation = sim3_components(relative)
    target_points = ((source_points - translation) @ rotation) / scale
    target_depth_value = target_points.norm(dim=-1)

    def make(window_id: int, points: torch.Tensor, desc: torch.Tensor):
        ray = F.normalize(points, dim=-1)
        uv = unit_ray_to_erp_pixel(ray, HEIGHT, WIDTH)
        xy = uv - 0.5
        record = recognizer.encode(
            window_id=window_id,
            frame_index=0,
            frame_id=2 * window_id,
            keypoints_xy=xy,
            descriptors=desc,
            scores=torch.ones(count),
            image_size=(HEIGHT, WIDTH),
            depth_map=torch.full((HEIGHT, WIDTH), 1.0),
            local_pose=torch.eye(4),
        )
        record.depth = points.norm(dim=-1).float()  # exact per-keypoint depth
        return record

    target_desc = descriptors[torch.randperm(count, generator=generator)] if shuffle_target else descriptors
    return make(0, source_points, descriptors), make(9, target_points, target_desc), target_depth_value


def test_bow_verification_accepts_true_loop_and_rejects_wrong_matches(vocabulary) -> None:
    # The vocabulary's descriptor dim is DIM; verification uses raw descriptors.
    recognizer = PanoramaBowPlaceRecognizer(vocabulary)
    truth = sim3_from_components(
        torch.tensor(1.2),
        sim3_exp(torch.tensor([0, 0, 0, 0.0, 0.9, 0.0, 0.0]))[:3, :3],
        torch.tensor([0.4, 0.0, -0.3]),
    )
    source, target, _ = _scene_keyframes(recognizer, truth)
    config = BowVerificationConfig(matcher="mnn", min_matches=32, min_inliers=24, ransac_iterations=128)
    result = verify_bow_keyframes(
        source, target, config=config, keypoint_matcher=None, retrieval_score=0.8,
        depth_factor_weight=0.1, s2_huber_delta_deg=1.0, loop_dcs_phi=25.0,
        coverage_fn=spherical_coverage_bins,
    )
    assert result.accepted, result.reason
    assert result.factor is not None and result.factor.kind == "sim3"
    torch.testing.assert_close(result.factor.measurement_target_to_source, truth, atol=2.0e-2, rtol=2.0e-2)
    assert result.metadata["solid_angle_inlier_ratio"] > 0.9
    assert len(result.dense_factors) == 1
    dense = result.dense_factors[0]
    assert dense.source == 0 and dense.target == 9 and dense.use_depth
    assert float(dense.factor_weight.mean()) == pytest.approx(1.0, rel=1.0e-4)

    wrong_source, wrong_target, _ = _scene_keyframes(recognizer, truth, shuffle_target=True)
    rejected = verify_bow_keyframes(
        wrong_source, wrong_target, config=BowVerificationConfig(matcher="mnn", mnn_min_cosine=-1.0, mnn_max_ratio=1.0),
        keypoint_matcher=None, retrieval_score=0.8, depth_factor_weight=0.1,
        s2_huber_delta_deg=1.0, loop_dcs_phi=25.0, coverage_fn=spherical_coverage_bins,
    )
    assert not rejected.accepted
    with pytest.raises(RuntimeError, match="SphereGlue"):
        verify_bow_keyframes(
            source, target, config=BowVerificationConfig(matcher="sphereglue"), keypoint_matcher=None,
            retrieval_score=0.8, depth_factor_weight=0.1, s2_huber_delta_deg=1.0,
            loop_dcs_phi=25.0, coverage_fn=spherical_coverage_bins,
        )


def _fake_packet(window_id: int, xy, descriptors, scores, depth: float = 3.0):
    keypoints = LoopKeypointSet(
        frame_index=0, keypoints_xy=xy, descriptors=descriptors.half(), scores=scores, image_size=(HEIGHT, WIDTH),
    )
    return SimpleNamespace(
        window_id=window_id,
        frame_ids=(2 * window_id, 2 * window_id + 1, 2 * window_id + 2, 2 * window_id + 3),
        loop_keypoints=keypoints,
        local_poses_c2w=torch.eye(4).repeat(4, 1, 1),
        observation=SimpleNamespace(refined_depth=torch.full((1, 4, 1, HEIGHT, WIDTH), depth)),
    )


def test_detector_bow_path_retrieves_verifies_and_reports_statistics(vocabulary, word_centers) -> None:
    # eta-normalisation is covered above; here raw L1 scores keep it simple.
    recognizer = PanoramaBowPlaceRecognizer(
        vocabulary, temporal_consistency=0, min_normalized_score=0.5, eta_normalization=False
    )
    calls = []

    def matcher(source: LoopKeypointSet, target: LoopKeypointSet):
        calls.append((source.count, target.count))
        # Same synthetic place -> identical layouts up to yaw: match by index.
        index = torch.arange(min(source.count, target.count))
        return index, index, torch.ones(index.numel())

    detector = PanoramaLoopDetector(
        exclude_recent_windows=3,
        min_matches=8,
        retrieval_method="bow",
        bow_recognizer=recognizer,
        bow_verification={"matcher": "sphereglue", "min_matches": 16, "min_inliers": 16, "min_inlier_ratio": 0.3},
        keypoint_matcher=matcher,
        loop_dcs_phi=25.0,
    )
    places = list(range(8)) + [1]
    results = None
    for window_id, place in enumerate(places):
        xy, descriptors, scores = _place_keyframe_inputs(word_centers, place, yaw_columns=0, seed=window_id)
        packet = _fake_packet(window_id, xy, descriptors, scores)
        results = detector.detect(packet)
        stats = detector.last_detection_stats
        assert stats["method"] == "bow"
        assert stats["retrieval_ms"] >= 0.0
        detector.add(packet)
    assert results is not None and results
    accepted = [value for value in results if value.accepted]
    assert accepted and accepted[0].source_window_id == 1 and accepted[0].target_window_id == 8
    assert accepted[0].metadata["retrieval_method"] == "bow"
    assert stats["retrieved"] >= 1 and stats["verified"] == 1
    assert calls
    # Records were lifted from the full packet and kept in sync with memory.
    assert len(detector.bow.keyframes) == len(detector.memory) == len(places)
    state = detector.bow_state()
    detector.add(_fake_packet(50, *_place_keyframe_inputs(word_centers, 5)))
    detector.memory.pop()
    detector.restore_bow_state(state)
    assert len(detector.bow.keyframes) == len(places)


def test_detector_bow_requires_vocabulary_and_keypoints(vocabulary) -> None:
    with pytest.raises(ValueError, match="vocabulary"):
        PanoramaLoopDetector(retrieval_method="bow")
    detector = PanoramaLoopDetector(retrieval_method="bow", bow_recognizer=PanoramaBowPlaceRecognizer(vocabulary))
    packet = SimpleNamespace(window_id=0, loop_keypoints=None)
    with pytest.raises(RuntimeError, match="loop_keypoints"):
        detector.detect(packet)
    with pytest.raises(ValueError, match="retrieval.method"):
        PanoramaLoopDetector(retrieval_method="netvlad")


def test_bow_query_cost_is_milliseconds_for_thousands_of_keyframes() -> None:
    """Inverted-index query latency with a realistic 10^4-word Zipf vocabulary."""

    rng = np.random.default_rng(0)
    words = 10_000
    idf = rng.uniform(1.0, 6.0, size=words)
    probability = 1.0 / np.arange(1, words + 1) ** 0.8
    probability /= probability.sum()
    index = InvertedIndex(words)
    for _ in range(3000):
        index.add(bow_vector(rng.choice(words, size=1024, p=probability), idf))
    queries = [bow_vector(rng.choice(words, size=1024, p=probability), idf) for _ in range(20)]
    start = time.perf_counter()
    for query in queries:
        index.score(query)
    per_query_ms = 1000.0 * (time.perf_counter() - start) / len(queries)
    # Generous CI bound; the measured value is reported in the PR notes.
    assert per_query_ms < 200.0


def test_chi_square_quantile_matches_reference_values() -> None:
    assert chi_square_quantile(0.99, 7) == pytest.approx(18.475, rel=5.0e-3)
    assert chi_square_quantile(0.99, 6) == pytest.approx(16.812, rel=5.0e-3)
    assert chi_square_quantile(0.95, 7) == pytest.approx(14.067, rel=5.0e-3)


def test_backend_loop_defaults_are_legacy_and_bow_requires_vocabulary() -> None:
    backend = SphericalSelfiGlobalBackend(PanoGaussianMap(config={}, device="cpu"), config={"enabled": True})
    assert backend.loop_commit_gate == "legacy"
    assert backend.loop_detector.retrieval_method == "descriptor"
    assert backend.loop_detector.bow is None
    assert backend.loop_allow_intra_submap is False
    with pytest.raises(ValueError, match="vocabulary_path"):
        SphericalSelfiGlobalBackend(
            PanoGaussianMap(config={}, device="cpu"),
            config={"enabled": True, "loop_closure": {"retrieval": {"method": "bow"}}},
        )
    with pytest.raises(ValueError, match="commit_gate"):
        SphericalSelfiGlobalBackend(
            PanoGaussianMap(config={}, device="cpu"),
            config={"enabled": True, "robust_loop": {"commit_gate": "ratio"}},
        )


def test_backend_builds_bow_detector_from_config(vocabulary, tmp_path: Path) -> None:
    path = vocabulary.save(tmp_path / "vocab.npz")
    backend = SphericalSelfiGlobalBackend(
        PanoGaussianMap(config={}, device="cpu"),
        config={
            "enabled": True,
            "loop_closure": {
                "retrieval": {"method": "hybrid"},
                "bow": {"vocabulary_path": str(path), "temporal_consistency": 2, "yaw_check": {"enabled": True}},
                "bow_verification": {"matcher": "mnn", "min_inliers": 20},
            },
            "robust_loop": {"mode": "dcs", "commit_gate": "chi2", "chi2": {"probability": 0.95}},
        },
    )
    detector = backend.loop_detector
    assert detector.retrieval_method == "hybrid"
    assert detector.bow is not None and detector.bow.temporal_consistency == 2 and detector.bow.yaw_check
    assert detector.bow_verification.matcher == "mnn" and detector.bow_verification.min_inliers == 20
    assert backend.loop_commit_gate == "chi2"
    assert backend.loop_chi2_probability == pytest.approx(0.95)
    with pytest.raises(ValueError, match="Unknown"):
        BowVerificationConfig.from_config({"bogus": 1})


# ---------------------------------------------------------------------------
# Backend chi-square commit gate and same-submap loops (hierarchical graph)
# ---------------------------------------------------------------------------


def _hierarchical_backend(robust_loop: dict) -> SphericalSelfiGlobalBackend:
    return SphericalSelfiGlobalBackend(
        PanoGaussianMap(config={}, device="cpu"),
        config={
            "enabled": True,
            "global_graph": {
                "node_mode": "chunk_first_stride",
                "expected_overlap_frames": 2,
                "optimization_trigger": "loop_only",
                "optimization_start_nodes": 6,
                "min_depth": 0.05,
                "max_depth": 20.0,
                "min_match_cosine": 0.2,
                "max_match_entropy": 1.0,
                "chunk_stride": {"target_index": 2, "holdout_stride": 5, "irls_iterations": 5},
                "skip_edge": {"enabled": False},
            },
            "voxel_fusion": {"voxel_sizes": [0.04, 0.08, 0.16, 0.32]},
            "hierarchical_submaps": {
                "enabled": True,
                "windows_per_submap": 5,
                "shared_boundary_nodes": 1,
            },
            "robust_loop": {"mode": "dcs", "dcs_phi": 25.0, "transactional": True, **robust_loop},
            "map_optimization": {"steps_per_window": 0, "final_steps": 0},
        },
    )


def _intra_submap_verification(backend, translation_error: float) -> PanoramaLoopVerification:
    source = backend.graph.transform(backend.window_anchor_nodes[0])
    target = backend.graph.transform(backend.window_anchor_nodes[2])
    measurement = sim3_inverse(source) @ target
    measurement = measurement.clone()
    measurement[0, 3] += float(translation_error)
    generator = torch.Generator().manual_seed(4)
    bearing = F.normalize(torch.randn(128, 3, generator=generator), dim=-1)
    dense = DenseSphericalLoopMeasurement(
        source=0,
        target=2,
        source_local_pose=torch.eye(4),
        target_local_pose=torch.eye(4),
        source_bearing=bearing,
        target_bearing=bearing.clone(),
        source_depth=torch.full((128,), 2.0),
        target_depth=torch.full((128,), 2.0),
        factor_weight=torch.ones(128),
        use_depth=True,
        edge_type="loop_dense_spherical",
        dcs_phi=25.0,
    )
    return PanoramaLoopVerification(
        accepted=True,
        factor=LoopPoseMeasurement(
            kind="sim3", source=0, target=2,
            measurement_target_to_source=measurement,
            information_diag=torch.ones(7) * 64.0,
            edge_type="loop", dcs_phi=25.0,
        ),
        source_window_id=0, target_window_id=2, retrieval_score=1.0,
        yaw_shift_columns=0, num_matches=128, inlier_ratio=1.0, residual=0.0,
        reason="synthetic_intra_submap_loop", dense_factors=(dense,),
    )


def _run_intra_submap_case(robust_loop: dict, translation_error: float):
    from tests.test_spherical_selfi_global_backend import _attach_identity_stride_matches, _packet

    backend = _hierarchical_backend(robust_loop)
    packets = [
        _packet(window, torch.eye(4).repeat(4, 1, 1), tuple(range(2 * window, 2 * window + 4)), height=32, width=64)
        for window in range(3)
    ]
    for packet in packets[:2]:
        _attach_identity_stride_matches(packet)
        backend.process_packet(packet)
    _attach_identity_stride_matches(packets[2])
    holder = {}

    def detect(packet):
        holder["verification"] = _intra_submap_verification(backend, translation_error)
        return [holder["verification"]]

    backend.loop_detector.detect = detect
    result = backend.process_packet(packets[2])
    return backend, result, holder["verification"]


def test_same_submap_loop_is_rejected_by_default_and_committed_with_flag() -> None:
    _, legacy_result, legacy = _run_intra_submap_case({}, 0.0)
    assert legacy_result.loop_accepted == 0
    assert legacy.reason == "intra_submap_or_missing_loop_measurement"
    assert legacy_result.diagnostics["loop_statistics"]["committed"] == 0

    backend, result, verification = _run_intra_submap_case(
        {"commit_gate": "chi2", "allow_intra_submap_loops": True}, 0.0
    )
    assert result.loop_accepted == 1, verification.reason
    transaction = verification.metadata["graph_transaction"]
    assert transaction["commit_gate"] == "chi2"
    assert transaction["intra_submap_loop"] is True
    loop = transaction["chi2"]["loops"][0]
    assert loop["chi_square_ok"] and loop["chi_square"] < loop["chi_square_threshold"]
    assert verification.metadata["path_consistency"]["window_gap"] == 2
    assert result.diagnostics["loop_statistics"]["committed"] == 1
    assert result.diagnostics["loop_statistics"]["commit_gate"] == "chi2"
    assert any(getattr(edge, "edge_type", "") == "loop_dense_spherical" for edge in backend.graph.edges)


def test_chi2_gate_rejects_inconsistent_loop_and_rolls_back() -> None:
    backend, result, verification = _run_intra_submap_case(
        {"commit_gate": "chi2", "allow_intra_submap_loops": True}, 0.8
    )
    assert result.loop_accepted == 0
    assert verification.reason == "loop_transaction_rejected"
    loop = verification.metadata["graph_transaction"]["chi2"]["loops"][0]
    assert not (loop["chi_square_ok"] and loop["dense_ok"])
    assert not any(getattr(edge, "edge_type", "") == "loop_dense_spherical" for edge in backend.graph.edges)




def test_exported_loop_keypoints_carry_the_detector_image_size() -> None:
    """Keypoints are pixels of the SuperPoint image (full resolution), not of the
    packet observation grid; using the packet size scrambled every BoW bearing
    and collapsed the loop Sim(3) scale to a constant ~0.005 on Holo360D."""

    from types import SimpleNamespace

    import torch

    from frontend.spherical_selfi.runtime import SphericalSelfiWindowFrontend

    anchor = SimpleNamespace(
        keypoints_xy=torch.tensor([[2871.0, 1381.0], [10.0, 20.0]]),
        descriptors=torch.randn(2, 256),
        scores=torch.ones(2),
        keypoint_hw=(1440, 2880),
    )
    frontend = SimpleNamespace(
        loop_keypoints_enabled=True,
        sphereglue_local_ba_matcher=SimpleNamespace(last_frame_features=[anchor]),
    )
    exported = SphericalSelfiWindowFrontend._export_loop_keypoints(frontend, (504, 1008))
    assert exported.image_size == (1440, 2880)
    anchor.keypoint_hw = None
    legacy = SphericalSelfiWindowFrontend._export_loop_keypoints(frontend, (504, 1008))
    assert legacy.image_size == (504, 1008)
