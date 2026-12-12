#!/usr/bin/env python3
"""Replay keyframe gating on a sequence without running SLAM (K0 evaluation).

Runs only the keyframe decision of ``SphericalSelfiRuntime.keyframes`` (depth-
free SuperPoint + SphereGlue against the last keyframe) over the frames of a
run config and reports:

* keyframe ratio, gap histogram and decision reasons;
* with ground-truth poses: translation baseline and rotation between
  consecutive keyframes, and the baseline relative to the median GT step;
* matching / decision time per frame.

    python tools/replay_keyframe_gate.py --config RUN_CONFIG.yaml \\
        --keyframes '{"mode": "parallax", "parallax_deg": 2.0}' --out replay.json

The run config is a resolved SLAM config (e.g. a prepared formal run); its
``SphericalSelfiRuntime.local_ba.matching`` block (SuperPoint/SphereGlue
checkpoints, ``full_resolution_keypoints``) defines the detector exactly as in
the frontend.  Non-keyframe poses need window depth and are not replayed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Iterable

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.spherical_selfi.keyframe_gate import (  # noqa: E402
    GateFeatures,
    KeyframeScheduler,
    merge_keyframe_config,
    so3_log,
)


def replay(
    frames: Iterable[Any],
    *,
    keyframe_config: dict[str, Any],
    extract: Callable[[Any], GateFeatures | None],
    match: Callable[[GateFeatures, GateFeatures], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None,
    is_heldout: Callable[[int], bool] | None = None,
    gt_pose: Callable[[Any], torch.Tensor | None] | None = None,
) -> dict[str, Any]:
    """Run only the keyframe decisions over ``frames`` and summarize them."""

    config = merge_keyframe_config(keyframe_config)
    scheduler = KeyframeScheduler(config, is_heldout=is_heldout)
    decisions: list[dict[str, Any]] = []
    poses: dict[int, torch.Tensor] = {}
    seconds: list[float] = []
    for frame in frames:
        frame_id = int(frame.frame_id)
        started = time.perf_counter()
        features = extract(frame) if scheduler.mode == "parallax" else None
        decision = scheduler.decide(frame_id, features, match if features is not None else None)
        seconds.append(time.perf_counter() - started)
        decisions.append(decision.diagnostics())
        pose = None if gt_pose is None else gt_pose(frame)
        if pose is not None:
            poses[frame_id] = torch.as_tensor(pose).double()
        # Keep memory bounded: only the last keyframe acts as a host here.
        scheduler.pending.clear()
        scheduler.prune_hosts(keep_last=1)
    keyframes = list(scheduler.keyframe_ids)
    frames_total = len(decisions)
    gaps = [b - a for a, b in zip(keyframes, keyframes[1:])]
    histogram: dict[str, int] = {}
    for gap in gaps:
        histogram[str(gap)] = histogram.get(str(gap), 0) + 1
    reasons: dict[str, int] = {}
    for item in decisions:
        reasons[item["reason"]] = reasons.get(item["reason"], 0) + 1
    summary: dict[str, Any] = {
        "keyframe_config": config,
        "frames": frames_total,
        "keyframes": len(keyframes),
        "keyframe_ratio": (len(keyframes) / frames_total) if frames_total else 0.0,
        "window_count_ratio_vs_all_frames": (len(keyframes) / frames_total) if frames_total else 0.0,
        "gap_histogram": dict(sorted(histogram.items(), key=lambda item: int(item[0]))),
        "reasons": reasons,
        "mean_decision_ms": 1000.0 * sum(seconds) / max(1, len(seconds)),
        "keyframe_ids": keyframes,
        "decisions": decisions,
    }
    ordered = sorted(poses)
    if len(ordered) >= 2:
        steps = [float((poses[b][:3, 3] - poses[a][:3, 3]).norm()) for a, b in zip(ordered, ordered[1:])]
        median_step = sorted(steps)[len(steps) // 2]
        kf = [frame for frame in keyframes if frame in poses]
        baselines = [float((poses[b][:3, 3] - poses[a][:3, 3]).norm()) for a, b in zip(kf, kf[1:])]
        rotations = [
            math.degrees(float(so3_log(poses[a][:3, :3].T @ poses[b][:3, :3]).norm())) for a, b in zip(kf, kf[1:])
        ]
        if baselines:
            summary["gt"] = {
                "median_frame_step": median_step,
                "median_keyframe_baseline": sorted(baselines)[len(baselines) // 2],
                "max_keyframe_baseline": max(baselines),
                "median_keyframe_baseline_in_frame_steps": (
                    sorted(baselines)[len(baselines) // 2] / median_step if median_step > 0 else float("nan")
                ),
                "median_keyframe_rotation_deg": sorted(rotations)[len(rotations) // 2],
            }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--keyframes", type=str, default='{"mode": "parallax"}', help="JSON keyframes config")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    from frontend.pano_droid.dataset import InvalidRegionMaskConfig, load_erp_image
    from frontend.pano_droid.interfaces import ensure_chw_image
    from models.spherical_selfi_gaussian_head import erp_bilinear_resize
    from models.sphereglue_local_ba import SphereGlueLocalBAMatcher
    from system.heldout_eval import HeldoutFrameSelector
    from system.pano_droid_gs_slam import iter_sequence_frames, load_config

    config = load_config(args.config)
    runtime = dict(config.get("SphericalSelfiRuntime", {}) or {})
    matching = dict(dict(runtime.get("local_ba", {}) or {}).get("matching", {}) or {})
    keyframe_config = json.loads(args.keyframes)
    matcher = SphereGlueLocalBAMatcher(matching, device=args.device)
    full_resolution = bool(matching.get("full_resolution_keypoints", False))
    max_width = int(matching.get("full_resolution_max_width", 0) or 0)
    invalid_enabled = bool(InvalidRegionMaskConfig.from_config(config).enabled)
    selector = HeldoutFrameSelector.from_config(config)

    def detector_image(frame: Any) -> torch.Tensor:
        if full_resolution and frame.meta and frame.meta.get("path"):
            image = load_erp_image(str(frame.meta["path"]), resize=None)
            if max_width and int(image.shape[-1]) > max_width:
                image = erp_bilinear_resize(image.unsqueeze(0), (max_width // 2, max_width))[0]
            return image
        return ensure_chw_image(frame.image).float()

    def extract(frame: Any) -> GateFeatures:
        image = detector_image(frame)
        invalid = None
        if invalid_enabled and frame.meta and frame.meta.get("invalid_mask") is not None:
            invalid = torch.as_tensor(frame.meta["invalid_mask"]).bool()
        with torch.inference_mode():
            sparse = matcher.extract_keypoints(image, invalid_mask=invalid)
        return GateFeatures(
            keypoints_xy=sparse.keypoints_xy,
            descriptors=sparse.descriptors,
            scores=sparse.scores,
            bearing=sparse.bearing.cpu(),
            keypoint_hw=tuple(int(v) for v in sparse.keypoint_hw),
        )

    def match(first: GateFeatures, second: GateFeatures):
        height, width = first.keypoint_hw
        with torch.inference_mode():
            a, b, c = matcher.match_sparse_keypoints(
                first.keypoints_xy, first.descriptors, first.scores,
                second.keypoints_xy, second.descriptors, second.scores,
                height=int(height), width=int(width),
            )
        return a.cpu(), b.cpu(), c.cpu()

    def frames() -> Iterable[Any]:
        for index, frame in enumerate(iter_sequence_frames(config)):
            if args.max_frames is not None and index >= int(args.max_frames):
                break
            selector.register(int(frame.frame_id))
            yield frame

    summary = replay(
        frames(),
        keyframe_config=keyframe_config,
        extract=extract,
        match=match,
        is_heldout=selector.is_heldout if selector.enabled else None,
        gt_pose=lambda frame: (frame.meta or {}).get("gt_c2w"),
    )
    summary["config"] = str(args.config)
    text = json.dumps({key: value for key, value in summary.items() if key != "decisions"}, indent=2)
    if args.out is not None:
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
