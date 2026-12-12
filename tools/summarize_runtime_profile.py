#!/usr/bin/env python
"""Summarize per-window stage timings from a run's ``runtime_profile.jsonl``.

Usage::

    python tools/summarize_runtime_profile.py <run_dir | runtime_profile.jsonl> [--json]

Reads the ``window_stage_profile`` records written by the spherical-Selfi
SLAM driver (one per window, rectangular ``<stage>_ms`` keys) and prints the
mean/median milliseconds per stage, each stage's share of the per-window
stage sum, and per-frame totals (stage time divided by the number of unique
frames the windows introduced).  Timings are only GPU-accurate when the run
used ``Runtime.profile_sync_cuda: true``; always report the GPU model the run
was measured on next to these numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from system.runtime_stage_profile import (  # noqa: E402
    WINDOW_DISJOINT_STAGE_KEYS,
    WINDOW_STAGE_EVENT,
    WINDOW_STAGE_KEYS,
)

REPORT_STAGES: tuple[str, ...] = tuple(
    dict.fromkeys((*WINDOW_STAGE_KEYS, "graph_other", "window_stage_sum"))
)


def resolve_profile_path(path: Path) -> Path:
    if path.is_dir():
        candidate = path / "runtime_profile.jsonl"
        if not candidate.is_file():
            raise FileNotFoundError(f"No runtime_profile.jsonl under {path}")
        return candidate
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_records(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    windows: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            event = record.get("event")
            if event == WINDOW_STAGE_EVENT:
                windows.append(record)
            elif event == "input_frame":
                frames.append(record)
    return windows, frames


def merge_window_records(windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sum records sharing a window id (``late_update`` supplements)."""

    merged: dict[int, dict[str, Any]] = {}
    for record in windows:
        window = int(record.get("window_id", 0))
        target = merged.get(window)
        if target is None:
            merged[window] = dict(record)
            continue
        for key, value in record.items():
            if key.endswith("_ms") or key == "new_frame_count":
                target[key] = float(target.get(key, 0.0)) + float(value)
        target["cuda_synchronized"] = bool(
            target.get("cuda_synchronized", False)
        ) and bool(record.get("cuda_synchronized", False))
    return [merged[window] for window in sorted(merged)]


def summarize(
    windows: list[dict[str, Any]],
    frames: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not windows:
        raise ValueError(
            "No window_stage_profile records found; enable RuntimeProfiling "
            "and use the spherical-Selfi global backend"
        )
    windows = merge_window_records(windows)
    new_frames = sum(int(record.get("new_frame_count", 0)) for record in windows)
    stage_sum_total = sum(
        float(record.get("window_stage_sum_ms", 0.0)) for record in windows
    )
    stages: dict[str, dict[str, float]] = {}
    for stage in REPORT_STAGES:
        values = [float(record.get(f"{stage}_ms", 0.0)) for record in windows]
        total = float(sum(values))
        stages[stage] = {
            "mean_ms": float(statistics.fmean(values)),
            "median_ms": float(statistics.median(values)),
            "max_ms": float(max(values)),
            "total_ms": total,
            "per_frame_ms": total / new_frames if new_frames > 0 else float("nan"),
            "share_of_stage_sum": (
                total / stage_sum_total
                if stage in WINDOW_DISJOINT_STAGE_KEYS and stage_sum_total > 0.0
                else float("nan")
            ),
        }
    summary: dict[str, Any] = {
        "windows": len(windows),
        "unique_frames": new_frames,
        "cuda_synchronized": all(
            bool(record.get("cuda_synchronized", False)) for record in windows
        ),
        "stage_sum_per_frame_ms": (
            stage_sum_total / new_frames if new_frames > 0 else float("nan")
        ),
        "stages": stages,
    }
    if frames:
        wall = [float(record.get("total_sec", 0.0)) for record in frames]
        summary["input_frame_wall"] = {
            "frames": len(wall),
            "mean_ms": 1000.0 * float(statistics.fmean(wall)),
            "median_ms": 1000.0 * float(statistics.median(wall)),
            "total_s": float(sum(wall)),
        }
    return summary


def format_table(summary: dict[str, Any]) -> str:
    lines = [
        f"windows={summary['windows']} unique_frames={summary['unique_frames']} "
        f"cuda_synchronized={summary['cuda_synchronized']}",
        f"{'stage':<26}{'mean_ms':>11}{'median_ms':>11}{'max_ms':>11}"
        f"{'ms/frame':>11}{'share':>8}",
    ]
    for stage, values in summary["stages"].items():
        share = values["share_of_stage_sum"]
        share_text = "" if share != share else f"{100.0 * share:7.1f}%"
        lines.append(
            f"{stage:<26}{values['mean_ms']:>11.1f}{values['median_ms']:>11.1f}"
            f"{values['max_ms']:>11.1f}{values['per_frame_ms']:>11.1f}{share_text:>8}"
        )
    lines.append(
        f"stage sum per frame: {summary['stage_sum_per_frame_ms']:.1f} ms"
    )
    wall = summary.get("input_frame_wall")
    if wall:
        lines.append(
            "driver wall per input frame: "
            f"mean {wall['mean_ms']:.1f} ms, median {wall['median_ms']:.1f} ms, "
            f"total {wall['total_s']:.1f} s over {wall['frames']} frames"
        )
    if not summary["cuda_synchronized"]:
        lines.append(
            "note: Runtime.profile_sync_cuda was false; asynchronous CUDA work "
            "may be attributed to a later stage"
        )
    return "\n".join(lines)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, float) and value != value:
        return None
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path, help="run directory or runtime_profile.jsonl")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = parser.parse_args(argv)
    profile_path = resolve_profile_path(args.path)
    windows, frames = load_records(profile_path)
    summary = summarize(windows, frames)
    summary["profile_path"] = str(profile_path)
    if args.json:
        print(json.dumps(_json_safe(summary), indent=2))
    else:
        print(f"profile: {profile_path}")
        print(format_table(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
