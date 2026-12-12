from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from system.runtime_stage_profile import (
    WINDOW_STAGE_EVENT,
    WINDOW_STAGE_KEYS,
    WindowStageProfiler,
    measure_stage,
)
from tools.summarize_runtime_profile import (
    format_table,
    load_records,
    main as summarize_main,
    summarize,
)


def test_measure_stage_is_noop_without_profiler() -> None:
    with measure_stage(None, 0, "pager"):
        value = 1
    assert value == 1


def test_window_records_are_rectangular_and_derive_graph_other() -> None:
    profiler = WindowStageProfiler()
    profiler.set_window_frames(0, [0, 1, 2, 3])
    profiler.set_window_frames(1, [2, 3, 4, 5])
    profiler.add(0, "panovggt_forward", 0.5)
    profiler.add(1, "graph_total", 0.3)
    profiler.add(1, "graph_periodic", 0.1)
    profiler.add(1, "graph_loop", 0.05)
    profiler.add(1, "photometric_camera", 0.2)
    with pytest.raises(KeyError):
        profiler.add(1, "not_a_stage", 1.0)

    records = profiler.pop_records_through(0)
    assert [record["window_id"] for record in records] == [0]
    assert profiler.pending_window_ids() == [1]
    [late] = profiler.pop_records_through(None)
    first = records[0]
    assert first["event"] == WINDOW_STAGE_EVENT
    for record in (first, late):
        assert {f"{stage}_ms" for stage in WINDOW_STAGE_KEYS} <= set(record)
        assert "graph_other_ms" in record and "window_stage_sum_ms" in record
    assert first["new_frame_count"] == 4 and late["new_frame_count"] == 2
    assert first["panovggt_forward_ms"] == pytest.approx(500.0)
    assert late["graph_other_ms"] == pytest.approx(150.0)
    assert late["window_stage_sum_ms"] == pytest.approx(100.0 + 50.0 + 150.0 + 200.0)
    assert profiler.pop_records_through(None) == []


def test_reentrant_measure_does_not_double_count(monkeypatch) -> None:
    import system.runtime_stage_profile as module

    ticks = itertools.count()
    monkeypatch.setattr(module.time, "perf_counter", lambda: float(next(ticks)))
    profiler = WindowStageProfiler()
    with profiler.measure(3, "cross_window_alignment"):
        with profiler.measure(3, "cross_window_alignment"):
            pass
    [record] = profiler.pop_records_through(None)
    # One interval (two clock reads 1 s apart); a nested accumulation would
    # have added a second interval.
    assert record["cross_window_alignment_ms"] == pytest.approx(1000.0)


def test_summarize_runtime_profile_reports_per_stage_and_per_frame(
    tmp_path: Path, capsys
) -> None:
    profiler = WindowStageProfiler()
    lines = [json.dumps({"event": "input_frame", "total_sec": 0.25})]
    for window in range(3):
        profiler.set_window_frames(window, [2 * window + offset for offset in range(4)])
        profiler.add(window, "local_ba", 0.01 * (window + 1))
        profiler.add(window, "photometric_joint", 0.1)
        for record in profiler.pop_records_through(window):
            lines.append(json.dumps(record, sort_keys=True))
    (tmp_path / "runtime_profile.jsonl").write_text("\n".join(lines) + "\n")

    windows, frames = load_records(tmp_path / "runtime_profile.jsonl")
    summary = summarize(windows, frames)
    assert summary["windows"] == 3
    assert summary["unique_frames"] == 8
    local_ba = summary["stages"]["local_ba"]
    assert local_ba["mean_ms"] == pytest.approx(20.0)
    assert local_ba["median_ms"] == pytest.approx(20.0)
    assert local_ba["per_frame_ms"] == pytest.approx(60.0 / 8.0)
    joint = summary["stages"]["photometric_joint"]
    assert joint["share_of_stage_sum"] == pytest.approx(300.0 / 360.0)
    assert summary["stage_sum_per_frame_ms"] == pytest.approx(360.0 / 8.0)
    assert "photometric_joint" in format_table(summary)

    assert summarize_main([str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["windows"] == 3


def test_late_stage_time_is_reemitted_and_merged_by_summarizer() -> None:
    profiler = WindowStageProfiler()
    profiler.set_window_frames(0, [0, 1, 2, 3])
    profiler.add(0, "photometric_joint", 0.1)
    [first] = profiler.pop_records_through(0)
    profiler.add(0, "photometric_joint", 0.05)
    [late] = profiler.pop_records_through(0)
    assert first["late_update"] is False and late["late_update"] is True
    summary = summarize([first, late])
    assert summary["windows"] == 1
    assert summary["unique_frames"] == 4
    assert summary["stages"]["photometric_joint"]["total_ms"] == pytest.approx(150.0)


def test_summarize_rejects_profiles_without_window_records(tmp_path: Path) -> None:
    path = tmp_path / "runtime_profile.jsonl"
    path.write_text(json.dumps({"event": "input_frame", "total_sec": 1.0}) + "\n")
    windows, frames = load_records(path)
    with pytest.raises(ValueError, match="window_stage_profile"):
        summarize(windows, frames)
