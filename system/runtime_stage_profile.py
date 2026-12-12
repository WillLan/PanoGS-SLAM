"""Per-window stage wall-clock profiling for the spherical-Selfi SLAM path.

The profiler is pure instrumentation: it only reads ``time.perf_counter`` and,
when ``Runtime.profile_sync_cuda`` is true, calls ``torch.cuda.synchronize()``
around measured sections so asynchronous kernels are attributed to the stage
that launched them.  Components receive the shared instance through a
``stage_profiler`` attribute and must treat ``None`` as "profiling off".
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import threading
import time
from typing import Any, Iterable, Iterator

# Every emitted window record carries all of these keys (``<stage>_ms``) so the
# JSONL rows are rectangular.  Stages that did not run in a window report 0.
WINDOW_STAGE_KEYS: tuple[str, ...] = (
    "panovggt_forward",
    "pager",
    "gaussian_head",
    "sphereglue_matching",
    "local_ba",
    "frontend_window_total",
    "voxel_refiner",
    "cross_window_alignment",
    "graph_periodic",
    "graph_loop",
    "graph_total",
    "backend_window_total",
    "photometric_camera",
    "photometric_dia",
    "photometric_joint",
    "photometric_total",
)

# Disjoint top-level stages whose sum approximates the per-window cost.
# ``graph_other`` (= graph_total - periodic - loop) is derived at emit time;
# frontend/backend/photometric totals include unlisted residual work and are
# reported separately.
WINDOW_DISJOINT_STAGE_KEYS: tuple[str, ...] = (
    "panovggt_forward",
    "pager",
    "gaussian_head",
    "sphereglue_matching",
    "local_ba",
    "voxel_refiner",
    "cross_window_alignment",
    "graph_periodic",
    "graph_loop",
    "graph_other",
    "photometric_camera",
    "photometric_dia",
    "photometric_joint",
)

WINDOW_STAGE_EVENT = "window_stage_profile"


def _cuda_synchronize() -> None:
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class WindowStageProfiler:
    """Accumulate stage seconds per window id and emit rectangular records."""

    def __init__(self, *, sync_cuda: bool = False) -> None:
        self.sync_cuda = bool(sync_cuda)
        self._seconds: dict[int, dict[str, float]] = {}
        self._frames: dict[int, tuple[int, ...]] = {}
        self._new_frames: dict[int, int] = {}
        self._seen_frames: set[int] = set()
        self._emitted: set[int] = set()
        self._active: set[tuple[int, str]] = set()
        # Optional numeric counters (e.g. P5b structure-BA node/track counts);
        # emitted as ``counter_<name>`` keys only for windows that have any,
        # so records of runs without counters are unchanged.
        self._counters: dict[int, dict[str, float]] = {}
        # Runtime.async_backend: frontend and backend threads both record.
        self._lock = threading.RLock()

    def synchronize(self) -> None:
        if self.sync_cuda:
            _cuda_synchronize()

    def add(self, window_id: int, stage: str, seconds: float) -> None:
        if stage not in WINDOW_STAGE_KEYS:
            raise KeyError(f"Unknown runtime profile stage {stage!r}")
        value = float(seconds)
        if value != value or value < 0.0:  # NaN or negative
            return
        with self._lock:
            bucket = self._seconds.setdefault(int(window_id), {})
            bucket[stage] = bucket.get(stage, 0.0) + value

    def add_counter(self, window_id: int, name: str, value: float) -> None:
        number = float(value)
        if number != number:  # NaN
            return
        with self._lock:
            bucket = self._counters.setdefault(int(window_id), {})
            bucket[str(name)] = bucket.get(str(name), 0.0) + number

    @contextmanager
    def measure(self, window_id: int, stage: str) -> Iterator[None]:
        key = (int(window_id), str(stage))
        if key in self._active:
            # Re-entrant measurement of the same stage must not double count.
            yield
            return
        self._active.add(key)
        self.synchronize()
        started = time.perf_counter()
        try:
            yield
        finally:
            self.synchronize()
            self._active.discard(key)
            self.add(window_id, stage, time.perf_counter() - started)

    def set_window_frames(self, window_id: int, frame_ids: Iterable[int]) -> None:
        window = int(window_id)
        frames = tuple(int(value) for value in frame_ids)
        with self._lock:
            self._frames[window] = frames
            new = [value for value in frames if value not in self._seen_frames]
            self._seen_frames.update(frames)
            self._new_frames[window] = self._new_frames.get(window, 0) + len(new)

    def pending_window_ids(self) -> list[int]:
        # A window that receives stage time after its record was emitted (e.g.
        # a later map-optimization pass re-queued for an older owner window)
        # is emitted again with ``late_update=True``; consumers sum records
        # that share a window id.
        return sorted(set(self._seconds) | set(self._frames) | set(self._counters))

    def pop_record(self, window_id: int) -> dict[str, Any]:
        window = int(window_id)
        seconds = self._seconds.pop(window, {})
        frames = self._frames.pop(window, ())
        new_frames = self._new_frames.pop(window, 0)
        late_update = window in self._emitted
        self._emitted.add(window)
        record: dict[str, Any] = {
            "event": WINDOW_STAGE_EVENT,
            "window_id": window,
            "late_update": bool(late_update),
            "frame_ids": list(frames),
            "frame_count": len(frames),
            "new_frame_count": int(new_frames),
            "cuda_synchronized": bool(self.sync_cuda),
        }
        for stage in WINDOW_STAGE_KEYS:
            record[f"{stage}_ms"] = 1000.0 * float(seconds.get(stage, 0.0))
        record["graph_other_ms"] = max(
            0.0,
            record["graph_total_ms"]
            - record["graph_periodic_ms"]
            - record["graph_loop_ms"],
        )
        record["window_stage_sum_ms"] = float(
            sum(record[f"{stage}_ms"] for stage in WINDOW_DISJOINT_STAGE_KEYS)
        )
        for name, value in sorted(self._counters.pop(window, {}).items()):
            record[f"counter_{name}"] = float(value)
        return record

    def pop_records_through(self, window_id: int | None) -> list[dict[str, Any]]:
        """Emit every pending window with id <= ``window_id`` (all if None)."""

        with self._lock:
            selected = [
                window
                for window in self.pending_window_ids()
                if window_id is None or window <= int(window_id)
            ]
            return [self.pop_record(window) for window in selected]


def measure_stage(
    profiler: WindowStageProfiler | None,
    window_id: int,
    stage: str,
):
    """Return a timing context, or a no-op context when profiling is off."""

    if profiler is None:
        return nullcontext()
    return profiler.measure(int(window_id), stage)


def profiler_synchronize(profiler: WindowStageProfiler | None) -> None:
    if profiler is not None:
        profiler.synchronize()
