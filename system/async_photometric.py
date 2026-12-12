"""Asynchronous photometric map optimization (``Runtime.async_photometric``).

Default off.  When enabled, the backend's pending photometric optimization
(``run_pending_map_optimization``: CAMERA / DIA / JOINT of the queued
windows) runs in a worker thread while the main thread tracks the next
frames.  The main thread joins the worker before the next window reaches the
backend (alignment / map write) and before finalization, so every map write
still sees a finished photometric transaction.

Both threads enqueue onto the device's default CUDA stream, so GPU work keeps
the synchronous path's stream ordering and caching-allocator semantics; the
overlap is between the threads' host-side work (Python, kernel launches,
host syncs) and the other thread's queued kernels.  A dedicated backend
stream was measured and rejected: on O_lion (40 frames) it lowered held-out
PSNR by ~0.4 dB in every run (20.60-20.67 vs 21.03-21.09), even with the
gsplat360 SH kernels (legacy-stream launches) ordered and the frontend
stream synchronized, consistent with cross-stream allocator reuse of blocks
shared between frontend and backend.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

import torch


class AsyncPhotometricRunner:
    """At most one in-flight photometric job, with explicit hand-over."""

    def __init__(self, device: torch.device | str | None) -> None:
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        if self.device.type == "cuda" and torch.cuda.is_available() and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._thread: threading.Thread | None = None
        self._result: Any = None
        self._error: BaseException | None = None
        self._elapsed = 0.0
        self._context: Any = None
        self.jobs = 0
        self.wait_seconds = 0.0
        self.job_seconds = 0.0

    @property
    def busy(self) -> bool:
        return self._thread is not None

    def submit(self, job: Callable[[], Any], *, context: Any = None) -> None:
        """Start ``job`` in the worker; ``context`` is returned by ``wait``."""

        if self._thread is not None:
            raise RuntimeError("AsyncPhotometricRunner: a job is already in flight")
        self._result = None
        self._error = None
        self._context = context
        # Grad / inference mode are thread-local: the worker inherits the
        # submitting thread's modes so results match the synchronous path.
        grad_enabled = torch.is_grad_enabled()
        inference = torch.is_inference_mode_enabled()
        device = self.device

        def run() -> None:
            started = time.perf_counter()
            try:
                if device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.set_device(device)
                with torch.inference_mode(inference), torch.set_grad_enabled(grad_enabled):
                    self._result = job()
            except BaseException as exc:  # re-raised by wait()
                self._error = exc
            finally:
                self._elapsed = float(time.perf_counter() - started)

        self._thread = threading.Thread(target=run, name="async-photometric", daemon=True)
        self.jobs += 1
        self._thread.start()

    def wait(self) -> tuple[Any, Any, float] | None:
        """Join the in-flight job; returns ``(result, context, job_seconds)``.

        Returns ``None`` when nothing is in flight.  Worker exceptions are
        re-raised here, in the main thread.
        """

        thread = self._thread
        if thread is None:
            return None
        started = time.perf_counter()
        thread.join()
        self.wait_seconds += float(time.perf_counter() - started)
        self.job_seconds += float(self._elapsed)
        self._thread = None
        error, self._error = self._error, None
        result, self._result = self._result, None
        context, self._context = self._context, None
        if error is not None:
            raise error
        return result, context, float(self._elapsed)

    def abandon(self) -> None:
        """Join the worker on an error path, discarding its result/error."""

        thread = self._thread
        if thread is not None:
            thread.join()
        self._thread = None
        self._result = None
        self._error = None
        self._context = None
