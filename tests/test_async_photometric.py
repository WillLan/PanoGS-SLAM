"""Runtime.async_photometric runner (no data, no weights)."""

from __future__ import annotations

import threading

import pytest
import torch

from frontend.spherical_selfi.window_packet import LocalGaussianWindowQueue
from system.async_photometric import AsyncPhotometricRunner


def test_job_result_context_and_mode_inheritance():
    runner = AsyncPhotometricRunner("cpu")
    seen = {}

    def job():
        seen["thread"] = threading.current_thread().name
        seen["grad"] = torch.is_grad_enabled()
        return {"steps": 3.0}

    with torch.no_grad():
        runner.submit(job, context="ctx")
    assert runner.busy
    result, context, seconds = runner.wait()
    assert result == {"steps": 3.0} and context == "ctx" and seconds >= 0.0
    assert seen == {"thread": "async-photometric", "grad": False}
    assert not runner.busy and runner.jobs == 1
    assert runner.wait() is None


def test_worker_error_is_raised_on_join_and_runner_recovers():
    runner = AsyncPhotometricRunner("cpu")

    def failing():
        raise RuntimeError("boom")

    runner.submit(failing)
    with pytest.raises(RuntimeError, match="boom"):
        runner.wait()
    runner.submit(lambda: 1)
    assert runner.wait()[0] == 1


def test_single_job_in_flight_and_abandon():
    runner = AsyncPhotometricRunner("cpu")
    gate = threading.Event()
    runner.submit(gate.wait)
    with pytest.raises(RuntimeError, match="already in flight"):
        runner.submit(lambda: None)
    gate.set()
    runner.abandon()
    assert not runner.busy and runner.wait() is None


def test_job_overlaps_main_thread_until_join():
    runner = AsyncPhotometricRunner("cpu")
    started = threading.Event()
    release = threading.Event()

    def job():
        started.set()
        release.wait(timeout=10.0)
        return "done"

    runner.submit(job)
    assert started.wait(timeout=10.0)
    assert runner.busy  # main thread continues while the job runs
    release.set()
    assert runner.wait()[0] == "done"


def test_window_queue_probe():
    queue = LocalGaussianWindowQueue()
    assert not queue.has_local_gaussian_windows()
    queue.enqueue_local_gaussian_window(object())
    assert queue.has_local_gaussian_windows()
    queue.consume_local_gaussian_windows()
    assert not queue.has_local_gaussian_windows()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_cuda_job_matches_synchronous_result():
    torch.manual_seed(0)
    a = torch.randn(512, 512, device="cuda")
    expected = (a @ a).sum().item()
    runner = AsyncPhotometricRunner(torch.device("cuda"))
    runner.submit(lambda: (a @ a).sum().item())
    frontend = (a * 2.0).sum().item()
    result, _, _ = runner.wait()
    assert result == pytest.approx(expected, rel=1e-5)
    assert frontend == pytest.approx(2.0 * a.sum().item(), rel=1e-5)
