"""``torch.func`` transforms serialised by one process-wide lock.

functorch keeps its transform levels (e.g. forward-AD levels used by
``jacfwd``) in process-global state, so two threads that run transforms at
the same time corrupt each other ("Trying to access a forward AD level with
an invalid index").  ``Runtime.async_backend`` runs the frontend keyframe
gate and the backend graphs in different threads, so every transform call
goes through these wrappers.  The lock is reentrant (nested ``vmap`` /
``jacrev`` on one thread) and uncontended in synchronous runs; results are
identical to calling ``torch.func`` directly.
"""

from __future__ import annotations

import functools
import threading
from typing import Any, Callable

import torch

FUNCTORCH_LOCK = threading.RLock()


def _locked(transform: Callable[..., Callable[..., Any]]) -> Callable[..., Callable[..., Any]]:
    @functools.wraps(transform)
    def build(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Callable[..., Any]:
        transformed = transform(function, *args, **kwargs)

        def call(*call_args: Any, **call_kwargs: Any) -> Any:
            with FUNCTORCH_LOCK:
                return transformed(*call_args, **call_kwargs)

        return call

    return build


jacfwd = _locked(torch.func.jacfwd)
jacrev = _locked(torch.func.jacrev)
vmap = _locked(torch.func.vmap)
