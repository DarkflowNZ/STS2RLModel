"""Opt-in process-wide GPU mutex for WSL2 ROCDXG single-queue stability.

Enabled only when ``SPIRE_GPU_LOCK=1``. When disabled (the default), ``gpu_guard()``
is a zero-overhead ``nullcontext()``.
"""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager, nullcontext
from typing import Iterator

ENABLED: bool = os.environ.get("SPIRE_GPU_LOCK") == "1"
_LOCK = threading.RLock()


@contextmanager
def _locked_sync(sync_cuda: bool) -> Iterator[None]:
    with _LOCK:
        try:
            yield
        finally:
            if sync_cuda:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()


def gpu_guard(sync_cuda: bool = True):
    if not ENABLED:
        return nullcontext()
    return _locked_sync(sync_cuda)
