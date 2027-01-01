from __future__ import annotations

import os
import threading
from contextlib import contextmanager, nullcontext
from typing import Iterator

ENABLED: bool = os.environ.get("SPIRE_GPU_LOCK") == "1"
_COND = threading.Condition(threading.Lock())
_OWNER: int | None = None
_DEPTH: int = 0
_HIGH_WAITERS: int = 0


def has_high_waiter() -> bool:
    return ENABLED and _HIGH_WAITERS > 0


def yield_if_contended(sync_cuda: bool = True) -> None:
    global _OWNER, _DEPTH
    if not ENABLED or _HIGH_WAITERS == 0:
        return
    tid = threading.get_ident()
    with _COND:
        if _OWNER != tid or _HIGH_WAITERS == 0:
            return
        saved_depth = _DEPTH
    if sync_cuda:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    with _COND:
        _OWNER = None
        _DEPTH = 0
        _COND.notify_all()
        try:
            while _DEPTH > 0 or _HIGH_WAITERS > 0:
                _COND.wait()
        except BaseException:
            raise
        _OWNER = tid
        _DEPTH = saved_depth


@contextmanager
def _locked_sync(sync_cuda: bool, high_priority: bool) -> Iterator[None]:
    global _OWNER, _DEPTH, _HIGH_WAITERS
    tid = threading.get_ident()
    with _COND:
        if _OWNER == tid:
            _DEPTH += 1
        else:
            if high_priority:
                _HIGH_WAITERS += 1
                try:
                    while _DEPTH > 0:
                        _COND.wait()
                finally:
                    _HIGH_WAITERS -= 1
                    if _HIGH_WAITERS == 0:
                        _COND.notify_all()
            else:
                while _DEPTH > 0 or _HIGH_WAITERS > 0:
                    _COND.wait()
            _OWNER = tid
            _DEPTH = 1
    try:
        yield
    finally:
        outer = False
        with _COND:
            if _OWNER == tid:
                outer = _DEPTH == 1
        try:
            if outer and sync_cuda:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
        finally:
            with _COND:
                if _OWNER == tid:
                    _DEPTH -= 1
                    if _DEPTH == 0:
                        _OWNER = None
                        _COND.notify_all()


def gpu_guard(sync_cuda: bool = True, *, high_priority: bool = False):
    if not ENABLED:
        return nullcontext()
    return _locked_sync(sync_cuda, high_priority)
