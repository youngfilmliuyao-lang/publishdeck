"""Cooperative pause / cancel hooks for long-running GPU jobs.

The queue worker installs a checkpoint callback in its thread context. Pipeline code
can call :func:`checkpoint` between expensive steps without depending on the web app
or on the concrete JobManager implementation.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Callable

_checkpoint: ContextVar[Callable[[], None] | None] = ContextVar("publishdeck_job_checkpoint", default=None)


def set_checkpoint(callback: Callable[[], None] | None) -> Token[Callable[[], None] | None]:
    return _checkpoint.set(callback)


def reset_checkpoint(token: Token[Callable[[], None] | None]) -> None:
    _checkpoint.reset(token)


def checkpoint() -> None:
    """Block while the current job is paused; raise if it has been cancelled."""
    callback = _checkpoint.get()
    if callback is not None:
        callback()
