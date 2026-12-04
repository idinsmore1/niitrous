"""The settings in effect.

Precedence, lowest to highest: built-in defaults, the settings file, an enclosing
:func:`override` block, then arguments passed to the call itself.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from . import config
from ._core import Settings

__all__ = ["current", "override", "resolve"]

_override: ContextVar[Settings | None] = ContextVar("niitrous_settings_override", default=None)


def current() -> Settings:
    """The settings a call would use right now, before its own arguments."""
    active = _override.get()
    return active if active is not None else config.load()


@contextmanager
def override(settings: Settings | None = None, /, **options: Any) -> Iterator[Settings]:
    """Change settings for the calls inside a ``with`` block.

    ::

        with niitrous.settings.override(strict=False, orientation="RAS"):
            niitrous.convert("study/", "out/")

    Blocks nest, and the change is local to the current thread or async task.
    """
    token = _override.set(resolve(settings, options))
    try:
        yield _override.get()  # type: ignore[misc]
    finally:
        _override.reset(token)


def resolve(settings: Settings | None, options: dict[str, Any]) -> Settings:
    """``settings`` (or the current settings) with ``options`` applied on top."""
    base = settings if settings is not None else current()
    return base.replace(**options) if options else base
