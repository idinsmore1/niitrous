"""Active settings resolution and scoped overrides.

Precedence (lowest to highest): built-in defaults, the settings file, enclosing
:func:`override` blocks, and per-call keyword arguments.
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
    """Return the currently active settings (from overrides or the config file), before per-call arguments."""
    active = _override.get()
    return active if active is not None else config.load()


@contextmanager
def override(settings: Settings | None = None, /, **options: Any) -> Iterator[Settings]:
    """Temporarily override settings within a ``with`` block.

    ::

        with niitrous.settings.override(strict=False, orientation="RAS"):
            niitrous.convert("study/", "out/")

    Overrides can be nested, and changes are scoped to the current thread or async task.
    """
    token = _override.set(resolve(settings, options))
    try:
        yield _override.get()  # type: ignore[misc]
    finally:
        _override.reset(token)


def resolve(settings: Settings | None, options: dict[str, Any]) -> Settings:
    """Return ``settings`` (or :func:`current` if ``None``) with keyword ``options`` applied."""
    base = settings if settings is not None else current()
    return base.replace(**options) if options else base
