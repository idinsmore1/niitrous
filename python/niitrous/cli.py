"""Entry point for the ``niitrous`` CLI (implemented in Rust)."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from . import _core


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``niitrous`` CLI and return its process exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    return _core.cli_main(["niitrous", *args])


if __name__ == "__main__":
    sys.exit(main())
