"""The ``niitrous`` command: ``niitrous scan|convert|config``. Implemented in Rust."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from . import _core


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit status."""
    args = list(sys.argv[1:] if argv is None else argv)
    return _core.cli_main(["niitrous", *args])


if __name__ == "__main__":
    sys.exit(main())
