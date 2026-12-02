"""Allow running the PoC with ``python -m migration``."""

from __future__ import annotations

from .main import main


if __name__ == "__main__":
    raise SystemExit(main())
