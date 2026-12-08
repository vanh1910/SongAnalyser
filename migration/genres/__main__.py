"""Allow running the genre migration with ``python -m migration.genres``."""

from __future__ import annotations

from .main import main


if __name__ == "__main__":
    raise SystemExit(main())
