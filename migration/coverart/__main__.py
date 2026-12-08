"""Allow running the cover-art migration with ``python -m migration.coverart``."""

from __future__ import annotations

from .main import main


if __name__ == "__main__":
    raise SystemExit(main())
