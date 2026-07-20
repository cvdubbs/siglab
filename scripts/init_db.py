#!/usr/bin/env python3
"""CLI: create the SQLite DB (if needed) and apply the schema."""

from __future__ import annotations

from fsl.config import CONFIG
from fsl.db.store import connect


def main() -> None:
    CONFIG.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(CONFIG.db_path)
    conn.close()
    print(f"Initialized DB at {CONFIG.db_path}")


if __name__ == "__main__":
    main()
