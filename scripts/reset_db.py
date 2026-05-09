#!/usr/bin/env python3
"""Reset and reinitialize the configured SQLite database."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.api.dependencies import build_runtime
from app.core.config import AppSettings


def main() -> int:
    parser = argparse.ArgumentParser(description="Delete the SQLite database and recreate the schema.")
    parser.add_argument("--db", dest="sqlite_path", help="SQLite database path.")
    parser.add_argument("--yes", action="store_true", help="Confirm deletion.")
    args = parser.parse_args()

    settings = AppSettings.from_env()
    if args.sqlite_path:
        settings.sqlite_path = args.sqlite_path
    db_path = Path(settings.sqlite_path)
    if db_path.exists():
        if not args.yes:
            raise SystemExit(f"Refusing to delete {db_path}; pass --yes to confirm.")
        db_path.unlink()
    runtime = build_runtime(settings)
    print(json.dumps({"reset": str(db_path), "stats": runtime.admin.stats()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
