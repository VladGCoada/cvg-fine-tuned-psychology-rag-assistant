#!/usr/bin/env python3
"""Ingest the psychology books JSONL dataset."""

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
    parser = argparse.ArgumentParser(description="Ingest book records and split them into retrievable chunks.")
    parser.add_argument("path", nargs="?", default="cleaned_books_dataset_Psychologybooks.jsonl")
    parser.add_argument("--db", dest="sqlite_path", help="SQLite database path.")
    parser.add_argument("--no-embed", action="store_true", help="Store chunks without embeddings.")
    args = parser.parse_args()

    settings = AppSettings.from_env()
    if args.sqlite_path:
        settings.sqlite_path = args.sqlite_path
    runtime = build_runtime(settings)
    count = runtime.pipeline.ingest_book_file(args.path, embed=not args.no_embed)
    print(json.dumps({"ingested_chunks": count, "stats": runtime.admin.stats()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
