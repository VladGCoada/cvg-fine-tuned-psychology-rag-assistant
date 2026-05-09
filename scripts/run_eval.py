#!/usr/bin/env python3
"""Run retrieval evaluation over ingested Q&A pairs."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.api.dependencies import build_runtime
from app.core.config import AppSettings


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval using stored Q&A questions.")
    parser.add_argument("--name", default="cli_eval")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--modality")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--db", dest="sqlite_path", help="SQLite database path.")
    args = parser.parse_args()

    settings = AppSettings.from_env()
    if args.sqlite_path:
        settings.sqlite_path = args.sqlite_path
    runtime = build_runtime(settings)
    cases = runtime.eval.cases_from_qa(limit=args.limit, modality=args.modality)
    result = runtime.eval.run(args.name, cases, top_k=args.top_k)
    run_id = runtime.store.save_eval_run(result, {"source": "script", "top_k": args.top_k})
    payload = asdict(result)
    payload["run_id"] = run_id
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
