#!/usr/bin/env python3
"""Download a Hugging Face model snapshot for offline local training/testing."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the Qwen 4-bit model snapshot.")
    parser.add_argument("--model-id", default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
    parser.add_argument("--local-dir", default="models/qwen2.5-7b-instruct-bnb-4bit")
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()

    local_dir = Path(args.local_dir)
    local_dir.parent.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=args.model_id,
        revision=args.revision,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
    )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
