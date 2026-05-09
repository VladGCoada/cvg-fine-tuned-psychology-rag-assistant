#!/usr/bin/env python3
"""Merge a LoRA adapter into a standalone full-precision model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_max_memory(items: list[str]) -> Dict[object, str]:
    if not items:
        return {0: "10GiB", "cpu": "10GiB"}
    parsed: Dict[object, str] = {}
    for item in items:
        key, value = item.split("=", 1)
        parsed[int(key) if key.isdigit() else key] = value
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge the trained psychology LoRA into a standalone Qwen model.")
    parser.add_argument("--base-model", default="models/qwen2.5-7b-instruct")
    parser.add_argument("--adapter", default="outputs/qwen2_5_7b_psychology_lora")
    parser.add_argument("--output-dir", default="outputs/qwen2_5_7b_psychology_merged_16bit")
    parser.add_argument("--offload-dir", default="outputs/merge_offload")
    parser.add_argument("--max-shard-size", default="2GB")
    parser.add_argument("--max-memory", action="append", default=[], help="Example: 0=10GiB or cpu=12GiB")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--no-disk-offload", action="store_true", help="Do not offload tensors to disk while loading base model.")
    parser.add_argument("--unsafe-serialization", action="store_true", help="Save as PyTorch .bin shards instead of safetensors.")
    args = parser.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    offload_dir = Path(args.offload_dir)
    offload_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)

    load_kwargs = {
        "torch_dtype": torch.float16,
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    if args.cpu_only:
        load_kwargs["device_map"] = {"": "cpu"}
    else:
        load_kwargs["device_map"] = "auto"
        load_kwargs["max_memory"] = parse_max_memory(args.max_memory)
        if not args.no_disk_offload:
            load_kwargs["offload_folder"] = str(offload_dir)
            load_kwargs["offload_state_dict"] = True

    print(json.dumps({"loading_base": args.base_model, "load_kwargs": {k: str(v) for k, v in load_kwargs.items()}}, indent=2))
    base = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kwargs)
    print(json.dumps({"loading_adapter": args.adapter}, indent=2))
    peft_kwargs = {}
    if not args.cpu_only:
        peft_kwargs["device_map"] = load_kwargs.get("device_map")
        peft_kwargs["max_memory"] = load_kwargs.get("max_memory")
        peft_kwargs["offload_folder"] = str(offload_dir)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False, **peft_kwargs)
    print(json.dumps({"merging": True}, indent=2))
    merged = model.merge_and_unload(progressbar=True, safe_merge=True)
    merged.config.use_cache = True
    save_safe = not args.unsafe_serialization
    print(json.dumps({"saving": str(output_dir), "safe_serialization": save_safe, "max_shard_size": args.max_shard_size}, indent=2))
    merged.save_pretrained(
        output_dir,
        safe_serialization=save_safe,
        max_shard_size=args.max_shard_size,
    )
    tokenizer.save_pretrained(output_dir)
    print(json.dumps({"saved": str(output_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
