#!/usr/bin/env python3
"""Smoke-test loading a saved LoRA adapter on top of the 4-bit Qwen base."""

from __future__ import annotations

import argparse
import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def gpu_report() -> dict:
    report = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }
    if torch.cuda.is_available():
        report.update(
            {
                "gpu": torch.cuda.get_device_name(0),
                "allocated_gb": round(torch.cuda.memory_allocated(0) / 1024**3, 3),
                "reserved_gb": round(torch.cuda.memory_reserved(0) / 1024**3, 3),
            }
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Load Qwen base plus a LoRA adapter and generate one response.")
    parser.add_argument("--base-model", default="models/qwen2.5-7b-instruct-bnb-4bit")
    parser.add_argument("--adapter", default="outputs/qwen_smoke_lora_2")
    parser.add_argument("--prompt", default="What happens in the brain during a panic attack?")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    print(json.dumps({"before_load": gpu_report()}, indent=2))
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quantization,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()
    print(json.dumps({"after_load": gpu_report()}, indent=2))

    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    generated_ids = output_ids[:, inputs.input_ids.shape[1] :]
    print(tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
