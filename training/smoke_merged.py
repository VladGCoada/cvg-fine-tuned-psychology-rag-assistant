#!/usr/bin/env python3
"""Smoke-test a standalone merged model."""

from __future__ import annotations

import argparse
import json

import torch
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
    parser = argparse.ArgumentParser(description="Load the standalone merged model and generate one response.")
    parser.add_argument("--model", default="outputs/qwen2_5_7b_psychology_merged_16bit")
    parser.add_argument("--prompt", default="What happens in the brain during a panic attack?")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--load-in-4bit", action="store_true", help="Quantize the merged fp16 model at load time.")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()

    print(json.dumps({"before_load": gpu_report()}, indent=2))
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    kwargs = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    if args.cpu_only:
        kwargs.update({"torch_dtype": torch.float16, "device_map": {"": "cpu"}})
    elif args.load_in_4bit:
        kwargs.update(
            {
                "device_map": "auto",
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                ),
            }
        )
    else:
        kwargs.update({"torch_dtype": torch.float16, "device_map": "auto"})

    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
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
