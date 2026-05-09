#!/usr/bin/env python3
"""QLoRA fine-tuning for the psychology Q&A dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)


TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_config(path: str | None) -> Dict[str, Any]:
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def chat_text(tokenizer: AutoTokenizer, messages: List[Dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def normalize_dataset(path: str, tokenizer: AutoTokenizer) -> Dataset:
    dataset = load_dataset("json", data_files=path, split="train")

    def to_text(row: Dict[str, Any]) -> Dict[str, str]:
        messages = row.get("messages")
        if isinstance(messages, list):
            return {"text": chat_text(tokenizer, messages)}
        question = str(row.get("question") or row.get("prompt") or "").strip()
        answer = str(row.get("answer") or row.get("completion") or "").strip()
        return {"text": chat_text(tokenizer, [{"role": "user", "content": question}, {"role": "assistant", "content": answer}])}

    dataset = dataset.map(to_text, remove_columns=dataset.column_names)
    return dataset.filter(lambda row: bool(row["text"].strip()))


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-7B-Instruct with QLoRA.")
    parser.add_argument("--config", default="training/qwen_qlora_config.json")
    parser.add_argument("--model-id")
    parser.add_argument("--dataset-path")
    parser.add_argument("--output-dir")
    parser.add_argument("--max-seq-length", type=int)
    parser.add_argument("--per-device-train-batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--num-train-epochs", type=float)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--lora-r", type=int)
    parser.add_argument("--lora-alpha", type=int)
    parser.add_argument("--lora-dropout", type=float)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    cfg = load_config(args.config)
    for key, value in vars(args).items():
        if value is not None and key != "config":
            cfg[key.replace("_", "-")] = value

    model_id = args.model_id or cfg.get("model_id", "unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
    dataset_path = args.dataset_path or cfg.get("dataset_path", "merged_cleaned_dataset_Q&A.jsonl")
    output_dir = args.output_dir or cfg.get("output_dir", "outputs/qwen2_5_7b_psychology_lora")
    max_seq_length = args.max_seq_length or int(cfg.get("max_seq_length", 1536))
    batch_size = args.per_device_train_batch_size or int(cfg.get("per_device_train_batch_size", 1))
    grad_accum = args.gradient_accumulation_steps or int(cfg.get("gradient_accumulation_steps", 8))
    learning_rate = args.learning_rate or float(cfg.get("learning_rate", 2e-4))
    epochs = args.num_train_epochs or float(cfg.get("num_train_epochs", 3))
    lora_r = args.lora_r or int(cfg.get("lora_r", 16))
    lora_alpha = args.lora_alpha or int(cfg.get("lora_alpha", 32))
    lora_dropout = args.lora_dropout if args.lora_dropout is not None else float(cfg.get("lora_dropout", 0.05))
    seed = args.seed or int(cfg.get("seed", 3407))

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. This script is intended for GPU QLoRA training.")
    set_seed(seed)

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quantization,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    dataset = normalize_dataset(dataset_path, tokenizer)

    def tokenize(row: Dict[str, str]) -> Dict[str, Any]:
        return tokenizer(row["text"], truncation=True, max_length=max_seq_length)

    tokenized = dataset.map(tokenize, remove_columns=dataset.column_names)
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        max_steps=args.max_steps,
        logging_steps=5,
        save_strategy="epoch" if args.max_steps < 0 else "steps",
        save_steps=25,
        fp16=True,
        optim="adamw_torch",
        gradient_checkpointing=True,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(json.dumps({"saved": output_dir}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
