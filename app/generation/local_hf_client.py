"""Local Hugging Face chat generator."""

from __future__ import annotations

from typing import Any, Optional, Sequence

from psychology_rag_monolith import (
    DEFAULT_MAX_CONTEXT_CHARS,
    DependencyError,
    LLMError,
    RetrievalHit,
    normalize_multiline,
)


class LocalHFGenerator:
    def __init__(
        self,
        model_path: str,
        prompt_builder: Any,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 0.9,
        load_in_4bit: bool = True,
        device_map: Optional[str] = "auto",
        trust_remote_code: bool = True,
    ):
        if not model_path:
            raise ValueError("model_path is required for LocalHFGenerator")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except Exception as exc:
            raise DependencyError("transformers, torch, and bitsandbytes are required for local_hf generation") from exc

        self.prompt_builder = prompt_builder
        self.max_new_tokens = max_new_tokens
        self.temperature = max(0.0, temperature)
        self.top_p = max(0.0, min(top_p, 1.0))
        self._torch = torch

        model_kwargs = {"trust_remote_code": trust_remote_code}
        if load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        if device_map:
            model_kwargs["device_map"] = device_map

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _target_device(self):
        try:
            return next(self.model.parameters()).device
        except Exception:
            return self._torch.device("cpu")

    def generate(self, query: str, hits: Sequence[RetrievalHit], modality: Optional[str], max_chars: int) -> str:
        try:
            prompt = self.prompt_builder.build(query, hits, modality, DEFAULT_MAX_CONTEXT_CHARS)
            if hasattr(self.tokenizer, "apply_chat_template"):
                prompt = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )

            inputs = self.tokenizer(prompt, return_tensors="pt")
            device = self._target_device()
            inputs = {k: v.to(device) for k, v in inputs.items()}

            token_budget = min(self.max_new_tokens, max(64, max_chars // 3))
            generate_kwargs = {
                "max_new_tokens": token_budget,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if self.temperature > 0:
                generate_kwargs.update(
                    {"do_sample": True, "temperature": self.temperature, "top_p": self.top_p}
                )
            else:
                generate_kwargs["do_sample"] = False

            with self._torch.inference_mode():
                output_ids = self.model.generate(**inputs, **generate_kwargs)
            answer_ids = output_ids[0][inputs["input_ids"].shape[1] :]
            text = self.tokenizer.decode(answer_ids, skip_special_tokens=True)
            return normalize_multiline(text)[:max_chars]
        except Exception as exc:
            raise LLMError(f"local_hf generation failed: {exc}") from exc
