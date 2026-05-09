"""API dependency wiring."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

from fastapi import Request

from app.core.config import AppSettings
from app.core.logging import setup_logging
from app.db.connection import build_store
from app.generation.answer_builder import ExtractiveGenerator
from app.generation.claude_client import ClaudeGenerator
from app.generation.local_hf_client import LocalHFGenerator
from app.generation.openai_client import OpenAIChatGenerator
from app.generation.prompts import PromptBuilder
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.hybrid import HybridRetriever
from app.services.chat_service import ChatService
from app.services.eval_service import EvaluationService
from psychology_rag_monolith import AdminService, HashingEmbedder, OpenAIEmbedder


@dataclass
class Runtime:
    settings: AppSettings
    store: Any
    embedder: Any
    pipeline: IngestionPipeline
    retriever: HybridRetriever
    generator: Any
    chat: ChatService
    eval: EvaluationService
    admin: AdminService


def build_embedder(settings: AppSettings) -> Any:
    if settings.embedding_provider == "hashing":
        return HashingEmbedder(settings.embedding_dim)
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(
            settings.openai_api_key or "",
            settings.openai_embedding_model,
            settings.embedding_dim,
            settings.request_timeout,
        )
    raise ValueError(settings.embedding_provider)


def build_generator(settings: AppSettings) -> Any:
    prompt_builder = PromptBuilder()
    if settings.generator_provider == "extractive":
        return ExtractiveGenerator()
    if settings.generator_provider == "local_hf":
        model_path = os.getenv("LOCAL_HF_MODEL_PATH", "").strip()
        if not model_path:
            raise ValueError("LOCAL_HF_MODEL_PATH is required when GENERATOR_PROVIDER=local_hf")
        load_in_4bit = os.getenv("LOCAL_HF_LOAD_IN_4BIT", "true").strip().lower() in {"1", "true", "yes", "on"}
        max_new_tokens = int(os.getenv("LOCAL_HF_MAX_NEW_TOKENS", "256"))
        temperature = float(os.getenv("LOCAL_HF_TEMPERATURE", "0.2"))
        top_p = float(os.getenv("LOCAL_HF_TOP_P", "0.9"))
        device_map = os.getenv("LOCAL_HF_DEVICE_MAP", "auto").strip() or "auto"
        return LocalHFGenerator(
            model_path=model_path,
            prompt_builder=prompt_builder,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            load_in_4bit=load_in_4bit,
            device_map=device_map,
        )
    if settings.generator_provider == "openai":
        return OpenAIChatGenerator(settings.openai_api_key or "", settings.openai_chat_model, prompt_builder, settings.request_timeout)
    if settings.generator_provider == "claude":
        return ClaudeGenerator(settings.anthropic_api_key or "", settings.claude_model, prompt_builder, settings.request_timeout)
    raise ValueError(settings.generator_provider)


def build_runtime(settings: Optional[AppSettings] = None) -> Runtime:
    settings = settings or AppSettings.from_env()
    settings.validate()
    setup_logging(settings.log_level)
    store = build_store(settings)
    store.init_schema()
    embedder = build_embedder(settings)
    pipeline = IngestionPipeline(store, embedder)
    retriever = HybridRetriever(store, embedder, settings.qa_threshold, settings.rrf_k)
    generator = build_generator(settings)
    chat = ChatService(settings, store, retriever, generator)
    eval_service = EvaluationService(store, retriever)
    admin = AdminService(settings, store, pipeline)
    return Runtime(settings, store, embedder, pipeline, retriever, generator, chat, eval_service, admin)


def get_runtime(request: Request) -> Runtime:
    return request.app.state.runtime
