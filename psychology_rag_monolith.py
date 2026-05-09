
from __future__ import annotations

import argparse
import asyncio
import csv
import dataclasses
import datetime as _dt
import hashlib
import heapq
import html
import inspect
import json
import logging
import math
import os
import random
import re
import sqlite3
import statistics
import sys
import textwrap
import time
import traceback
import uuid
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, ClassVar, Deque, Dict, Generator, Iterable, Iterator, List, Mapping, MutableMapping, Optional, Protocol, Sequence, Set, Tuple, TypeVar, Union

try:
    import numpy as _np
except Exception:
    _np = None

try:
    from fastapi import FastAPI, HTTPException, Query, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
    from pydantic import BaseModel, Field
except Exception:
    FastAPI = None
    HTTPException = Exception
    Query = None
    Request = Any
    CORSMiddleware = None
    HTMLResponse = None
    JSONResponse = None
    PlainTextResponse = None
    BaseModel = object
    Field = lambda default=None, **kwargs: default

try:
    import psycopg
    from psycopg.rows import dict_row
except Exception:
    psycopg = None
    dict_row = None

try:
    import httpx
except Exception:
    httpx = None

T = TypeVar('T')
LOGGER = logging.getLogger('psychology_rag')
UTC = _dt.timezone.utc

DEFAULT_APP_NAME = 'psychology-rag-assistant'
DEFAULT_DB_PATH = './psychology_rag.sqlite3'
DEFAULT_EMBEDDING_DIM = 384
DEFAULT_QA_THRESHOLD = 0.88
DEFAULT_TOP_K = 8
DEFAULT_BOOK_TOP_K = 8
DEFAULT_QA_TOP_K = 5
DEFAULT_RRF_K = 60
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 160
DEFAULT_MAX_CONTEXT_CHARS = 14000
DEFAULT_MAX_ANSWER_CHARS = 6000
DEFAULT_REQUEST_TIMEOUT = 60
DEFAULT_EVAL_TOP_K = 5
DEFAULT_MIN_CITATION_SCORE = 0.12
DEFAULT_SAFETY_MESSAGE = 'This assistant provides educational information, not medical diagnosis, crisis support, or a substitute for a licensed clinician.'
SUPPORTED_BACKENDS = {'sqlite', 'postgres'}
SUPPORTED_EMBEDDERS = {'hashing', 'openai'}
SUPPORTED_GENERATORS = {'extractive', 'openai', 'claude', 'local_hf'}

SQLITE_SCHEMA = [
    '''CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        author TEXT,
        year INTEGER,
        source_path TEXT,
        modality TEXT,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )''',
    '''CREATE TABLE IF NOT EXISTS chunks (
        id TEXT PRIMARY KEY,
        document_id TEXT NOT NULL,
        chunk_index INTEGER NOT NULL,
        text TEXT NOT NULL,
        page_start INTEGER,
        page_end INTEGER,
        section TEXT,
        modality TEXT,
        is_table INTEGER NOT NULL DEFAULT 0,
        embedding_json TEXT,
        token_count INTEGER NOT NULL DEFAULT 0,
        content_hash TEXT NOT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY(document_id) REFERENCES documents(id)
    )''',
    '''CREATE TABLE IF NOT EXISTS qa_pairs (
        id TEXT PRIMARY KEY,
        document_id TEXT,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        source_chunk_id TEXT,
        page_start INTEGER,
        page_end INTEGER,
        modality TEXT,
        confidence REAL NOT NULL DEFAULT 1.0,
        question_embedding_json TEXT,
        answer_embedding_json TEXT,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY(document_id) REFERENCES documents(id),
        FOREIGN KEY(source_chunk_id) REFERENCES chunks(id)
    )''',
    '''CREATE TABLE IF NOT EXISTS retrieval_logs (
        id TEXT PRIMARY KEY,
        query TEXT NOT NULL,
        query_hash TEXT NOT NULL,
        modality TEXT,
        qa_score REAL,
        book_score REAL,
        route TEXT NOT NULL,
        answer_chars INTEGER NOT NULL,
        latency_ms INTEGER NOT NULL,
        created_at TEXT NOT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}'
    )''',
    '''CREATE TABLE IF NOT EXISTS eval_runs (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        total INTEGER NOT NULL,
        top1 REAL NOT NULL,
        top3 REAL NOT NULL,
        top5 REAL NOT NULL,
        mrr REAL NOT NULL,
        latency_ms INTEGER NOT NULL,
        created_at TEXT NOT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}'
    )''',
    '''CREATE INDEX IF NOT EXISTS idx_documents_title ON documents(title)''',
    '''CREATE INDEX IF NOT EXISTS idx_documents_modality ON documents(modality)''',
    '''CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id)''',
    '''CREATE INDEX IF NOT EXISTS idx_chunks_modality ON chunks(modality)''',
    '''CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(content_hash)''',
    '''CREATE INDEX IF NOT EXISTS idx_qa_document ON qa_pairs(document_id)''',
    '''CREATE INDEX IF NOT EXISTS idx_qa_modality ON qa_pairs(modality)''',
    '''CREATE INDEX IF NOT EXISTS idx_logs_hash ON retrieval_logs(query_hash)''',
]

POSTGRES_SCHEMA = [
    '''CREATE EXTENSION IF NOT EXISTS vector''',
    '''CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        author TEXT,
        year INTEGER,
        source_path TEXT,
        modality TEXT,
        metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL
    )''',
    '''CREATE TABLE IF NOT EXISTS chunks (
        id TEXT PRIMARY KEY,
        document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        chunk_index INTEGER NOT NULL,
        text TEXT NOT NULL,
        page_start INTEGER,
        page_end INTEGER,
        section TEXT,
        modality TEXT,
        is_table BOOLEAN NOT NULL DEFAULT FALSE,
        embedding VECTOR(%DIM%),
        token_count INTEGER NOT NULL DEFAULT 0,
        content_hash TEXT NOT NULL,
        metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL
    )''',
    '''CREATE TABLE IF NOT EXISTS qa_pairs (
        id TEXT PRIMARY KEY,
        document_id TEXT REFERENCES documents(id) ON DELETE SET NULL,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        source_chunk_id TEXT REFERENCES chunks(id) ON DELETE SET NULL,
        page_start INTEGER,
        page_end INTEGER,
        modality TEXT,
        confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
        question_embedding VECTOR(%DIM%),
        answer_embedding VECTOR(%DIM%),
        metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL
    )''',
    '''CREATE TABLE IF NOT EXISTS retrieval_logs (
        id TEXT PRIMARY KEY,
        query TEXT NOT NULL,
        query_hash TEXT NOT NULL,
        modality TEXT,
        qa_score DOUBLE PRECISION,
        book_score DOUBLE PRECISION,
        route TEXT NOT NULL,
        answer_chars INTEGER NOT NULL,
        latency_ms INTEGER NOT NULL,
        created_at TIMESTAMPTZ NOT NULL,
        metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb
    )''',
    '''CREATE TABLE IF NOT EXISTS eval_runs (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        total INTEGER NOT NULL,
        top1 DOUBLE PRECISION NOT NULL,
        top3 DOUBLE PRECISION NOT NULL,
        top5 DOUBLE PRECISION NOT NULL,
        mrr DOUBLE PRECISION NOT NULL,
        latency_ms INTEGER NOT NULL,
        created_at TIMESTAMPTZ NOT NULL,
        metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb
    )''',
    '''CREATE INDEX IF NOT EXISTS idx_documents_modality ON documents(modality)''',
    '''CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id)''',
    '''CREATE INDEX IF NOT EXISTS idx_chunks_modality ON chunks(modality)''',
    '''CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(content_hash)''',
    '''CREATE INDEX IF NOT EXISTS idx_qa_document ON qa_pairs(document_id)''',
    '''CREATE INDEX IF NOT EXISTS idx_qa_modality ON qa_pairs(modality)''',
    '''CREATE INDEX IF NOT EXISTS idx_logs_hash ON retrieval_logs(query_hash)''',
    '''CREATE INDEX IF NOT EXISTS idx_chunks_embedding_ivfflat ON chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)''',
    '''CREATE INDEX IF NOT EXISTS idx_qa_question_embedding_ivfflat ON qa_pairs USING ivfflat (question_embedding vector_cosine_ops) WITH (lists = 100)''',
]

@dataclass
class AppSettings:
    app_name: str = DEFAULT_APP_NAME
    backend: str = 'sqlite'
    sqlite_path: str = DEFAULT_DB_PATH
    postgres_dsn: Optional[str] = None
    embedding_provider: str = 'hashing'
    embedding_dim: int = DEFAULT_EMBEDDING_DIM
    generator_provider: str = 'extractive'
    openai_api_key: Optional[str] = None
    openai_embedding_model: str = 'text-embedding-3-small'
    openai_chat_model: str = 'gpt-4.1-mini'
    anthropic_api_key: Optional[str] = None
    claude_model: str = 'claude-3-5-sonnet-latest'
    qa_threshold: float = DEFAULT_QA_THRESHOLD
    top_k: int = DEFAULT_TOP_K
    qa_top_k: int = DEFAULT_QA_TOP_K
    book_top_k: int = DEFAULT_BOOK_TOP_K
    rrf_k: int = DEFAULT_RRF_K
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS
    max_answer_chars: int = DEFAULT_MAX_ANSWER_CHARS
    cors_origins: str = '*'
    log_level: str = 'INFO'
    request_timeout: int = DEFAULT_REQUEST_TIMEOUT
    safety_message: str = DEFAULT_SAFETY_MESSAGE
    enable_query_logging: bool = True

    @classmethod
    def from_env(cls) -> 'AppSettings':
        return cls(
            app_name=os.getenv('APP_NAME', DEFAULT_APP_NAME),
            backend=os.getenv('RAG_BACKEND', 'sqlite'),
            sqlite_path=os.getenv('SQLITE_PATH', DEFAULT_DB_PATH),
            postgres_dsn=os.getenv('POSTGRES_DSN'),
            embedding_provider=os.getenv('EMBEDDING_PROVIDER', 'hashing'),
            embedding_dim=int(os.getenv('EMBEDDING_DIM', str(DEFAULT_EMBEDDING_DIM))),
            generator_provider=os.getenv('GENERATOR_PROVIDER', 'extractive'),
            openai_api_key=os.getenv('OPENAI_API_KEY'),
            openai_embedding_model=os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small'),
            openai_chat_model=os.getenv('OPENAI_CHAT_MODEL', 'gpt-4.1-mini'),
            anthropic_api_key=os.getenv('ANTHROPIC_API_KEY'),
            claude_model=os.getenv('CLAUDE_MODEL', 'claude-3-5-sonnet-latest'),
            qa_threshold=float(os.getenv('QA_THRESHOLD', str(DEFAULT_QA_THRESHOLD))),
            top_k=int(os.getenv('TOP_K', str(DEFAULT_TOP_K))),
            qa_top_k=int(os.getenv('QA_TOP_K', str(DEFAULT_QA_TOP_K))),
            book_top_k=int(os.getenv('BOOK_TOP_K', str(DEFAULT_BOOK_TOP_K))),
            rrf_k=int(os.getenv('RRF_K', str(DEFAULT_RRF_K))),
            max_context_chars=int(os.getenv('MAX_CONTEXT_CHARS', str(DEFAULT_MAX_CONTEXT_CHARS))),
            max_answer_chars=int(os.getenv('MAX_ANSWER_CHARS', str(DEFAULT_MAX_ANSWER_CHARS))),
            cors_origins=os.getenv('CORS_ORIGINS', '*'),
            log_level=os.getenv('LOG_LEVEL', 'INFO'),
            request_timeout=int(os.getenv('REQUEST_TIMEOUT', str(DEFAULT_REQUEST_TIMEOUT))),
            safety_message=os.getenv('SAFETY_MESSAGE', DEFAULT_SAFETY_MESSAGE),
            enable_query_logging=os.getenv('ENABLE_QUERY_LOGGING', 'true').lower() in {'1','true','yes','on'},
        )

    def validate(self) -> None:
        if self.backend not in SUPPORTED_BACKENDS:
            raise ValueError(f'Unsupported backend: {self.backend}')
        if self.embedding_provider not in SUPPORTED_EMBEDDERS:
            raise ValueError(f'Unsupported embedding provider: {self.embedding_provider}')
        if self.generator_provider not in SUPPORTED_GENERATORS:
            raise ValueError(f'Unsupported generator provider: {self.generator_provider}')
        if self.backend == 'postgres' and not self.postgres_dsn:
            raise ValueError('POSTGRES_DSN is required when RAG_BACKEND=postgres')
        if self.embedding_provider == 'openai' and not self.openai_api_key:
            raise ValueError('OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai')
        if self.generator_provider == 'openai' and not self.openai_api_key:
            raise ValueError('OPENAI_API_KEY is required when GENERATOR_PROVIDER=openai')
        if self.generator_provider == 'claude' and not self.anthropic_api_key:
            raise ValueError('ANTHROPIC_API_KEY is required when GENERATOR_PROVIDER=claude')

@dataclass
class Document:
    id: str
    title: str
    author: Optional[str] = None
    year: Optional[int] = None
    source_path: Optional[str] = None
    modality: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: now_iso())
    updated_at: str = field(default_factory=lambda: now_iso())

@dataclass
class Chunk:
    id: str
    document_id: str
    chunk_index: int
    text: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    section: Optional[str] = None
    modality: Optional[str] = None
    is_table: bool = False
    embedding: Optional[List[float]] = None
    token_count: int = 0
    content_hash: str = ''
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: now_iso())
    updated_at: str = field(default_factory=lambda: now_iso())

@dataclass
class QAPair:
    id: str
    question: str
    answer: str
    document_id: Optional[str] = None
    source_chunk_id: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    modality: Optional[str] = None
    confidence: float = 1.0
    question_embedding: Optional[List[float]] = None
    answer_embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: now_iso())
    updated_at: str = field(default_factory=lambda: now_iso())

@dataclass
class RetrievalHit:
    id: str
    kind: str
    score: float
    rank: int
    text: str
    document_id: Optional[str] = None
    title: Optional[str] = None
    author: Optional[str] = None
    year: Optional[int] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    modality: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class RetrievalBundle:
    query: str
    modality: Optional[str]
    qa_hits: List[RetrievalHit]
    book_hits: List[RetrievalHit]
    fused_hits: List[RetrievalHit]
    route: str
    best_qa_score: float
    best_book_score: float
    latency_ms: int

@dataclass
class ChatAnswer:
    answer: str
    citations: List[Dict[str, Any]]
    route: str
    qa_score: float
    book_score: float
    latency_ms: int
    retrieval_hits: List[Dict[str, Any]]
    safety_notice: str

@dataclass
class EvalCase:
    id: str
    question: str
    expected_chunk_id: Optional[str]
    expected_document_id: Optional[str]
    modality: Optional[str]

@dataclass
class EvalResult:
    name: str
    total: int
    top1: float
    top3: float
    top5: float
    mrr: float
    mean_latency_ms: float
    misses: List[Dict[str, Any]]

class RagError(Exception):
    pass

class NotFoundError(RagError):
    pass

class ValidationError(RagError):
    pass

class DependencyError(RagError):
    pass

class StorageError(RagError):
    pass

class LLMError(RagError):
    pass

def setup_logging(level: str = 'INFO') -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format='%(asctime)s %(levelname)s %(name)s %(message)s')

def now_iso() -> str:
    return _dt.datetime.now(tz=UTC).isoformat()

def stable_id(prefix: str, *parts: Any) -> str:
    h = hashlib.sha256()
    for part in parts:
        if part is None:
            h.update(b'<none>')
        else:
            h.update(str(part).encode('utf-8'))
        h.update(b'\x00')
    return f'{prefix}_{h.hexdigest()[:24]}'

def content_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode('utf-8')).hexdigest()

def json_dumps(data: Any) -> str:
    return json.dumps(data if data is not None else {}, ensure_ascii=False, sort_keys=True, separators=(',', ':'))

def json_loads(raw: Any) -> Any:
    if raw is None:
        return {}
    if isinstance(raw, (dict, list)):
        return raw
    if raw == '':
        return {}
    return json.loads(raw)

def as_int(value: Any) -> Optional[int]:
    if value is None or value == '':
        return None
    try:
        return int(value)
    except Exception:
        return None

def as_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == '':
        return default
    try:
        return float(value)
    except Exception:
        return default

def normalize_text(text: Any) -> str:
    if text is None:
        return ''
    text = str(text).replace('\x00', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def normalize_multiline(text: Any) -> str:
    if text is None:
        return ''
    text = str(text).replace('\x00', ' ')
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def clean_title(text: Any) -> str:
    value = normalize_text(text)
    return value or 'Untitled'

def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))

def flatten(items: Iterable[Iterable[T]]) -> List[T]:
    return [x for seq in items for x in seq]

def batched(seq: Sequence[T], size: int) -> Iterator[List[T]]:
    for i in range(0, len(seq), size):
        yield list(seq[i:i+size])

def read_jsonl(path: Union[str, Path]) -> Iterator[Dict[str, Any]]:
    with Path(path).open('r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as exc:
                raise ValidationError(f'Invalid JSONL at {path}:{line_no}: {exc}') from exc
            if not isinstance(obj, dict):
                raise ValidationError(f'Expected object at {path}:{line_no}')
            yield obj

def write_jsonl(path: Union[str, Path], rows: Iterable[Mapping[str, Any]]) -> None:
    with Path(path).open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(dict(row), ensure_ascii=False) + '\n')

def read_csv(path: Union[str, Path]) -> Iterator[Dict[str, Any]]:
    with Path(path).open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield dict(row)

def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z][a-zA-Z0-9_'-]{1,}|\d+(?:\.\d+)?", normalize_text(text).lower())

def sentence_split(text: str) -> List[str]:
    text = normalize_multiline(text)
    if not text:
        return []
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', text)
    return [p.strip() for p in parts if p.strip()]

def estimate_tokens(text: str) -> int:
    return max(1, len(tokenize(text)))

def cosine(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> float:
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for i in range(n):
        x = float(a[i])
        y = float(b[i])
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0 or nb <= 0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))

def normalize_vector(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 0:
        return [0.0 for _ in vec]
    return [float(x) / norm for x in vec]

def vector_to_json(vec: Optional[Sequence[float]]) -> Optional[str]:
    if vec is None:
        return None
    return json.dumps([round(float(x), 8) for x in vec], separators=(',', ':'))

def vector_from_json(raw: Any) -> Optional[List[float]]:
    if raw is None or raw == '':
        return None
    if isinstance(raw, list):
        return [float(x) for x in raw]
    return [float(x) for x in json.loads(raw)]

def vector_to_pg(vec: Optional[Sequence[float]]) -> Optional[str]:
    if vec is None:
        return None
    return '[' + ','.join(f'{float(x):.8f}' for x in vec) + ']'

def strip_markdown(text: str) -> str:
    text = re.sub(r'```.*?```', ' ', text, flags=re.S)
    text = re.sub(r'`([^`]*)`', r'\1', text)
    text = re.sub(r'[#*_>\[\]()]', ' ', text)
    return normalize_text(text)

def first_present(data: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in data and data[key] not in (None, ''):
            return data[key]
    return default

def parse_metadata(value: Any) -> Dict[str, Any]:
    if value is None or value == '':
        return {}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {'raw_metadata': value}
    return {'raw_metadata': value}

def modality_candidates(text: str) -> Dict[str, int]:
    lower = normalize_text(text).lower()
    scores: Dict[str, int] = {}
    for modality, terms in MODALITY_KEYWORDS.items():
        score = 0
        for term in terms:
            if term in lower:
                score += 1
        if score:
            scores[modality] = score
    return scores

def infer_modality(text: str, explicit: Optional[str] = None) -> Optional[str]:
    if explicit:
        value = normalize_text(explicit).lower().replace(' ', '_').replace('-', '_')
        if value:
            return value
    scores = modality_candidates(text)
    if not scores:
        return None
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

def page_label(start: Optional[int], end: Optional[int]) -> str:
    if start is None and end is None:
        return ''
    if start is not None and end is not None and start != end:
        return f'pp. {start}-{end}'
    page = start if start is not None else end
    return f'p. {page}'

def citation_label(hit: RetrievalHit) -> str:
    title = hit.title or 'Unknown source'
    author = hit.author or 'Unknown author'
    year = f', {hit.year}' if hit.year else ''
    pages = page_label(hit.page_start, hit.page_end)
    suffix = f', {pages}' if pages else ''
    return f'{author}{year}, {title}{suffix}'

def escape_html(text: str) -> str:
    return html.escape(text, quote=True)

class Timer:
    def __enter__(self) -> 'Timer':
        self.start = time.perf_counter()
        self.end = self.start
        return self
    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.end = time.perf_counter()
    @property
    def ms(self) -> int:
        return int((self.end - self.start) * 1000)

class EmbeddingProvider(Protocol):
    dim: int
    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]: ...
    def embed_text(self, text: str) -> List[float]: ...

class HashingEmbedder:
    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM):
        self.dim = dim

    def embed_text(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = tokenize(text)
        if not tokens:
            return vec
        for tok in tokens:
            h = hashlib.blake2b(tok.encode('utf-8'), digest_size=16).digest()
            idx = int.from_bytes(h[:4], 'big') % self.dim
            sign = 1.0 if (h[4] & 1) else -1.0
            weight = 1.0 + min(3.0, math.log1p(len(tok)))
            vec[idx] += sign * weight
            if len(tok) > 5:
                for ngram in self._char_ngrams(tok):
                    hh = hashlib.blake2b(ngram.encode('utf-8'), digest_size=16).digest()
                    j = int.from_bytes(hh[:4], 'big') % self.dim
                    s = 0.35 if (hh[4] & 1) else -0.35
                    vec[j] += s
        return normalize_vector(vec)

    def _char_ngrams(self, tok: str) -> Iterator[str]:
        padded = f'<{tok}>'
        for n in (3, 4):
            for i in range(0, max(0, len(padded) - n + 1)):
                yield padded[i:i+n]

class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str, dim: int = DEFAULT_EMBEDDING_DIM, timeout: int = DEFAULT_REQUEST_TIMEOUT):
        if httpx is None:
            raise DependencyError('httpx is required for OpenAI embeddings')
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.timeout = timeout

    def embed_text(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        payload: Dict[str, Any] = {'model': self.model, 'input': list(texts)}
        headers = {'Authorization': f'Bearer {self.api_key}', 'Content-Type': 'application/json'}
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post('https://api.openai.com/v1/embeddings', headers=headers, json=payload)
            if resp.status_code >= 400:
                raise LLMError(f'OpenAI embeddings error {resp.status_code}: {resp.text[:500]}')
            data = resp.json()
        vectors = [item['embedding'] for item in sorted(data['data'], key=lambda x: x['index'])]
        self.dim = len(vectors[0]) if vectors else self.dim
        return [normalize_vector(v) for v in vectors]

class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: List[List[str]] = []
        self.doc_ids: List[str] = []
        self.df: Counter[str] = Counter()
        self.avgdl = 0.0
        self._built = False

    def add(self, doc_id: str, text: str) -> None:
        toks = tokenize(text)
        self.docs.append(toks)
        self.doc_ids.append(doc_id)
        for tok in set(toks):
            self.df[tok] += 1
        self._built = False

    def build(self) -> None:
        if not self.docs:
            self.avgdl = 0.0
        else:
            self.avgdl = sum(len(d) for d in self.docs) / len(self.docs)
        self._built = True

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        if not self._built:
            self.build()
        q = tokenize(query)
        if not q or not self.docs:
            return []
        q_terms = Counter(q)
        scores: List[Tuple[float, int]] = []
        n_docs = len(self.docs)
        for idx, doc in enumerate(self.docs):
            dl = len(doc)
            tf = Counter(doc)
            score = 0.0
            for term, qf in q_terms.items():
                if term not in tf:
                    continue
                df = self.df.get(term, 0)
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf[term] + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1.0))
                score += idf * (tf[term] * (self.k1 + 1) / denom) * (1 + math.log(qf))
            if score > 0:
                scores.append((score, idx))
        scores.sort(reverse=True)
        return [(self.doc_ids[idx], score) for score, idx in scores[:top_k]]

class Store(Protocol):
    def init_schema(self) -> None: ...
    def upsert_document(self, doc: Document) -> None: ...
    def upsert_chunk(self, chunk: Chunk) -> None: ...
    def upsert_qa_pair(self, qa: QAPair) -> None: ...
    def get_document(self, document_id: str) -> Optional[Document]: ...
    def get_chunk(self, chunk_id: str) -> Optional[Chunk]: ...
    def get_qa_pair(self, qa_id: str) -> Optional[QAPair]: ...
    def list_documents(self, limit: int = 100, offset: int = 0) -> List[Document]: ...
    def iter_chunks(self, modality: Optional[str] = None) -> Iterator[Chunk]: ...
    def iter_qa_pairs(self, modality: Optional[str] = None) -> Iterator[QAPair]: ...
    def count_documents(self) -> int: ...
    def count_chunks(self) -> int: ...
    def count_qa_pairs(self) -> int: ...
    def log_retrieval(self, row: Mapping[str, Any]) -> None: ...
    def save_eval_run(self, result: EvalResult, metadata: Mapping[str, Any]) -> str: ...

class SQLiteStore:
    def __init__(self, path: str = DEFAULT_DB_PATH):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            for sql in SQLITE_SCHEMA:
                conn.execute(sql)

    def upsert_document(self, doc: Document) -> None:
        with self.connect() as conn:
            conn.execute('''INSERT INTO documents (id,title,author,year,source_path,modality,metadata_json,created_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET title=excluded.title, author=excluded.author, year=excluded.year,
                source_path=excluded.source_path, modality=excluded.modality, metadata_json=excluded.metadata_json, updated_at=excluded.updated_at''',
                (doc.id, doc.title, doc.author, doc.year, doc.source_path, doc.modality, json_dumps(doc.metadata), doc.created_at, now_iso()))

    def upsert_chunk(self, chunk: Chunk) -> None:
        if not chunk.content_hash:
            chunk.content_hash = content_hash(chunk.text)
        if not chunk.token_count:
            chunk.token_count = estimate_tokens(chunk.text)
        with self.connect() as conn:
            conn.execute('''INSERT INTO chunks (id,document_id,chunk_index,text,page_start,page_end,section,modality,is_table,embedding_json,token_count,content_hash,metadata_json,created_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET document_id=excluded.document_id, chunk_index=excluded.chunk_index, text=excluded.text,
                page_start=excluded.page_start, page_end=excluded.page_end, section=excluded.section, modality=excluded.modality,
                is_table=excluded.is_table, embedding_json=excluded.embedding_json, token_count=excluded.token_count,
                content_hash=excluded.content_hash, metadata_json=excluded.metadata_json, updated_at=excluded.updated_at''',
                (chunk.id, chunk.document_id, chunk.chunk_index, chunk.text, chunk.page_start, chunk.page_end, chunk.section,
                 chunk.modality, 1 if chunk.is_table else 0, vector_to_json(chunk.embedding), chunk.token_count,
                 chunk.content_hash, json_dumps(chunk.metadata), chunk.created_at, now_iso()))

    def upsert_qa_pair(self, qa: QAPair) -> None:
        with self.connect() as conn:
            conn.execute('''INSERT INTO qa_pairs (id,document_id,question,answer,source_chunk_id,page_start,page_end,modality,confidence,question_embedding_json,answer_embedding_json,metadata_json,created_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET document_id=excluded.document_id, question=excluded.question, answer=excluded.answer,
                source_chunk_id=excluded.source_chunk_id, page_start=excluded.page_start, page_end=excluded.page_end,
                modality=excluded.modality, confidence=excluded.confidence, question_embedding_json=excluded.question_embedding_json,
                answer_embedding_json=excluded.answer_embedding_json, metadata_json=excluded.metadata_json, updated_at=excluded.updated_at''',
                (qa.id, qa.document_id, qa.question, qa.answer, qa.source_chunk_id, qa.page_start, qa.page_end, qa.modality,
                 qa.confidence, vector_to_json(qa.question_embedding), vector_to_json(qa.answer_embedding), json_dumps(qa.metadata), qa.created_at, now_iso()))

    def get_document(self, document_id: str) -> Optional[Document]:
        with self.connect() as conn:
            row = conn.execute('SELECT * FROM documents WHERE id=?', (document_id,)).fetchone()
        return self._row_document(row) if row else None

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        with self.connect() as conn:
            row = conn.execute('SELECT * FROM chunks WHERE id=?', (chunk_id,)).fetchone()
        return self._row_chunk(row) if row else None

    def get_qa_pair(self, qa_id: str) -> Optional[QAPair]:
        with self.connect() as conn:
            row = conn.execute('SELECT * FROM qa_pairs WHERE id=?', (qa_id,)).fetchone()
        return self._row_qa(row) if row else None

    def list_documents(self, limit: int = 100, offset: int = 0) -> List[Document]:
        with self.connect() as conn:
            rows = conn.execute('SELECT * FROM documents ORDER BY title LIMIT ? OFFSET ?', (limit, offset)).fetchall()
        return [self._row_document(r) for r in rows]

    def iter_chunks(self, modality: Optional[str] = None) -> Iterator[Chunk]:
        with self.connect() as conn:
            if modality:
                rows = conn.execute('SELECT * FROM chunks WHERE modality=? ORDER BY document_id, chunk_index', (modality,)).fetchall()
            else:
                rows = conn.execute('SELECT * FROM chunks ORDER BY document_id, chunk_index').fetchall()
        for row in rows:
            yield self._row_chunk(row)

    def iter_qa_pairs(self, modality: Optional[str] = None) -> Iterator[QAPair]:
        with self.connect() as conn:
            if modality:
                rows = conn.execute('SELECT * FROM qa_pairs WHERE modality=? ORDER BY id', (modality,)).fetchall()
            else:
                rows = conn.execute('SELECT * FROM qa_pairs ORDER BY id').fetchall()
        for row in rows:
            yield self._row_qa(row)

    def count_documents(self) -> int:
        return self._count('documents')

    def count_chunks(self) -> int:
        return self._count('chunks')

    def count_qa_pairs(self) -> int:
        return self._count('qa_pairs')

    def _count(self, table: str) -> int:
        with self.connect() as conn:
            row = conn.execute(f'SELECT COUNT(*) AS n FROM {table}').fetchone()
        return int(row['n'])

    def log_retrieval(self, row: Mapping[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute('''INSERT INTO retrieval_logs (id,query,query_hash,modality,qa_score,book_score,route,answer_chars,latency_ms,created_at,metadata_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                (row['id'], row['query'], row['query_hash'], row.get('modality'), row.get('qa_score'), row.get('book_score'), row['route'], row['answer_chars'], row['latency_ms'], row['created_at'], json_dumps(row.get('metadata', {}))))

    def save_eval_run(self, result: EvalResult, metadata: Mapping[str, Any]) -> str:
        run_id = stable_id('eval', result.name, now_iso())
        with self.connect() as conn:
            conn.execute('''INSERT INTO eval_runs (id,name,total,top1,top3,top5,mrr,latency_ms,created_at,metadata_json)
                VALUES (?,?,?,?,?,?,?,?,?,?)''',
                (run_id, result.name, result.total, result.top1, result.top3, result.top5, result.mrr, int(result.mean_latency_ms), now_iso(), json_dumps(dict(metadata))))
        return run_id

    def _row_document(self, row: Mapping[str, Any]) -> Document:
        return Document(id=row['id'], title=row['title'], author=row['author'], year=row['year'], source_path=row['source_path'], modality=row['modality'], metadata=json_loads(row['metadata_json']), created_at=row['created_at'], updated_at=row['updated_at'])

    def _row_chunk(self, row: Mapping[str, Any]) -> Chunk:
        return Chunk(id=row['id'], document_id=row['document_id'], chunk_index=row['chunk_index'], text=row['text'], page_start=row['page_start'], page_end=row['page_end'], section=row['section'], modality=row['modality'], is_table=bool(row['is_table']), embedding=vector_from_json(row['embedding_json']), token_count=row['token_count'], content_hash=row['content_hash'], metadata=json_loads(row['metadata_json']), created_at=row['created_at'], updated_at=row['updated_at'])

    def _row_qa(self, row: Mapping[str, Any]) -> QAPair:
        return QAPair(id=row['id'], document_id=row['document_id'], question=row['question'], answer=row['answer'], source_chunk_id=row['source_chunk_id'], page_start=row['page_start'], page_end=row['page_end'], modality=row['modality'], confidence=row['confidence'], question_embedding=vector_from_json(row['question_embedding_json']), answer_embedding=vector_from_json(row['answer_embedding_json']), metadata=json_loads(row['metadata_json']), created_at=row['created_at'], updated_at=row['updated_at'])

class PostgresStore:
    def __init__(self, dsn: str, embedding_dim: int):
        if psycopg is None:
            raise DependencyError('psycopg is required for Postgres backend')
        self.dsn = dsn
        self.embedding_dim = embedding_dim

    @contextmanager
    def connect(self) -> Iterator[Any]:
        conn = psycopg.connect(self.dsn, row_factory=dict_row)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                for sql in POSTGRES_SCHEMA:
                    cur.execute(sql.replace('%DIM%', str(self.embedding_dim)))

    def upsert_document(self, doc: Document) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute('''INSERT INTO documents (id,title,author,year,source_path,modality,metadata_json,created_at,updated_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s)
                    ON CONFLICT(id) DO UPDATE SET title=EXCLUDED.title, author=EXCLUDED.author, year=EXCLUDED.year,
                    source_path=EXCLUDED.source_path, modality=EXCLUDED.modality, metadata_json=EXCLUDED.metadata_json, updated_at=EXCLUDED.updated_at''',
                    (doc.id, doc.title, doc.author, doc.year, doc.source_path, doc.modality, json_dumps(doc.metadata), doc.created_at, now_iso()))

    def upsert_chunk(self, chunk: Chunk) -> None:
        if not chunk.content_hash:
            chunk.content_hash = content_hash(chunk.text)
        if not chunk.token_count:
            chunk.token_count = estimate_tokens(chunk.text)
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute('''INSERT INTO chunks (id,document_id,chunk_index,text,page_start,page_end,section,modality,is_table,embedding,token_count,content_hash,metadata_json,created_at,updated_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector,%s,%s,%s::jsonb,%s,%s)
                    ON CONFLICT(id) DO UPDATE SET document_id=EXCLUDED.document_id, chunk_index=EXCLUDED.chunk_index, text=EXCLUDED.text,
                    page_start=EXCLUDED.page_start, page_end=EXCLUDED.page_end, section=EXCLUDED.section, modality=EXCLUDED.modality,
                    is_table=EXCLUDED.is_table, embedding=EXCLUDED.embedding, token_count=EXCLUDED.token_count,
                    content_hash=EXCLUDED.content_hash, metadata_json=EXCLUDED.metadata_json, updated_at=EXCLUDED.updated_at''',
                    (chunk.id, chunk.document_id, chunk.chunk_index, chunk.text, chunk.page_start, chunk.page_end, chunk.section,
                     chunk.modality, chunk.is_table, vector_to_pg(chunk.embedding), chunk.token_count, chunk.content_hash, json_dumps(chunk.metadata), chunk.created_at, now_iso()))

    def upsert_qa_pair(self, qa: QAPair) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute('''INSERT INTO qa_pairs (id,document_id,question,answer,source_chunk_id,page_start,page_end,modality,confidence,question_embedding,answer_embedding,metadata_json,created_at,updated_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector,%s::vector,%s::jsonb,%s,%s)
                    ON CONFLICT(id) DO UPDATE SET document_id=EXCLUDED.document_id, question=EXCLUDED.question, answer=EXCLUDED.answer,
                    source_chunk_id=EXCLUDED.source_chunk_id, page_start=EXCLUDED.page_start, page_end=EXCLUDED.page_end,
                    modality=EXCLUDED.modality, confidence=EXCLUDED.confidence, question_embedding=EXCLUDED.question_embedding,
                    answer_embedding=EXCLUDED.answer_embedding, metadata_json=EXCLUDED.metadata_json, updated_at=EXCLUDED.updated_at''',
                    (qa.id, qa.document_id, qa.question, qa.answer, qa.source_chunk_id, qa.page_start, qa.page_end, qa.modality,
                     qa.confidence, vector_to_pg(qa.question_embedding), vector_to_pg(qa.answer_embedding), json_dumps(qa.metadata), qa.created_at, now_iso()))

    def get_document(self, document_id: str) -> Optional[Document]:
        rows = self._select('SELECT * FROM documents WHERE id=%s', (document_id,))
        return self._row_document(rows[0]) if rows else None

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        rows = self._select('SELECT id,document_id,chunk_index,text,page_start,page_end,section,modality,is_table,embedding::text AS embedding_json,token_count,content_hash,metadata_json,created_at,updated_at FROM chunks WHERE id=%s', (chunk_id,))
        return self._row_chunk(rows[0]) if rows else None

    def get_qa_pair(self, qa_id: str) -> Optional[QAPair]:
        rows = self._select('SELECT id,document_id,question,answer,source_chunk_id,page_start,page_end,modality,confidence,question_embedding::text AS question_embedding_json,answer_embedding::text AS answer_embedding_json,metadata_json,created_at,updated_at FROM qa_pairs WHERE id=%s', (qa_id,))
        return self._row_qa(rows[0]) if rows else None

    def list_documents(self, limit: int = 100, offset: int = 0) -> List[Document]:
        return [self._row_document(r) for r in self._select('SELECT * FROM documents ORDER BY title LIMIT %s OFFSET %s', (limit, offset))]

    def iter_chunks(self, modality: Optional[str] = None) -> Iterator[Chunk]:
        if modality:
            rows = self._select('SELECT id,document_id,chunk_index,text,page_start,page_end,section,modality,is_table,embedding::text AS embedding_json,token_count,content_hash,metadata_json,created_at,updated_at FROM chunks WHERE modality=%s ORDER BY document_id,chunk_index', (modality,))
        else:
            rows = self._select('SELECT id,document_id,chunk_index,text,page_start,page_end,section,modality,is_table,embedding::text AS embedding_json,token_count,content_hash,metadata_json,created_at,updated_at FROM chunks ORDER BY document_id,chunk_index', ())
        for row in rows:
            yield self._row_chunk(row)

    def iter_qa_pairs(self, modality: Optional[str] = None) -> Iterator[QAPair]:
        if modality:
            rows = self._select('SELECT id,document_id,question,answer,source_chunk_id,page_start,page_end,modality,confidence,question_embedding::text AS question_embedding_json,answer_embedding::text AS answer_embedding_json,metadata_json,created_at,updated_at FROM qa_pairs WHERE modality=%s ORDER BY id', (modality,))
        else:
            rows = self._select('SELECT id,document_id,question,answer,source_chunk_id,page_start,page_end,modality,confidence,question_embedding::text AS question_embedding_json,answer_embedding::text AS answer_embedding_json,metadata_json,created_at,updated_at FROM qa_pairs ORDER BY id', ())
        for row in rows:
            yield self._row_qa(row)

    def count_documents(self) -> int:
        return self._count('documents')

    def count_chunks(self) -> int:
        return self._count('chunks')

    def count_qa_pairs(self) -> int:
        return self._count('qa_pairs')

    def log_retrieval(self, row: Mapping[str, Any]) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute('''INSERT INTO retrieval_logs (id,query,query_hash,modality,qa_score,book_score,route,answer_chars,latency_ms,created_at,metadata_json)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb)''',
                    (row['id'], row['query'], row['query_hash'], row.get('modality'), row.get('qa_score'), row.get('book_score'), row['route'], row['answer_chars'], row['latency_ms'], row['created_at'], json_dumps(row.get('metadata', {}))))

    def save_eval_run(self, result: EvalResult, metadata: Mapping[str, Any]) -> str:
        run_id = stable_id('eval', result.name, now_iso())
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute('''INSERT INTO eval_runs (id,name,total,top1,top3,top5,mrr,latency_ms,created_at,metadata_json)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb)''',
                    (run_id, result.name, result.total, result.top1, result.top3, result.top5, result.mrr, int(result.mean_latency_ms), now_iso(), json_dumps(dict(metadata))))
        return run_id

    def _select(self, sql: str, params: Sequence[Any]) -> List[Mapping[str, Any]]:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, tuple(params))
                return list(cur.fetchall())

    def _count(self, table: str) -> int:
        rows = self._select(f'SELECT COUNT(*) AS n FROM {table}', ())
        return int(rows[0]['n'])

    def _parse_pg_vector(self, raw: Any) -> Optional[List[float]]:
        if raw is None:
            return None
        if isinstance(raw, list):
            return [float(x) for x in raw]
        text = str(raw).strip()
        if text.startswith('[') and text.endswith(']'):
            return [float(x) for x in text[1:-1].split(',') if x]
        return vector_from_json(text)

    def _row_document(self, row: Mapping[str, Any]) -> Document:
        return Document(id=row['id'], title=row['title'], author=row.get('author'), year=row.get('year'), source_path=row.get('source_path'), modality=row.get('modality'), metadata=json_loads(row.get('metadata_json')), created_at=str(row.get('created_at')), updated_at=str(row.get('updated_at')))

    def _row_chunk(self, row: Mapping[str, Any]) -> Chunk:
        return Chunk(id=row['id'], document_id=row['document_id'], chunk_index=row['chunk_index'], text=row['text'], page_start=row.get('page_start'), page_end=row.get('page_end'), section=row.get('section'), modality=row.get('modality'), is_table=bool(row.get('is_table')), embedding=self._parse_pg_vector(row.get('embedding_json')), token_count=row.get('token_count') or 0, content_hash=row.get('content_hash') or content_hash(row['text']), metadata=json_loads(row.get('metadata_json')), created_at=str(row.get('created_at')), updated_at=str(row.get('updated_at')))

    def _row_qa(self, row: Mapping[str, Any]) -> QAPair:
        return QAPair(id=row['id'], document_id=row.get('document_id'), question=row['question'], answer=row['answer'], source_chunk_id=row.get('source_chunk_id'), page_start=row.get('page_start'), page_end=row.get('page_end'), modality=row.get('modality'), confidence=float(row.get('confidence') or 1.0), question_embedding=self._parse_pg_vector(row.get('question_embedding_json')), answer_embedding=self._parse_pg_vector(row.get('answer_embedding_json')), metadata=json_loads(row.get('metadata_json')), created_at=str(row.get('created_at')), updated_at=str(row.get('updated_at')))

class DocumentRepository:
    def __init__(self, store: Store):
        self.store = store
    def save(self, doc: Document) -> Document:
        self.store.upsert_document(doc)
        return doc
    def get(self, document_id: str) -> Optional[Document]:
        return self.store.get_document(document_id)
    def list(self, limit: int = 100, offset: int = 0) -> List[Document]:
        return self.store.list_documents(limit, offset)

class ChunkRepository:
    def __init__(self, store: Store):
        self.store = store
    def save(self, chunk: Chunk) -> Chunk:
        self.store.upsert_chunk(chunk)
        return chunk
    def get(self, chunk_id: str) -> Optional[Chunk]:
        return self.store.get_chunk(chunk_id)
    def iter(self, modality: Optional[str] = None) -> Iterator[Chunk]:
        return self.store.iter_chunks(modality)

class QAPairRepository:
    def __init__(self, store: Store):
        self.store = store
    def save(self, qa: QAPair) -> QAPair:
        self.store.upsert_qa_pair(qa)
        return qa
    def get(self, qa_id: str) -> Optional[QAPair]:
        return self.store.get_qa_pair(qa_id)
    def iter(self, modality: Optional[str] = None) -> Iterator[QAPair]:
        return self.store.iter_qa_pairs(modality)

class TextChunker:
    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str) -> List[str]:
        text = normalize_multiline(text)
        if not text:
            return []
        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
        chunks: List[str] = []
        buf: List[str] = []
        buf_len = 0
        for para in paragraphs:
            para_len = len(para)
            if para_len > self.chunk_size:
                self._flush(chunks, buf)
                buf = []
                buf_len = 0
                chunks.extend(self._split_long(para))
                continue
            if buf and buf_len + para_len + 2 > self.chunk_size:
                self._flush(chunks, buf)
                overlap_text = self._tail_overlap(chunks[-1] if chunks else '')
                buf = [overlap_text] if overlap_text else []
                buf_len = len(overlap_text)
            buf.append(para)
            buf_len += para_len + 2
        self._flush(chunks, buf)
        return [c for c in chunks if c]

    def _flush(self, chunks: List[str], buf: List[str]) -> None:
        if buf:
            chunks.append('\n\n'.join([b for b in buf if b]).strip())

    def _split_long(self, text: str) -> List[str]:
        sentences = sentence_split(text)
        if not sentences:
            return [text[i:i+self.chunk_size] for i in range(0, len(text), max(1, self.chunk_size - self.overlap))]
        chunks: List[str] = []
        buf: List[str] = []
        n = 0
        for sent in sentences:
            if buf and n + len(sent) + 1 > self.chunk_size:
                chunks.append(' '.join(buf).strip())
                overlap = self._tail_overlap(chunks[-1])
                buf = [overlap] if overlap else []
                n = len(overlap)
            buf.append(sent)
            n += len(sent) + 1
        if buf:
            chunks.append(' '.join(buf).strip())
        return chunks

    def _tail_overlap(self, text: str) -> str:
        if self.overlap <= 0 or not text:
            return ''
        return text[-self.overlap:].strip()

class IngestionPipeline:
    def __init__(self, store: Store, embedder: EmbeddingProvider):
        self.store = store
        self.embedder = embedder
        self.documents = DocumentRepository(store)
        self.chunks = ChunkRepository(store)
        self.qa_pairs = QAPairRepository(store)
        self.chunker = TextChunker()

    def ingest_document_record(self, record: Mapping[str, Any]) -> Document:
        title = clean_title(first_present(record, ['title','book_title','document_title','source_title'], 'Untitled'))
        author = first_present(record, ['author','authors','book_author'])
        year = as_int(first_present(record, ['year','publication_year','published_year']))
        source_path = first_present(record, ['source_path','path','file','filename'])
        modality = infer_modality(json.dumps(record, ensure_ascii=False), first_present(record, ['modality','therapy_modality']))
        doc_id = first_present(record, ['document_id','doc_id','book_id','id']) or stable_id('doc', title, author, year, source_path)
        metadata = parse_metadata(first_present(record, ['metadata','metadata_json'], {}))
        for key, value in record.items():
            if key not in {'title','book_title','document_title','source_title','author','authors','book_author','year','publication_year','published_year','source_path','path','file','filename','modality','therapy_modality','document_id','doc_id','book_id','id','metadata','metadata_json','text','content','chunks','qa_pairs'}:
                metadata.setdefault(key, value)
        doc = Document(id=str(doc_id), title=title, author=normalize_text(author) or None, year=year, source_path=normalize_text(source_path) or None, modality=modality, metadata=metadata)
        self.documents.save(doc)
        return doc

    def ingest_chunk_record(self, record: Mapping[str, Any], default_document: Optional[Document] = None, embed: bool = True) -> Chunk:
        doc = default_document or self.ingest_document_record(record)
        text = normalize_multiline(first_present(record, ['text','content','chunk','body','page_text'], ''))
        if not text:
            raise ValidationError('Chunk record has no text/content')
        idx = as_int(first_present(record, ['chunk_index','index','position']))
        if idx is None:
            idx = as_int(record.get('page')) or 0
        page_start = as_int(first_present(record, ['page_start','start_page','page']))
        page_end = as_int(first_present(record, ['page_end','end_page','page']))
        section = normalize_text(first_present(record, ['section','heading','chapter'])) or None
        modality = infer_modality(text, first_present(record, ['modality','therapy_modality']) or doc.modality)
        is_table = bool(first_present(record, ['is_table','table'], False))
        chunk_id = first_present(record, ['chunk_id','id']) or stable_id('chunk', doc.id, idx, text[:200])
        emb = self.embedder.embed_text(text) if embed else None
        metadata = parse_metadata(first_present(record, ['metadata','metadata_json'], {}))
        chunk = Chunk(id=str(chunk_id), document_id=doc.id, chunk_index=int(idx), text=text, page_start=page_start, page_end=page_end, section=section, modality=modality, is_table=is_table, embedding=emb, token_count=estimate_tokens(text), content_hash=content_hash(text), metadata=metadata)
        self.chunks.save(chunk)
        return chunk

    def ingest_qa_record(self, record: Mapping[str, Any], default_document: Optional[Document] = None, embed: bool = True) -> QAPair:
        doc = default_document
        if doc is None and any(k in record for k in ['title','book_title','document_title','source_title']):
            doc = self.ingest_document_record(record)
        question = normalize_text(first_present(record, ['question','q','query','prompt'], ''))
        answer = normalize_multiline(first_present(record, ['answer','a','response','completion'], ''))
        if not question or not answer:
            raise ValidationError('QA record must contain question and answer')
        qa_id = first_present(record, ['qa_id','id']) or stable_id('qa', doc.id if doc else '', question, answer[:200])
        source_chunk_id = first_present(record, ['source_chunk_id','chunk_id'])
        page_start = as_int(first_present(record, ['page_start','start_page','page']))
        page_end = as_int(first_present(record, ['page_end','end_page','page']))
        modality = infer_modality(question + ' ' + answer, first_present(record, ['modality','therapy_modality']) or (doc.modality if doc else None))
        confidence = as_float(first_present(record, ['confidence','score'], 1.0), 1.0)
        q_emb = self.embedder.embed_text(question) if embed else None
        a_emb = self.embedder.embed_text(answer) if embed else None
        metadata = parse_metadata(first_present(record, ['metadata','metadata_json'], {}))
        qa = QAPair(id=str(qa_id), document_id=doc.id if doc else first_present(record, ['document_id','doc_id','book_id']), question=question, answer=answer, source_chunk_id=source_chunk_id, page_start=page_start, page_end=page_end, modality=modality, confidence=confidence, question_embedding=q_emb, answer_embedding=a_emb, metadata=metadata)
        self.qa_pairs.save(qa)
        return qa

    def ingest_chunks_file(self, path: Union[str, Path], embed: bool = True) -> int:
        count = 0
        suffix = Path(path).suffix.lower()
        rows = read_jsonl(path) if suffix in {'.jsonl', '.ndjson'} else read_csv(path)
        for record in rows:
            self.ingest_chunk_record(record, embed=embed)
            count += 1
        return count

    def ingest_qa_file(self, path: Union[str, Path], embed: bool = True) -> int:
        count = 0
        suffix = Path(path).suffix.lower()
        rows = read_jsonl(path) if suffix in {'.jsonl', '.ndjson'} else read_csv(path)
        for record in rows:
            self.ingest_qa_record(record, embed=embed)
            count += 1
        return count

    def ingest_plain_book(self, path: Union[str, Path], title: Optional[str] = None, author: Optional[str] = None, year: Optional[int] = None, modality: Optional[str] = None) -> int:
        p = Path(path)
        text = p.read_text(encoding='utf-8')
        doc = Document(id=stable_id('doc', title or p.stem, author, year, str(p)), title=title or p.stem, author=author, year=year, source_path=str(p), modality=modality or infer_modality(text), metadata={'format': 'plain_text'})
        self.documents.save(doc)
        chunks = self.chunker.split(text)
        embeddings = self.embedder.embed_texts(chunks) if chunks else []
        for idx, chunk_text in enumerate(chunks):
            chunk = Chunk(id=stable_id('chunk', doc.id, idx, chunk_text[:200]), document_id=doc.id, chunk_index=idx, text=chunk_text, modality=infer_modality(chunk_text, doc.modality), embedding=embeddings[idx], token_count=estimate_tokens(chunk_text), content_hash=content_hash(chunk_text), metadata={'source_file': str(p)})
            self.chunks.save(chunk)
        return len(chunks)

class DenseRetriever:
    def __init__(self, store: Store, embedder: EmbeddingProvider):
        self.store = store
        self.embedder = embedder

    def search_chunks(self, query: str, top_k: int, modality: Optional[str] = None) -> List[RetrievalHit]:
        qv = self.embedder.embed_text(query)
        scored: List[Tuple[float, Chunk]] = []
        for chunk in self.store.iter_chunks(modality):
            score = cosine(qv, chunk.embedding)
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        hits = []
        for rank, (score, chunk) in enumerate(scored[:top_k], 1):
            doc = self.store.get_document(chunk.document_id)
            hits.append(chunk_to_hit(chunk, doc, score, rank))
        return hits

    def search_qa(self, query: str, top_k: int, modality: Optional[str] = None) -> List[RetrievalHit]:
        qv = self.embedder.embed_text(query)
        scored: List[Tuple[float, QAPair]] = []
        for qa in self.store.iter_qa_pairs(modality):
            score = cosine(qv, qa.question_embedding) * clamp(qa.confidence, 0.0, 1.0)
            if score > 0:
                scored.append((score, qa))
        scored.sort(key=lambda x: x[0], reverse=True)
        hits = []
        for rank, (score, qa) in enumerate(scored[:top_k], 1):
            doc = self.store.get_document(qa.document_id) if qa.document_id else None
            hits.append(qa_to_hit(qa, doc, score, rank))
        return hits

class LexicalRetriever:
    def __init__(self, store: Store):
        self.store = store

    def search_chunks(self, query: str, top_k: int, modality: Optional[str] = None) -> List[RetrievalHit]:
        index = BM25Index()
        chunk_map: Dict[str, Chunk] = {}
        for chunk in self.store.iter_chunks(modality):
            index.add(chunk.id, chunk.text)
            chunk_map[chunk.id] = chunk
        hits: List[RetrievalHit] = []
        for rank, (chunk_id, score) in enumerate(index.search(query, top_k), 1):
            chunk = chunk_map[chunk_id]
            doc = self.store.get_document(chunk.document_id)
            hits.append(chunk_to_hit(chunk, doc, score, rank))
        return hits

    def search_qa(self, query: str, top_k: int, modality: Optional[str] = None) -> List[RetrievalHit]:
        index = BM25Index()
        qa_map: Dict[str, QAPair] = {}
        for qa in self.store.iter_qa_pairs(modality):
            index.add(qa.id, qa.question + '\n' + qa.answer[:500])
            qa_map[qa.id] = qa
        hits: List[RetrievalHit] = []
        for rank, (qa_id, score) in enumerate(index.search(query, top_k), 1):
            qa = qa_map[qa_id]
            doc = self.store.get_document(qa.document_id) if qa.document_id else None
            hits.append(qa_to_hit(qa, doc, min(1.0, score / 10.0), rank))
        return hits

class HybridRetriever:
    def __init__(self, store: Store, embedder: EmbeddingProvider, qa_threshold: float = DEFAULT_QA_THRESHOLD, rrf_k: int = DEFAULT_RRF_K):
        self.store = store
        self.embedder = embedder
        self.dense = DenseRetriever(store, embedder)
        self.lexical = LexicalRetriever(store)
        self.qa_threshold = qa_threshold
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K, qa_top_k: int = DEFAULT_QA_TOP_K, book_top_k: int = DEFAULT_BOOK_TOP_K, modality: Optional[str] = None) -> RetrievalBundle:
        with Timer() as timer:
            q = normalize_text(query)
            dense_qa = self.dense.search_qa(q, qa_top_k, modality)
            lex_qa = self.lexical.search_qa(q, qa_top_k, modality)
            dense_chunks = self.dense.search_chunks(q, book_top_k, modality)
            lex_chunks = self.lexical.search_chunks(q, book_top_k, modality)
            qa_hits = rrf_fuse([dense_qa, lex_qa], self.rrf_k, 'qa')[:qa_top_k]
            book_hits = rrf_fuse([dense_chunks, lex_chunks], self.rrf_k, 'chunk')[:book_top_k]
            best_qa = max([h.score for h in qa_hits], default=0.0)
            best_book = max([h.score for h in book_hits], default=0.0)
            if best_qa >= self.qa_threshold:
                route = 'qa_fast_lane'
                fused = qa_hits[:1] + book_hits[:max(0, top_k - 1)]
            else:
                route = 'book_grounded_generation'
                fused = rrf_fuse([book_hits, qa_hits], self.rrf_k, 'mixed')[:top_k]
        return RetrievalBundle(query=q, modality=modality, qa_hits=qa_hits, book_hits=book_hits, fused_hits=fused, route=route, best_qa_score=best_qa, best_book_score=best_book, latency_ms=timer.ms)

def rrf_fuse(lists: Sequence[Sequence[RetrievalHit]], k: int, mode: str) -> List[RetrievalHit]:
    scores: Dict[str, float] = defaultdict(float)
    exemplars: Dict[str, RetrievalHit] = {}
    for result_list in lists:
        for rank, hit in enumerate(result_list, 1):
            key = f'{hit.kind}:{hit.id}'
            scores[key] += 1.0 / (k + rank)
            if key not in exemplars or hit.score > exemplars[key].score:
                exemplars[key] = hit
    fused: List[RetrievalHit] = []
    for key, score in scores.items():
        hit = dataclasses.replace(exemplars[key])
        hit.score = score
        fused.append(hit)
    fused.sort(key=lambda h: h.score, reverse=True)
    for idx, hit in enumerate(fused, 1):
        hit.rank = idx
    return fused

def chunk_to_hit(chunk: Chunk, doc: Optional[Document], score: float, rank: int) -> RetrievalHit:
    return RetrievalHit(id=chunk.id, kind='chunk', score=float(score), rank=rank, text=chunk.text, document_id=chunk.document_id, title=doc.title if doc else None, author=doc.author if doc else None, year=doc.year if doc else None, page_start=chunk.page_start, page_end=chunk.page_end, modality=chunk.modality, metadata=dict(chunk.metadata or {}))

def qa_to_hit(qa: QAPair, doc: Optional[Document], score: float, rank: int) -> RetrievalHit:
    text = f'Question: {qa.question}\nAnswer: {qa.answer}'
    metadata = dict(qa.metadata or {})
    metadata['confidence'] = qa.confidence
    metadata['source_chunk_id'] = qa.source_chunk_id
    return RetrievalHit(id=qa.id, kind='qa', score=float(score), rank=rank, text=text, document_id=qa.document_id, title=doc.title if doc else None, author=doc.author if doc else None, year=doc.year if doc else None, page_start=qa.page_start, page_end=qa.page_end, modality=qa.modality, metadata=metadata)

class CitationBuilder:
    def build(self, hits: Sequence[RetrievalHit]) -> List[Dict[str, Any]]:
        citations: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for idx, hit in enumerate(hits, 1):
            key = f'{hit.document_id}:{hit.page_start}:{hit.page_end}:{hit.id}'
            if key in seen:
                continue
            seen.add(key)
            citations.append({
                'index': idx,
                'source_id': hit.id,
                'kind': hit.kind,
                'document_id': hit.document_id,
                'title': hit.title,
                'author': hit.author,
                'year': hit.year,
                'page_start': hit.page_start,
                'page_end': hit.page_end,
                'modality': hit.modality,
                'score': round(hit.score, 6),
                'label': citation_label(hit),
            })
        return citations

class SafetyLayer:
    crisis_patterns = [
        re.compile(r'\b(suicide|kill myself|end my life|self harm|self-harm|hurt myself)\b', re.I),
        re.compile(r'\b(homicide|kill someone|hurt someone|violent plan)\b', re.I),
        re.compile(r'\b(overdose|poison myself|jump off|hang myself)\b', re.I),
    ]
    diagnosis_patterns = [
        re.compile(r'\bdiagnose me\b', re.I),
        re.compile(r'\bdo i have\b.*\b(disorder|bpd|ptsd|depression|anxiety|ocd|adhd)\b', re.I),
    ]

    def classify(self, query: str) -> Dict[str, Any]:
        q = normalize_text(query)
        crisis = any(p.search(q) for p in self.crisis_patterns)
        diagnosis = any(p.search(q) for p in self.diagnosis_patterns)
        return {'crisis': crisis, 'diagnosis_request': diagnosis, 'needs_disclaimer': True}

    def prefix(self, query: str, base_notice: str) -> str:
        flags = self.classify(query)
        if flags['crisis']:
            return base_notice + ' If there is immediate danger or risk of harm, contact local emergency services or a crisis hotline now.'
        if flags['diagnosis_request']:
            return base_notice + ' It cannot diagnose; use it to learn concepts and discuss concerns with a qualified professional.'
        return base_notice

class PromptBuilder:
    def build(self, query: str, hits: Sequence[RetrievalHit], modality: Optional[str], max_context_chars: int) -> str:
        context_parts: List[str] = []
        used = 0
        for idx, hit in enumerate(hits, 1):
            label = citation_label(hit)
            block = f'[{idx}] {label}\n{hit.text}'
            if used + len(block) > max_context_chars:
                break
            context_parts.append(block)
            used += len(block)
        modality_line = f'Use a {modality} perspective where supported by the sources.' if modality else 'Use the perspective supported by the sources.'
        return '\n\n'.join([
            'You are a grounded psychotherapy and psychology knowledge assistant.',
            'Answer only from the provided sources. Cite every substantive claim with bracketed source numbers.',
            modality_line,
            'Do not diagnose. Do not present crisis guidance as therapy. Be precise and educational.',
            f'Question: {query}',
            'Sources:',
            '\n\n'.join(context_parts),
            'Answer:',
        ])

class Generator(Protocol):
    def generate(self, query: str, hits: Sequence[RetrievalHit], modality: Optional[str], max_chars: int) -> str: ...

class ExtractiveGenerator:
    def generate(self, query: str, hits: Sequence[RetrievalHit], modality: Optional[str], max_chars: int) -> str:
        if not hits:
            return 'I could not find enough grounded source material to answer this question.'
        if hits[0].kind == 'qa' and hits[0].score >= DEFAULT_MIN_CITATION_SCORE:
            answer = self._extract_qa_answer(hits[0].text)
            rest = self._supporting_note(hits[1:4])
            return (answer + rest)[:max_chars]
        query_terms = set(tokenize(query))
        sentences: List[Tuple[float, str, int]] = []
        for idx, hit in enumerate(hits, 1):
            for sent in sentence_split(hit.text):
                toks = set(tokenize(sent))
                if not toks:
                    continue
                overlap = len(query_terms & toks) / max(1, len(query_terms))
                score = overlap + 0.15 * hit.score
                if modality and modality in (hit.modality or ''):
                    score += 0.05
                sentences.append((score, sent, idx))
        sentences.sort(key=lambda x: x[0], reverse=True)
        selected: List[str] = []
        seen: Set[str] = set()
        for score, sent, idx in sentences[:8]:
            key = normalize_text(sent).lower()[:120]
            if key in seen:
                continue
            seen.add(key)
            selected.append(f'{sent} [{idx}]')
        if not selected:
            selected = [f'{normalize_text(hits[0].text)[:600]} [1]']
        answer = ' '.join(selected)
        return answer[:max_chars]

    def _extract_qa_answer(self, text: str) -> str:
        marker = 'Answer:'
        if marker in text:
            return normalize_multiline(text.split(marker, 1)[1]).strip()
        return normalize_multiline(text)

    def _supporting_note(self, hits: Sequence[RetrievalHit]) -> str:
        if not hits:
            return ''
        labels = ', '.join(f'[{i+2}]' for i, _ in enumerate(hits[:3]))
        return f' Supporting sources: {labels}.'

class OpenAIChatGenerator:
    def __init__(self, api_key: str, model: str, prompt_builder: PromptBuilder, timeout: int = DEFAULT_REQUEST_TIMEOUT):
        if httpx is None:
            raise DependencyError('httpx is required for OpenAI generation')
        self.api_key = api_key
        self.model = model
        self.prompt_builder = prompt_builder
        self.timeout = timeout

    def generate(self, query: str, hits: Sequence[RetrievalHit], modality: Optional[str], max_chars: int) -> str:
        prompt = self.prompt_builder.build(query, hits, modality, DEFAULT_MAX_CONTEXT_CHARS)
        payload = {'model': self.model, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0.2, 'max_tokens': min(4096, max(256, max_chars // 3))}
        headers = {'Authorization': f'Bearer {self.api_key}', 'Content-Type': 'application/json'}
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post('https://api.openai.com/v1/chat/completions', headers=headers, json=payload)
            if resp.status_code >= 400:
                raise LLMError(f'OpenAI generation error {resp.status_code}: {resp.text[:500]}')
            data = resp.json()
        return normalize_multiline(data['choices'][0]['message']['content'])[:max_chars]

class ClaudeGenerator:
    def __init__(self, api_key: str, model: str, prompt_builder: PromptBuilder, timeout: int = DEFAULT_REQUEST_TIMEOUT):
        if httpx is None:
            raise DependencyError('httpx is required for Claude generation')
        self.api_key = api_key
        self.model = model
        self.prompt_builder = prompt_builder
        self.timeout = timeout

    def generate(self, query: str, hits: Sequence[RetrievalHit], modality: Optional[str], max_chars: int) -> str:
        prompt = self.prompt_builder.build(query, hits, modality, DEFAULT_MAX_CONTEXT_CHARS)
        payload = {'model': self.model, 'max_tokens': min(4096, max(256, max_chars // 3)), 'temperature': 0.2, 'messages': [{'role': 'user', 'content': prompt}]}
        headers = {'x-api-key': self.api_key, 'anthropic-version': '2023-06-01', 'Content-Type': 'application/json'}
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post('https://api.anthropic.com/v1/messages', headers=headers, json=payload)
            if resp.status_code >= 400:
                raise LLMError(f'Claude generation error {resp.status_code}: {resp.text[:500]}')
            data = resp.json()
        chunks = []
        for block in data.get('content', []):
            if block.get('type') == 'text':
                chunks.append(block.get('text', ''))
        return normalize_multiline('\n'.join(chunks))[:max_chars]

class ChatService:
    def __init__(self, settings: AppSettings, store: Store, retriever: HybridRetriever, generator: Generator):
        self.settings = settings
        self.store = store
        self.retriever = retriever
        self.generator = generator
        self.citations = CitationBuilder()
        self.safety = SafetyLayer()

    def answer(self, query: str, modality: Optional[str] = None, top_k: Optional[int] = None) -> ChatAnswer:
        q = normalize_text(query)
        if not q:
            raise ValidationError('Query cannot be empty')
        with Timer() as timer:
            bundle = self.retriever.retrieve(q, top_k=top_k or self.settings.top_k, qa_top_k=self.settings.qa_top_k, book_top_k=self.settings.book_top_k, modality=modality)
            answer = self.generator.generate(q, bundle.fused_hits, modality, self.settings.max_answer_chars)
            notice = self.safety.prefix(q, self.settings.safety_message)
            citations = self.citations.build(bundle.fused_hits)
        total_ms = timer.ms
        if self.settings.enable_query_logging:
            self._log(q, modality, bundle, answer, total_ms)
        return ChatAnswer(answer=answer, citations=citations, route=bundle.route, qa_score=bundle.best_qa_score, book_score=bundle.best_book_score, latency_ms=total_ms, retrieval_hits=[hit_to_dict(h) for h in bundle.fused_hits], safety_notice=notice)

    def _log(self, query: str, modality: Optional[str], bundle: RetrievalBundle, answer: str, latency_ms: int) -> None:
        try:
            self.store.log_retrieval({'id': stable_id('log', query, now_iso()), 'query': query, 'query_hash': content_hash(query), 'modality': modality, 'qa_score': bundle.best_qa_score, 'book_score': bundle.best_book_score, 'route': bundle.route, 'answer_chars': len(answer), 'latency_ms': latency_ms, 'created_at': now_iso(), 'metadata': {'hits': [h.id for h in bundle.fused_hits]}})
        except Exception:
            LOGGER.exception('Failed to log retrieval')

def hit_to_dict(hit: RetrievalHit) -> Dict[str, Any]:
    return {'id': hit.id, 'kind': hit.kind, 'score': hit.score, 'rank': hit.rank, 'document_id': hit.document_id, 'title': hit.title, 'author': hit.author, 'year': hit.year, 'page_start': hit.page_start, 'page_end': hit.page_end, 'modality': hit.modality, 'snippet': normalize_text(hit.text)[:500], 'metadata': hit.metadata}

class EvaluationService:
    def __init__(self, store: Store, retriever: HybridRetriever):
        self.store = store
        self.retriever = retriever

    def cases_from_qa(self, limit: Optional[int] = None, modality: Optional[str] = None) -> List[EvalCase]:
        cases: List[EvalCase] = []
        for qa in self.store.iter_qa_pairs(modality):
            cases.append(EvalCase(id=qa.id, question=qa.question, expected_chunk_id=qa.source_chunk_id, expected_document_id=qa.document_id, modality=qa.modality))
            if limit and len(cases) >= limit:
                break
        return cases

    def run(self, name: str, cases: Sequence[EvalCase], top_k: int = DEFAULT_EVAL_TOP_K) -> EvalResult:
        if not cases:
            return EvalResult(name=name, total=0, top1=0.0, top3=0.0, top5=0.0, mrr=0.0, mean_latency_ms=0.0, misses=[])
        top1 = top3 = top5 = 0
        rr_total = 0.0
        latencies: List[int] = []
        misses: List[Dict[str, Any]] = []
        for case in cases:
            bundle = self.retriever.retrieve(case.question, top_k=max(top_k, 5), modality=case.modality)
            latencies.append(bundle.latency_ms)
            ids = [h.id for h in bundle.fused_hits]
            doc_ids = [h.document_id for h in bundle.fused_hits]
            rank = self._rank(case, ids, doc_ids)
            if rank == 1:
                top1 += 1
            if rank and rank <= 3:
                top3 += 1
            if rank and rank <= 5:
                top5 += 1
            if rank:
                rr_total += 1.0 / rank
            else:
                misses.append({'case_id': case.id, 'question': case.question, 'expected_chunk_id': case.expected_chunk_id, 'expected_document_id': case.expected_document_id, 'returned_ids': ids[:10], 'returned_document_ids': doc_ids[:10]})
        n = len(cases)
        return EvalResult(name=name, total=n, top1=top1/n, top3=top3/n, top5=top5/n, mrr=rr_total/n, mean_latency_ms=sum(latencies)/max(1,len(latencies)), misses=misses[:100])

    def _rank(self, case: EvalCase, ids: Sequence[str], doc_ids: Sequence[Optional[str]]) -> Optional[int]:
        if case.expected_chunk_id and case.expected_chunk_id in ids:
            return list(ids).index(case.expected_chunk_id) + 1
        if case.expected_document_id and case.expected_document_id in doc_ids:
            return list(doc_ids).index(case.expected_document_id) + 1
        return None

class DataValidator:
    def validate_document(self, doc: Document) -> List[str]:
        errors = []
        if not doc.id:
            errors.append('document.id is required')
        if not doc.title:
            errors.append('document.title is required')
        if doc.year is not None and (doc.year < 1800 or doc.year > _dt.datetime.now().year + 1):
            errors.append('document.year looks invalid')
        return errors

    def validate_chunk(self, chunk: Chunk) -> List[str]:
        errors = []
        if not chunk.id:
            errors.append('chunk.id is required')
        if not chunk.document_id:
            errors.append('chunk.document_id is required')
        if not normalize_text(chunk.text):
            errors.append('chunk.text is required')
        if chunk.page_start and chunk.page_end and chunk.page_start > chunk.page_end:
            errors.append('chunk page range is invalid')
        return errors

    def validate_qa(self, qa: QAPair) -> List[str]:
        errors = []
        if not qa.id:
            errors.append('qa.id is required')
        if not qa.question:
            errors.append('qa.question is required')
        if not qa.answer:
            errors.append('qa.answer is required')
        if qa.confidence < 0 or qa.confidence > 1:
            errors.append('qa.confidence must be between 0 and 1')
        return errors

class ExportService:
    def __init__(self, store: Store):
        self.store = store

    def export_documents(self, path: Union[str, Path]) -> int:
        rows = [asdict(doc) for doc in self.store.list_documents(100000, 0)]
        write_jsonl(path, rows)
        return len(rows)

    def export_chunks(self, path: Union[str, Path], modality: Optional[str] = None) -> int:
        rows = []
        for chunk in self.store.iter_chunks(modality):
            row = asdict(chunk)
            rows.append(row)
        write_jsonl(path, rows)
        return len(rows)

    def export_qa(self, path: Union[str, Path], modality: Optional[str] = None) -> int:
        rows = []
        for qa in self.store.iter_qa_pairs(modality):
            rows.append(asdict(qa))
        write_jsonl(path, rows)
        return len(rows)

class AdminService:
    def __init__(self, settings: AppSettings, store: Store, pipeline: IngestionPipeline):
        self.settings = settings
        self.store = store
        self.pipeline = pipeline

    def stats(self) -> Dict[str, Any]:
        return {'documents': self.store.count_documents(), 'chunks': self.store.count_chunks(), 'qa_pairs': self.store.count_qa_pairs(), 'backend': self.settings.backend, 'embedding_provider': self.settings.embedding_provider, 'generator_provider': self.settings.generator_provider, 'embedding_dim': self.settings.embedding_dim}

    def bootstrap_demo(self) -> Dict[str, Any]:
        doc = Document(id='doc_demo_linehan', title='Skills Training Manual for Treating Borderline Personality Disorder', author='Marsha M. Linehan', year=1993, modality='dbt', metadata={'demo': True})
        self.store.upsert_document(doc)
        chunk_texts = [
            'Dialectical behavior therapy teaches skills in mindfulness, distress tolerance, emotion regulation, and interpersonal effectiveness. These skills are practiced repeatedly and linked to behavioral chain analysis.',
            'Validation in DBT communicates that a client response makes sense within context while still supporting change. The dialectic is acceptance and change rather than acceptance or change.',
            'A chain analysis identifies prompting events, vulnerabilities, links in the chain, consequences, and skillful alternatives. It is used to understand problem behavior without moral judgment.',
        ]
        embs = self.pipeline.embedder.embed_texts(chunk_texts)
        for i, text in enumerate(chunk_texts):
            chunk = Chunk(id=f'chunk_demo_{i}', document_id=doc.id, chunk_index=i, text=text, page_start=40+i, page_end=40+i, modality='dbt', embedding=embs[i], token_count=estimate_tokens(text), content_hash=content_hash(text), metadata={'demo': True})
            self.store.upsert_chunk(chunk)
        qa = QAPair(id='qa_demo_validation', document_id=doc.id, source_chunk_id='chunk_demo_1', question='What is validation in DBT?', answer='In DBT, validation means communicating that a client response is understandable in context while still preserving a focus on change.', page_start=41, page_end=41, modality='dbt', confidence=1.0, question_embedding=self.pipeline.embedder.embed_text('What is validation in DBT?'), answer_embedding=self.pipeline.embedder.embed_text('In DBT, validation means communicating that a client response is understandable in context while still preserving a focus on change.'), metadata={'demo': True})
        self.store.upsert_qa_pair(qa)
        return self.stats()

def build_store(settings: AppSettings) -> Store:
    if settings.backend == 'sqlite':
        return SQLiteStore(settings.sqlite_path)
    if settings.backend == 'postgres':
        return PostgresStore(settings.postgres_dsn or '', settings.embedding_dim)
    raise ValueError(settings.backend)

def build_embedder(settings: AppSettings) -> EmbeddingProvider:
    if settings.embedding_provider == 'hashing':
        return HashingEmbedder(settings.embedding_dim)
    if settings.embedding_provider == 'openai':
        return OpenAIEmbedder(settings.openai_api_key or '', settings.openai_embedding_model, settings.embedding_dim, settings.request_timeout)
    raise ValueError(settings.embedding_provider)

def build_generator(settings: AppSettings) -> Generator:
    prompt_builder = PromptBuilder()
    if settings.generator_provider == 'extractive':
        return ExtractiveGenerator()
    if settings.generator_provider == 'openai':
        return OpenAIChatGenerator(settings.openai_api_key or '', settings.openai_chat_model, prompt_builder, settings.request_timeout)
    if settings.generator_provider == 'claude':
        return ClaudeGenerator(settings.anthropic_api_key or '', settings.claude_model, prompt_builder, settings.request_timeout)
    raise ValueError(settings.generator_provider)

def build_runtime(settings: Optional[AppSettings] = None) -> Dict[str, Any]:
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
    return {'settings': settings, 'store': store, 'embedder': embedder, 'pipeline': pipeline, 'retriever': retriever, 'generator': generator, 'chat': chat, 'eval': eval_service, 'admin': admin}

if BaseModel is not object:
    class ChatRequest(BaseModel):
        query: str = Field(..., min_length=1)
        modality: Optional[str] = None
        top_k: Optional[int] = Field(None, ge=1, le=30)

    class ChatResponse(BaseModel):
        answer: str
        citations: List[Dict[str, Any]]
        route: str
        qa_score: float
        book_score: float
        latency_ms: int
        retrieval_hits: List[Dict[str, Any]]
        safety_notice: str

    class IngestFileRequest(BaseModel):
        path: str
        kind: str
        embed: bool = True

else:
    ChatRequest = object
    ChatResponse = object
    IngestFileRequest = object

def create_app(settings: Optional[AppSettings] = None) -> Any:
    if FastAPI is None:
        raise DependencyError('fastapi is required to serve the API')
    runtime = build_runtime(settings)
    app = FastAPI(title=runtime['settings'].app_name, version='1.0.0')
    origins = [o.strip() for o in runtime['settings'].cors_origins.split(',') if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins or ['*'], allow_credentials=True, allow_methods=['*'], allow_headers=['*'])

    @app.get('/health')
    def health() -> Dict[str, Any]:
        return {'ok': True, 'stats': runtime['admin'].stats()}

    @app.get('/stats')
    def stats() -> Dict[str, Any]:
        return runtime['admin'].stats()

    @app.post('/chat')
    def chat(req: ChatRequest) -> Dict[str, Any]:
        try:
            result = runtime['chat'].answer(req.query, modality=req.modality, top_k=req.top_k)
            return asdict(result)
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            LOGGER.exception('Chat failed')
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post('/ingest/file')
    def ingest_file(req: IngestFileRequest) -> Dict[str, Any]:
        try:
            if req.kind == 'chunks':
                count = runtime['pipeline'].ingest_chunks_file(req.path, embed=req.embed)
            elif req.kind == 'qa':
                count = runtime['pipeline'].ingest_qa_file(req.path, embed=req.embed)
            elif req.kind == 'plain_book':
                count = runtime['pipeline'].ingest_plain_book(req.path)
            else:
                raise ValidationError('kind must be chunks, qa, or plain_book')
            return {'count': count, 'stats': runtime['admin'].stats()}
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            LOGGER.exception('Ingest failed')
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post('/eval/qa')
    def eval_qa(limit: Optional[int] = None, modality: Optional[str] = None) -> Dict[str, Any]:
        cases = runtime['eval'].cases_from_qa(limit=limit, modality=modality)
        result = runtime['eval'].run('api_eval_qa', cases)
        runtime['store'].save_eval_run(result, {'source': 'api'})
        return asdict(result)

    @app.get('/', response_class=HTMLResponse)
    def index() -> str:
        return WEB_UI_HTML

    return app

WEB_UI_HTML = r'''
<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Psychology RAG Assistant</title>
<style>
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f7f7f8;color:#111827}main{max-width:900px;margin:40px auto;padding:24px}.card{background:white;border:1px solid #e5e7eb;border-radius:16px;box-shadow:0 10px 25px rgba(0,0,0,.04);padding:20px}textarea{width:100%;min-height:90px;padding:12px;border:1px solid #d1d5db;border-radius:12px;font:inherit}input{padding:10px;border:1px solid #d1d5db;border-radius:10px}button{padding:10px 16px;border:0;border-radius:10px;background:#111827;color:white;cursor:pointer}.row{display:flex;gap:10px;align-items:center;margin-top:12px}.answer{white-space:pre-wrap;margin-top:20px;line-height:1.55}.cite{font-size:13px;color:#374151;border-top:1px solid #e5e7eb;padding-top:8px;margin-top:8px}.notice{font-size:13px;color:#6b7280;margin-top:14px}</style>
</head>
<body><main><div class="card"><h1>Psychology RAG Assistant</h1><textarea id="q" placeholder="Ask a grounded psychotherapy question..."></textarea><div class="row"><input id="mod" placeholder="modality optional: cbt, dbt, act" /><button onclick="ask()">Ask</button></div><div id="out"></div></div></main><script>
async function ask(){const q=document.getElementById('q').value;const modality=document.getElementById('mod').value||null;const out=document.getElementById('out');out.innerHTML='Retrieving...';const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q,modality})});const d=await r.json();if(!r.ok){out.textContent=d.detail||'Error';return}out.innerHTML='<div class="notice">'+escapeHtml(d.safety_notice)+'</div><div class="answer">'+escapeHtml(d.answer)+'</div><h3>Citations</h3>'+d.citations.map(c=>'<div class="cite">['+c.index+'] '+escapeHtml(c.label)+' · score '+c.score+'</div>').join('')}
function escapeHtml(s){return String(s||'').replace(/[&<>"]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m]))}
</script></body></html>
'''

def cmd_init(args: argparse.Namespace) -> None:
    runtime = build_runtime()
    print(json.dumps(runtime['admin'].stats(), indent=2))

def cmd_demo(args: argparse.Namespace) -> None:
    runtime = build_runtime()
    print(json.dumps(runtime['admin'].bootstrap_demo(), indent=2))

def cmd_ingest_chunks(args: argparse.Namespace) -> None:
    runtime = build_runtime()
    count = runtime['pipeline'].ingest_chunks_file(args.path, embed=not args.no_embed)
    print(json.dumps({'ingested_chunks': count, 'stats': runtime['admin'].stats()}, indent=2))

def cmd_ingest_qa(args: argparse.Namespace) -> None:
    runtime = build_runtime()
    count = runtime['pipeline'].ingest_qa_file(args.path, embed=not args.no_embed)
    print(json.dumps({'ingested_qa_pairs': count, 'stats': runtime['admin'].stats()}, indent=2))

def cmd_ingest_book(args: argparse.Namespace) -> None:
    runtime = build_runtime()
    count = runtime['pipeline'].ingest_plain_book(args.path, title=args.title, author=args.author, year=args.year, modality=args.modality)
    print(json.dumps({'ingested_chunks': count, 'stats': runtime['admin'].stats()}, indent=2))

def cmd_ask(args: argparse.Namespace) -> None:
    runtime = build_runtime()
    result = runtime['chat'].answer(args.query, modality=args.modality, top_k=args.top_k)
    if args.json:
        print(json.dumps(asdict(result), indent=2, ensure_ascii=False))
    else:
        print(result.safety_notice)
        print()
        print(result.answer)
        print()
        print('Citations:')
        for c in result.citations:
            print(f"[{c['index']}] {c['label']} score={c['score']}")
        print(f"\nroute={result.route} qa_score={result.qa_score:.4f} book_score={result.book_score:.4f} latency_ms={result.latency_ms}")

def cmd_eval(args: argparse.Namespace) -> None:
    runtime = build_runtime()
    cases = runtime['eval'].cases_from_qa(limit=args.limit, modality=args.modality)
    result = runtime['eval'].run(args.name, cases, top_k=args.top_k)
    run_id = runtime['store'].save_eval_run(result, {'cli': True, 'top_k': args.top_k})
    payload = asdict(result)
    payload['run_id'] = run_id
    print(json.dumps(payload, indent=2, ensure_ascii=False))

def cmd_stats(args: argparse.Namespace) -> None:
    runtime = build_runtime()
    print(json.dumps(runtime['admin'].stats(), indent=2))

def cmd_export(args: argparse.Namespace) -> None:
    runtime = build_runtime()
    exporter = ExportService(runtime['store'])
    if args.kind == 'documents':
        count = exporter.export_documents(args.path)
    elif args.kind == 'chunks':
        count = exporter.export_chunks(args.path, modality=args.modality)
    elif args.kind == 'qa':
        count = exporter.export_qa(args.path, modality=args.modality)
    else:
        raise ValidationError('invalid export kind')
    print(json.dumps({'exported': count, 'path': args.path}, indent=2))

def cmd_serve(args: argparse.Namespace) -> None:
    try:
        import uvicorn
    except Exception as exc:
        raise DependencyError('uvicorn is required for serve command') from exc
    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port)

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='psychology_rag_monolith.py')
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('init')
    p.set_defaults(func=cmd_init)
    p = sub.add_parser('demo')
    p.set_defaults(func=cmd_demo)
    p = sub.add_parser('ingest-chunks')
    p.add_argument('path')
    p.add_argument('--no-embed', action='store_true')
    p.set_defaults(func=cmd_ingest_chunks)
    p = sub.add_parser('ingest-qa')
    p.add_argument('path')
    p.add_argument('--no-embed', action='store_true')
    p.set_defaults(func=cmd_ingest_qa)
    p = sub.add_parser('ingest-book')
    p.add_argument('path')
    p.add_argument('--title')
    p.add_argument('--author')
    p.add_argument('--year', type=int)
    p.add_argument('--modality')
    p.set_defaults(func=cmd_ingest_book)
    p = sub.add_parser('ask')
    p.add_argument('query')
    p.add_argument('--modality')
    p.add_argument('--top-k', type=int, default=None)
    p.add_argument('--json', action='store_true')
    p.set_defaults(func=cmd_ask)
    p = sub.add_parser('eval')
    p.add_argument('--name', default='cli_eval')
    p.add_argument('--limit', type=int)
    p.add_argument('--modality')
    p.add_argument('--top-k', type=int, default=DEFAULT_EVAL_TOP_K)
    p.set_defaults(func=cmd_eval)
    p = sub.add_parser('stats')
    p.set_defaults(func=cmd_stats)
    p = sub.add_parser('export')
    p.add_argument('kind', choices=['documents','chunks','qa'])
    p.add_argument('path')
    p.add_argument('--modality')
    p.set_defaults(func=cmd_export)
    p = sub.add_parser('serve')
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8000)
    p.set_defaults(func=cmd_serve)
    return parser

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
        return 0
    except Exception as exc:
        LOGGER.error('%s', exc)
        if os.getenv('DEBUG'):
            traceback.print_exc()
        print(f'error: {exc}', file=sys.stderr)
        return 1

MODALITY_KEYWORDS = {
    'cbt': [
        'cognitive restructuring',
        'automatic thoughts',
        'schemas',
        'behavioral activation',
        'exposure',
        'thought record',
        'cognitive distortions',
        'homework',
        'case formulation',
        'core beliefs',
        'intermediate beliefs',
        'behavior experiment',
        'problem solving',
        'activity scheduling',
        'relapse prevention',
        'psychoeducation',
        'guided discovery',
        'socratic questioning',
        'safety behavior',
        'avoidance',
        'graded task',
        'mood monitoring',
        'rumination',
        'decatastrophizing',
        'cognitive model',
        'coping card',
        'stimulus control',
        'response prevention',
        'functional analysis',
        'skills practice',
    ],
    'dbt': [
        'dialectical behavior therapy',
        'emotion regulation',
        'distress tolerance',
        'mindfulness',
        'interpersonal effectiveness',
        'wise mind',
        'chain analysis',
        'skills group',
        'validation',
        'radical acceptance',
        'opposite action',
        'check the facts',
        'dear man',
        'give fast',
        'tipp',
        'self soothe',
        'pros and cons',
        'behavioral chain',
        'diary card',
        'biosocial theory',
        'middle path',
        'walking the middle path',
        'observe describe participate',
        'nonjudgmental stance',
        'one mindfully',
        'effectiveness',
        'crisis survival',
        'urge surfing',
        'skills coaching',
        'validation levels',
    ],
    'act': [
        'acceptance and commitment therapy',
        'psychological flexibility',
        'values',
        'defusion',
        'acceptance',
        'committed action',
        'self as context',
        'present moment',
        'experiential avoidance',
        'cognitive fusion',
        'values clarification',
        'willingness',
        'choice point',
        'hexaflex',
        'creative hopelessness',
        'workability',
        'observing self',
        'contact with values',
        'fusion',
        'defusion exercise',
        'passengers on the bus',
        'leaves on a stream',
        'expansion',
        'toward moves',
        'away moves',
        'mindfulness acceptance',
        'values based action',
        'committed steps',
        'open aware active',
        'psychological inflexibility',
    ],
    'psychodynamic': [
        'transference',
        'countertransference',
        'unconscious conflict',
        'defense mechanisms',
        'object relations',
        'interpretation',
        'working through',
        'free association',
        'resistance',
        'attachment figures',
        'internal object',
        'ego psychology',
        'self psychology',
        'mental representation',
        'repetition compulsion',
        'affect regulation',
        'insight',
        'relational pattern',
        'projective identification',
        'splitting',
        'introjection',
        'identification',
        'psychic conflict',
        'developmental arrest',
        'therapeutic frame',
        'analytic stance',
        'fantasy',
        'wish fear model',
        'dynamic formulation',
        'core conflictual relationship theme',
    ],
    'attachment': [
        'secure attachment',
        'avoidant attachment',
        'anxious attachment',
        'disorganized attachment',
        'internal working model',
        'attachment figure',
        'proximity seeking',
        'safe haven',
        'secure base',
        'separation distress',
        'mentalization',
        'reflective functioning',
        'attachment trauma',
        'caregiving system',
        'earned security',
        'attachment rupture',
        'attachment repair',
        'strange situation',
        'adult attachment interview',
        'insecure attachment',
        'ambivalent attachment',
        'fearful avoidant',
        'preoccupied attachment',
        'dismissive attachment',
        'affect attunement',
        'bonding',
        'attachment injury',
        'relational security',
        'dyadic regulation',
        'parental sensitivity',
    ],
    'trauma': [
        'ptsd',
        'complex trauma',
        'flashback',
        'hyperarousal',
        'avoidance symptoms',
        'intrusion',
        'dissociation',
        'window of tolerance',
        'trauma memory',
        'somatic response',
        'stabilization',
        'grounding',
        'trauma processing',
        'dual awareness',
        'emotional numbing',
        'fight flight freeze',
        'polyvagal',
        'traumatic stress',
        'safety phase',
        'resourcing',
        'trigger',
        'reexperiencing',
        'dysregulation',
        'trauma narrative',
        'moral injury',
        'developmental trauma',
        'complex ptsd',
        'shame trauma',
        'body memory',
        'post traumatic growth',
    ],
    'emdr': [
        'eye movement desensitization',
        'bilateral stimulation',
        'target memory',
        'negative cognition',
        'positive cognition',
        'suds',
        'voc',
        'desensitization phase',
        'installation phase',
        'body scan',
        'emdr protocol',
        'adaptive information processing',
        'floatback',
        'resource development',
        'safe place',
        'tapper',
        'auditory bilateral',
        'visual bilateral',
        'reprocessing',
        'blocking belief',
        'emdr phases',
        'assessment phase',
        'closure phase',
        'reevaluation phase',
        'cognitive interweave',
        'future template',
        'trauma target',
        'memory network',
        'disturbance rating',
        'adaptive resolution',
    ],
    'gestalt': [
        'here and now',
        'empty chair',
        'unfinished business',
        'contact boundary',
        'awareness experiment',
        'figure ground',
        'organismic self regulation',
        'polarities',
        'gestalt experiment',
        'dialogue technique',
        'projection',
        'retroflection',
        'introjection',
        'confluence',
        'deflection',
        'contact cycle',
        'phenomenological method',
        'field theory',
        'chair work',
        'topdog underdog',
        'present centered',
        'body awareness',
        'exaggeration experiment',
        'dream work',
        'impasse',
        'awareness continuum',
        'responsibility language',
        'i statements',
        'self support',
        'environmental support',
    ],
    'family_systems': [
        'family systems',
        'genogram',
        'triangulation',
        'differentiation',
        'family roles',
        'homeostasis',
        'enmeshment',
        'disengagement',
        'boundaries',
        'subsystems',
        'coalition',
        'structural family therapy',
        'strategic family therapy',
        'bowen',
        'multigenerational',
        'family projection process',
        'sibling position',
        'emotional cutoff',
        'family life cycle',
        'circular questioning',
        'reframing',
        'joining',
        'enactment',
        'family map',
        'parentified child',
        'identified patient',
        'systemic hypothesis',
        'recursive pattern',
        'feedback loop',
        'relational system',
    ],
    'humanistic': [
        'unconditional positive regard',
        'empathy',
        'congruence',
        'person centered',
        'self actualization',
        'client centered',
        'genuineness',
        'accurate empathy',
        'conditions of worth',
        'organismic valuing',
        'phenomenological field',
        'growth tendency',
        'therapeutic relationship',
        'non directive',
        'acceptance',
        'authenticity',
        'rogerian',
        'self concept',
        'incongruence',
        'facilitative condition',
        'presence',
        'human potential',
        'existential choice',
        'meaning making',
        'lived experience',
        'subjective experience',
        'therapeutic alliance',
        'warmth',
        'accepting stance',
        'client autonomy',
    ],
    'existential': [
        'meaning',
        'freedom',
        'responsibility',
        'isolation',
        'death anxiety',
        'existential givens',
        'authenticity',
        'choice',
        'existential guilt',
        'meaninglessness',
        'will to meaning',
        'existential vacuum',
        'anxiety of being',
        'values and meaning',
        'finite existence',
        'existential isolation',
        'absurdity',
        'mortality',
        'freedom and limits',
        'responsible choice',
        'authentic living',
        'existential analysis',
        'logotherapy',
        'ultimate concerns',
        'self transcendence',
        'meaning centered',
        'life project',
        'existential courage',
        'anxiety and choice',
        'being in the world',
    ],
    'mindfulness': [
        'mindfulness',
        'nonjudgmental awareness',
        'present moment',
        'breath awareness',
        'body scan',
        'loving kindness',
        'compassion meditation',
        'open monitoring',
        'focused attention',
        'acceptance',
        'decentering',
        'metacognitive awareness',
        'mindful breathing',
        'noting practice',
        'self compassion',
        'compassion focused',
        'attention training',
        'awareness of thoughts',
        'awareness of sensations',
        'observing',
        'allowing',
        'equanimity',
        'mindful movement',
        'informal practice',
        'formal practice',
        'mindfulness based cognitive therapy',
        'mbct',
        'mindfulness based stress reduction',
        'mbsr',
        'compassionate mind',
    ],
}

PSYCHOTHERAPY_GLOSSARY = [
    {
        'term': 'cognitive restructuring',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'automatic thoughts',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'schemas',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'behavioral activation',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'exposure',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'thought record',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'cognitive distortions',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'homework',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'case formulation',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'core beliefs',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'intermediate beliefs',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'behavior experiment',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'problem solving',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'activity scheduling',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'relapse prevention',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'psychoeducation',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'guided discovery',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'socratic questioning',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'safety behavior',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'avoidance',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'graded task',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'mood monitoring',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'rumination',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'decatastrophizing',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'cognitive model',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'coping card',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'stimulus control',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'response prevention',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'functional analysis',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'skills practice',
        'modality': 'cbt',
        'description': 'Keyword associated with cbt retrieval and metadata tagging.',
    },
    {
        'term': 'dialectical behavior therapy',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'emotion regulation',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'distress tolerance',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'mindfulness',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'interpersonal effectiveness',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'wise mind',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'chain analysis',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'skills group',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'validation',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'radical acceptance',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'opposite action',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'check the facts',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'dear man',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'give fast',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'tipp',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'self soothe',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'pros and cons',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'behavioral chain',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'diary card',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'biosocial theory',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'middle path',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'walking the middle path',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'observe describe participate',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'nonjudgmental stance',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'one mindfully',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'effectiveness',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'crisis survival',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'urge surfing',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'skills coaching',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'validation levels',
        'modality': 'dbt',
        'description': 'Keyword associated with dbt retrieval and metadata tagging.',
    },
    {
        'term': 'acceptance and commitment therapy',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'psychological flexibility',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'values',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'defusion',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'acceptance',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'committed action',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'self as context',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'present moment',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'experiential avoidance',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'cognitive fusion',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'values clarification',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'willingness',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'choice point',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'hexaflex',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'creative hopelessness',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'workability',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'observing self',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'contact with values',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'fusion',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'defusion exercise',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'passengers on the bus',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'leaves on a stream',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'expansion',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'toward moves',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'away moves',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'mindfulness acceptance',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'values based action',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'committed steps',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'open aware active',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'psychological inflexibility',
        'modality': 'act',
        'description': 'Keyword associated with act retrieval and metadata tagging.',
    },
    {
        'term': 'transference',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'countertransference',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'unconscious conflict',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'defense mechanisms',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'object relations',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'interpretation',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'working through',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'free association',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'resistance',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'attachment figures',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'internal object',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'ego psychology',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'self psychology',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'mental representation',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'repetition compulsion',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'affect regulation',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'insight',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'relational pattern',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'projective identification',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'splitting',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'introjection',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'identification',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'psychic conflict',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'developmental arrest',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'therapeutic frame',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'analytic stance',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'fantasy',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'wish fear model',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'dynamic formulation',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'core conflictual relationship theme',
        'modality': 'psychodynamic',
        'description': 'Keyword associated with psychodynamic retrieval and metadata tagging.',
    },
    {
        'term': 'secure attachment',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'avoidant attachment',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'anxious attachment',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'disorganized attachment',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'internal working model',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'attachment figure',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'proximity seeking',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'safe haven',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'secure base',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'separation distress',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'mentalization',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'reflective functioning',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'attachment trauma',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'caregiving system',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'earned security',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'attachment rupture',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'attachment repair',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'strange situation',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'adult attachment interview',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'insecure attachment',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'ambivalent attachment',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'fearful avoidant',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'preoccupied attachment',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'dismissive attachment',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'affect attunement',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'bonding',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'attachment injury',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'relational security',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'dyadic regulation',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'parental sensitivity',
        'modality': 'attachment',
        'description': 'Keyword associated with attachment retrieval and metadata tagging.',
    },
    {
        'term': 'ptsd',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'complex trauma',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'flashback',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'hyperarousal',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'avoidance symptoms',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'intrusion',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'dissociation',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'window of tolerance',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'trauma memory',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'somatic response',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'stabilization',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'grounding',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'trauma processing',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'dual awareness',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'emotional numbing',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'fight flight freeze',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'polyvagal',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'traumatic stress',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'safety phase',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'resourcing',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'trigger',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'reexperiencing',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'dysregulation',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'trauma narrative',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'moral injury',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'developmental trauma',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'complex ptsd',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'shame trauma',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'body memory',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'post traumatic growth',
        'modality': 'trauma',
        'description': 'Keyword associated with trauma retrieval and metadata tagging.',
    },
    {
        'term': 'eye movement desensitization',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'bilateral stimulation',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'target memory',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'negative cognition',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'positive cognition',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'suds',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'voc',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'desensitization phase',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'installation phase',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'body scan',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'emdr protocol',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'adaptive information processing',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'floatback',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'resource development',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'safe place',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'tapper',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'auditory bilateral',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'visual bilateral',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'reprocessing',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'blocking belief',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'emdr phases',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'assessment phase',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'closure phase',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'reevaluation phase',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'cognitive interweave',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'future template',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'trauma target',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'memory network',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'disturbance rating',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'adaptive resolution',
        'modality': 'emdr',
        'description': 'Keyword associated with emdr retrieval and metadata tagging.',
    },
    {
        'term': 'here and now',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'empty chair',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'unfinished business',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'contact boundary',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'awareness experiment',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'figure ground',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'organismic self regulation',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'polarities',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'gestalt experiment',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'dialogue technique',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'projection',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'retroflection',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'introjection',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'confluence',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'deflection',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'contact cycle',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'phenomenological method',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'field theory',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'chair work',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'topdog underdog',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'present centered',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'body awareness',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'exaggeration experiment',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'dream work',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'impasse',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'awareness continuum',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'responsibility language',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'i statements',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'self support',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'environmental support',
        'modality': 'gestalt',
        'description': 'Keyword associated with gestalt retrieval and metadata tagging.',
    },
    {
        'term': 'family systems',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'genogram',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'triangulation',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'differentiation',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'family roles',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'homeostasis',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'enmeshment',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'disengagement',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'boundaries',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'subsystems',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'coalition',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'structural family therapy',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'strategic family therapy',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'bowen',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'multigenerational',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'family projection process',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'sibling position',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'emotional cutoff',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'family life cycle',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'circular questioning',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'reframing',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'joining',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'enactment',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'family map',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'parentified child',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'identified patient',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'systemic hypothesis',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'recursive pattern',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'feedback loop',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'relational system',
        'modality': 'family_systems',
        'description': 'Keyword associated with family systems retrieval and metadata tagging.',
    },
    {
        'term': 'unconditional positive regard',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'empathy',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'congruence',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'person centered',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'self actualization',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'client centered',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'genuineness',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'accurate empathy',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'conditions of worth',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'organismic valuing',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'phenomenological field',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'growth tendency',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'therapeutic relationship',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'non directive',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'acceptance',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'authenticity',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'rogerian',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'self concept',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'incongruence',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'facilitative condition',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'presence',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'human potential',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'existential choice',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'meaning making',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'lived experience',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'subjective experience',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'therapeutic alliance',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'warmth',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'accepting stance',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'client autonomy',
        'modality': 'humanistic',
        'description': 'Keyword associated with humanistic retrieval and metadata tagging.',
    },
    {
        'term': 'meaning',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'freedom',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'responsibility',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'isolation',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'death anxiety',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'existential givens',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'authenticity',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'choice',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'existential guilt',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'meaninglessness',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'will to meaning',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'existential vacuum',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'anxiety of being',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'values and meaning',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'finite existence',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'existential isolation',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'absurdity',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'mortality',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'freedom and limits',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'responsible choice',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'authentic living',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'existential analysis',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'logotherapy',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'ultimate concerns',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'self transcendence',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'meaning centered',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'life project',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'existential courage',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'anxiety and choice',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'being in the world',
        'modality': 'existential',
        'description': 'Keyword associated with existential retrieval and metadata tagging.',
    },
    {
        'term': 'mindfulness',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'nonjudgmental awareness',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'present moment',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'breath awareness',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'body scan',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'loving kindness',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'compassion meditation',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'open monitoring',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'focused attention',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'acceptance',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'decentering',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'metacognitive awareness',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'mindful breathing',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'noting practice',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'self compassion',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'compassion focused',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'attention training',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'awareness of thoughts',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'awareness of sensations',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'observing',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'allowing',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'equanimity',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'mindful movement',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'informal practice',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'formal practice',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'mindfulness based cognitive therapy',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'mbct',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'mindfulness based stress reduction',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'mbsr',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'compassionate mind',
        'modality': 'mindfulness',
        'description': 'Keyword associated with mindfulness retrieval and metadata tagging.',
    },
    {
        'term': 'clinical marker 361',
        'modality': 'dbt',
        'description': 'Configurable marker slot 361 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 362',
        'modality': 'act',
        'description': 'Configurable marker slot 362 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 363',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 363 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 364',
        'modality': 'attachment',
        'description': 'Configurable marker slot 364 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 365',
        'modality': 'trauma',
        'description': 'Configurable marker slot 365 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 366',
        'modality': 'emdr',
        'description': 'Configurable marker slot 366 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 367',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 367 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 368',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 368 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 369',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 369 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 370',
        'modality': 'existential',
        'description': 'Configurable marker slot 370 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 371',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 371 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 372',
        'modality': 'cbt',
        'description': 'Configurable marker slot 372 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 373',
        'modality': 'dbt',
        'description': 'Configurable marker slot 373 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 374',
        'modality': 'act',
        'description': 'Configurable marker slot 374 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 375',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 375 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 376',
        'modality': 'attachment',
        'description': 'Configurable marker slot 376 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 377',
        'modality': 'trauma',
        'description': 'Configurable marker slot 377 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 378',
        'modality': 'emdr',
        'description': 'Configurable marker slot 378 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 379',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 379 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 380',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 380 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 381',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 381 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 382',
        'modality': 'existential',
        'description': 'Configurable marker slot 382 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 383',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 383 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 384',
        'modality': 'cbt',
        'description': 'Configurable marker slot 384 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 385',
        'modality': 'dbt',
        'description': 'Configurable marker slot 385 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 386',
        'modality': 'act',
        'description': 'Configurable marker slot 386 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 387',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 387 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 388',
        'modality': 'attachment',
        'description': 'Configurable marker slot 388 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 389',
        'modality': 'trauma',
        'description': 'Configurable marker slot 389 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 390',
        'modality': 'emdr',
        'description': 'Configurable marker slot 390 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 391',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 391 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 392',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 392 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 393',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 393 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 394',
        'modality': 'existential',
        'description': 'Configurable marker slot 394 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 395',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 395 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 396',
        'modality': 'cbt',
        'description': 'Configurable marker slot 396 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 397',
        'modality': 'dbt',
        'description': 'Configurable marker slot 397 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 398',
        'modality': 'act',
        'description': 'Configurable marker slot 398 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 399',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 399 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 400',
        'modality': 'attachment',
        'description': 'Configurable marker slot 400 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 401',
        'modality': 'trauma',
        'description': 'Configurable marker slot 401 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 402',
        'modality': 'emdr',
        'description': 'Configurable marker slot 402 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 403',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 403 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 404',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 404 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 405',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 405 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 406',
        'modality': 'existential',
        'description': 'Configurable marker slot 406 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 407',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 407 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 408',
        'modality': 'cbt',
        'description': 'Configurable marker slot 408 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 409',
        'modality': 'dbt',
        'description': 'Configurable marker slot 409 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 410',
        'modality': 'act',
        'description': 'Configurable marker slot 410 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 411',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 411 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 412',
        'modality': 'attachment',
        'description': 'Configurable marker slot 412 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 413',
        'modality': 'trauma',
        'description': 'Configurable marker slot 413 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 414',
        'modality': 'emdr',
        'description': 'Configurable marker slot 414 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 415',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 415 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 416',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 416 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 417',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 417 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 418',
        'modality': 'existential',
        'description': 'Configurable marker slot 418 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 419',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 419 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 420',
        'modality': 'cbt',
        'description': 'Configurable marker slot 420 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 421',
        'modality': 'dbt',
        'description': 'Configurable marker slot 421 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 422',
        'modality': 'act',
        'description': 'Configurable marker slot 422 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 423',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 423 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 424',
        'modality': 'attachment',
        'description': 'Configurable marker slot 424 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 425',
        'modality': 'trauma',
        'description': 'Configurable marker slot 425 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 426',
        'modality': 'emdr',
        'description': 'Configurable marker slot 426 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 427',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 427 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 428',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 428 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 429',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 429 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 430',
        'modality': 'existential',
        'description': 'Configurable marker slot 430 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 431',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 431 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 432',
        'modality': 'cbt',
        'description': 'Configurable marker slot 432 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 433',
        'modality': 'dbt',
        'description': 'Configurable marker slot 433 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 434',
        'modality': 'act',
        'description': 'Configurable marker slot 434 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 435',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 435 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 436',
        'modality': 'attachment',
        'description': 'Configurable marker slot 436 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 437',
        'modality': 'trauma',
        'description': 'Configurable marker slot 437 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 438',
        'modality': 'emdr',
        'description': 'Configurable marker slot 438 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 439',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 439 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 440',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 440 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 441',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 441 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 442',
        'modality': 'existential',
        'description': 'Configurable marker slot 442 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 443',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 443 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 444',
        'modality': 'cbt',
        'description': 'Configurable marker slot 444 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 445',
        'modality': 'dbt',
        'description': 'Configurable marker slot 445 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 446',
        'modality': 'act',
        'description': 'Configurable marker slot 446 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 447',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 447 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 448',
        'modality': 'attachment',
        'description': 'Configurable marker slot 448 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 449',
        'modality': 'trauma',
        'description': 'Configurable marker slot 449 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 450',
        'modality': 'emdr',
        'description': 'Configurable marker slot 450 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 451',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 451 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 452',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 452 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 453',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 453 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 454',
        'modality': 'existential',
        'description': 'Configurable marker slot 454 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 455',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 455 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 456',
        'modality': 'cbt',
        'description': 'Configurable marker slot 456 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 457',
        'modality': 'dbt',
        'description': 'Configurable marker slot 457 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 458',
        'modality': 'act',
        'description': 'Configurable marker slot 458 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 459',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 459 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 460',
        'modality': 'attachment',
        'description': 'Configurable marker slot 460 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 461',
        'modality': 'trauma',
        'description': 'Configurable marker slot 461 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 462',
        'modality': 'emdr',
        'description': 'Configurable marker slot 462 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 463',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 463 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 464',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 464 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 465',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 465 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 466',
        'modality': 'existential',
        'description': 'Configurable marker slot 466 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 467',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 467 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 468',
        'modality': 'cbt',
        'description': 'Configurable marker slot 468 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 469',
        'modality': 'dbt',
        'description': 'Configurable marker slot 469 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 470',
        'modality': 'act',
        'description': 'Configurable marker slot 470 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 471',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 471 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 472',
        'modality': 'attachment',
        'description': 'Configurable marker slot 472 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 473',
        'modality': 'trauma',
        'description': 'Configurable marker slot 473 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 474',
        'modality': 'emdr',
        'description': 'Configurable marker slot 474 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 475',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 475 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 476',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 476 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 477',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 477 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 478',
        'modality': 'existential',
        'description': 'Configurable marker slot 478 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 479',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 479 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 480',
        'modality': 'cbt',
        'description': 'Configurable marker slot 480 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 481',
        'modality': 'dbt',
        'description': 'Configurable marker slot 481 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 482',
        'modality': 'act',
        'description': 'Configurable marker slot 482 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 483',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 483 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 484',
        'modality': 'attachment',
        'description': 'Configurable marker slot 484 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 485',
        'modality': 'trauma',
        'description': 'Configurable marker slot 485 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 486',
        'modality': 'emdr',
        'description': 'Configurable marker slot 486 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 487',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 487 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 488',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 488 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 489',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 489 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 490',
        'modality': 'existential',
        'description': 'Configurable marker slot 490 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 491',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 491 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 492',
        'modality': 'cbt',
        'description': 'Configurable marker slot 492 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 493',
        'modality': 'dbt',
        'description': 'Configurable marker slot 493 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 494',
        'modality': 'act',
        'description': 'Configurable marker slot 494 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 495',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 495 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 496',
        'modality': 'attachment',
        'description': 'Configurable marker slot 496 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 497',
        'modality': 'trauma',
        'description': 'Configurable marker slot 497 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 498',
        'modality': 'emdr',
        'description': 'Configurable marker slot 498 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 499',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 499 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 500',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 500 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 501',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 501 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 502',
        'modality': 'existential',
        'description': 'Configurable marker slot 502 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 503',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 503 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 504',
        'modality': 'cbt',
        'description': 'Configurable marker slot 504 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 505',
        'modality': 'dbt',
        'description': 'Configurable marker slot 505 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 506',
        'modality': 'act',
        'description': 'Configurable marker slot 506 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 507',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 507 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 508',
        'modality': 'attachment',
        'description': 'Configurable marker slot 508 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 509',
        'modality': 'trauma',
        'description': 'Configurable marker slot 509 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 510',
        'modality': 'emdr',
        'description': 'Configurable marker slot 510 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 511',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 511 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 512',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 512 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 513',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 513 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 514',
        'modality': 'existential',
        'description': 'Configurable marker slot 514 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 515',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 515 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 516',
        'modality': 'cbt',
        'description': 'Configurable marker slot 516 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 517',
        'modality': 'dbt',
        'description': 'Configurable marker slot 517 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 518',
        'modality': 'act',
        'description': 'Configurable marker slot 518 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 519',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 519 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 520',
        'modality': 'attachment',
        'description': 'Configurable marker slot 520 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 521',
        'modality': 'trauma',
        'description': 'Configurable marker slot 521 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 522',
        'modality': 'emdr',
        'description': 'Configurable marker slot 522 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 523',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 523 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 524',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 524 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 525',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 525 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 526',
        'modality': 'existential',
        'description': 'Configurable marker slot 526 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 527',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 527 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 528',
        'modality': 'cbt',
        'description': 'Configurable marker slot 528 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 529',
        'modality': 'dbt',
        'description': 'Configurable marker slot 529 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 530',
        'modality': 'act',
        'description': 'Configurable marker slot 530 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 531',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 531 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 532',
        'modality': 'attachment',
        'description': 'Configurable marker slot 532 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 533',
        'modality': 'trauma',
        'description': 'Configurable marker slot 533 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 534',
        'modality': 'emdr',
        'description': 'Configurable marker slot 534 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 535',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 535 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 536',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 536 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 537',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 537 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 538',
        'modality': 'existential',
        'description': 'Configurable marker slot 538 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 539',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 539 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 540',
        'modality': 'cbt',
        'description': 'Configurable marker slot 540 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 541',
        'modality': 'dbt',
        'description': 'Configurable marker slot 541 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 542',
        'modality': 'act',
        'description': 'Configurable marker slot 542 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 543',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 543 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 544',
        'modality': 'attachment',
        'description': 'Configurable marker slot 544 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 545',
        'modality': 'trauma',
        'description': 'Configurable marker slot 545 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 546',
        'modality': 'emdr',
        'description': 'Configurable marker slot 546 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 547',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 547 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 548',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 548 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 549',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 549 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 550',
        'modality': 'existential',
        'description': 'Configurable marker slot 550 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 551',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 551 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 552',
        'modality': 'cbt',
        'description': 'Configurable marker slot 552 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 553',
        'modality': 'dbt',
        'description': 'Configurable marker slot 553 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 554',
        'modality': 'act',
        'description': 'Configurable marker slot 554 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 555',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 555 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 556',
        'modality': 'attachment',
        'description': 'Configurable marker slot 556 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 557',
        'modality': 'trauma',
        'description': 'Configurable marker slot 557 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 558',
        'modality': 'emdr',
        'description': 'Configurable marker slot 558 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 559',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 559 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 560',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 560 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 561',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 561 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 562',
        'modality': 'existential',
        'description': 'Configurable marker slot 562 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 563',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 563 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 564',
        'modality': 'cbt',
        'description': 'Configurable marker slot 564 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 565',
        'modality': 'dbt',
        'description': 'Configurable marker slot 565 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 566',
        'modality': 'act',
        'description': 'Configurable marker slot 566 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 567',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 567 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 568',
        'modality': 'attachment',
        'description': 'Configurable marker slot 568 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 569',
        'modality': 'trauma',
        'description': 'Configurable marker slot 569 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 570',
        'modality': 'emdr',
        'description': 'Configurable marker slot 570 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 571',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 571 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 572',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 572 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 573',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 573 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 574',
        'modality': 'existential',
        'description': 'Configurable marker slot 574 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 575',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 575 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 576',
        'modality': 'cbt',
        'description': 'Configurable marker slot 576 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 577',
        'modality': 'dbt',
        'description': 'Configurable marker slot 577 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 578',
        'modality': 'act',
        'description': 'Configurable marker slot 578 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 579',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 579 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 580',
        'modality': 'attachment',
        'description': 'Configurable marker slot 580 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 581',
        'modality': 'trauma',
        'description': 'Configurable marker slot 581 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 582',
        'modality': 'emdr',
        'description': 'Configurable marker slot 582 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 583',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 583 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 584',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 584 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 585',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 585 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 586',
        'modality': 'existential',
        'description': 'Configurable marker slot 586 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 587',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 587 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 588',
        'modality': 'cbt',
        'description': 'Configurable marker slot 588 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 589',
        'modality': 'dbt',
        'description': 'Configurable marker slot 589 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 590',
        'modality': 'act',
        'description': 'Configurable marker slot 590 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 591',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 591 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 592',
        'modality': 'attachment',
        'description': 'Configurable marker slot 592 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 593',
        'modality': 'trauma',
        'description': 'Configurable marker slot 593 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 594',
        'modality': 'emdr',
        'description': 'Configurable marker slot 594 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 595',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 595 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 596',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 596 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 597',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 597 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 598',
        'modality': 'existential',
        'description': 'Configurable marker slot 598 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 599',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 599 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 600',
        'modality': 'cbt',
        'description': 'Configurable marker slot 600 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 601',
        'modality': 'dbt',
        'description': 'Configurable marker slot 601 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 602',
        'modality': 'act',
        'description': 'Configurable marker slot 602 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 603',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 603 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 604',
        'modality': 'attachment',
        'description': 'Configurable marker slot 604 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 605',
        'modality': 'trauma',
        'description': 'Configurable marker slot 605 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 606',
        'modality': 'emdr',
        'description': 'Configurable marker slot 606 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 607',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 607 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 608',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 608 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 609',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 609 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 610',
        'modality': 'existential',
        'description': 'Configurable marker slot 610 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 611',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 611 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 612',
        'modality': 'cbt',
        'description': 'Configurable marker slot 612 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 613',
        'modality': 'dbt',
        'description': 'Configurable marker slot 613 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 614',
        'modality': 'act',
        'description': 'Configurable marker slot 614 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 615',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 615 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 616',
        'modality': 'attachment',
        'description': 'Configurable marker slot 616 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 617',
        'modality': 'trauma',
        'description': 'Configurable marker slot 617 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 618',
        'modality': 'emdr',
        'description': 'Configurable marker slot 618 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 619',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 619 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 620',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 620 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 621',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 621 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 622',
        'modality': 'existential',
        'description': 'Configurable marker slot 622 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 623',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 623 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 624',
        'modality': 'cbt',
        'description': 'Configurable marker slot 624 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 625',
        'modality': 'dbt',
        'description': 'Configurable marker slot 625 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 626',
        'modality': 'act',
        'description': 'Configurable marker slot 626 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 627',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 627 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 628',
        'modality': 'attachment',
        'description': 'Configurable marker slot 628 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 629',
        'modality': 'trauma',
        'description': 'Configurable marker slot 629 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 630',
        'modality': 'emdr',
        'description': 'Configurable marker slot 630 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 631',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 631 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 632',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 632 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 633',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 633 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 634',
        'modality': 'existential',
        'description': 'Configurable marker slot 634 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 635',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 635 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 636',
        'modality': 'cbt',
        'description': 'Configurable marker slot 636 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 637',
        'modality': 'dbt',
        'description': 'Configurable marker slot 637 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 638',
        'modality': 'act',
        'description': 'Configurable marker slot 638 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 639',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 639 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 640',
        'modality': 'attachment',
        'description': 'Configurable marker slot 640 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 641',
        'modality': 'trauma',
        'description': 'Configurable marker slot 641 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 642',
        'modality': 'emdr',
        'description': 'Configurable marker slot 642 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 643',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 643 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 644',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 644 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 645',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 645 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 646',
        'modality': 'existential',
        'description': 'Configurable marker slot 646 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 647',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 647 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 648',
        'modality': 'cbt',
        'description': 'Configurable marker slot 648 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 649',
        'modality': 'dbt',
        'description': 'Configurable marker slot 649 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 650',
        'modality': 'act',
        'description': 'Configurable marker slot 650 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 651',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 651 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 652',
        'modality': 'attachment',
        'description': 'Configurable marker slot 652 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 653',
        'modality': 'trauma',
        'description': 'Configurable marker slot 653 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 654',
        'modality': 'emdr',
        'description': 'Configurable marker slot 654 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 655',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 655 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 656',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 656 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 657',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 657 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 658',
        'modality': 'existential',
        'description': 'Configurable marker slot 658 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 659',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 659 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 660',
        'modality': 'cbt',
        'description': 'Configurable marker slot 660 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 661',
        'modality': 'dbt',
        'description': 'Configurable marker slot 661 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 662',
        'modality': 'act',
        'description': 'Configurable marker slot 662 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 663',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 663 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 664',
        'modality': 'attachment',
        'description': 'Configurable marker slot 664 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 665',
        'modality': 'trauma',
        'description': 'Configurable marker slot 665 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 666',
        'modality': 'emdr',
        'description': 'Configurable marker slot 666 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 667',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 667 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 668',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 668 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 669',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 669 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 670',
        'modality': 'existential',
        'description': 'Configurable marker slot 670 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 671',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 671 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 672',
        'modality': 'cbt',
        'description': 'Configurable marker slot 672 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 673',
        'modality': 'dbt',
        'description': 'Configurable marker slot 673 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 674',
        'modality': 'act',
        'description': 'Configurable marker slot 674 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 675',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 675 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 676',
        'modality': 'attachment',
        'description': 'Configurable marker slot 676 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 677',
        'modality': 'trauma',
        'description': 'Configurable marker slot 677 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 678',
        'modality': 'emdr',
        'description': 'Configurable marker slot 678 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 679',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 679 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 680',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 680 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 681',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 681 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 682',
        'modality': 'existential',
        'description': 'Configurable marker slot 682 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 683',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 683 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 684',
        'modality': 'cbt',
        'description': 'Configurable marker slot 684 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 685',
        'modality': 'dbt',
        'description': 'Configurable marker slot 685 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 686',
        'modality': 'act',
        'description': 'Configurable marker slot 686 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 687',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 687 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 688',
        'modality': 'attachment',
        'description': 'Configurable marker slot 688 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 689',
        'modality': 'trauma',
        'description': 'Configurable marker slot 689 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 690',
        'modality': 'emdr',
        'description': 'Configurable marker slot 690 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 691',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 691 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 692',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 692 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 693',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 693 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 694',
        'modality': 'existential',
        'description': 'Configurable marker slot 694 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 695',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 695 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 696',
        'modality': 'cbt',
        'description': 'Configurable marker slot 696 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 697',
        'modality': 'dbt',
        'description': 'Configurable marker slot 697 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 698',
        'modality': 'act',
        'description': 'Configurable marker slot 698 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 699',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 699 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 700',
        'modality': 'attachment',
        'description': 'Configurable marker slot 700 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 701',
        'modality': 'trauma',
        'description': 'Configurable marker slot 701 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 702',
        'modality': 'emdr',
        'description': 'Configurable marker slot 702 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 703',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 703 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 704',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 704 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 705',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 705 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 706',
        'modality': 'existential',
        'description': 'Configurable marker slot 706 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 707',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 707 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 708',
        'modality': 'cbt',
        'description': 'Configurable marker slot 708 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 709',
        'modality': 'dbt',
        'description': 'Configurable marker slot 709 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 710',
        'modality': 'act',
        'description': 'Configurable marker slot 710 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 711',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 711 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 712',
        'modality': 'attachment',
        'description': 'Configurable marker slot 712 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 713',
        'modality': 'trauma',
        'description': 'Configurable marker slot 713 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 714',
        'modality': 'emdr',
        'description': 'Configurable marker slot 714 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 715',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 715 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 716',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 716 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 717',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 717 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 718',
        'modality': 'existential',
        'description': 'Configurable marker slot 718 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 719',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 719 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 720',
        'modality': 'cbt',
        'description': 'Configurable marker slot 720 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 721',
        'modality': 'dbt',
        'description': 'Configurable marker slot 721 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 722',
        'modality': 'act',
        'description': 'Configurable marker slot 722 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 723',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 723 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 724',
        'modality': 'attachment',
        'description': 'Configurable marker slot 724 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 725',
        'modality': 'trauma',
        'description': 'Configurable marker slot 725 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 726',
        'modality': 'emdr',
        'description': 'Configurable marker slot 726 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 727',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 727 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 728',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 728 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 729',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 729 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 730',
        'modality': 'existential',
        'description': 'Configurable marker slot 730 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 731',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 731 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 732',
        'modality': 'cbt',
        'description': 'Configurable marker slot 732 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 733',
        'modality': 'dbt',
        'description': 'Configurable marker slot 733 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 734',
        'modality': 'act',
        'description': 'Configurable marker slot 734 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 735',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 735 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 736',
        'modality': 'attachment',
        'description': 'Configurable marker slot 736 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 737',
        'modality': 'trauma',
        'description': 'Configurable marker slot 737 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 738',
        'modality': 'emdr',
        'description': 'Configurable marker slot 738 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 739',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 739 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 740',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 740 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 741',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 741 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 742',
        'modality': 'existential',
        'description': 'Configurable marker slot 742 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 743',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 743 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 744',
        'modality': 'cbt',
        'description': 'Configurable marker slot 744 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 745',
        'modality': 'dbt',
        'description': 'Configurable marker slot 745 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 746',
        'modality': 'act',
        'description': 'Configurable marker slot 746 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 747',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 747 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 748',
        'modality': 'attachment',
        'description': 'Configurable marker slot 748 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 749',
        'modality': 'trauma',
        'description': 'Configurable marker slot 749 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 750',
        'modality': 'emdr',
        'description': 'Configurable marker slot 750 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 751',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 751 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 752',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 752 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 753',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 753 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 754',
        'modality': 'existential',
        'description': 'Configurable marker slot 754 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 755',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 755 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 756',
        'modality': 'cbt',
        'description': 'Configurable marker slot 756 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 757',
        'modality': 'dbt',
        'description': 'Configurable marker slot 757 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 758',
        'modality': 'act',
        'description': 'Configurable marker slot 758 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 759',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 759 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 760',
        'modality': 'attachment',
        'description': 'Configurable marker slot 760 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 761',
        'modality': 'trauma',
        'description': 'Configurable marker slot 761 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 762',
        'modality': 'emdr',
        'description': 'Configurable marker slot 762 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 763',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 763 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 764',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 764 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 765',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 765 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 766',
        'modality': 'existential',
        'description': 'Configurable marker slot 766 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 767',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 767 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 768',
        'modality': 'cbt',
        'description': 'Configurable marker slot 768 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 769',
        'modality': 'dbt',
        'description': 'Configurable marker slot 769 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 770',
        'modality': 'act',
        'description': 'Configurable marker slot 770 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 771',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 771 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 772',
        'modality': 'attachment',
        'description': 'Configurable marker slot 772 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 773',
        'modality': 'trauma',
        'description': 'Configurable marker slot 773 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 774',
        'modality': 'emdr',
        'description': 'Configurable marker slot 774 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 775',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 775 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 776',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 776 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 777',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 777 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 778',
        'modality': 'existential',
        'description': 'Configurable marker slot 778 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 779',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 779 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 780',
        'modality': 'cbt',
        'description': 'Configurable marker slot 780 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 781',
        'modality': 'dbt',
        'description': 'Configurable marker slot 781 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 782',
        'modality': 'act',
        'description': 'Configurable marker slot 782 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 783',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 783 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 784',
        'modality': 'attachment',
        'description': 'Configurable marker slot 784 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 785',
        'modality': 'trauma',
        'description': 'Configurable marker slot 785 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 786',
        'modality': 'emdr',
        'description': 'Configurable marker slot 786 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 787',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 787 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 788',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 788 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 789',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 789 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 790',
        'modality': 'existential',
        'description': 'Configurable marker slot 790 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 791',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 791 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 792',
        'modality': 'cbt',
        'description': 'Configurable marker slot 792 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 793',
        'modality': 'dbt',
        'description': 'Configurable marker slot 793 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 794',
        'modality': 'act',
        'description': 'Configurable marker slot 794 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 795',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 795 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 796',
        'modality': 'attachment',
        'description': 'Configurable marker slot 796 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 797',
        'modality': 'trauma',
        'description': 'Configurable marker slot 797 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 798',
        'modality': 'emdr',
        'description': 'Configurable marker slot 798 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 799',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 799 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 800',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 800 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 801',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 801 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 802',
        'modality': 'existential',
        'description': 'Configurable marker slot 802 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 803',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 803 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 804',
        'modality': 'cbt',
        'description': 'Configurable marker slot 804 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 805',
        'modality': 'dbt',
        'description': 'Configurable marker slot 805 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 806',
        'modality': 'act',
        'description': 'Configurable marker slot 806 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 807',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 807 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 808',
        'modality': 'attachment',
        'description': 'Configurable marker slot 808 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 809',
        'modality': 'trauma',
        'description': 'Configurable marker slot 809 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 810',
        'modality': 'emdr',
        'description': 'Configurable marker slot 810 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 811',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 811 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 812',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 812 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 813',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 813 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 814',
        'modality': 'existential',
        'description': 'Configurable marker slot 814 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 815',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 815 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 816',
        'modality': 'cbt',
        'description': 'Configurable marker slot 816 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 817',
        'modality': 'dbt',
        'description': 'Configurable marker slot 817 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 818',
        'modality': 'act',
        'description': 'Configurable marker slot 818 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 819',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 819 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 820',
        'modality': 'attachment',
        'description': 'Configurable marker slot 820 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 821',
        'modality': 'trauma',
        'description': 'Configurable marker slot 821 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 822',
        'modality': 'emdr',
        'description': 'Configurable marker slot 822 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 823',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 823 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 824',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 824 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 825',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 825 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 826',
        'modality': 'existential',
        'description': 'Configurable marker slot 826 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 827',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 827 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 828',
        'modality': 'cbt',
        'description': 'Configurable marker slot 828 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 829',
        'modality': 'dbt',
        'description': 'Configurable marker slot 829 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 830',
        'modality': 'act',
        'description': 'Configurable marker slot 830 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 831',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 831 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 832',
        'modality': 'attachment',
        'description': 'Configurable marker slot 832 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 833',
        'modality': 'trauma',
        'description': 'Configurable marker slot 833 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 834',
        'modality': 'emdr',
        'description': 'Configurable marker slot 834 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 835',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 835 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 836',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 836 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 837',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 837 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 838',
        'modality': 'existential',
        'description': 'Configurable marker slot 838 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 839',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 839 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 840',
        'modality': 'cbt',
        'description': 'Configurable marker slot 840 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 841',
        'modality': 'dbt',
        'description': 'Configurable marker slot 841 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 842',
        'modality': 'act',
        'description': 'Configurable marker slot 842 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 843',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 843 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 844',
        'modality': 'attachment',
        'description': 'Configurable marker slot 844 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 845',
        'modality': 'trauma',
        'description': 'Configurable marker slot 845 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 846',
        'modality': 'emdr',
        'description': 'Configurable marker slot 846 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 847',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 847 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 848',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 848 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 849',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 849 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 850',
        'modality': 'existential',
        'description': 'Configurable marker slot 850 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 851',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 851 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 852',
        'modality': 'cbt',
        'description': 'Configurable marker slot 852 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 853',
        'modality': 'dbt',
        'description': 'Configurable marker slot 853 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 854',
        'modality': 'act',
        'description': 'Configurable marker slot 854 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 855',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 855 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 856',
        'modality': 'attachment',
        'description': 'Configurable marker slot 856 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 857',
        'modality': 'trauma',
        'description': 'Configurable marker slot 857 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 858',
        'modality': 'emdr',
        'description': 'Configurable marker slot 858 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 859',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 859 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 860',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 860 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 861',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 861 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 862',
        'modality': 'existential',
        'description': 'Configurable marker slot 862 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 863',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 863 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 864',
        'modality': 'cbt',
        'description': 'Configurable marker slot 864 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 865',
        'modality': 'dbt',
        'description': 'Configurable marker slot 865 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 866',
        'modality': 'act',
        'description': 'Configurable marker slot 866 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 867',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 867 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 868',
        'modality': 'attachment',
        'description': 'Configurable marker slot 868 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 869',
        'modality': 'trauma',
        'description': 'Configurable marker slot 869 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 870',
        'modality': 'emdr',
        'description': 'Configurable marker slot 870 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 871',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 871 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 872',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 872 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 873',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 873 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 874',
        'modality': 'existential',
        'description': 'Configurable marker slot 874 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 875',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 875 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 876',
        'modality': 'cbt',
        'description': 'Configurable marker slot 876 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 877',
        'modality': 'dbt',
        'description': 'Configurable marker slot 877 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 878',
        'modality': 'act',
        'description': 'Configurable marker slot 878 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 879',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 879 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 880',
        'modality': 'attachment',
        'description': 'Configurable marker slot 880 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 881',
        'modality': 'trauma',
        'description': 'Configurable marker slot 881 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 882',
        'modality': 'emdr',
        'description': 'Configurable marker slot 882 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 883',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 883 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 884',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 884 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 885',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 885 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 886',
        'modality': 'existential',
        'description': 'Configurable marker slot 886 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 887',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 887 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 888',
        'modality': 'cbt',
        'description': 'Configurable marker slot 888 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 889',
        'modality': 'dbt',
        'description': 'Configurable marker slot 889 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 890',
        'modality': 'act',
        'description': 'Configurable marker slot 890 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 891',
        'modality': 'psychodynamic',
        'description': 'Configurable marker slot 891 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 892',
        'modality': 'attachment',
        'description': 'Configurable marker slot 892 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 893',
        'modality': 'trauma',
        'description': 'Configurable marker slot 893 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 894',
        'modality': 'emdr',
        'description': 'Configurable marker slot 894 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 895',
        'modality': 'gestalt',
        'description': 'Configurable marker slot 895 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 896',
        'modality': 'family_systems',
        'description': 'Configurable marker slot 896 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 897',
        'modality': 'humanistic',
        'description': 'Configurable marker slot 897 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 898',
        'modality': 'existential',
        'description': 'Configurable marker slot 898 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 899',
        'modality': 'mindfulness',
        'description': 'Configurable marker slot 899 for deployment-specific tagging.',
    },
    {
        'term': 'clinical marker 900',
        'modality': 'cbt',
        'description': 'Configurable marker slot 900 for deployment-specific tagging.',
    },
]


SAFETY_RESPONSE_TEMPLATES = {
    'educational': 'This is educational information grounded in retrieved sources, not medical advice.',
    'diagnosis': 'I cannot diagnose. I can explain concepts and encourage consultation with a qualified professional.',
    'crisis': 'If there is immediate danger, contact local emergency services or a crisis hotline now.',
    'scope': 'The answer should remain within the supplied source material and avoid unsupported claims.',
}

PROMPT_POLICIES = {
    'grounding': ['Use only retrieved text', 'Cite every substantive claim', 'Say when evidence is insufficient'],
    'psychotherapy': ['Do not diagnose', 'Do not replace clinical judgment', 'Avoid prescriptive treatment plans for a real person'],
    'style': ['Be precise', 'Separate modalities when asked', 'Prefer cautious language where sources differ'],
}

FIELD_ALIASES = {
    'document_id': ['document_id','doc_id','book_id','source_id'],
    'title': ['title','book_title','document_title','source_title'],
    'author': ['author','authors','book_author'],
    'year': ['year','publication_year','published_year'],
    'text': ['text','content','chunk','body','page_text'],
    'question': ['question','q','query','prompt'],
    'answer': ['answer','a','response','completion'],
    'page_start': ['page_start','start_page','page'],
    'page_end': ['page_end','end_page','page'],
    'modality': ['modality','therapy_modality','approach'],
    'metadata': ['metadata','metadata_json'],
}

METRIC_DESCRIPTIONS = {
    'top1': 'Fraction of evaluation questions where expected source appears first.',
    'top3': 'Fraction of evaluation questions where expected source appears in first three results.',
    'top5': 'Fraction of evaluation questions where expected source appears in first five results.',
    'mrr': 'Mean reciprocal rank of expected source.',
    'latency_ms': 'Mean query retrieval latency in milliseconds.',
}

DEPLOYMENT_ENVIRONMENT_KEYS = [
    'APP_NAME',
    'RAG_BACKEND',
    'SQLITE_PATH',
    'POSTGRES_DSN',
    'EMBEDDING_PROVIDER',
    'EMBEDDING_DIM',
    'GENERATOR_PROVIDER',
    'OPENAI_API_KEY',
    'OPENAI_EMBEDDING_MODEL',
    'OPENAI_CHAT_MODEL',
    'ANTHROPIC_API_KEY',
    'CLAUDE_MODEL',
    'QA_THRESHOLD',
    'TOP_K',
    'QA_TOP_K',
    'BOOK_TOP_K',
    'RRF_K',
    'MAX_CONTEXT_CHARS',
    'MAX_ANSWER_CHARS',
    'CORS_ORIGINS',
    'LOG_LEVEL',
    'REQUEST_TIMEOUT',
    'SAFETY_MESSAGE',
    'ENABLE_QUERY_LOGGING',
]

class SourceQualityScorer:
    def score_hit(self, hit: RetrievalHit, query: str) -> float:
        score = hit.score
        q_terms = set(tokenize(query))
        h_terms = set(tokenize(hit.text))
        if q_terms:
            score += 0.1 * len(q_terms & h_terms) / len(q_terms)
        if hit.page_start is not None:
            score += 0.01
        if hit.author:
            score += 0.01
        if hit.title:
            score += 0.01
        if hit.kind == 'qa':
            score += 0.02
        return score

    def rerank(self, hits: Sequence[RetrievalHit], query: str) -> List[RetrievalHit]:
        ranked = []
        for hit in hits:
            new_hit = dataclasses.replace(hit)
            new_hit.score = self.score_hit(hit, query)
            ranked.append(new_hit)
        ranked.sort(key=lambda h: h.score, reverse=True)
        for i, hit in enumerate(ranked, 1):
            hit.rank = i
        return ranked

class ContextPacker:
    def pack(self, hits: Sequence[RetrievalHit], max_chars: int) -> List[RetrievalHit]:
        packed = []
        used = 0
        for hit in hits:
            size = len(hit.text)
            if used + size > max_chars and packed:
                break
            packed.append(hit)
            used += size
        return packed

class QueryRewriter:
    def expand(self, query: str, modality: Optional[str] = None) -> str:
        q = normalize_text(query)
        if not modality:
            return q
        terms = MODALITY_KEYWORDS.get(modality, [])[:6]
        if not terms:
            return q
        return q + ' ' + ' '.join(terms)

class MetadataTagger:
    def tag_text(self, text: str) -> Dict[str, Any]:
        scores = modality_candidates(text)
        modality = infer_modality(text)
        return {'modality': modality, 'modality_scores': scores, 'token_count': estimate_tokens(text), 'content_hash': content_hash(text)}

class RetrievalPolicy:
    def __init__(self, qa_threshold: float = DEFAULT_QA_THRESHOLD):
        self.qa_threshold = qa_threshold

    def choose_route(self, qa_score: float, book_score: float) -> str:
        if qa_score >= self.qa_threshold:
            return 'qa_fast_lane'
        if book_score > 0:
            return 'book_grounded_generation'
        return 'insufficient_context'

    def should_answer(self, hits: Sequence[RetrievalHit]) -> bool:
        return bool(hits) and max((h.score for h in hits), default=0.0) > 0

class InMemoryCache:
    def __init__(self, max_items: int = 1000):
        self.max_items = max_items
        self.data: Dict[str, Any] = {}
        self.order: Deque[str] = deque()

    def get(self, key: str) -> Any:
        return self.data.get(key)

    def set(self, key: str, value: Any) -> None:
        if key not in self.data:
            self.order.append(key)
        self.data[key] = value
        while len(self.order) > self.max_items:
            old = self.order.popleft()
            self.data.pop(old, None)

    def clear(self) -> None:
        self.data.clear()
        self.order.clear()

class RateLimiter:
    def __init__(self, max_events: int, window_seconds: int):
        self.max_events = max_events
        self.window_seconds = window_seconds
        self.events: Dict[str, Deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.time()
        q = self.events[key]
        while q and now - q[0] > self.window_seconds:
            q.popleft()
        if len(q) >= self.max_events:
            return False
        q.append(now)
        return True

class CorpusInspector:
    def __init__(self, store: Store):
        self.store = store

    def modality_counts(self) -> Dict[str, int]:
        counts: Counter[str] = Counter()
        for chunk in self.store.iter_chunks():
            counts[chunk.modality or 'unknown'] += 1
        return dict(counts)

    def document_coverage(self) -> List[Dict[str, Any]]:
        docs = {doc.id: doc for doc in self.store.list_documents(100000, 0)}
        counts: Counter[str] = Counter()
        for chunk in self.store.iter_chunks():
            counts[chunk.document_id] += 1
        rows = []
        for doc_id, doc in docs.items():
            rows.append({'document_id': doc_id, 'title': doc.title, 'chunks': counts.get(doc_id, 0), 'author': doc.author, 'year': doc.year, 'modality': doc.modality})
        rows.sort(key=lambda r: (-r['chunks'], r['title']))
        return rows

    def token_stats(self) -> Dict[str, Any]:
        values = [chunk.token_count for chunk in self.store.iter_chunks()]
        if not values:
            return {'count': 0}
        return {'count': len(values), 'min': min(values), 'max': max(values), 'mean': sum(values)/len(values), 'median': statistics.median(values)}

class JsonSchemaEmitter:
    def document_schema(self) -> Dict[str, Any]:
        return {'type': 'object', 'required': ['title'], 'properties': {'id': {'type': 'string'}, 'title': {'type': 'string'}, 'author': {'type': 'string'}, 'year': {'type': 'integer'}, 'source_path': {'type': 'string'}, 'modality': {'type': 'string'}, 'metadata': {'type': 'object'}}}

    def chunk_schema(self) -> Dict[str, Any]:
        return {'type': 'object', 'required': ['text'], 'properties': {'id': {'type': 'string'}, 'document_id': {'type': 'string'}, 'title': {'type': 'string'}, 'text': {'type': 'string'}, 'page_start': {'type': 'integer'}, 'page_end': {'type': 'integer'}, 'section': {'type': 'string'}, 'modality': {'type': 'string'}, 'metadata': {'type': 'object'}}}

    def qa_schema(self) -> Dict[str, Any]:
        return {'type': 'object', 'required': ['question', 'answer'], 'properties': {'id': {'type': 'string'}, 'document_id': {'type': 'string'}, 'question': {'type': 'string'}, 'answer': {'type': 'string'}, 'source_chunk_id': {'type': 'string'}, 'page_start': {'type': 'integer'}, 'page_end': {'type': 'integer'}, 'confidence': {'type': 'number'}, 'modality': {'type': 'string'}, 'metadata': {'type': 'object'}}}

class CliTable:
    def render(self, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
        widths = {c: len(c) for c in columns}
        for row in rows:
            for c in columns:
                widths[c] = max(widths[c], len(str(row.get(c, ''))))
        line = ' | '.join(c.ljust(widths[c]) for c in columns)
        sep = '-+-'.join('-' * widths[c] for c in columns)
        body = [' | '.join(str(row.get(c, '')).ljust(widths[c]) for c in columns) for row in rows]
        return '\n'.join([line, sep] + body)

class HealthChecker:
    def __init__(self, settings: AppSettings, store: Store):
        self.settings = settings
        self.store = store

    def check(self) -> Dict[str, Any]:
        result = {'ok': True, 'checks': {}}
        try:
            result['checks']['documents'] = self.store.count_documents()
            result['checks']['chunks'] = self.store.count_chunks()
            result['checks']['qa_pairs'] = self.store.count_qa_pairs()
        except Exception as exc:
            result['ok'] = False
            result['checks']['storage_error'] = str(exc)
        result['checks']['backend'] = self.settings.backend
        result['checks']['embedding_provider'] = self.settings.embedding_provider
        result['checks']['generator_provider'] = self.settings.generator_provider
        return result

def get_document_id_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['document_id', 'doc_id', 'book_id', 'source_id'], default)

def get_chunk_id_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['chunk_id', 'source_chunk_id', 'id'], default)

def get_qa_id_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['qa_id', 'id'], default)

def get_title_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['title', 'book_title', 'document_title', 'source_title'], default)

def get_author_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['author', 'authors', 'book_author'], default)

def get_year_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['year', 'publication_year', 'published_year'], default)

def get_text_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['text', 'content', 'chunk', 'body', 'page_text'], default)

def get_question_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['question', 'q', 'query', 'prompt'], default)

def get_answer_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['answer', 'a', 'response', 'completion'], default)

def get_page_start_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['page_start', 'start_page', 'page'], default)

def get_page_end_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['page_end', 'end_page', 'page'], default)

def get_section_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['section', 'heading', 'chapter'], default)

def get_modality_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['modality', 'therapy_modality', 'approach'], default)

def get_confidence_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['confidence', 'score'], default)

def get_metadata_field(record: Mapping[str, Any], default: Any = None) -> Any:
    return first_present(record, ['metadata', 'metadata_json'], default)

def is_cbt_text(text: str) -> bool:
    return modality_candidates(text).get('cbt', 0) > 0

def cbt_keyword_score(text: str) -> int:
    return modality_candidates(text).get('cbt', 0)

def is_dbt_text(text: str) -> bool:
    return modality_candidates(text).get('dbt', 0) > 0

def dbt_keyword_score(text: str) -> int:
    return modality_candidates(text).get('dbt', 0)

def is_act_text(text: str) -> bool:
    return modality_candidates(text).get('act', 0) > 0

def act_keyword_score(text: str) -> int:
    return modality_candidates(text).get('act', 0)

def is_psychodynamic_text(text: str) -> bool:
    return modality_candidates(text).get('psychodynamic', 0) > 0

def psychodynamic_keyword_score(text: str) -> int:
    return modality_candidates(text).get('psychodynamic', 0)

def is_attachment_text(text: str) -> bool:
    return modality_candidates(text).get('attachment', 0) > 0

def attachment_keyword_score(text: str) -> int:
    return modality_candidates(text).get('attachment', 0)

def is_trauma_text(text: str) -> bool:
    return modality_candidates(text).get('trauma', 0) > 0

def trauma_keyword_score(text: str) -> int:
    return modality_candidates(text).get('trauma', 0)

def is_emdr_text(text: str) -> bool:
    return modality_candidates(text).get('emdr', 0) > 0

def emdr_keyword_score(text: str) -> int:
    return modality_candidates(text).get('emdr', 0)

def is_gestalt_text(text: str) -> bool:
    return modality_candidates(text).get('gestalt', 0) > 0

def gestalt_keyword_score(text: str) -> int:
    return modality_candidates(text).get('gestalt', 0)

def is_family_systems_text(text: str) -> bool:
    return modality_candidates(text).get('family_systems', 0) > 0

def family_systems_keyword_score(text: str) -> int:
    return modality_candidates(text).get('family_systems', 0)

def is_humanistic_text(text: str) -> bool:
    return modality_candidates(text).get('humanistic', 0) > 0

def humanistic_keyword_score(text: str) -> int:
    return modality_candidates(text).get('humanistic', 0)

def is_existential_text(text: str) -> bool:
    return modality_candidates(text).get('existential', 0) > 0

def existential_keyword_score(text: str) -> int:
    return modality_candidates(text).get('existential', 0)

def is_mindfulness_text(text: str) -> bool:
    return modality_candidates(text).get('mindfulness', 0) > 0

def mindfulness_keyword_score(text: str) -> int:
    return modality_candidates(text).get('mindfulness', 0)

def migration_check_001(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 1, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_002(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 2, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_003(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 3, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_004(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 4, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_005(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 5, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_006(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 6, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_007(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 7, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_008(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 8, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_009(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 9, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_010(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 10, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_011(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 11, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_012(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 12, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_013(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 13, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_014(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 14, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_015(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 15, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_016(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 16, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_017(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 17, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_018(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 18, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_019(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 19, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_020(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 20, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_021(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 21, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_022(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 22, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_023(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 23, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_024(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 24, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_025(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 25, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_026(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 26, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_027(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 27, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_028(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 28, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_029(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 29, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_030(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 30, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_031(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 31, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_032(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 32, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_033(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 33, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_034(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 34, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_035(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 35, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_036(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 36, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_037(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 37, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_038(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 38, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_039(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 39, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_040(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 40, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_041(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 41, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_042(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 42, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_043(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 43, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_044(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 44, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_045(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 45, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_046(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 46, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_047(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 47, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_048(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 48, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_049(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 49, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_050(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 50, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_051(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 51, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_052(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 52, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_053(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 53, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_054(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 54, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_055(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 55, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_056(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 56, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_057(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 57, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_058(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 58, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_059(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 59, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_060(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 60, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_061(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 61, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_062(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 62, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_063(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 63, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_064(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 64, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_065(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 65, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_066(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 66, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_067(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 67, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_068(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 68, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_069(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 69, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_070(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 70, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_071(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 71, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_072(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 72, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_073(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 73, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_074(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 74, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_075(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 75, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_076(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 76, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_077(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 77, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_078(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 78, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_079(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 79, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_080(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 80, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_081(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 81, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_082(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 82, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_083(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 83, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_084(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 84, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_085(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 85, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_086(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 86, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_087(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 87, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_088(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 88, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_089(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 89, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_090(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 90, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_091(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 91, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_092(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 92, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_093(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 93, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_094(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 94, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_095(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 95, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_096(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 96, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_097(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 97, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_098(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 98, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_099(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 99, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_100(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 100, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_101(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 101, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_102(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 102, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_103(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 103, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_104(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 104, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_105(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 105, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_106(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 106, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_107(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 107, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_108(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 108, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_109(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 109, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_110(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 110, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_111(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 111, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_112(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 112, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_113(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 113, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_114(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 114, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_115(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 115, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_116(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 116, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_117(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 117, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_118(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 118, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_119(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 119, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_120(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 120, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_121(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 121, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_122(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 122, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_123(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 123, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_124(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 124, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_125(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 125, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_126(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 126, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_127(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 127, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_128(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 128, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_129(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 129, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_130(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 130, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_131(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 131, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_132(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 132, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_133(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 133, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_134(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 134, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_135(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 135, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_136(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 136, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_137(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 137, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_138(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 138, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_139(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 139, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_140(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 140, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_141(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 141, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_142(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 142, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_143(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 143, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_144(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 144, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_145(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 145, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_146(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 146, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_147(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 147, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_148(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 148, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_149(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 149, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def migration_check_150(settings: AppSettings) -> Dict[str, Any]:
    return {'check': 150, 'backend': settings.backend, 'embedding_dim': settings.embedding_dim, 'ok': settings.embedding_dim > 0}

def regression_probe_001(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 1, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_002(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 2, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_003(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 3, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_004(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 4, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_005(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 5, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_006(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 6, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_007(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 7, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_008(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 8, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_009(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 9, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_010(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 10, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_011(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 11, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_012(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 12, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_013(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 13, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_014(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 14, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_015(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 15, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_016(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 16, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_017(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 17, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_018(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 18, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_019(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 19, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_020(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 20, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_021(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 21, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_022(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 22, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_023(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 23, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_024(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 24, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_025(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 25, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_026(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 26, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_027(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 27, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_028(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 28, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_029(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 29, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_030(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 30, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_031(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 31, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_032(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 32, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_033(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 33, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_034(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 34, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_035(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 35, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_036(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 36, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_037(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 37, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_038(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 38, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_039(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 39, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_040(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 40, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_041(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 41, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_042(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 42, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_043(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 43, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_044(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 44, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_045(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 45, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_046(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 46, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_047(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 47, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_048(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 48, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_049(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 49, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_050(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 50, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_051(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 51, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_052(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 52, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_053(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 53, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_054(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 54, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_055(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 55, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_056(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 56, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_057(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 57, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_058(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 58, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_059(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 59, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_060(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 60, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_061(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 61, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_062(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 62, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_063(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 63, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_064(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 64, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_065(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 65, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_066(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 66, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_067(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 67, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_068(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 68, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_069(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 69, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_070(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 70, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_071(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 71, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_072(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 72, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_073(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 73, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_074(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 74, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_075(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 75, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_076(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 76, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_077(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 77, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_078(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 78, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_079(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 79, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_080(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 80, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_081(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 81, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_082(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 82, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_083(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 83, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_084(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 84, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_085(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 85, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_086(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 86, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_087(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 87, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_088(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 88, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_089(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 89, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_090(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 90, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_091(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 91, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_092(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 92, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_093(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 93, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_094(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 94, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_095(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 95, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_096(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 96, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_097(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 97, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_098(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 98, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_099(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 99, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

def regression_probe_100(service: ChatService) -> Dict[str, Any]:
    query = 'What is validation in DBT?'
    result = service.answer(query, modality='dbt', top_k=3)
    return {'probe': 100, 'route': result.route, 'citations': len(result.citations), 'ok': bool(result.answer)}

if __name__ == '__main__':
    raise SystemExit(main())
