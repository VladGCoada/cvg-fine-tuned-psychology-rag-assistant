"""API request and response schemas."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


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
    kind: str = Field(..., description="books, qa, chunks, or plain_book")
    embed: bool = True


class EvalQARequest(BaseModel):
    name: str = "api_eval_qa"
    limit: Optional[int] = Field(None, ge=1)
    modality: Optional[str] = None
    top_k: int = Field(5, ge=1, le=30)
