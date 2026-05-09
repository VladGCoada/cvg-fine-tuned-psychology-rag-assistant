"""Chat routes."""

from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import Runtime, get_runtime
from app.api.schemas import ChatRequest
from app.core.errors import ValidationError
from app.core.logging import LOGGER

router = APIRouter(tags=["chat"])


@router.post("/chat")
def chat(req: ChatRequest, runtime: Runtime = Depends(get_runtime)):
    try:
        return asdict(runtime.chat.answer(req.query, modality=req.modality, top_k=req.top_k))
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Chat failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
