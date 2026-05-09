"""Health and stats routes."""

from typing import Any, Dict

from fastapi import APIRouter, Depends

from app.api.dependencies import Runtime, get_runtime

router = APIRouter(tags=["health"])


@router.get("/health")
def health(runtime: Runtime = Depends(get_runtime)) -> Dict[str, Any]:
    return {"ok": True, "stats": runtime.admin.stats()}


@router.get("/stats")
def stats(runtime: Runtime = Depends(get_runtime)) -> Dict[str, Any]:
    return runtime.admin.stats()
