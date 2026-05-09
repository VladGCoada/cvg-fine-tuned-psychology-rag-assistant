"""Ingestion routes."""

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import Runtime, get_runtime
from app.api.schemas import IngestFileRequest
from app.core.errors import ValidationError
from app.core.logging import LOGGER
from app.services.ingest_service import IngestService

router = APIRouter(prefix="/ingest", tags=["ingest"])


@router.post("/file")
def ingest_file(req: IngestFileRequest, runtime: Runtime = Depends(get_runtime)):
    try:
        count = IngestService(runtime.pipeline).ingest_file(req.path, req.kind, embed=req.embed)
        return {"count": count, "stats": runtime.admin.stats()}
    except (ValidationError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Ingest failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
