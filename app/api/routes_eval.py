"""Evaluation routes."""

from dataclasses import asdict

from fastapi import APIRouter, Depends

from app.api.dependencies import Runtime, get_runtime
from app.api.schemas import EvalQARequest

router = APIRouter(prefix="/eval", tags=["eval"])


@router.post("/qa")
def eval_qa(req: EvalQARequest, runtime: Runtime = Depends(get_runtime)):
    cases = runtime.eval.cases_from_qa(limit=req.limit, modality=req.modality)
    result = runtime.eval.run(req.name, cases, top_k=req.top_k)
    run_id = runtime.store.save_eval_run(result, {"source": "api", "top_k": req.top_k})
    payload = asdict(result)
    payload["run_id"] = run_id
    return payload
