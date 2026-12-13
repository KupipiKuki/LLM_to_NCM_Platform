"""Opt-in FastAPI router for Visual Foundations typed job and artifact contracts."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from runtime.visual.job_manager import VisualJobManager


class VisualJobSubmitRequest(BaseModel):
    schema_version: int = Field(default=1, ge=1, le=1)
    capability_id: str = Field(..., min_length=1)
    inputs: Dict[str, Any] = Field(default_factory=dict)
    depends_on: List[str] = Field(default_factory=list)
    expected_outputs: List[str] = Field(default_factory=list)
    constraints: Dict[str, Any] = Field(default_factory=dict)
    deadline_s: float = Field(default=30.0, gt=0.0, le=300.0)
    idempotency_key: Optional[str] = Field(default=None)
    seed: Optional[int] = Field(default=42)
    run_async: bool = Field(default=False)


def create_visual_router(
    *,
    get_visual_manager: Callable[[], Optional[VisualJobManager]],
) -> APIRouter:
    """Create the opt-in `/v1/ncm/visual/*` router."""
    router = APIRouter(prefix="/v1/ncm/visual", tags=["visual-opt-in"])

    def _require_mgr() -> VisualJobManager:
        mgr = get_visual_manager()
        if mgr is None:
            raise HTTPException(status_code=503, detail="Visual job manager is not initialized")
        return mgr

    @router.get("/capabilities")
    def list_capabilities(include_portfolio: bool = True) -> Dict[str, Any]:
        return _require_mgr().registry.list_capabilities(include_portfolio=include_portfolio)

    @router.post("/jobs")
    def submit_job(req: VisualJobSubmitRequest) -> Dict[str, Any]:
        return _require_mgr().submit_job(
            capability_id=req.capability_id,
            inputs=req.inputs,
            depends_on=req.depends_on,
            expected_outputs=req.expected_outputs,
            constraints=req.constraints,
            deadline_s=req.deadline_s,
            idempotency_key=req.idempotency_key,
            seed=req.seed,
            run_async=req.run_async,
        )

    @router.get("/jobs/{job_id}")
    def get_job(job_id: str) -> Dict[str, Any]:
        job = _require_mgr().get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Unknown visual job: {job_id}")
        return job

    @router.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> Dict[str, Any]:
        try:
            return _require_mgr().cancel_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/artifacts/{artifact_id}")
    def get_artifact(artifact_id: str) -> Dict[str, Any]:
        art = _require_mgr().get_artifact(artifact_id)
        if art is None:
            raise HTTPException(status_code=404, detail=f"Unknown visual artifact: {artifact_id}")
        return art

    return router
