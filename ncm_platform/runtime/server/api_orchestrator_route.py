"""
FastAPI Router for Autonomous Mixture-of-Specialists DAG Execution (`v3.2.1`).
Mounted inside `runtime/server/api.py` to expose `POST /v1/ncm/orchestrate`.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from runtime.engine.mixture_orchestrator import MixtureOfSpecialistsOrchestrator


class OrchestrateRequest(BaseModel):
    goal: str = Field(..., min_length=4, description="High-level software/scientific objective to decompose and execute.")
    step_unit_tests: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Optional per-step-id or per-expert verification assertions.",
    )
    step_prompt_overrides: Dict[str, str] = Field(
        default_factory=dict,
        description="Optional per-step-id or per-expert exact prompt overrides.",
    )
    override_steps: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Optional explicit DAG steps skipping planner generation.",
    )
    num_candidates: int = Field(default=4, ge=1, le=8)
    max_retries_per_step: int = Field(default=2, ge=1, le=4)
    run_final_review: bool = Field(default=False)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.2)
    max_context_chars: int = Field(default=1400, ge=128, le=4096)
    integration_tests: List[str] = Field(
        default_factory=list,
        description="Optional end-to-end integration assertions executed across combined Python artifacts.",
    )
    max_steps: int = Field(default=8, ge=1, le=20)
    max_total_runtime_s: float = Field(default=120.0, ge=5.0, le=600.0)


def create_orchestrator_router(
    get_engine: Callable,
    get_db: Optional[Callable] = None,
    should_log_fn: Optional[Callable] = None,
) -> APIRouter:
    router = APIRouter(prefix="/v1/ncm", tags=["orchestrator"])

    @router.post("/orchestrate")
    def orchestrate_goal(req: OrchestrateRequest, request: Request) -> Dict[str, Any]:
        engine = get_engine()
        if engine is None:
            raise HTTPException(status_code=503, detail="NCM inference engine not initialized")

        orch = MixtureOfSpecialistsOrchestrator(
            engine=engine,
            max_context_chars=req.max_context_chars,
        )
        outcome = orch.execute_goal(
            goal=req.goal,
            step_unit_tests=req.step_unit_tests,
            step_prompt_overrides=req.step_prompt_overrides,
            override_steps=req.override_steps,
            num_candidates=req.num_candidates,
            max_retries_per_step=req.max_retries_per_step,
            run_final_review=req.run_final_review,
            temperature=req.temperature,
            integration_tests=req.integration_tests,
            max_steps=req.max_steps,
            max_total_runtime_s=req.max_total_runtime_s,
        )

        if get_db is not None and should_log_fn is not None:
            db = get_db()
            if should_log_fn(request, db):
                for sr in outcome.step_results:
                    try:
                        exp_spec = engine.registry.get_expert(sr.expert)
                        pool_id = exp_spec.pool_id
                    except Exception:
                        pool_id = "default"
                    db.log_invocation(
                        expert=sr.expert,
                        pool_id=pool_id,
                        header=sr.prompt,
                        code=sr.code,
                        ast_valid=sr.ast_valid,
                        tests_passed=sr.tests_passed,
                        error=sr.error,
                        entropy_score=0.0,
                        branched_to=None,
                        latency_ms=sr.latency_ms,
                        unit_tests=req.step_unit_tests.get(sr.step_id) or req.step_unit_tests.get(sr.expert),
                    )

        return outcome.to_dict()

    return router
