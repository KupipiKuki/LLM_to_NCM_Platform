"""
FastAPI Router for Multi-Expert Python Ensemble & Bounded Judge Refactoring Loop (`v2.3.0`).
Mounted inside `runtime/server/api.py` to expose `POST /v1/ncm/ensemble`.
"""
from __future__ import annotations

import os
from typing import Callable, List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from runtime.engine.ensemble_judge import MultiExpertPythonEnsemble


class EnsembleRequest(BaseModel):
    header: str = Field(..., min_length=4)
    unit_tests: List[str] = Field(default_factory=list)
    experts: Optional[List[str]] = Field(
        default=None,
        description="Candidate specialists (defaults to loaded Python experts among core, algo_competitive, scimath, data, grid).",
    )
    candidates_per_expert: int = Field(default=2, ge=1, le=4)
    temperature: float = Field(default=0.45, ge=0.0, le=1.2)
    max_iterations: int = Field(default=3, ge=1, le=5)
    target_score: float = Field(default=85.0, ge=0.0, le=100.0)
    use_llm_judge: bool = Field(default=False)
    fast_path_primary: bool = Field(default=True)
    seed: Optional[int] = Field(default=None)


def create_ensemble_router(
    get_engine: Callable,
    get_db: Optional[Callable] = None,
    should_log_fn: Optional[Callable] = None,
) -> APIRouter:
    router = APIRouter(prefix="/v1/ncm", tags=["ensemble"])

    @router.post("/ensemble")
    def generate_with_ensemble(req: EnsembleRequest, request: Request):
        engine = get_engine()
        if engine is None:
            raise HTTPException(status_code=503, detail="NCM inference engine not initialized")

        judge_cfg = None
        if req.use_llm_judge:
            judge_cfg = {
                "model": os.environ.get("NCM_JUDGE_MODEL", "gemma3:4b"),
                "base_url": os.environ.get("NCM_JUDGE_BASE_URL", "http://127.0.0.1:8766/v1"),
                "api_key": os.environ.get("NCM_JUDGE_API_KEY", "local-no-key"),
            }

        default_py = ["core", "algo_competitive", "scimath", "data", "grid"]
        avail = set(engine.registry.experts.keys()) if hasattr(engine, "registry") else set(default_py)
        active_defaults = [e for e in default_py if e in avail] or ["core"]

        try:
            ensemble = MultiExpertPythonEnsemble(
                engine=engine,
                default_experts=req.experts or active_defaults,
                judge_llm_cfg=judge_cfg,
            )
            outcome = ensemble.solve_with_refactor_loop(
                header=req.header,
                unit_tests=req.unit_tests,
                experts=req.experts or active_defaults,
                candidates_per_expert=req.candidates_per_expert,
                temperature=req.temperature,
                max_iterations=req.max_iterations,
                target_score=req.target_score,
                fast_path_primary=req.fast_path_primary,
                seed=req.seed,
            )

            if get_db is not None and should_log_fn is not None:
                db = get_db()
                if should_log_fn(request, db) and outcome.winning_expert:
                    exp_spec = engine.registry.get_expert(outcome.winning_expert)
                    db.log_invocation(
                        expert=outcome.winning_expert,
                        pool_id=exp_spec.pool_id,
                        header=req.header,
                        code=outcome.best_code,
                        ast_valid=bool(outcome.success),
                        tests_passed=bool(outcome.success),
                        error=None if outcome.success else outcome.judge_rationale,
                        entropy_score=0.0,
                        branched_to=None,
                        latency_ms=outcome.total_latency_ms,
                        unit_tests=req.unit_tests,
                    )

            return outcome.__dict__
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    return router
