from contextlib import asynccontextmanager
import hashlib
import hmac
import os
from pathlib import Path
import re
import time
import uuid
from typing import Dict, List, Optional, Tuple, Union

from fastapi import Body, FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

from runtime.engine.inference import NCMInferenceEngine, WindowExceededError
from runtime.engine.loader import NCMModelRegistry
from runtime.engine.power_systems import PowerSystemsReferences
from runtime.engine.recovery_policy import (
    assemble_authoritative_header,
    load_serving_profile,
    select_ranked_recovery_candidate,
)
from runtime.engine.verifiers import verify_python_candidate
from runtime.server.api_ensemble_route import create_ensemble_router
from runtime.server.api_orchestrator_route import create_orchestrator_router
from runtime.telemetry.knowledge_db import NCMKnowledgeDB


class GenerateRequest(BaseModel):
    expert: str = Field(..., description="Specialist name from registry (e.g., 'core', 'scimath', 'godot_4_7', 'web_ui').")
    header: str = Field(..., min_length=1, description="Function signature + docstring / doc-comment (or guidance when source_signature is set).")
    unit_tests: List[str] = Field(default_factory=list, description="Inline assert statements for sandbox verification.")
    required_selectors: Optional[List[str]] = Field(default=None, description="Optional CSS selectors for web_ui verification.")
    num_candidates: int = Field(default=4, ge=1, le=8)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.5)
    enable_branching: bool = Field(default=True)
    source_signature: Optional[str] = Field(default=None, description="Optional immutable source signature for authoritative header assembly.")
    source_contract: Optional[str] = Field(default=None, description="Optional verbatim source contract preserved in docstring.")
    deterministic_regex_import: bool = Field(default=False, description="Prepend `import re` deterministically for `regex_parsing` under clean namespace.")
    incumbent_code: Optional[str] = Field(default=None, description="Optional route-qualified Turn-1 incumbent candidate for ranked recovery retention.")
    incumbent_route_ok: bool = Field(default=True, description="Whether incumbent_code was route-qualified.")
    public_tests: Optional[List[str]] = Field(default=None, description="Optional original public smoke tests separated from recovery regression tests.")


class InfillRequest(BaseModel):
    expert: str = Field(..., description="Specialist name from registry.")
    prefix_code: str = Field(..., description="Exact code preceding the masked block.")
    suffix_code: str = Field(..., description="Exact code following the masked block.")
    unit_tests: List[str] = Field(default_factory=list)
    num_candidates: int = Field(default=4, ge=1, le=8)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.5)
    enable_branching: bool = True
    lesson_failure: Optional[str] = Field(default=None, min_length=1, max_length=512)
    lesson_family_id: Optional[str] = Field(default=None, min_length=1, max_length=128)


class CodeResponse(BaseModel):
    code: str
    ast_valid: bool
    tests_passed: bool
    error: Optional[str] = None
    entropy_score: float
    branched_to: Optional[str] = None
    latency_ms: float
    candidate_index: int
    pool_id: str = "default"
    executed_expert: Optional[str] = None
    selected_candidate: Optional[str] = None
    incumbent_rank: Optional[List[int]] = None
    new_candidate_rank: Optional[List[int]] = None
    selected_passed_recovery_assertions: Optional[bool] = None


class ReloadRequest(BaseModel):
    expert: Optional[str] = Field(
        default=None,
        description="Optional single expert name to hot-swap without reloading the shared backbone.",
    )
    registry_path: Optional[str] = Field(
        default=None,
        description="Optional staged or rollback registry JSON path to load atomically.",
    )


class OpenAICompletionRequest(BaseModel):
    model: str = Field(default="ncm-auto")
    prompt: Union[str, List[str]]
    max_tokens: Optional[int] = Field(default=160, ge=0, le=512)
    temperature: Optional[float] = Field(default=0.0, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=0.95, ge=0.0, le=1.0)
    n: int = Field(default=1, ge=1, le=16)
    stop: Optional[Union[str, List[str]]] = None
    echo: bool = False
    logprobs: Optional[int] = Field(default=None, ge=0, le=20)


class ChatMessage(BaseModel):
    role: str
    content: str


class OpenAIChatRequest(BaseModel):
    model: str = Field(default="ncm-auto")
    messages: List[ChatMessage]
    max_tokens: Optional[int] = Field(default=256, ge=1, le=512)
    temperature: Optional[float] = Field(default=0.0, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=0.95, ge=0.0, le=1.0)
    n: int = Field(default=1, ge=1, le=16)
    stop: Optional[Union[str, List[str]]] = None


def _should_log_telemetry(request: Request, db: Optional[NCMKnowledgeDB]) -> bool:
    if db is None:
        return False
    if os.environ.get("NCM_BENCHMARK_MODE", "").strip().lower() in ("1", "true", "yes"):
        return False
    hdr_val = request.headers.get("X-NCM-No-Log", "").strip().lower()
    return hdr_val not in ("1", "true", "yes")


def _authorize_admin_reload(request: Request) -> None:
    """Restricts `/v1/ncm/reload` to bearer/header admin token or trusted loopback when unconfigured."""
    expected = os.environ.get("NCM_ADMIN_TOKEN", "").strip()
    if expected:
        provided = request.headers.get("X-NCM-Admin-Token", "").strip()
        if not provided:
            auth_hdr = request.headers.get("Authorization", "").strip()
            if auth_hdr.lower().startswith("bearer "):
                provided = auth_hdr[7:].strip()
        if not provided or not hmac.compare_digest(provided, expected):
            raise HTTPException(status_code=403, detail="Admin token required for /v1/ncm/reload")
        return

    client_host = request.client.host if request.client else ""
    if client_host not in ("127.0.0.1", "::1", "localhost", "testclient"):
        raise HTTPException(status_code=403, detail="Reload restricted to loopback or authenticated admin")


def _frame_chat_prompt(messages: List[ChatMessage], model: str) -> Tuple[str, str, str]:
    """Frames free-form chat instructions into header-anchored code or structured QA prompts."""
    raw_text = "\n".join(m.content.strip("\r\n") for m in messages if m.content and m.content.strip()).strip()
    if not raw_text:
        return model, raw_text, ""

    # Strip a single outer markdown code fence when harnesses wrap raw code prompts
    fence_m = re.match(r"^\s*```[a-zA-Z0-9_+-]*\n([\s\S]*?)\n```\s*$", raw_text)
    if fence_m:
        raw_text = fence_m.group(1).strip("\r\n")

    # Structured QA/logic prompt stays unframed
    if any(tok in raw_text for tok in ("Question:", "Premise 1:", "Reasoning:", "Answer:")):
        return model, raw_text, ""

    # Raw code declaration (including HumanEval/EvalPlus import, comment, or decorator prefixes) or markup
    if re.match(
        r"^\s*(?:from\s+|import\s+|#|@|package\s+|//|/\*|export\s+|def\s+|async\s+def\s+|class\s+|function\s+|public\s+|func\s+|<!--|<div\b|<section\b|<nav\b|<article\b|<aside\b)",
        raw_text,
    ) or re.search(
        r"(?:^|\n)\s*(?:async\s+def|def|class|function|public\s+(?:static|class)|func)\s+\w+",
        raw_text,
    ):
        hdr = raw_text.rstrip() + "\n"
        return model, hdr, hdr

    low = raw_text.lower()
    padded_low = f" {low} "
    sig_m = re.search(r"`([a-zA-Z_]\w*\s*\([^)]*\))`", raw_text)
    is_code_ask = sig_m is not None or any(
        kw in low
        for kw in ("write a python", "python function", "write a function", "javascript function", "pandas", "numpy", "method ")
    )
    if is_code_ask:
        sig = sig_m.group(1) if sig_m else "solution(*args)"
        if "javascript" in low or " js " in padded_low:
            hdr = f"/** {raw_text} */\nfunction {sig} {{\n"
        else:
            clean_doc = raw_text.replace('"""', "'''")
            hdr = f'def {sig}:\n    """{clean_doc}"""\n'
        return model, hdr, hdr

    # Free-form natural-language reasoning / multiple-choice QA
    suffix = "\nAnswer:" if (re.search(r"\bA\.\s+", raw_text) and re.search(r"\bB\.\s+", raw_text)) else "\nReasoning:"
    return model, raw_text + suffix, ""


def create_app(
    registry_path: Optional[str] = None,
    knowledge_db_path: Optional[str] = None,
    skip_missing_experts: bool = False,
    enable_visual_profile: Optional[bool] = None,
    visual_state_dir: Optional[str] = None,
) -> FastAPI:
    reg_file = registry_path or os.environ.get("NCM_REGISTRY_PATH", "config/registry.json")
    from runtime.visual.contracts import is_visual_profile_enabled

    visual_enabled = is_visual_profile_enabled(enable_visual_profile)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        skill_root = os.environ.get("NCM_POWER_SYSTEMS_SKILL_ROOT")
        app.state.power_systems_references = PowerSystemsReferences(Path(skill_root)) if skill_root else None
        lesson_db = os.environ.get("NCM_GRID_LESSONS_DB")
        app.state.grid_lesson_recovery = None
        if lesson_db:
            from runtime.telemetry.grid_recovery import GridLessonRecovery

            app.state.grid_lesson_recovery = GridLessonRecovery(Path(lesson_db))
        registry = NCMModelRegistry(registry_path=reg_file)
        registry.load_all(skip_missing_experts=skip_missing_experts)
        app.state.registry = registry
        app.state.engine = NCMInferenceEngine(registry)

        db_path = (
            knowledge_db_path
            or os.environ.get("NCM_KNOWLEDGE_DB")
            or registry.raw_registry.get("knowledge_db_path")
        )
        app.state.knowledge_db = NCMKnowledgeDB(db_path) if db_path else None
        if visual_enabled:
            from runtime.visual.contracts import VisualBackendRegistry
            from runtime.visual.job_manager import VisualJobManager

            v_dir = Path(
                visual_state_dir
                or os.environ.get("NCM_VISUAL_STATE_DIR", "")
                or (Path(reg_file).resolve().parent.parent / "checkpoints" / "visual_state")
            )
            v_reg = VisualBackendRegistry(text_registry=registry, visual_profile_enabled=True)
            app.state.visual_manager = VisualJobManager(v_dir, registry=v_reg)
        else:
            app.state.visual_manager = None

        # Warm up CUDA kernels & Python sandbox once at startup to eliminate 15-20s first-request spike
        if registry.experts:
            try:
                from runtime.engine.verifiers import verify_python_candidates_batch
                first_exp = next(iter(registry.experts.keys()))
                warm_hdr = "def _ncm_warmup(x):\n    \"\"\"Warmup.\"\"\""
                warm_cond = app.state.engine.pack_header_condition(first_exp, warm_hdr, num_candidates=1)
                app.state.engine.generate_candidates(first_exp, warm_cond, temperature=0.0, enable_branching=False)
                verify_python_candidates_batch(["def _w(): return 1"], ["assert _w() == 1"])
            except Exception:
                pass
        yield

    app = FastAPI(
        title="NCM Multi-Pool Specialist Inference Runtime",
        version="3.2.0",
        lifespan=lifespan,
    )
    app.include_router(
        create_ensemble_router(
            get_engine=lambda: getattr(app.state, "engine", None),
            get_db=lambda: getattr(app.state, "knowledge_db", None),
            should_log_fn=_should_log_telemetry,
        )
    )
    app.include_router(
        create_orchestrator_router(
            get_engine=lambda: getattr(app.state, "engine", None),
            get_db=lambda: getattr(app.state, "knowledge_db", None),
            should_log_fn=_should_log_telemetry,
        )
    )
    if visual_enabled:
        from runtime.server.api_visual_route import create_visual_router

        app.include_router(
            create_visual_router(
                get_visual_manager=lambda: getattr(app.state, "visual_manager", None),
            )
        )

    @app.get("/health")
    def health() -> Dict:
        import torch

        reg: NCMModelRegistry = app.state.registry
        mem_gib = round(reg.get_memory_footprint_gb(), 4)
        missing = list(getattr(reg, "missing_experts", {}).keys())
        cuda_ok = torch.cuda.is_available()
        return {
            "status": "ok",
            "ready": len(missing) == 0 and len(reg.experts) > 0,
            "runtime_version": str(reg.raw_registry.get("runtime_version", "3.2.0")),
            "registry_path": str(reg.registry_path),
            "registry_sha256": reg.canonical_registry_sha256(),
            "device": reg.device,
            "loaded_pools": list(reg.pools.keys()),
            "loaded_experts": list(reg.experts.keys()),
            "missing_experts": missing,
            "memory_gb": mem_gib,
            "memory_gib": mem_gib,
            "max_vram_gb": float(reg.raw_registry.get("max_vram_gb", 1.5)),
            "cuda_allocated_gib": round(torch.cuda.memory_allocated() / (1024 ** 3), 4) if cuda_ok else 0.0,
            "cuda_reserved_gib": round(torch.cuda.memory_reserved() / (1024 ** 3), 4) if cuda_ok else 0.0,
            "cuda_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4) if cuda_ok else 0.0,
            "cuda_peak_reserved_gib": round(torch.cuda.max_memory_reserved() / (1024 ** 3), 4) if cuda_ok else 0.0,
        }

    @app.post("/v1/ncm/reload")
    def reload_models(request: Request, req: Optional[ReloadRequest] = Body(default=None)) -> Dict:
        _authorize_admin_reload(request)
        reg: NCMModelRegistry = app.state.registry
        try:
            if req and req.registry_path:
                reg.reload_from_path(req.registry_path, skip_missing_experts=skip_missing_experts)
            elif req and req.expert:
                reg.load_single_expert(req.expert, skip_missing_experts=skip_missing_experts)
            else:
                reg.load_all(skip_missing_experts=skip_missing_experts)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
        mem_gib = round(reg.get_memory_footprint_gb(), 4)
        return {
            "status": "reloaded",
            "reloaded_expert": (
                f"registry:{Path(req.registry_path).name}"
                if (req and req.registry_path)
                else (req.expert if (req and req.expert) else "all")
            ),
            "registry_path": str(reg.registry_path),
            "registry_sha256": reg.canonical_registry_sha256(),
            "device": reg.device,
            "loaded_pools": list(reg.pools.keys()),
            "loaded_experts": list(reg.experts.keys()),
            "missing_experts": list(getattr(reg, "missing_experts", {}).keys()),
            "memory_gb": mem_gib,
            "memory_gib": mem_gib,
        }

    @app.get("/v1/ncm/roster")
    def get_roster() -> Dict:
        reg: NCMModelRegistry = app.state.registry
        return {
            "memory_gb": round(reg.get_memory_footprint_gb(), 4),
            "pools": {
                pid: {
                    "seq_len": p.vq_config.seq_len,
                    "vocab_size": p.vq_config.vocab_size,
                    "scales": list(p.vq_config.scales),
                    "description": p.description,
                }
                for pid, p in reg.pools.items()
            },
            "experts": {
                name: {
                    "pool": spec.pool_id,
                    "verifier": spec.verifier_type,
                    "default_temperature": spec.default_temperature,
                    "fallback_expert": spec.fallback_expert,
                    "description": spec.description,
                }
                for name, spec in reg.experts.items()
            },
        }

    @app.get("/v1/ncm/serving-profile")
    def get_serving_profile() -> Dict:
        reg: NCMModelRegistry = app.state.registry
        profile = load_serving_profile()
        reg_path_obj = Path(reg.registry_path)
        raw_reg_sha = hashlib.sha256(reg_path_obj.read_bytes()).hexdigest() if reg_path_obj.is_file() else None
        canonical_reg_sha = reg.canonical_registry_sha256()
        return {
            "profile": profile,
            "runtime_posture": {
                "bwrap_verify_enabled": os.environ.get("NCM_BWRAP_VERIFY", "0").strip() == "1",
                "benchmark_mode": os.environ.get("NCM_BENCHMARK_MODE", "").strip().lower() in ("1", "true", "yes"),
                "registry_path": str(reg.registry_path),
                "registry_file_sha256": raw_reg_sha,
                "registry_canonical_sha256": canonical_reg_sha,
                "registry_sha256": canonical_reg_sha,
                "loaded_experts_count": len(reg.experts),
            },
        }

    @app.post("/v1/ncm/generate", response_model=CodeResponse)
    def generate_function(req: GenerateRequest, request: Request) -> CodeResponse:
        engine: NCMInferenceEngine = app.state.engine
        db: Optional[NCMKnowledgeDB] = app.state.knowledge_db
        try:
            resolved_expert = engine.resolve_expert_name(req.expert, req.header)
            if req.source_signature:
                effective_header = assemble_authoritative_header(
                    req.source_signature,
                    guidance=req.header,
                    source_contract=req.source_contract or "",
                    specialist=resolved_expert,
                    deterministic_regex_import=req.deterministic_regex_import,
                )
            else:
                effective_header = req.header
                if req.deterministic_regex_import and resolved_expert == "regex_parsing" and "import re" not in effective_header:
                    effective_header = f"import re\n\n{effective_header}"
            pub_checks = list(req.public_tests) if req.public_tests is not None else list(req.unit_tests)
            combined_checks = list(dict.fromkeys([*pub_checks, *req.unit_tests]))
            cond = engine.pack_header_condition(resolved_expert, effective_header, num_candidates=req.num_candidates)
            references = getattr(request.app.state, "power_systems_references", None)
            if references is not None:
                cond, _ = references.condition(engine, resolved_expert, effective_header, cond)
            res = engine.generate_candidates(
                expert_name=resolved_expert,
                cond_tokens=cond,
                unit_tests=combined_checks,
                temperature=req.temperature,
                enable_branching=req.enable_branching,
                required_selectors=req.required_selectors,
            )
            resp_data = dict(res.__dict__)
            if req.incumbent_code is not None:
                def _verify_cb(src: str, checks: List[str]) -> Tuple[bool, Optional[str]]:
                    vr = verify_python_candidate(src, checks)
                    return bool(vr.ast_valid and vr.tests_passed), vr.error

                sel = select_ranked_recovery_candidate(
                    incumbent_code=req.incumbent_code,
                    incumbent_route_ok=req.incumbent_route_ok,
                    new_code=res.code,
                    available_checks=combined_checks,
                    public_tests=pub_checks,
                    verifier_fn=_verify_cb,
                )
                resp_data["selected_candidate"] = sel["selected_candidate"]
                resp_data["incumbent_rank"] = sel["incumbent_rank"]
                resp_data["new_candidate_rank"] = sel["new_candidate_rank"]
                resp_data["selected_passed_recovery_assertions"] = sel["selected_passed_recovery_assertions"]
                if sel["selected_candidate"] == "incumbent" and sel["selected_code"] is not None:
                    resp_data["code"] = sel["selected_code"]
                    resp_data["ast_valid"] = bool(sel["incumbent_rank"][0] == 1)
                    resp_data["tests_passed"] = bool(sel["selected_passed_recovery_assertions"])
                    if resp_data["tests_passed"]:
                        resp_data["error"] = None
                elif sel["selected_candidate"] == "new_recovery_candidate":
                    resp_data["ast_valid"] = bool(sel["new_candidate_rank"][0] == 1)
                    resp_data["tests_passed"] = bool(sel["selected_passed_recovery_assertions"])
                    if resp_data["tests_passed"]:
                        resp_data["error"] = None
            if _should_log_telemetry(request, db):
                db.log_invocation(
                    expert=resolved_expert,
                    pool_id=res.pool_id,
                    header=effective_header,
                    code=resp_data["code"],
                    ast_valid=resp_data["ast_valid"],
                    tests_passed=resp_data["tests_passed"],
                    error=resp_data["error"],
                    entropy_score=res.entropy_score,
                    branched_to=res.branched_to,
                    latency_ms=res.latency_ms,
                    unit_tests=combined_checks,
                )
            return CodeResponse(**resp_data)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except WindowExceededError as e:
            raise HTTPException(status_code=422, detail=str(e))

    @app.post("/v1/ncm/infill", response_model=CodeResponse)
    def infill_block(req: InfillRequest, request: Request, response: Response) -> CodeResponse:
        engine: NCMInferenceEngine = app.state.engine
        db: Optional[NCMKnowledgeDB] = app.state.knowledge_db
        try:
            resolved_expert = engine.resolve_expert_name(req.expert, req.prefix_code)
            cond = engine.pack_infill_condition(
                expert_name=resolved_expert,
                prefix_code=req.prefix_code,
                suffix_code=req.suffix_code,
                num_candidates=req.num_candidates,
            )
            if req.lesson_failure is not None and not req.lesson_family_id:
                raise HTTPException(status_code=422, detail="lesson_failure requires lesson_family_id")
            recovery = getattr(app.state, "grid_lesson_recovery", None)
            lesson_id = None
            if recovery is not None and req.lesson_failure is not None:
                cond, lesson_id, added_tokens = recovery.condition(
                    engine, resolved_expert, cond, error=req.lesson_failure,
                    family_id=req.lesson_family_id, unit_tests=req.unit_tests,
                )
                if lesson_id is not None:
                    response.headers["X-NCM-Lesson-Id"] = lesson_id
                    response.headers["X-NCM-Lesson-Tokens"] = str(added_tokens)
            res = engine.generate_candidates(
                expert_name=resolved_expert,
                cond_tokens=cond,
                unit_tests=req.unit_tests,
                temperature=req.temperature,
                enable_branching=req.enable_branching and lesson_id is None,
            )
            if _should_log_telemetry(request, db):
                db.log_invocation(
                    expert=resolved_expert,
                    pool_id=res.pool_id,
                    header=req.prefix_code,
                    code=res.code,
                    ast_valid=res.ast_valid,
                    tests_passed=res.tests_passed,
                    error=res.error,
                    entropy_score=res.entropy_score,
                    branched_to=res.branched_to,
                    latency_ms=res.latency_ms,
                    unit_tests=req.unit_tests,
                )
            return CodeResponse(**res.__dict__)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except WindowExceededError as e:
            raise HTTPException(status_code=422, detail=str(e))

    @app.get("/v1/models")
    def list_openai_models() -> Dict:
        reg: NCMModelRegistry = app.state.registry
        now = int(time.time())
        model_ids = ["ncm-auto", "ncm-base"] + [f"ncm-{name}" for name in reg.experts.keys()]
        return {
            "object": "list",
            "data": [{"id": mid, "object": "model", "created": now, "owned_by": "ncm-platform"} for mid in model_ids],
        }

    @app.post("/v1/completions")
    def openai_completions(req: OpenAICompletionRequest) -> Dict:
        engine: NCMInferenceEngine = app.state.engine
        prompts = [req.prompt] if isinstance(req.prompt, str) else list(req.prompt)
        stops = [req.stop] if isinstance(req.stop, str) else req.stop
        choices = []
        prompt_tokens = 0
        completion_tokens = 0
        resolved_experts: List[str] = []
        try:
            choice_idx = 0
            for p in prompts:
                res = engine.openai_complete(
                    model_name=req.model,
                    prompt=p,
                    max_tokens=160 if req.max_tokens is None else req.max_tokens,
                    temperature=0.0 if req.temperature is None else req.temperature,
                    top_p=0.95 if req.top_p is None else req.top_p,
                    n=req.n,
                    stop=stops,
                    echo=req.echo,
                    logprobs=req.logprobs,
                )
                if res.get("resolved_expert"):
                    resolved_experts.append(str(res["resolved_expert"]))
                texts = res.get("texts") or [res["text"]]
                finish_reasons = res.get("finish_reasons") or [res["finish_reason"]] * len(texts)
                logprobs_list = res.get("logprobs_list") or [res.get("logprobs")] * len(texts)
                for txt, fr, lp in zip(texts, finish_reasons, logprobs_list):
                    choices.append({
                        "index": choice_idx,
                        "text": txt,
                        "logprobs": lp,
                        "finish_reason": fr,
                    })
                    choice_idx += 1
                prompt_tokens += res["tokens_prompt"]
                completion_tokens += res["tokens_completion"]
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:16]}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": req.model,
            "ncm_resolved_expert": resolved_experts[-1] if resolved_experts else None,
            "ncm_resolved_experts": resolved_experts,
            "choices": choices,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    @app.post("/v1/chat/completions")
    def openai_chat_completions(req: OpenAIChatRequest) -> Dict:
        engine: NCMInferenceEngine = app.state.engine
        eff_model, prompt, code_prefix = _frame_chat_prompt(req.messages, req.model)
        stops = [req.stop] if isinstance(req.stop, str) else req.stop
        try:
            res = engine.openai_complete(
                model_name=eff_model,
                prompt=prompt,
                max_tokens=256 if req.max_tokens is None else req.max_tokens,
                temperature=0.0 if req.temperature is None else req.temperature,
                top_p=0.95 if req.top_p is None else req.top_p,
                n=req.n,
                stop=stops,
                echo=False,
                logprobs=None,
            )
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        texts = res.get("texts") or [res["text"]]
        finish_reasons = res.get("finish_reasons") or [res["finish_reason"]] * len(texts)
        chat_choices = []
        for idx, (txt, fr) in enumerate(zip(texts, finish_reasons)):
            content_out = (code_prefix + txt).rstrip() if code_prefix else txt.strip()
            chat_choices.append({
                "index": idx,
                "message": {"role": "assistant", "content": content_out},
                "finish_reason": fr,
            })
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model,
            "ncm_resolved_expert": res.get("resolved_expert"),
            "choices": chat_choices,
            "usage": {
                "prompt_tokens": res["tokens_prompt"],
                "completion_tokens": res["tokens_completion"],
                "total_tokens": res["tokens_prompt"] + res["tokens_completion"],
            },
        }

    return app


def run_cli() -> None:
    import uvicorn

    host = os.environ.get("NCM_HOST", "127.0.0.1")
    port = int(os.environ.get("NCM_PORT", "8765"))
    uvicorn.run("runtime.server.api:app", host=host, port=port)


app = create_app()
