import os
from contextlib import asynccontextmanager
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from engine.loader import NCMModelRoster
from engine.inference import NCMInferenceEngine, WindowExceededError

engine: Optional[NCMInferenceEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    reg_path = os.environ.get("NCM_REGISTRY_PATH", "registry.json")
    device = os.environ.get("NCM_DEVICE", "cuda")
    roster = NCMModelRoster(reg_path, device=device)
    engine = NCMInferenceEngine(roster)
    yield


app = FastAPI(title="NCM Specialist Inference Runtime", version="1.0.0", lifespan=lifespan)


class GenerateRequest(BaseModel):
    expert: str = Field(..., description="Specialist name from registry.json")
    header: str = Field(..., min_length=4)
    unit_tests: Optional[List[str]] = Field(default_factory=list)
    num_candidates: int = Field(default=4, ge=1, le=8)
    temperature: float = Field(default=0.6, ge=0.0, le=1.5)


class InfillRequest(BaseModel):
    expert: str
    prefix_code: str
    suffix_code: str
    span_tokens: int = Field(default=48, ge=4, le=192)
    unit_tests: Optional[List[str]] = Field(default_factory=list)
    num_candidates: int = Field(default=4, ge=1, le=8)
    temperature: float = Field(default=0.6, ge=0.0, le=1.5)


@app.get("/v1/ncm/roster")
def list_roster():
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return {
        "device": engine.roster.device,
        "seq_len": engine.roster.cfg.seq_len,
        "scales": list(engine.roster.cfg.scales),
        "loaded_experts": list(engine.roster.experts.keys()),
    }


@app.post("/v1/ncm/generate")
def generate_function(req: GenerateRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    try:
        cond = engine.pack_header_condition(req.header, num_candidates=req.num_candidates)
        return engine.synthesize(req.expert, cond, unit_tests=req.unit_tests, temperature=req.temperature)
    except WindowExceededError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/v1/ncm/infill")
def infill_block(req: InfillRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    try:
        cond = engine.pack_infill_condition(
            req.prefix_code, req.suffix_code, span_tokens=req.span_tokens, num_candidates=req.num_candidates
        )
        return engine.synthesize(req.expert, cond, unit_tests=req.unit_tests, temperature=req.temperature)
    except WindowExceededError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
