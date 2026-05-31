# backend/main.py

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

import time
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model_loader import (
    load_label_encoder,
    load_model,
    predict_single,
    list_available_models,
    MODEL_CONFIGS,
    DEVICE,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("main")


# ── Schemas ───────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    description: str = Field(..., min_length=5)
    model_name:  str = Field(default="SecureBERT")

class PredictResponse(BaseModel):
    severity:          str
    confidence:        float
    inference_time_ms: float
    all_scores:        dict
    model_used:        str

class BatchItem(BaseModel):
    id:          Optional[str] = None
    description: str

class BatchRequest(BaseModel):
    items:      list[BatchItem]
    model_name: str = "SecureBERT"

class BatchResponseItem(BaseModel):
    id:                Optional[str]
    description:       str
    severity:          str
    confidence:        float
    inference_time_ms: float

class BatchResponse(BaseModel):
    results:       list[BatchResponseItem]
    total_items:   int
    total_time_ms: float
    avg_time_ms:   float
    model_used:    str


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=== CVE Classifier API startup (CPU mode) ===")
    available = list_available_models()
    logger.info(f"Model tersedia: {available}")
    load_label_encoder()
    for name in available:
        try:
            load_model(name)
            logger.info(f"  ✓ {name} dimuat ke CPU")
        except Exception as e:
            logger.warning(f"  ✗ {name} gagal dimuat: {e}")
    logger.info("Server siap.")
    yield
    logger.info("Server berhenti.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="CVE Severity Classifier API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status":           "ok",
        "device":           "cpu",
        "models_available": list_available_models(),
    }

@app.get("/models")
def get_models():
    return {"models": list_available_models()}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        return predict_single(req.description, req.model_name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error prediksi: {str(e)}")

@app.post("/predict-batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    if not req.items:
        raise HTTPException(status_code=400, detail="Items kosong.")
    if len(req.items) > 500:
        raise HTTPException(status_code=400, detail="Maks 500 items per request.")

    t_start = time.perf_counter()
    results = []

    for item in req.items:
        try:
            res = predict_single(item.description, req.model_name)
            results.append(BatchResponseItem(
                id=item.id,
                description=item.description[:150],
                severity=res["severity"],
                confidence=res["confidence"],
                inference_time_ms=res["inference_time_ms"],
            ))
        except Exception:
            results.append(BatchResponseItem(
                id=item.id,
                description=item.description[:150],
                severity="ERROR",
                confidence=0.0,
                inference_time_ms=0.0,
            ))

    total_ms = (time.perf_counter() - t_start) * 1000
    valid    = [r.inference_time_ms for r in results if r.severity != "ERROR"]
    avg_ms   = round(sum(valid) / len(valid), 2) if valid else 0.0

    return BatchResponse(
        results=results,
        total_items=len(results),
        total_time_ms=round(total_ms, 2),
        avg_time_ms=avg_ms,
        model_used=req.model_name,
    )
