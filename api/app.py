"""FastAPI service for real-data financial sentiment scoring."""

from __future__ import annotations

import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predict import SentimentRegistry, batch_score, predict_call, predict_sentence

logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","msg":"%(message)s"}',
)
logger = logging.getLogger("earnings_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        SentimentRegistry.load()
        logger.info("Sentiment model ready.")
    except FileNotFoundError as exc:
        logger.warning(str(exc))
    yield


app = FastAPI(
    title="NLP Earnings Sentiment API",
    description=(
        "Financial sentence and earnings transcript sentiment scoring trained on "
        "the real Financial PhraseBank dataset. Built by Isaac Asiedu."
    ),
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def latency_header(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Response-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
    return response


class SentenceRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=2000)
    model_config = {
        "json_schema_extra": {
            "example": {
                "text": "Operating profit increased as demand improved in the cloud segment."
            }
        }
    }


class SentenceResponse(BaseModel):
    request_id: str
    text: str
    predicted: str
    positive: float
    neutral: float
    negative: float
    confidence: float
    model_version: str
    latency_ms: Optional[float] = None


class CallRequest(BaseModel):
    transcript: str = Field(..., min_length=50)
    ticker: str = Field("UNKNOWN", max_length=10)
    model_config = {
        "json_schema_extra": {
            "example": {
                "ticker": "AAPL",
                "transcript": (
                    "Revenue increased in the quarter and gross margin improved. "
                    "Management noted some uncertainty from foreign exchange pressure. "
                    "Demand for services remained strong."
                ),
            }
        }
    }


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=500)


@app.get("/", tags=["Meta"])
def root():
    return {"service": "NLP Earnings Sentiment API", "version": app.version}


@app.get("/healthz", tags=["Ops"])
def health():
    return {"status": "ok"}


@app.get("/readyz", tags=["Ops"])
def ready():
    try:
        _, meta = SentimentRegistry.load()
        metrics = meta.get("metrics", {})
        return {
            "status": "ready",
            "sha": meta.get("sha256", "unknown")[:12],
            "test_accuracy": metrics.get("test_accuracy"),
            "test_macro_f1": metrics.get("test_macro_f1"),
        }
    except Exception as exc:
        raise HTTPException(503, detail=str(exc)) from exc


@app.get("/v1/model/info", tags=["Model"])
def model_info():
    try:
        _, meta = SentimentRegistry.load()
        return meta
    except FileNotFoundError as exc:
        raise HTTPException(404, detail=str(exc)) from exc


@app.post("/v1/sentence", response_model=SentenceResponse, tags=["Scoring"])
def score_sentence(req: SentenceRequest):
    t0 = time.perf_counter()
    try:
        result = predict_sentence(req.text)
    except Exception as exc:
        logger.error("Sentence scoring error: %s", exc)
        raise HTTPException(500, detail=str(exc)) from exc

    return SentenceResponse(
        request_id=str(uuid.uuid4()),
        text=req.text[:120] + "..." if len(req.text) > 120 else req.text,
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        **result,
    )


@app.post("/v1/call", tags=["Scoring"])
def score_call(req: CallRequest):
    t0 = time.perf_counter()
    try:
        result = predict_call(req.transcript, req.ticker)
    except Exception as exc:
        raise HTTPException(500, detail=str(exc)) from exc
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    result["request_id"] = str(uuid.uuid4())
    return result


@app.post("/v1/batch", tags=["Scoring"])
def score_batch(req: BatchRequest):
    t0 = time.perf_counter()
    try:
        results = batch_score(req.texts)
    except Exception as exc:
        raise HTTPException(500, detail=str(exc)) from exc
    return {
        "request_id": str(uuid.uuid4()),
        "count": len(results),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        "results": results,
    }


@app.post("/v1/model/reload", tags=["Ops"])
def reload():
    try:
        _, meta = SentimentRegistry.reload()
        return {"status": "reloaded", "sha": meta.get("sha256", "unknown")[:12]}
    except Exception as exc:
        raise HTTPException(500, detail=str(exc)) from exc


try:
    from mangum import Mangum

    handler = Mangum(app)
except ImportError:
    pass
