"""FastAPI service for relevant-priors inference."""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.predictor import DEFAULT_ARTIFACT_PATH, RelevantPriorsPredictor

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("relevant_priors_api")

_predictor: RelevantPriorsPredictor | None = None
_load_error: str | None = None


class Study(BaseModel):
    study_id: str = ""
    study_description: str = ""
    study_date: str | None = None

    model_config = {"extra": "allow"}


class Case(BaseModel):
    case_id: str = ""
    patient_id: str | None = None
    patient_name: str | None = None
    current_study: Study = Field(default_factory=Study)
    prior_studies: list[Study] = Field(default_factory=list)

    model_config = {"extra": "allow"}


class PredictRequest(BaseModel):
    challenge_id: str | None = None
    schema_version: int | None = None
    generated_at: str | None = None
    cases: list[Case] = Field(default_factory=list)

    model_config = {"extra": "allow"}


class Prediction(BaseModel):
    case_id: str
    study_id: str
    predicted_is_relevant: bool


class PredictResponse(BaseModel):
    predictions: list[Prediction]


def load_predictor() -> None:
    global _predictor, _load_error
    artifact_path = Path(os.getenv("MODEL_ARTIFACT", str(DEFAULT_ARTIFACT_PATH)))
    try:
        _predictor = RelevantPriorsPredictor.load(artifact_path)
        _load_error = None
        logger.info("model_loaded artifact_path=%s metadata=%s", artifact_path, _predictor.metadata)
    except Exception as exc:  # pragma: no cover - exercised in deployment smoke tests
        _predictor = None
        _load_error = repr(exc)
        logger.exception("model_load_failed artifact_path=%s", artifact_path)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_predictor()
    yield


app = FastAPI(title="Relevant Priors API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": _predictor is not None,
        "model_loaded": _predictor is not None,
        "load_error": _load_error,
    }


def _flatten_pairs(payload: PredictRequest) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for case in payload.cases:
        current = case.current_study
        case_id = case.case_id or current.study_id
        for prior in case.prior_studies:
            pairs.append(
                {
                    "case_id": case_id,
                    "study_id": prior.study_id,
                    "current_description": current.study_description,
                    "prior_description": prior.study_description,
                    "current_date": current.study_date,
                    "prior_date": prior.study_date,
                }
            )
    return pairs


async def _predict(payload: PredictRequest, request: Request) -> PredictResponse:
    if _predictor is None:
        raise HTTPException(status_code=503, detail=f"model not loaded: {_load_error}")

    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    started = time.perf_counter()
    pairs = _flatten_pairs(payload)
    try:
        predictions, stats = _predictor.predict_pairs(pairs)
    except Exception:
        logger.exception(
            "prediction_failed request_id=%s case_count=%d prior_count=%d",
            request_id,
            len(payload.cases),
            len(pairs),
        )
        raise

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    feature_stats = stats.feature_stats
    logger.info(
        "prediction_complete request_id=%s case_count=%d prior_count=%d "
        "prediction_count=%d pair_cache_hits=%d pair_cache_misses=%d "
        "embedding_cache_hits=%d embedding_cache_misses=%d unique_descriptions_encoded=%d "
        "elapsed_ms=%.2f",
        request_id,
        len(payload.cases),
        len(pairs),
        len(predictions),
        feature_stats.pair_cache_hits,
        feature_stats.pair_cache_misses,
        feature_stats.embedding_cache_hits,
        feature_stats.embedding_cache_misses,
        feature_stats.unique_descriptions_encoded,
        elapsed_ms,
    )
    return PredictResponse(predictions=predictions)


@app.post("/predict", response_model=PredictResponse)
async def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    return await _predict(payload, request)


@app.post("/", response_model=PredictResponse)
async def predict_root(payload: PredictRequest, request: Request) -> PredictResponse:
    return await _predict(payload, request)
