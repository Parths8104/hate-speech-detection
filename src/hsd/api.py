"""FastAPI inference service.

Run:
    uvicorn hsd.api:app --reload
Then POST to /predict, or open /docs for the interactive UI.
"""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from hsd.predict import DEFAULT_MODEL, Predictor

app = FastAPI(
    title="Hate Speech Detection API",
    description="Classifies text and returns per-class voting scores.",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    text: str = Field(..., min_length=1, max_length=5000)


class PredictResponse(BaseModel):
    label: str
    confidence: float | None = None
    scores: dict[str, float] | None = None


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    model_path = os.getenv("MODEL_PATH", DEFAULT_MODEL)
    return Predictor(model_path)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def _ready_predictor() -> Predictor:
    try:
        return get_predictor()
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail="Model unavailable. Train or mount a compatible artifact."
        ) from exc


@app.get("/ready")
def ready() -> dict:
    return {"status": "ready", "labels": _ready_predictor().labels}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    predictor = _ready_predictor()
    try:
        result = predictor.predict(req.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="No usable text after preprocessing") from exc
    return PredictResponse(
        label=result["label"],
        confidence=result.get("confidence"),
        scores=result.get("scores"),
    )
