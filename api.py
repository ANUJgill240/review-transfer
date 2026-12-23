"""Loopback inference with bounded, in-memory monitoring."""
import json
import time
from collections import Counter, deque
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent
sample = json.loads((ROOT / "sample.json").read_text())
app = FastAPI(title="review-transfer", version="1.0")
bundle = joblib.load(ROOT / "model.joblib")
lock = Lock()
counts = Counter()
latencies = deque(maxlen=500)
flags = deque(maxlen=100)


def outside(row, bounds):
    return bool(np.any((row < bounds[0]) | (row > bounds[1])))


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True,
                              json_schema_extra={"examples": [sample]})
    text: str = Field(min_length=1, max_length=3000)


def infer(item):
    if not item.text.strip():
        raise HTTPException(422, "Enter a review")
    known = bundle[0].transform([item.text]).nnz
    score = float(bundle.predict_proba([item.text])[0, 1])
    return {"positive_score": score, "known_terms": known}, known == 0


@app.middleware("http")
async def monitor(request, call_next):
    if request.url.path != "/predict":
        return await call_next(request)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        with lock:
            counts[str(status)] += 1
            latencies.append((time.perf_counter()-start)*1000)


@app.get("/health")
def health():
    return {"status": "ready", "project": app.title}


@app.get("/metrics")
def metrics():
    with lock:
        rate = sum(flags)/max(len(flags), 1)
        return {"requests": sum(counts.values()), "status_codes": dict(counts),
                "p95_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else 0,
                "window": len(flags), "warning_rate": rate,
                "alert": len(flags) >= 20 and rate >= .2}


@app.post("/predict")
def predict(item: Input):
    result, flag = infer(item)
    with lock:
        flags.append(bool(flag))
    return {**result, "warning": bool(flag)}
