"""Local prediction API. Run with python -m uvicorn api:app --port 8000."""
import json
from functools import lru_cache

from fastapi import FastAPI, HTTPException

from src.data import ROOT, Customer
from src.scoring import load_bundle, score_one

app = FastAPI(title="Customer churn", version="1.0.0")
example = json.loads((ROOT / "examples" / "customer.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_model():
    try:
        return load_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health")
def health():
    bundle = get_model()
    return {"status": "ready", "model": bundle["name"], "threshold": bundle["threshold"]}


@app.post("/predict", openapi_extra={
    "requestBody": {"content": {"application/json": {"example": example}}}
})
def predict(customer: Customer):
    """Score one customer and return signed SHAP contributions."""
    return score_one(get_model(), customer)
