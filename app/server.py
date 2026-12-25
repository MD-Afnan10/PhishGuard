"""
PhishGuard Interactive Prototype Server (FastAPI + Uvicorn).

100% local, offline, privacy-preserving prototype:
  - No credentials collected
  - No links opened or contacted
  - Defangs URLs and redacts PII before display

Run locally:
  python app/server.py
  (Opens on http://127.0.0.1:8000)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.predictor import MODEL_META, PhishGuardEngine

app = FastAPI(
    title="PhishGuard Prototype",
    description="Explainable Multilingual Phishing & Scam SMS Detection (CSE 4531, Group G-03)",
    version="1.0.0",
)

engine = PhishGuardEngine(preload_default=True)

FIGURES_DIR = ROOT / "results" / "figures"
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


class AnalyzeRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    model_key: str = Field(default="03_xlm_roberta")


class CompareRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


@app.get("/")
def index():
    return FileResponse(APP_DIR / "static" / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": str(engine.device),
        "models": [
            {"key": k, "name": v["name"], "kind": v["kind"], "default_threshold": v["default_threshold"]}
            for k, v in MODEL_META.items()
        ],
    }


@app.get("/api/benchmarks")
def benchmarks():
    csv_path = ROOT / "results" / "all_models_rq1_to_rq4_comparison.csv"
    if not csv_path.exists():
        return {"rows": []}
    df = pd.read_csv(csv_path)
    df = df.astype(object).where(pd.notna(df), None)
    return {"rows": df.to_dict(orient="records")}


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    try:
        return engine.predict(req.message, model_key=req.model_key)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/compare")
def compare(req: CompareRequest):
    try:
        return engine.compare_all(req.message)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
