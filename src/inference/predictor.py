"""
Unified PhishGuard Inference & Explainability Engine.

Supports all 4 evaluated models seamlessly (100% local, offline, no external lookups):
  - `03_xlm_roberta` (Default flagship — best overall on RQ3 & RQ4)
  - `04_muril`       (South Asian / Bangla / Banglish specialist transformer)
  - `02_tfidf_logreg` (Fast classical Word+Char TF-IDF + Logistic Regression baseline)
  - `01_rule_based`  (Multilingual heuristic cue scorer)

Every prediction pairs the model's calibrated probability with plain-language
multilingual suspicious-cue explanations and defanged display text.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "models" / "01_rule_based")):
    if p not in sys.path:
        sys.path.insert(0, p)

from explainer import analyze_message
from src.common.text_normalize import URL_DEFANGED_RE, model_text, safe_text

MODEL_META = {
    "03_xlm_roberta": {
        "name": "XLM-RoBERTa (PhishGuard Flagship)",
        "kind": "transformer",
        "path": ROOT / "models" / "03_xlm_roberta" / "artifacts" / "rq4_mixed_all_best",
        "default_threshold": 0.74,
    },
    "04_muril": {
        "name": "MuRIL (Bangla / South Asian Transformer)",
        "kind": "transformer",
        "path": ROOT / "models" / "04_muril" / "artifacts" / "rq4_mixed_all_best",
        "default_threshold": 0.69,
    },
    "02_tfidf_logreg": {
        "name": "Word+Char TF-IDF + Logistic Regression",
        "kind": "sklearn",
        "path": ROOT / "models" / "02_tfidf_logreg" / "artifacts" / "rq4_mixed_all.joblib",
        "default_threshold": 0.77,
    },
    "01_rule_based": {
        "name": "Rule-Based Heuristic Baseline",
        "kind": "rule",
        "path": None,
        "default_threshold": 0.19,
    },
}


def detect_script_label(text: str) -> str:
    cleaned = URL_DEFANGED_RE.sub(" ", re.sub(r"<[A-Z_]+>", " ", text))
    bn = len(re.findall(r"[\u0980-\u09FF]", cleaned))
    la = len(re.findall(r"[A-Za-z]", cleaned))
    tot = bn + la
    if tot == 0:
        return "Other / Symbols"
    if bn / tot >= 0.8:
        return "Bangla Script"
    if la / tot >= 0.8:
        return "Latin Script (English / Banglish)"
    return "Code-Mixed (Bangla + Latin)"


class PhishGuardEngine:
    def __init__(self, preload_default: bool = False):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._cache: dict[str, Any] = {}
        if preload_default:
            self._load("03_xlm_roberta")

    def _load(self, model_key: str) -> Any:
        if model_key not in MODEL_META:
            raise ValueError(f"Unknown model_key: {model_key}. Choose from {list(MODEL_META)}")
        if model_key in self._cache:
            return self._cache[model_key]

        meta = MODEL_META[model_key]
        kind = meta["kind"]

        if kind == "rule":
            bundle = {"threshold": meta["default_threshold"]}
        elif kind == "sklearn":
            loaded = joblib.load(meta["path"])
            bundle = {
                "pipeline": loaded["pipeline"],
                "threshold": float(loaded.get("threshold", meta["default_threshold"])),
            }
        elif kind == "transformer":
            ckpt = Path(meta["path"])
            tok = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True, use_fast=True)
            mdl = AutoModelForSequenceClassification.from_pretrained(str(ckpt), local_files_only=True)
            mdl.eval().to(self.device)
            th = meta["default_threshold"]
            meta_file = ckpt / "phishguard_meta.json"
            if meta_file.exists():
                with open(meta_file, "r", encoding="utf-8") as f:
                    th = float(json.load(f).get("threshold", th))
            bundle = {"model": mdl, "tokenizer": tok, "threshold": th}
        else:
            raise ValueError(f"Unsupported kind: {kind}")

        self._cache[model_key] = bundle
        return bundle

    @torch.no_grad()
    def _score_model(self, model_key: str, text_m: str, rule_score: float) -> tuple[float, float]:
        bundle = self._load(model_key)
        kind = MODEL_META[model_key]["kind"]
        th = float(bundle["threshold"])

        if kind == "rule":
            return float(rule_score), th
        if kind == "sklearn":
            p = float(bundle["pipeline"].predict_proba([text_m])[0, 1])
            return p, th
        if kind == "transformer":
            tok = bundle["tokenizer"]
            mdl = bundle["model"]
            enc = tok(text_m, truncation=True, max_length=128, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                logits = mdl(**enc).logits
            p = float(torch.softmax(logits.float(), dim=-1)[0, 1].item())
            return p, th
        raise ValueError(kind)

    def predict(self, message: str, model_key: str = "03_xlm_roberta") -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_msg = (message or "").strip()
        if not raw_msg:
            raise ValueError("Message cannot be empty.")

        st = safe_text(raw_msg)
        mt = model_text(st)
        expl = analyze_message(raw_msg)
        prob_scam, threshold = self._score_model(model_key, mt, expl["rule_score"])

        is_scam = prob_scam >= threshold
        confidence = prob_scam if is_scam else (1.0 - prob_scam)

        if prob_scam >= max(threshold, 0.85):
            risk_level = "High Risk"
        elif is_scam:
            risk_level = "Suspicious"
        elif prob_scam >= threshold * 0.65:
            risk_level = "Borderline — Verify Carefully"
        else:
            risk_level = "Low Risk"

        # Contextualize plain-language explanation combining semantic model + rule cues
        cues = expl["cues"]
        benign_signals = expl["benign_signals"]
        if is_scam and cues:
            top = "; ".join(c["title"] for c in sorted(cues, key=lambda x: x["weight"], reverse=True)[:3])
            narrative = f"Classified as Phishing / Scam ({prob_scam*100:.1f}% risk). Detected suspicious cue(s): {top}."
        elif is_scam and not cues:
            narrative = (
                f"Classified as Phishing / Scam ({prob_scam*100:.1f}% risk) based on semantic phrasing and intent "
                "patterns (typical of fluent or AI-paraphrased scams without obvious legacy keywords)."
            )
        elif not is_scam and cues:
            narrative = (
                f"Classified as Legitimate ({(1-prob_scam)*100:.1f}% confidence), though {len(cues)} surface cue(s) "
                "were noted (common in promotional or transactional SMS). Always double-check before clicking links."
            )
        else:
            narrative = expl["explanation_summary"]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "model_key": model_key,
            "model_name": MODEL_META[model_key]["name"],
            "device": str(self.device),
            "latency_ms": latency_ms,
            "label": "Phishing / Scam" if is_scam else "Legitimate",
            "is_scam": is_scam,
            "risk_level": risk_level,
            "scam_probability": round(prob_scam, 4),
            "confidence": round(confidence, 4),
            "threshold": round(threshold, 4),
            "detected_script": detect_script_label(st),
            "safe_text": st,
            "model_input_text": mt,
            "rule_score": expl["rule_score"],
            "explanation_summary": narrative,
            "cues": cues,
            "benign_signals": benign_signals,
        }

    def compare_all(self, message: str) -> dict[str, Any]:
        primary = self.predict(message, "03_xlm_roberta")
        comparisons = []
        for mk in ["03_xlm_roberta", "04_muril", "02_tfidf_logreg", "01_rule_based"]:
            r = primary if mk == "03_xlm_roberta" else self.predict(message, mk)
            comparisons.append({
                "model_key": mk,
                "model_name": r["model_name"],
                "label": r["label"],
                "is_scam": r["is_scam"],
                "scam_probability": r["scam_probability"],
                "threshold": r["threshold"],
                "risk_level": r["risk_level"],
                "latency_ms": r["latency_ms"],
            })
        return {
            "primary": primary,
            "comparisons": comparisons,
        }
