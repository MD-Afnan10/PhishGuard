"""
Shared evaluation metrics and RQ1-RQ4 reporting utilities for PhishGuard.

Computes:
  - Overall Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, False Positive Rate (FPR), FNR
  - Per-language breakdown (bn, banglish, code_mixed, en)
  - Per-label_fine FPR breakdown (e.g., promo vs normal vs ai_legit_hard vs exais_ham)
  - Validation threshold selection (maximizing F1 with optional FPR guard)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "Dataset" / "processed"


def load_split(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    fnr = fn / (fn + tp) if (fn + tp) > 0 else float("nan")

    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else None
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both else None

    return {
        "n": int(len(y_true)),
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "fpr": round(float(fpr), 4) if not np.isnan(fpr) else None,
        "fnr": round(float(fnr), 4) if not np.isnan(fnr) else None,
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def tune_threshold_on_val(
    y_val: np.ndarray,
    prob_val: np.ndarray,
    max_fpr: float = 0.05,
) -> tuple[float, dict[str, Any]]:
    """
    Pick threshold on validation split that maximizes F1 while keeping val FPR <= max_fpr.
    Falls back to overall best F1 if no threshold satisfies max_fpr.
    """
    y_val = np.asarray(y_val, dtype=int)
    prob_val = np.asarray(prob_val, dtype=float)
    candidates = np.linspace(0.10, 0.90, 81)

    best_guarded = (-1.0, 0.5, None)
    best_overall = (-1.0, 0.5, None)

    for th in candidates:
        m = compute_binary_metrics(y_val, prob_val, float(th))
        if m["f1"] > best_overall[0]:
            best_overall = (m["f1"], float(th), m)
        if m["fpr"] is not None and m["fpr"] <= max_fpr and m["f1"] > best_guarded[0]:
            best_guarded = (m["f1"], float(th), m)

    if best_guarded[2] is not None:
        return best_guarded[1], best_guarded[2]
    return best_overall[1], best_overall[2]


def evaluate_dataframe(
    df: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    include_exais_fpr_only: bool = False,
) -> dict[str, Any]:
    """Evaluate predictions overall, by language, and by label_fine."""
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    if include_exais_fpr_only:
        # ExAIS_SMS: report False Positive / flag rate separately on exais_ham and exais_telco_spam
        out: dict[str, Any] = {"threshold": round(float(threshold), 4), "by_label_fine": {}}
        for lf, idx in df.groupby("label_fine").groups.items():
            pos = df.index.get_indexer(idx)
            flagged = int(y_pred[pos].sum())
            total = int(len(pos))
            out["by_label_fine"][str(lf)] = {
                "n": total,
                "flagged_as_scam": flagged,
                "flag_rate": round(flagged / total, 4) if total else None,
            }
        # Primary benign FPR is on exais_ham
        ham_info = out["by_label_fine"].get("exais_ham", {})
        out["exais_ham_fpr"] = ham_info.get("flag_rate")
        return out

    y_true = df["label"].to_numpy(dtype=int)
    result: dict[str, Any] = {
        "overall": compute_binary_metrics(y_true, y_prob, threshold),
        "by_language": {},
        "fpr_by_benign_subtype": {},
    }

    if "language" in df.columns:
        for lang in sorted(df["language"].dropna().unique()):
            mask = (df["language"] == lang).to_numpy()
            if mask.sum() > 0:
                result["by_language"][str(lang)] = compute_binary_metrics(
                    y_true[mask], y_prob[mask], threshold
                )

    if "label_fine" in df.columns:
        benign_mask = y_true == 0
        for lf in sorted(df.loc[benign_mask, "label_fine"].dropna().unique()):
            mask = benign_mask & (df["label_fine"] == lf).to_numpy()
            n_sub = int(mask.sum())
            fp_sub = int(y_pred[mask].sum())
            result["fpr_by_benign_subtype"][str(lf)] = {
                "n": n_sub,
                "fp": fp_sub,
                "fpr": round(fp_sub / n_sub, 4) if n_sub else None,
            }

    return result


def save_results_summary(results: dict[str, Any], out_dir: Path, model_name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "rq1_to_rq4_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Flat CSV summary table for easy comparison across models
    rows = []
    for exp_key, exp_val in results.get("experiments", {}).items():
        for test_key, metrics_obj in exp_val.get("tests", {}).items():
            if "overall" in metrics_obj:
                m = metrics_obj["overall"]
                rows.append({
                    "model": model_name,
                    "experiment": exp_key,
                    "test_set": test_key,
                    "n": m["n"],
                    "threshold": m["threshold"],
                    "accuracy": m["accuracy"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "fpr": m["fpr"],
                    "roc_auc": m["roc_auc"],
                })
            elif "exais_ham_fpr" in metrics_obj:
                rows.append({
                    "model": model_name,
                    "experiment": exp_key,
                    "test_set": test_key,
                    "n": metrics_obj["by_label_fine"]["exais_ham"]["n"],
                    "threshold": metrics_obj["threshold"],
                    "accuracy": None,
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "fpr": metrics_obj["exais_ham_fpr"],
                    "roc_auc": None,
                })
    pd.DataFrame(rows).to_csv(out_dir / "rq1_to_rq4_summary.csv", index=False)
