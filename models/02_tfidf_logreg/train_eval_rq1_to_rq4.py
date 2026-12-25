"""
Model 02: Word + Char (3-5) N-gram TF-IDF + Logistic Regression (RQ1-RQ4).

Trains 4 separate models strictly following the leak-free RQ1-RQ4 splits:
  - RQ1: human_train -> tested on ai_gen_test & ai_gen_all_1200
  - RQ2: ai_gen_train -> tested on human_test
  - RQ3: mixed_rq3_train (Bengali + AI_gen) -> tested on 100% unseen Mendeley, ExAIS FPR, unseen AI scenarios
  - RQ4: mixed_all_train (Human + AI_gen) -> tested on ai_paraphrased_test vs paired rq4_original_human_paired

Saves:
  - artifacts/*.joblib (model pipeline + tuned threshold + metadata)
  - results/rq1_to_rq4_metrics.json & rq1_to_rq4_summary.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.metrics import (
    evaluate_dataframe,
    load_split,
    save_results_summary,
    tune_threshold_on_val,
)

ARTIFACTS_DIR = HERE / "artifacts"
RESULTS_DIR = HERE / "results"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def build_pipeline(c_val: float = 2.0) -> Pipeline:
    word_vec = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u)<[A-Z_]+>|[\u0980-\u09FF]+|[A-Za-z0-9_]{2,}",
        ngram_range=(1, 2),
        min_df=2,
        max_features=40000,
        sublinear_tf=True,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=60000,
        sublinear_tf=True,
    )
    features = FeatureUnion([("word", word_vec), ("char", char_vec)])
    clf = LogisticRegression(
        C=c_val,
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=42,
    )
    return Pipeline([("tfidf", features), ("clf", clf)])


def fit_and_select(train_df: pd.DataFrame, val_df: pd.DataFrame, artifact_name: str) -> tuple[Pipeline, float, dict[str, Any]]:
    X_train = train_df["text_model"].tolist()
    y_train = train_df["label"].to_numpy(dtype=int)
    X_val = val_df["text_model"].tolist()
    y_val = val_df["label"].to_numpy(dtype=int)

    best_score = -1.0
    best_bundle = None

    for c_val in (0.5, 1.0, 2.0, 4.0):
        pipe = build_pipeline(c_val=c_val)
        pipe.fit(X_train, y_train)
        val_probs = pipe.predict_proba(X_val)[:, 1]
        th, val_m = tune_threshold_on_val(y_val, val_probs, max_fpr=0.05)
        if val_m["f1"] > best_score:
            best_score = val_m["f1"]
            best_bundle = (pipe, th, {**val_m, "best_C": c_val})

    pipe, th, val_meta = best_bundle
    joblib.dump(
        {"pipeline": pipe, "threshold": th, "val_metrics": val_meta},
        ARTIFACTS_DIR / f"{artifact_name}.joblib",
    )
    return pipe, th, val_meta


def predict_probs(pipe: Pipeline, df: pd.DataFrame) -> np.ndarray:
    return pipe.predict_proba(df["text_model"].tolist())[:, 1]


def main():
    splits = {
        name: load_split(name)
        for name in [
            "human_train", "human_val", "human_test",
            "ai_gen_train", "ai_gen_val", "ai_gen_test",
            "mixed_rq3_train", "mixed_rq3_val", "mendeley_unseen_all", "exais_unseen_fpr",
            "mixed_all_train", "mixed_all_val", "ai_paraphrased_test", "rq4_original_human_paired",
        ]
    }
    ai_all_df = pd.concat([splits["ai_gen_train"], splits["ai_gen_val"], splits["ai_gen_test"]], ignore_index=True)

    experiments = {}

    # RQ1: Human -> AI
    print("Training RQ1 (human_train)...")
    pipe_rq1, th_rq1, val_rq1 = fit_and_select(splits["human_train"], splits["human_val"], "rq1_human_only")
    experiments["RQ1_human_to_ai"] = {
        "val_tuned_threshold": round(th_rq1, 4),
        "val_metrics": val_rq1,
        "tests": {
            "ai_gen_test_unseen_scenarios": evaluate_dataframe(splits["ai_gen_test"], predict_probs(pipe_rq1, splits["ai_gen_test"]), th_rq1),
            "ai_gen_all_1200": evaluate_dataframe(ai_all_df, predict_probs(pipe_rq1, ai_all_df), th_rq1),
            "human_test_in_domain": evaluate_dataframe(splits["human_test"], predict_probs(pipe_rq1, splits["human_test"]), th_rq1),
        },
    }

    # RQ2: AI -> Human
    print("Training RQ2 (ai_gen_train)...")
    pipe_rq2, th_rq2, val_rq2 = fit_and_select(splits["ai_gen_train"], splits["ai_gen_val"], "rq2_ai_only")
    experiments["RQ2_ai_to_human"] = {
        "val_tuned_threshold": round(th_rq2, 4),
        "val_metrics": val_rq2,
        "tests": {
            "human_test": evaluate_dataframe(splits["human_test"], predict_probs(pipe_rq2, splits["human_test"]), th_rq2),
            "ai_gen_test_unseen_scenarios": evaluate_dataframe(splits["ai_gen_test"], predict_probs(pipe_rq2, splits["ai_gen_test"]), th_rq2),
        },
    }

    # RQ3: Mixed (Bengali + AI_gen) -> Unseen Mendeley, ExAIS FPR, Unseen AI scenarios
    print("Training RQ3 (mixed_rq3_train)...")
    pipe_rq3, th_rq3, val_rq3 = fit_and_select(splits["mixed_rq3_train"], splits["mixed_rq3_val"], "rq3_mixed_unseen")
    experiments["RQ3_mixed_to_unseen"] = {
        "val_tuned_threshold": round(th_rq3, 4),
        "val_metrics": val_rq3,
        "tests": {
            "mendeley_unseen_all": evaluate_dataframe(splits["mendeley_unseen_all"], predict_probs(pipe_rq3, splits["mendeley_unseen_all"]), th_rq3),
            "exais_unseen_fpr": evaluate_dataframe(splits["exais_unseen_fpr"], predict_probs(pipe_rq3, splits["exais_unseen_fpr"]), th_rq3, include_exais_fpr_only=True),
            "ai_gen_test_unseen_scenarios": evaluate_dataframe(splits["ai_gen_test"], predict_probs(pipe_rq3, splits["ai_gen_test"]), th_rq3),
        },
    }

    # RQ4: Mixed All (Human + AI_gen) -> AI-Paraphrased vs Paired Original Human
    print("Training RQ4 (mixed_all_train)...")
    pipe_rq4, th_rq4, val_rq4 = fit_and_select(splits["mixed_all_train"], splits["mixed_all_val"], "rq4_mixed_all")
    experiments["RQ4_mixed_to_paraphrased"] = {
        "val_tuned_threshold": round(th_rq4, 4),
        "val_metrics": val_rq4,
        "tests": {
            "ai_paraphrased_test": evaluate_dataframe(splits["ai_paraphrased_test"], predict_probs(pipe_rq4, splits["ai_paraphrased_test"]), th_rq4),
            "rq4_original_human_paired": evaluate_dataframe(splits["rq4_original_human_paired"], predict_probs(pipe_rq4, splits["rq4_original_human_paired"]), th_rq4),
            "human_test": evaluate_dataframe(splits["human_test"], predict_probs(pipe_rq4, splits["human_test"]), th_rq4),
            "ai_gen_test_unseen_scenarios": evaluate_dataframe(splits["ai_gen_test"], predict_probs(pipe_rq4, splits["ai_gen_test"]), th_rq4),
        },
    }

    results = {
        "model": "02_tfidf_logreg",
        "description": "Word (1-2) + Char (3-5) TF-IDF with class-weighted Logistic Regression (C & threshold tuned on val).",
        "experiments": experiments,
    }
    save_results_summary(results, RESULTS_DIR, "02_tfidf_logreg")

    summary_df = pd.read_csv(RESULTS_DIR / "rq1_to_rq4_summary.csv")
    print("\n=== MODEL 02: WORD+CHAR TF-IDF + LOGISTIC REGRESSION (RQ1-RQ4) ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
