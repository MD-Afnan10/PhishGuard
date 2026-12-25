"""
Evaluate Baseline 01 (Multilingual Rule-Based Heuristic Detector) across RQ1-RQ4.

Tunes the decision threshold strictly on each RQ's validation split (maximizing F1 with
val FPR <= 0.05 guard) and evaluates on all test splits, saving JSON & CSV reports to:
  models/01_rule_based/results/
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from explainer import score_texts
from src.common.metrics import (
    evaluate_dataframe,
    load_split,
    save_results_summary,
    tune_threshold_on_val,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _score_df(df: pd.DataFrame) -> np.ndarray:
    # Rule explainer uses `text` (safe text with defanged URLs intact so link/shortener rules work!)
    return np.asarray(score_texts(df["text"].tolist()), dtype=float)


def main():
    # Preload splits once and cache rule scores (deterministic, no training parameters)
    split_names = [
        "human_val", "human_test",
        "ai_gen_train", "ai_gen_val", "ai_gen_test",
        "mixed_rq3_val", "mendeley_unseen_all", "exais_unseen_fpr",
        "mixed_all_val", "ai_paraphrased_test", "rq4_original_human_paired",
    ]
    dfs = {name: load_split(name) for name in split_names}
    scores = {name: _score_df(df) for name, df in dfs.items()}

    ai_all_df = pd.concat([dfs["ai_gen_train"], dfs["ai_gen_val"], dfs["ai_gen_test"]], ignore_index=True)
    ai_all_scores = np.concatenate([scores["ai_gen_train"], scores["ai_gen_val"], scores["ai_gen_test"]])

    experiments = {}

    # RQ1: Threshold tuned on human_val -> tested on AI-generated
    th_rq1, val_rq1 = tune_threshold_on_val(dfs["human_val"]["label"].to_numpy(), scores["human_val"], max_fpr=0.05)
    experiments["RQ1_human_to_ai"] = {
        "val_tuned_threshold": round(th_rq1, 4),
        "val_metrics": val_rq1,
        "tests": {
            "ai_gen_test_unseen_scenarios": evaluate_dataframe(dfs["ai_gen_test"], scores["ai_gen_test"], th_rq1),
            "ai_gen_all_1200": evaluate_dataframe(ai_all_df, ai_all_scores, th_rq1),
        },
    }

    # RQ2: Threshold tuned on ai_gen_val -> tested on human_test
    th_rq2, val_rq2 = tune_threshold_on_val(dfs["ai_gen_val"]["label"].to_numpy(), scores["ai_gen_val"], max_fpr=0.05)
    experiments["RQ2_ai_to_human"] = {
        "val_tuned_threshold": round(th_rq2, 4),
        "val_metrics": val_rq2,
        "tests": {
            "human_test": evaluate_dataframe(dfs["human_test"], scores["human_test"], th_rq2),
        },
    }

    # RQ3: Threshold tuned on mixed_rq3_val -> tested on unseen Mendeley, ExAIS FPR, unseen AI scenarios
    th_rq3, val_rq3 = tune_threshold_on_val(dfs["mixed_rq3_val"]["label"].to_numpy(), scores["mixed_rq3_val"], max_fpr=0.05)
    experiments["RQ3_mixed_to_unseen"] = {
        "val_tuned_threshold": round(th_rq3, 4),
        "val_metrics": val_rq3,
        "tests": {
            "mendeley_unseen_all": evaluate_dataframe(dfs["mendeley_unseen_all"], scores["mendeley_unseen_all"], th_rq3),
            "exais_unseen_fpr": evaluate_dataframe(dfs["exais_unseen_fpr"], scores["exais_unseen_fpr"], th_rq3, include_exais_fpr_only=True),
            "ai_gen_test_unseen_scenarios": evaluate_dataframe(dfs["ai_gen_test"], scores["ai_gen_test"], th_rq3),
        },
    }

    # RQ4: Threshold tuned on mixed_all_val -> tested on AI-paraphrased vs paired original human
    th_rq4, val_rq4 = tune_threshold_on_val(dfs["mixed_all_val"]["label"].to_numpy(), scores["mixed_all_val"], max_fpr=0.05)
    experiments["RQ4_mixed_to_paraphrased"] = {
        "val_tuned_threshold": round(th_rq4, 4),
        "val_metrics": val_rq4,
        "tests": {
            "ai_paraphrased_test": evaluate_dataframe(dfs["ai_paraphrased_test"], scores["ai_paraphrased_test"], th_rq4),
            "rq4_original_human_paired": evaluate_dataframe(dfs["rq4_original_human_paired"], scores["rq4_original_human_paired"], th_rq4),
            "human_test": evaluate_dataframe(dfs["human_test"], scores["human_test"], th_rq4),
        },
    }

    results = {
        "model": "01_rule_based",
        "description": "Multilingual weighted suspicious-cue heuristic baseline (Bangla, Banglish, Code-Mixed, English).",
        "experiments": experiments,
    }
    save_results_summary(results, RESULTS_DIR, "01_rule_based")

    summary_df = pd.read_csv(RESULTS_DIR / "rq1_to_rq4_summary.csv")
    print("=== MODEL 01: RULE-BASED HEURISTIC BASELINE (RQ1-RQ4) ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
