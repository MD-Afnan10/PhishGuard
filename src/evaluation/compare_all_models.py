"""
Compile unified 4-model comparison tables across RQ1-RQ4, languages, and benign FPR subtypes.

Reads results from:
  - models/01_rule_based/results/rq1_to_rq4_metrics.json
  - models/02_tfidf_logreg/results/rq1_to_rq4_metrics.json
  - models/03_xlm_roberta/results/rq1_to_rq4_metrics.json
  - models/04_muril/results/rq1_to_rq4_metrics.json

Outputs to results/:
  - all_models_rq1_to_rq4_comparison.csv
  - per_language_rq_comparison.csv
  - benign_subtype_fpr_comparison.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_KEYS = ["01_rule_based", "02_tfidf_logreg", "03_xlm_roberta", "04_muril"]


def main():
    all_json = {}
    summary_frames = []
    for mk in MODEL_KEYS:
        res_dir = MODELS_DIR / mk / "results"
        with open(res_dir / "rq1_to_rq4_metrics.json", "r", encoding="utf-8") as f:
            all_json[mk] = json.load(f)
        summary_frames.append(pd.read_csv(res_dir / "rq1_to_rq4_summary.csv"))

    master = pd.concat(summary_frames, ignore_index=True)
    master.to_csv(OUT_DIR / "all_models_rq1_to_rq4_comparison.csv", index=False)

    # Per-language breakdown on the key multilingual test sets
    lang_rows = []
    key_pairs = [
        ("RQ1_human_to_ai", "ai_gen_all_1200"),
        ("RQ2_ai_to_human", "human_test"),
        ("RQ4_mixed_to_paraphrased", "ai_paraphrased_test"),
        ("RQ4_mixed_to_paraphrased", "rq4_original_human_paired"),
        ("RQ4_mixed_to_paraphrased", "human_test"),
    ]
    for mk in MODEL_KEYS:
        exps = all_json[mk]["experiments"]
        for rq, tset in key_pairs:
            t_obj = exps.get(rq, {}).get("tests", {}).get(tset, {})
            for lang, m in t_obj.get("by_language", {}).items():
                lang_rows.append({
                    "model": mk,
                    "experiment": rq,
                    "test_set": tset,
                    "language": lang,
                    "n": m["n"],
                    "f1": m["f1"],
                    "recall": m["recall"],
                    "precision": m["precision"],
                    "fpr": m["fpr"],
                    "roc_auc": m["roc_auc"],
                })
    lang_df = pd.DataFrame(lang_rows)
    lang_df.to_csv(OUT_DIR / "per_language_rq_comparison.csv", index=False)

    # Benign subtype FPR breakdown
    fpr_rows = []
    for mk in MODEL_KEYS:
        exps = all_json[mk]["experiments"]
        for rq, exp_val in exps.items():
            for tset, t_obj in exp_val.get("tests", {}).items():
                for subtype, info in t_obj.get("fpr_by_benign_subtype", {}).items():
                    fpr_rows.append({
                        "model": mk,
                        "experiment": rq,
                        "test_set": tset,
                        "benign_subtype": subtype,
                        "n": info["n"],
                        "fp": info["fp"],
                        "fpr": info["fpr"],
                    })
                if "by_label_fine" in t_obj:
                    for subtype, info in t_obj["by_label_fine"].items():
                        fpr_rows.append({
                            "model": mk,
                            "experiment": rq,
                            "test_set": tset,
                            "benign_subtype": subtype,
                            "n": info["n"],
                            "fp": info["flagged_as_scam"],
                            "fpr": info["flag_rate"],
                        })
    fpr_df = pd.DataFrame(fpr_rows)
    fpr_df.to_csv(OUT_DIR / "benign_subtype_fpr_comparison.csv", index=False)

    print("=== MASTER 4-MODEL COMPARISON (PIVOT: F1 | RECALL | FPR) ===")
    key_evals = [
        ("RQ1_human_to_ai", "ai_gen_all_1200"),
        ("RQ1_human_to_ai", "ai_gen_test_unseen_scenarios"),
        ("RQ2_ai_to_human", "human_test"),
        ("RQ3_mixed_to_unseen", "mendeley_unseen_all"),
        ("RQ3_mixed_to_unseen", "exais_unseen_fpr"),
        ("RQ3_mixed_to_unseen", "ai_gen_test_unseen_scenarios"),
        ("RQ4_mixed_to_paraphrased", "rq4_original_human_paired"),
        ("RQ4_mixed_to_paraphrased", "ai_paraphrased_test"),
        ("RQ4_mixed_to_paraphrased", "human_test"),
    ]
    for rq, tset in key_evals:
        sub = master[(master["experiment"] == rq) & (master["test_set"] == tset)]
        print(f"\n[{rq} :: {tset}]")
        print(sub[["model", "f1", "recall", "precision", "fpr", "roc_auc"]].to_string(index=False))

    print("\n=== RQ4 AI-PARAPHRASED PER-LANGUAGE COMPARISON (F1 / FPR) ===")
    sub_l = lang_df[(lang_df["experiment"] == "RQ4_mixed_to_paraphrased") & (lang_df["test_set"] == "ai_paraphrased_test")]
    piv_f1 = sub_l.pivot(index="model", columns="language", values="f1")
    piv_fpr = sub_l.pivot(index="model", columns="language", values="fpr")
    print("F1:\n", piv_f1.to_string())
    print("\nFPR:\n", piv_fpr.to_string())

    print("\n=== RQ4 HUMAN_TEST PER-LANGUAGE COMPARISON (F1 / FPR) ===")
    sub_h = lang_df[(lang_df["experiment"] == "RQ4_mixed_to_paraphrased") & (lang_df["test_set"] == "human_test")]
    print("F1:\n", sub_h.pivot(index="model", columns="language", values="f1").to_string())
    print("\nFPR:\n", sub_h.pivot(index="model", columns="language", values="fpr").to_string())

    print("\nSaved comparison CSVs to:", OUT_DIR)


if __name__ == "__main__":
    main()
