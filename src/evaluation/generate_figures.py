"""
Generate publication-quality 300-DPI figures for the PhishGuard CSE 4531 report.

Outputs saved to results/figures/:
  1. fig1_rq1_to_rq4_f1_comparison.png
  2. fig2_fpr_tradeoff_comparison.png
  3. fig3_per_language_f1_rq4.png
  4. fig4_roc_curves_rq3_rq4.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, roc_curve

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(ROOT), str(ROOT / "models" / "01_rule_based")):
    if p not in sys.path:
        sys.path.insert(0, p)

from explainer import score_texts
from src.common.metrics import load_split

sns.set_theme(style="whitegrid", font_scale=1.05)

MODEL_ORDER = ["01_rule_based", "02_tfidf_logreg", "03_xlm_roberta", "04_muril"]
MODEL_LABELS = {
    "01_rule_based": "Rule-Based",
    "02_tfidf_logreg": "TF-IDF + LogReg",
    "03_xlm_roberta": "XLM-RoBERTa",
    "04_muril": "MuRIL",
}
PALETTE = {
    "Rule-Based": "#94a3b8",
    "TF-IDF + LogReg": "#3b82f6",
    "XLM-RoBERTa": "#059669",
    "MuRIL": "#8b5cf6",
}


def fig1_f1_comparison(master: pd.DataFrame) -> None:
    targets = [
        ("RQ1_human_to_ai", "ai_gen_all_1200", "RQ1\nHuman → AI"),
        ("RQ2_ai_to_human", "human_test", "RQ2\nAI → Human"),
        ("RQ3_mixed_to_unseen", "mendeley_unseen_all", "RQ3\nUnseen Mendeley"),
        ("RQ4_mixed_to_paraphrased", "ai_paraphrased_test", "RQ4\nAI-Paraphrased"),
        ("RQ4_mixed_to_paraphrased", "human_test", "Mixed\nHuman Test"),
    ]
    rows = []
    for rq, tset, label in targets:
        sub = master[(master["experiment"] == rq) & (master["test_set"] == tset)]
        for mk in MODEL_ORDER:
            r = sub[sub["model"] == mk]
            if len(r):
                rows.append({"Benchmark": label, "Model": MODEL_LABELS[mk], "F1": float(r["f1"].iloc[0])})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.barplot(data=df, x="Benchmark", y="F1", hue="Model", palette=PALETTE, ax=ax, edgecolor="#1e293b", linewidth=0.5)
    ax.set_ylim(0, 1.09)
    ax.set_ylabel("F1 Score (Phishing / Scam Class)")
    ax.set_xlabel("")
    ax.set_title("PhishGuard Cross-Origin & Generalization F1 Across RQ1–RQ4", fontweight="bold", pad=12)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_rq1_to_rq4_f1_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_fpr_comparison(master: pd.DataFrame) -> None:
    targets = [
        ("RQ1_human_to_ai", "ai_gen_all_1200", "RQ1\nAI Benign\n(Hard Neg.)"),
        ("RQ2_ai_to_human", "human_test", "RQ2\nHuman Test"),
        ("RQ3_mixed_to_unseen", "mendeley_unseen_all", "RQ3\nUnseen Mendeley"),
        ("RQ3_mixed_to_unseen", "exais_unseen_fpr", "RQ3\nUnseen ExAIS Ham"),
        ("RQ4_mixed_to_paraphrased", "rq4_original_human_paired", "RQ4\nOrig. Human"),
        ("RQ4_mixed_to_paraphrased", "ai_paraphrased_test", "RQ4\nAI-Paraphrased"),
    ]
    rows = []
    for rq, tset, label in targets:
        sub = master[(master["experiment"] == rq) & (master["test_set"] == tset)]
        for mk in MODEL_ORDER:
            r = sub[sub["model"] == mk]
            if len(r) and pd.notna(r["fpr"].iloc[0]):
                rows.append({"Slice": label, "Model": MODEL_LABELS[mk], "FPR (%)": float(r["fpr"].iloc[0]) * 100.0})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(11, 5.2))
    sns.barplot(data=df, x="Slice", y="FPR (%)", hue="Model", palette=PALETTE, ax=ax, edgecolor="#1e293b", linewidth=0.5)
    ax.axhline(5.0, color="#ef4444", linestyle="--", linewidth=1.1, label="5% Target FPR Guard")
    ax.set_ylim(0, 48)
    ax.set_ylabel("False Positive Rate (%) — Lower is Better")
    ax.set_xlabel("")
    ax.set_title("False Positive Rate (FPR) Across Benign & Unseen Slices", fontweight="bold", pad=12)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=7.5, padding=2)
    ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=5, frameon=False)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_fpr_tradeoff_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_per_language(lang_df: pd.DataFrame) -> None:
    lang_map = {"bn": "Bangla", "banglish": "Banglish", "code_mixed": "Code-Mixed", "en": "English"}
    lang_order = ["Bangla", "Banglish", "Code-Mixed", "English"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    panels = [
        ("human_test", "In-Domain Human Test (n = 3,017)"),
        ("ai_paraphrased_test", "RQ4 AI-Paraphrased Test (n = 400)"),
    ]
    for ax, (tset, title) in zip(axes, panels):
        sub = lang_df[(lang_df["experiment"] == "RQ4_mixed_to_paraphrased") & (lang_df["test_set"] == tset)].copy()
        sub["Language"] = sub["language"].map(lang_map)
        sub["Model"] = sub["model"].map(MODEL_LABELS)
        sns.barplot(
            data=sub, x="Language", y="f1", hue="Model",
            order=lang_order, hue_order=[MODEL_LABELS[m] for m in MODEL_ORDER],
            palette=PALETTE, ax=ax, edgecolor="#1e293b", linewidth=0.5,
        )
        ax.set_ylim(0, 1.09)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("F1 Score" if ax is axes[0] else "")
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)
        ax.get_legend().remove()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=4, frameon=False)
    fig.suptitle("Multilingual Performance Breakdown by Language & Script (RQ4 Mixed Models)", fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_per_language_f1_rq4.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_roc_curves() -> None:
    mend = load_split("mendeley_unseen_all")
    para = load_split("ai_paraphrased_test")

    tfidf_rq3 = joblib.load(ROOT / "models" / "02_tfidf_logreg" / "artifacts" / "rq3_mixed_unseen.joblib")["pipeline"]
    tfidf_rq4 = joblib.load(ROOT / "models" / "02_tfidf_logreg" / "artifacts" / "rq4_mixed_all.joblib")["pipeline"]

    xlmr_rq3 = pd.read_parquet(ROOT / "models" / "03_xlm_roberta" / "predictions" / "rq3_mendeley_unseen_all.parquet")["prob_scam"].to_numpy()
    xlmr_rq4 = pd.read_parquet(ROOT / "models" / "03_xlm_roberta" / "predictions" / "rq4_ai_paraphrased_test.parquet")["prob_scam"].to_numpy()
    muril_rq3 = pd.read_parquet(ROOT / "models" / "04_muril" / "predictions" / "rq3_mendeley_unseen_all.parquet")["prob_scam"].to_numpy()
    muril_rq4 = pd.read_parquet(ROOT / "models" / "04_muril" / "predictions" / "rq4_ai_paraphrased_test.parquet")["prob_scam"].to_numpy()

    rule_rq3 = np.asarray(score_texts(mend["text"].tolist()), dtype=float)
    rule_rq4 = np.asarray(score_texts(para["text"].tolist()), dtype=float)

    tf_rq3 = tfidf_rq3.predict_proba(mend["text_model"].tolist())[:, 1]
    tf_rq4 = tfidf_rq4.predict_proba(para["text_model"].tolist())[:, 1]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    panels = [
        (axes[0], "RQ3: Unseen Mendeley Dataset (n = 5,310)", mend["label"].to_numpy(), [
            ("Rule-Based", rule_rq3),
            ("TF-IDF + LogReg", tf_rq3),
            ("XLM-RoBERTa", xlmr_rq3),
            ("MuRIL", muril_rq3),
        ]),
        (axes[1], "RQ4: AI-Paraphrased Multilingual Test (n = 400)", para["label"].to_numpy(), [
            ("Rule-Based", rule_rq4),
            ("TF-IDF + LogReg", tf_rq4),
            ("XLM-RoBERTa", xlmr_rq4),
            ("MuRIL", muril_rq4),
        ]),
    ]

    for ax, title, y_true, curves in panels:
        for label, probs in curves:
            fpr, tpr, _ = roc_curve(y_true, probs)
            roc_auc = auc(fpr, tpr)
            lw = 2.4 if label == "XLM-RoBERTa" else 1.7
            ax.plot(fpr, tpr, label=f"{label} (AUC = {roc_auc:.3f})", color=PALETTE[label], linewidth=lw)
        ax.plot([0, 1], [0, 1], linestyle=":", color="#64748b", linewidth=1.0)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.legend(loc="lower right", frameon=True, fontsize=9)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.02)

    fig.suptitle("ROC Curve Comparison on Unseen Dataset (RQ3) and AI-Paraphrased Scams (RQ4)", fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_roc_curves_rq3_rq4.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    master = pd.read_csv(RESULTS_DIR / "all_models_rq1_to_rq4_comparison.csv")
    lang_df = pd.read_csv(RESULTS_DIR / "per_language_rq_comparison.csv")
    fig1_f1_comparison(master)
    fig2_fpr_comparison(master)
    fig3_per_language(lang_df)
    fig4_roc_curves()
    print("Generated all 4 figures in:", FIG_DIR)
    for f in sorted(FIG_DIR.glob("*.png")):
        print(f"  {f.name} ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
