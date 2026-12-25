# PhishGuard: Explainable Multilingual Phishing & Scam Message Detection

Research prototype and experimental pipeline for **CSE 4531 Computer Security (Section H, Group G-03)**, Department of CSE, United International University.

## Project Structure

```text
PhishGuard/
├── app/
│   ├── server.py                        # FastAPI local web prototype (100% offline, no links opened)
│   └── static/index.html                # Paste-and-analyze UI + 4-model comparator + Benchmarks & Charts tab
├── docs/
│   ├── PhishGuard_Project_Report.pdf    # Complete 11-page CSE 4531 final project report
│   ├── G-03.pdf                         # Project proposal (PDF)
│   └── PhishGuard_Project_Proposal.docx # Project proposal (DOCX)
├── Dataset/
│   ├── README.md                        # Dataset provenance, licenses, schema & RQ split documentation
│   ├── raw/                             # Public datasets: bengali_sms_smishing, mendeley_sms_phishing, exais_sms
│   ├── synthetic/                       # Controlled ai_generated (1,200) & ai_paraphrased (400) + manifest
│   └── processed/                       # Cleaned, PII-redacted, URL-defanged, template/source-split RQ1-RQ4 files
├── models/
│   ├── 01_rule_based/                   # Multilingual suspicious-cue explainer & heuristic baseline
│   ├── 02_tfidf_logreg/                 # Word+Char (3-5) TF-IDF + Logistic Regression (RQ1-RQ4)
│   ├── 03_xlm_roberta/                  # Fine-tuned xlm-roberta-base (PhishGuard Flagship)
│   └── 04_muril/                        # Fine-tuned google/muril-base-cased (South Asian / Bangla / Banglish)
├── results/
│   ├── all_models_rq1_to_rq4_comparison.csv
│   ├── per_language_rq_comparison.csv
│   ├── benign_subtype_fpr_comparison.csv
│   └── figures/                         # 4 publication-grade 300-DPI PNG charts
├── src/
│   ├── common/                          # Shared text normalizer, RQ1-RQ4 evaluator, FP16 transformer runner
│   ├── data/build_processed_datasets.py # End-to-end preprocessing & leak-free split pipeline
│   ├── evaluation/                      # Cross-model comparison & report chart generators
│   └── inference/predictor.py           # Unified local inference & explainability engine
├── requirements.txt
└── .gitignore
```

## Setup & Run the Prototype UI

```bash
pip install -r requirements.txt
python app/server.py
```

Then open **http://127.0.0.1:8000** in your browser.

- **Message Analyzer tab:** Paste any Bangla, Banglish, Code-Mixed, or English SMS (or click a demo chip), select any of the 4 models (default: **XLM-RoBERTa**), or click **Compare All 4 Models** for side-by-side verdicts, risk scores, defanged preview with highlighted suspicious cues, and plain-language explanations.
- **RQ1–RQ4 Benchmarks & Charts tab:** Inspect all 4 high-resolution report figures and the full 45-row RQ1–RQ4 evaluation table.

> **Note on large model weights:** Multi-GB binary weights (`*.safetensors`, `*.joblib`, `models/_pretrained_cache/`) are excluded from Git via `.gitignore`. Run the training commands below to regenerate local checkpoints after a fresh clone.

## Reproducing the Full Pipeline

```bash
# 1. Build unified, PII-scrubbed, URL-defanged, template-grouped splits
python src/data/build_processed_datasets.py

# 2. Evaluate / Train all 4 models in separate folders
python models/01_rule_based/evaluate_rq1_to_rq4.py
python models/02_tfidf_logreg/train_eval_rq1_to_rq4.py
python -u models/03_xlm_roberta/train_eval_rq1_to_rq4.py
python -u models/04_muril/train_eval_rq1_to_rq4.py

# 3. Compile unified tables and 300-DPI report charts
python src/evaluation/compare_all_models.py
python src/evaluation/generate_figures.py
```

## Ethics & Privacy Note
PhishGuard is an academic research prototype built to support user awareness. All inference runs locally without external lookups, no pasted links are fetched or opened, and no credentials are stored. A *Legitimate* verdict does not guarantee safety; always verify unexpected financial or account requests via official channels.
