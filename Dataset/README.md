# PhishGuard Datasets

Public raw datasets and controlled synthetic datasets for **PhishGuard: Explainable Multilingual Phishing and Scam Message Detection** (CSE 4531, Group G-03).

## Folder Layout

```text
Dataset/
├── README.md
├── raw/
│   ├── bengali_sms_smishing/   # Hugging Face: shariul-islam/bengali-sms-smishing-dataset (MIT)
│   ├── mendeley_sms_phishing/  # Mendeley Data: DOI 10.17632/f45bkkt8pr.1 (CC BY 4.0)
│   └── exais_sms/              # GitHub: AbayomiAlli/SMS-Spam-Dataset (Apache 2.0)
└── synthetic/
    ├── ai_generated.csv / .parquet         # 1,200 fluent LLM-authored SMS (RQ1, RQ2, RQ3/RQ4)
    ├── ai_paraphrased.csv / .parquet       # 400 fluent LLM-paraphrased held-out human SMS (RQ4)
    ├── paraphrase_seed_manifest.json       # Leak-prevention manifest of the 400 parent human IDs/hashes
    └── synthetic_validation_report.json    # Automated safety, script, balance & dedup QA report
```

---

## 1. Raw Public Datasets (18,216 Messages)

| Dataset | Folder | Rows | Labels | Linguistic Coverage | License | Notes |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **Bengali SMS Smishing** | `raw/bengali_sms_smishing/` | 7,005 | `smish`: 2,809, `normal`: 2,488, `promo`: 1,708 | `Banglish` (1,801), `Bengali` (1,790), `English` (1,735), `CodeMix` (1,679) | MIT | `promo` = legitimate commercial SMS; 3 exact internal dupes; 0 overlap with Mendeley. |
| **Mendeley SMS Phishing** | `raw/mendeley_sms_phishing/` | 5,971 | `ham`: 4,844, `smishing`: 638, `spam`: 489 | English (`latin`: 5,969) | CC BY 4.0 | Includes `URL`, `EMAIL`, `PHONE` flags; 140 exact internal dupes to remove during cleaning. |
| **ExAIS_SMS** | `raw/exais_sms/` | 5,240 | `HAM`: 2,890, `SPAM`: 2,350 | English / Nigerian-English | Apache 2.0 | 20 headerless CSVs (`USER 1.csv`–`USER 20.csv`); label is col 6, message text spans cols `7:` (rejoin with `,`). Held out as unseen dataset for **RQ3**. |

---

## 2. Controlled Synthetic Datasets (1,600 Messages)

All synthetic texts use **fictional entities only** (e.g., TakaPay, PayBangla, CashBD, Padma Trust Bank, DeshExpress, BanglaTel), **fictional phone numbers** (`01000-XXXXXX`, `+8801000-XXXXXX`, `+1-555-01XX`, `16000`), and **defanged `.invalid` / `.example` URLs** (`hxxps://...[.]invalid/...`).

### A. `synthetic/ai_generated.csv` & `.parquet` (1,200 rows — RQ1, RQ2, Mixed Train)
- **Languages (300 each):** `bn` (Bangla script), `banglish` (Latin), `code_mixed` (Bangla + English), `en` (English) — 100% script-verified.
- **Class balance:** `label=1` (`ai_smish`: 624) vs. `label=0` (576 total: `ai_legit_hard`: 336 realistic transactional/OTP/delivery/promo hard negatives + `ai_legit_normal`: 240 everyday SMS).
- **Scenario-grouped split (`ai_split_group`):**
  - `train_scenario` (800 rows across 8 scenarios): `mfs_account_security`, `bank_card_kyc`, `parcel_courier_delivery`, `job_remote_recruitment`, `lottery_cashback_reward`, `telecom_sim_data`, `utility_bill_service`, `friend_family_request`.
  - `heldout_scenario` (400 rows across 4 unseen scenarios): `university_scholarship_fee`, `ecommerce_refund_order`, `govt_nid_subsidy`, `tax_customs_legal`.
- **Quality & Safety:** 0 exact duplicates, 0 near-duplicate pairs (char 3–5gram cosine ≥ 0.85), 0 live URLs, 0 real brands/PII.

### B. `synthetic/ai_paraphrased.csv` & `.parquet` (400 rows — RQ4)
- **Origin:** 1-to-1 fluent LLM paraphrases of 400 held-out human SMS seeds (`300` from `bengali_sms_smishing/test.parquet` + `100` held-out deduplicated rows from `mendeley_sms_phishing`).
- **Languages:** `bn` (75), `banglish` (75), `code_mixed` (75), `en` (175).
- **Class balance:** `label=1` (210 phishing/smishing) vs. `label=0` (190 legitimate normal/promo/ham).
- **Leakage prevention:** `paraphrase_seed_manifest.json` logs every `parent_source`, `parent_row_idx`, and `parent_hash` so none of the 400 parent human messages ever enter any training split.
- **Quality & Safety:** 0 identical copies, 0 label mismatches, 0 live URLs, 0 real brands/PII, 0 overlap with `ai_generated`.

---

## 3. Processed Unified & Leak-Free Splits (`Dataset/processed/`)

Generated reproducibly by `src/data/build_processed_datasets.py` (audit saved in `Dataset/processed/processing_report.json`).

### Cleaning & Anti-Leakage Guarantees
- **Unicode NFC + PII Redaction + URL Defanging:** All emails → `<EMAIL>`, phone numbers → `<PHONE>`, long numeric IDs → `<NUM_ID>`, markdown links unwrapped, and **0 live clickable URLs** across all processed files.
- **Anti-Shortcut `text_model` Column:** Normalizes all URLs uniformly to `<URL>` / `<URL_SHORT>` and phones to `<PHONE>` across both human and synthetic datasets so models cannot exploit synthetic `.invalid`/`.example` domain suffixes as shortcuts, while `text` retains the defanged URL for rule-based explainability.
- **Template-Grouped Splitting:** TF-IDF char 3–5gram clustering (cosine ≥ 0.85) caught **343 near-duplicate template clusters (926 rows)** spanning the original `bengali_sms_smishing` splits and locked each cluster to a single split (`0` cross-split template overlap).
- **Strict RQ4 Zero Leakage:** All **400/400** parent human messages behind `ai_paraphrased_test` are locked inside `human_test` (`0` in train/val) and also saved as `rq4_original_human_paired` for paired before-vs-after paraphrase evaluation.

### Key Split Files (`.parquet` & `.csv`)

| File | Rows | Class Balance (`0` Legit / `1` Scam) | Languages | Role |
| :--- | ---: | :--- | :--- | :--- |
| `human_train` | 7,634 | 5,781 / 1,853 | `en` 4,676 · `banglish` 1,132 · `bn` 976 · `code_mixed` 850 | **RQ1** train |
| `human_val` | 1,504 | 1,155 / 349 | `en` 971 · `code_mixed` 193 · `banglish` 177 · `bn` 163 | **RQ1** val |
| `human_test` | 3,017 | 2,040 / 977 | `en` 1,362 · `code_mixed` 607 · `bn` 582 · `banglish` 466 | **RQ2** test & human benchmark |
| `ai_gen_train` | 600 | 288 / 312 | 150 each (`bn`, `banglish`, `code_mixed`, `en`) | **RQ2** train (6 scenarios) |
| `ai_gen_val` | 200 | 96 / 104 | 50 each | **RQ2** val (2 unseen scenarios) |
| `ai_gen_test` | 400 | 192 / 208 | 100 each | **RQ1** test (4 unseen scenarios) |
| `mixed_rq3_train` | 4,557 | 2,686 / 1,871 | `bengali_train` + `ai_gen_train` | **RQ3** train (Mendeley & ExAIS unseen) |
| `mixed_rq3_val` | 907 | 526 / 381 | `bengali_val` + `ai_gen_val` | **RQ3** val |
| `mendeley_unseen_all` | 5,310 | 4,833 / 477 | `en` 5,310 (`smishing` + `ham`) | **RQ3** unseen smishing dataset test |
| `exais_unseen_fpr` | 3,819 | `exais_ham`: 2,382 · `exais_telco_spam`: 1,437 | `en` 3,819 | **RQ3** unseen benign/telco FPR stress test |
| `mixed_all_train` | 8,234 | 6,069 / 2,165 | `human_train` + `ai_gen_train` | **RQ4** & prototype train |
| `mixed_all_val` | 1,704 | 1,251 / 453 | `human_val` + `ai_gen_val` | **RQ4** & prototype val |
| `ai_paraphrased_test` | 400 | 190 / 210 | `en` 175 · `bn` 75 · `banglish` 75 · `code_mixed` 75 | **RQ4** AI-paraphrased test |
| `rq4_original_human_paired` | 400 | 190 / 210 | Exact 400 parent human messages | **RQ4** paired baseline before paraphrasing |

