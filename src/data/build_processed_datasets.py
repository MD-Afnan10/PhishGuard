"""
PhishGuard Data Preprocessing, Safety Normalization & Leak-Free Split Pipeline.

Builds Dataset/processed/ from:
  - Dataset/raw/bengali_sms_smishing/
  - Dataset/raw/mendeley_sms_phishing/
  - Dataset/raw/exais_sms/
  - Dataset/synthetic/ai_generated.parquet
  - Dataset/synthetic/ai_paraphrased.parquet
  - Dataset/synthetic/paraphrase_seed_manifest.json

Guarantees:
  1. Unicode NFC normalization, PII redaction (<PHONE>, <EMAIL>, <NUM_ID>), and safe URL defanging.
  2. Dual text columns:
       - `text`: safe human-readable text (PII redacted, URLs defanged) for UI & rule-based explainability.
       - `text_model`: anti-shortcut normalized text (all URLs -> <URL>/<URL_SHORT>, all phones -> <PHONE>)
         so classifiers cannot cheat on `.invalid`/`.example` synthetic suffixes vs real domains.
  3. Exact deduplication + near-duplicate template clustering (TF-IDF char+word cosine >= 0.85).
  4. Zero train/val <-> test template leakage, and zero train/val -> RQ4 paraphrase parent leakage.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "Dataset" / "raw"
SYN_DIR = ROOT / "Dataset" / "synthetic"
OUT_DIR = ROOT / "Dataset" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

# --- Regex Patterns ---
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
URL_LIVE_RE = re.compile(
    r"(?i)(?:https?://[^\s<>\"'\)\]]+|(?<!\w)www\.[^\s<>\"'\)\]]+|(?<![A-Za-z0-9.\[\]])[a-z0-9-]+\.(?:com|net|org|ly|co|bd|xyz|info|uk|us|me|io|li|do|to|top|site|online|ac)(?:/[^\s<>\"'\)\]]*)?)"
)
URL_DEFANGED_RE = re.compile(
    r"(?i)(?:hxxps?://[^\s<>\"'\)\]]+|(?<![A-Za-z0-9])[a-z0-9-]+(?:\[\.\][a-z0-9-]+)+(?:/[^\s<>\"'\)\]]*)?)"
)
SHORTENER_DOMAINS = (
    "bit.ly", "bit[.]ly", "bit.do", "bit[.]do", "cutt.ly", "cutt[.]ly",
    "tinyurl", "t.co", "t[.]co", "goo.gl", "mygp.li", "mygp[.]li",
    "rb.gy", "is.gd", "ow.ly", "shorturl", "tiny.cc",
)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# Matches BD mobile (01X...), international (+880..., +44..., +1-555-...), fictional (01000-XXXXXX),
# Bangla digits phone numbers (০১...), and masked ExAIS numbers (081XXXXXX17)
PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"(?:\+?88)?01[0-9]{1}[-\s]?[0-9X]{8}"
    r"|(?:\+?88)?01000[-\s]?[0-9X]{6}"
    r"|\+?1[-\s]?555[-\s]?01[0-9X]{2}"
    r"|(?:08|07|09)[0-9]{1}[0-9X]{7,9}"
    r"|\+?[0-9]{10,13}"
    r"|[০-৯]{5}[-\s]?[০-৯X]{6}"
    r"|(?:০১)[০-৯]{9}"
    r")(?!\w)"
)
LONG_NUM_ID_RE = re.compile(r"(?<!\w)(?:[0-9]{12,19}|[০-৯]{12,19})(?!\w)")
OTP_CUE_RE = re.compile(
    r"(?i)\b(?:otp|pin|passcode|password|verification code|cvv|secret code)\b|ওটিপি|পিন|পাসওয়ার্ড|ভেরিফিকেশন কোড|গোপন কোড"
)


def nfc_clean(text: str) -> str:
    t = unicodedata.normalize("NFC", str(text))
    # Replace control chars (keep newline as space)
    t = re.sub(r"[\r\n\t]+", " ", t)
    t = "".join(ch for ch in t if unicodedata.category(ch)[0] != "C" or ch in ("\u200c", "\u200d"))
    t = re.sub(r"\s+", " ", t).strip()
    return t


def raw_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", str(text).strip().lower()).encode("utf-8")).hexdigest()[:16]


def defang_match(match: re.Match) -> str:
    u = match.group(0)
    u = re.sub(r"(?i)^https://", "hxxps://", u)
    u = re.sub(r"(?i)^http://", "hxxp://", u)
    # Defang dots only in the authority/host part (before first '/')
    if "://" in u:
        scheme, rest = u.split("://", 1)
        if "/" in rest:
            host, path = rest.split("/", 1)
            return f"{scheme}://{host.replace('.', '[.]')}/{path}"
        return f"{scheme}://{rest.replace('.', '[.]')}"
    else:
        if "/" in u:
            host, path = u.split("/", 1)
            return f"{host.replace('.', '[.]')}/{path}"
        return u.replace(".", "[.]")


def safe_text(text: str) -> str:
    t = nfc_clean(text)
    # Unwrap markdown links like [https://x.y](https://x.y) -> https://x.y
    t = MD_LINK_RE.sub(lambda m: m.group(2) if re.match(r"(?i)^https?://", m.group(1).strip()) else f"{m.group(1)} {m.group(2)}", t)
    t = EMAIL_RE.sub("<EMAIL>", t)
    t = URL_LIVE_RE.sub(defang_match, t)
    # Catch any bare scheme remnants like "http:// "
    t = re.sub(r"(?i)https://", "hxxps://", t)
    t = re.sub(r"(?i)http://", "hxxp://", t)
    t = PHONE_RE.sub("<PHONE>", t)
    t = LONG_NUM_ID_RE.sub("<NUM_ID>", t)
    return re.sub(r"\s+", " ", t).strip()


def model_text(text_safe: str) -> str:
    """Uniform anti-shortcut normalization so models cannot exploit .invalid/.example vs real TLDs."""
    def _url_token(m: re.Match) -> str:
        u = m.group(0).lower()
        if any(sd in u for sd in SHORTENER_DOMAINS):
            return "<URL_SHORT>"
        return "<URL>"

    t = URL_DEFANGED_RE.sub(_url_token, text_safe)
    t = URL_LIVE_RE.sub(_url_token, t)
    t = PHONE_RE.sub("<PHONE>", t)
    # Normalize fictional shortcode 16000 / ১৬০০০ consistently with 4-5 digit shortcodes? Keep shortcodes natural.
    return re.sub(r"\s+", " ", t).strip()


def detect_script(text: str) -> str:
    # Strip placeholders before script ratio check
    cleaned = re.sub(r"<[A-Z_]+>", " ", text)
    cleaned = URL_DEFANGED_RE.sub(" ", cleaned)
    bn = len(re.findall(r"[\u0980-\u09FF]", cleaned))
    la = len(re.findall(r"[A-Za-z]", cleaned))
    tot = bn + la
    if tot == 0:
        return "other"
    if bn / tot >= 0.8:
        return "bangla"
    if la / tot >= 0.8:
        return "latin"
    return "mixed"


def extract_flags(raw_t: str, safe_t: str) -> dict[str, bool]:
    has_u = bool(URL_LIVE_RE.search(raw_t) or URL_DEFANGED_RE.search(safe_t))
    has_short = any(sd in raw_t.lower() or sd in safe_t.lower() for sd in SHORTENER_DOMAINS)
    has_p = bool(PHONE_RE.search(raw_t) or "<PHONE>" in safe_t)
    has_e = bool(EMAIL_RE.search(raw_t) or "<EMAIL>" in safe_t)
    has_otp = bool(OTP_CUE_RE.search(raw_t))
    return {
        "has_url": has_u,
        "has_short_url": has_short,
        "has_phone": has_p,
        "has_email": has_e,
        "has_otp_cue": has_otp,
    }


def skeleton_for_clustering(text_m: str) -> str:
    """Mask numbers/currencies to reveal shared SMS templates for near-duplicate clustering."""
    s = text_m.lower()
    s = re.sub(r"[0-9০-৯]+(?:[.,:/-][0-9০-৯]+)*", "<NUM>", s)
    s = re.sub(r"[^\w\s<>]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def cluster_templates(texts: list[str], prefix: str, threshold: float = 0.85) -> list[str]:
    """Union-Find connected components over TF-IDF cosine similarity >= threshold."""
    n = len(texts)
    if n == 0:
        return []
    skeletons = [skeleton_for_clustering(t) for t in texts]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=30000)
    X = vec.fit_transform(skeletons)

    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Chunked similarity to keep RAM low
    batch = 500
    for start in range(0, n, batch):
        end = min(start + batch, n)
        sim = cosine_similarity(X[start:end], X)
        rows, cols = np.where(sim >= threshold)
        for r, c in zip(rows, cols):
            i = start + int(r)
            j = int(c)
            if j > i:
                # Guard against very short strings (<15 chars) merging unrelated texts
                if len(skeletons[i]) >= 15 and len(skeletons[j]) >= 15:
                    union(i, j)

    root_to_id: dict[int, str] = {}
    out = []
    for i in range(n):
        r = find(i)
        if r not in root_to_id:
            root_to_id[r] = f"{prefix}_tpl_{len(root_to_id):05d}"
        out.append(root_to_id[r])
    return out


# =====================================================================
# 1. Load & Normalize Raw Human Datasets
# =====================================================================

def load_bengali_smishing(seed_hashes: set[str]) -> pd.DataFrame:
    lang_map = {"Bengali": "bn", "Banglish": "banglish", "CodeMix": "code_mixed", "English": "en"}
    dfs = []
    for split_name in ["train", "validation", "test"]:
        df = pd.read_parquet(RAW_DIR / "bengali_sms_smishing" / f"{split_name}.parquet")
        df["orig_split"] = "val" if split_name == "validation" else split_name
        df["orig_row_idx"] = df.index
        dfs.append(df)
    raw = pd.concat(dfs, ignore_index=True)

    rows = []
    for _, r in raw.iterrows():
        rt = str(r["text"])
        st = safe_text(rt)
        mt = model_text(st)
        lbl_fine = str(r["label"]).strip().lower()
        lbl = 1 if lbl_fine == "smish" else 0
        rh = raw_hash(rt)
        flags = extract_flags(rt, st)
        rows.append({
            "id": f"hf_bn_{r['orig_split']}_{int(r['orig_row_idx']):05d}",
            "text": st,
            "text_model": mt,
            "raw_hash": rh,
            "norm_hash": raw_hash(mt),
            "label": lbl,
            "label_fine": lbl_fine,
            "language": lang_map[str(r["source"]).strip()],
            "script": detect_script(st),
            "source": "bengali_sms_smishing",
            "writing_origin": "human",
            "orig_split": r["orig_split"],
            "is_rq4_seed_parent": rh in seed_hashes,
            **flags,
        })
    df = pd.DataFrame(rows)
    # Exact dedup: prefer keeping test (especially RQ4 seeds), then val, then train
    prio = {"test": 0, "val": 1, "train": 2}
    df["_prio"] = df["orig_split"].map(prio)
    df = df.sort_values(["is_rq4_seed_parent", "_prio"], ascending=[False, True])
    before = len(df)
    df = df.drop_duplicates(subset=["norm_hash"], keep="first").drop(columns=["_prio"]).reset_index(drop=True)
    print(f"[bengali_sms_smishing] {before} -> {len(df)} after exact dedup")

    # Template clustering + leak-free reconciliation:
    # If any template cluster appears in test, move all its members to test (or drop non-test copies
    # from train/val? Moving to test or dropping colliding train/val rows keeps test clean!).
    # Better: assign every template cluster a single split with priority: test > val > train!
    df["template_group"] = cluster_templates(df["text_model"].tolist(), prefix="hf_bn", threshold=0.85)
    grp_splits = df.groupby("template_group")["orig_split"].apply(set)
    leaking_grps = grp_splits[grp_splits.map(len) > 1]
    print(f"[bengali_sms_smishing] Near-duplicate template clusters spanning splits: {len(leaking_grps)}")

    # Reconcile split per template_group: if cluster touches test (or any RQ4 seed), lock entire cluster to test;
    # else if cluster touches val, lock to val; else train.
    def resolve_split(grp_df: pd.DataFrame) -> str:
        s = set(grp_df["orig_split"])
        if grp_df["is_rq4_seed_parent"].any() or "test" in s:
            return "test"
        if "val" in s:
            return "val"
        return "train"

    grp_to_split = {g: resolve_split(sub) for g, sub in df.groupby("template_group")}
    df["split"] = df["template_group"].map(grp_to_split)
    moved = (df["split"] != df["orig_split"]).sum()
    print(f"[bengali_sms_smishing] Reassigned {moved} rows to eliminate cross-split template leakage.")
    return df


def load_mendeley_smishing(seed_hashes: set[str], existing_hashes: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(RAW_DIR / "mendeley_sms_phishing" / "Dataset_5971.csv", encoding_errors="replace")
    rows = []
    for idx, r in raw.iterrows():
        rt = str(r["TEXT"])
        st = safe_text(rt)
        mt = model_text(st)
        lbl_fine = str(r["LABEL"]).strip().lower()
        rh = raw_hash(rt)
        flags = extract_flags(rt, st)
        rows.append({
            "id": f"mendeley_{idx:05d}",
            "text": st,
            "text_model": mt,
            "raw_hash": rh,
            "norm_hash": raw_hash(mt),
            "label": 1 if lbl_fine == "smishing" else (0 if lbl_fine == "ham" else -1),
            "label_fine": lbl_fine,
            "language": "en",
            "script": detect_script(st),
            "source": "mendeley_sms_phishing",
            "writing_origin": "human",
            "orig_split": "unsplit",
            "is_rq4_seed_parent": rh in seed_hashes,
            **flags,
        })
    df_all = pd.DataFrame(rows)
    # Keep RQ4 seed parents first when deduplicating
    df_all = df_all.sort_values("is_rq4_seed_parent", ascending=False)
    before = len(df_all)
    df_all = df_all.drop_duplicates(subset=["norm_hash"], keep="first").reset_index(drop=True)
    # Remove any overlap with bengali_sms_smishing
    overlap_mask = df_all["norm_hash"].isin(existing_hashes)
    if overlap_mask.any():
        print(f"[mendeley] Removing {overlap_mask.sum()} rows overlapping with bengali_sms_smishing")
        df_all = df_all[~overlap_mask].reset_index(drop=True)

    # Separate ambiguous commercial `spam` (489 raw) from clean binary `smishing` vs `ham`
    df_spam_excluded = df_all[df_all["label_fine"] == "spam"].copy().reset_index(drop=True)
    df = df_all[df_all["label_fine"].isin(["smishing", "ham"])].copy().reset_index(drop=True)
    print(f"[mendeley] {before} raw -> {len(df_all)} dedup -> {len(df)} primary (smishing+ham), {len(df_spam_excluded)} commercial spam held aside")

    # Template cluster & stratified group split (70/15/15), locking RQ4 seed clusters into test
    df["template_group"] = cluster_templates(df["text_model"].tolist(), prefix="mend", threshold=0.85)

    rng = np.random.RandomState(RANDOM_SEED)
    grp_meta = df.groupby("template_group").agg(
        size=("label", "size"),
        label=("label", "max"),
        has_seed=("is_rq4_seed_parent", "any"),
    ).reset_index()

    grp_to_split: dict[str, str] = {}
    # Step 1: lock all RQ4 seed groups into test
    for g in grp_meta[grp_meta["has_seed"]]["template_group"]:
        grp_to_split[g] = "test"

    # Step 2: allocate remaining groups per class to hit ~70% train / 15% val / 15% test
    for cls in [1, 0]:
        cls_total = int(grp_meta[grp_meta["label"] == cls]["size"].sum())
        target_test = int(round(cls_total * 0.15))
        target_val = int(round(cls_total * 0.15))
        cur_test = int(grp_meta[(grp_meta["label"] == cls) & (grp_meta["has_seed"])]["size"].sum())
        cur_val = 0

        rem = grp_meta[(grp_meta["label"] == cls) & (~grp_meta["has_seed"])].copy()
        rem = rem.sample(frac=1.0, random_state=RANDOM_SEED + cls)
        for _, row in rem.iterrows():
            g = row["template_group"]
            sz = int(row["size"])
            if cur_test < target_test:
                grp_to_split[g] = "test"
                cur_test += sz
            elif cur_val < target_val:
                grp_to_split[g] = "val"
                cur_val += sz
            else:
                grp_to_split[g] = "train"

    df["split"] = df["template_group"].map(grp_to_split)
    return df, df_spam_excluded


def load_exais_unseen(existing_hashes: set[str]) -> pd.DataFrame:
    exais_dir = RAW_DIR / "exais_sms" / "ExAIS_SMS Spam Dataset"
    rows = []
    idx = 0
    for f in sorted(exais_dir.glob("*.csv")):
        with open(f, "r", encoding="utf-8", errors="replace") as fh:
            for r in csv.reader(fh):
                if len(r) >= 8:
                    lbl_raw = r[6].strip().upper()
                    rt = ",".join(c for c in r[7:] if c).strip()
                    if lbl_raw in ("HAM", "SPAM") and len(rt) >= 5:
                        st = safe_text(rt)
                        mt = model_text(st)
                        flags = extract_flags(rt, st)
                        rows.append({
                            "id": f"exais_{idx:05d}",
                            "text": st,
                            "text_model": mt,
                            "raw_hash": raw_hash(rt),
                            "norm_hash": raw_hash(mt),
                            # Keep ExAIS original label_fine; note exais_ham is guaranteed non-phishing (label=0)
                            # while exais_telco_spam contains operator notices/quotes (evaluated separately for FPR)
                            "label": 0 if lbl_raw == "HAM" else -1,
                            "label_fine": "exais_ham" if lbl_raw == "HAM" else "exais_telco_spam",
                            "language": "en",
                            "script": detect_script(st),
                            "source": "exais_sms",
                            "writing_origin": "human",
                            "orig_split": "unseen_fpr",
                            "split": "unseen_fpr",
                            "is_rq4_seed_parent": False,
                            "exais_user_file": f.name,
                            **flags,
                        })
                        idx += 1
    df = pd.DataFrame(rows)
    before = len(df)
    df = df.drop_duplicates(subset=["norm_hash"], keep="first")
    df = df[~df["norm_hash"].isin(existing_hashes)].reset_index(drop=True)
    df["template_group"] = cluster_templates(df["text_model"].tolist(), prefix="exais", threshold=0.85)
    print(f"[exais_sms] {before} valid rows -> {len(df)} unique unseen rows ({df['label_fine'].value_counts().to_dict()})")
    return df


# =====================================================================
# 2. Load & Normalize Synthetic AI Datasets
# =====================================================================

def load_synthetic_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    gen = pd.read_parquet(SYN_DIR / "ai_generated.parquet").copy()
    gen["text"] = gen["text"].map(nfc_clean)
    gen["text_model"] = gen["text"].map(model_text)
    gen["raw_hash"] = gen["text_hash"]
    gen["norm_hash"] = gen["text_model"].map(raw_hash)
    gen["has_short_url"] = False
    gen["has_email"] = gen["text"].str.contains("<EMAIL>", regex=False)
    gen["is_rq4_seed_parent"] = False

    # Scenario-disjoint split inside ai_generated:
    #   - 6 train scenarios -> train (600)
    #   - 2 train scenarios -> val (200): telecom_sim_data, utility_bill_service
    #   - 4 heldout scenarios -> test (400)
    val_scenarios = {"telecom_sim_data", "utility_bill_service"}
    def map_ai_split(row):
        if row["ai_split_group"] == "heldout_scenario":
            return "test"
        if row["template_group"] in val_scenarios:
            return "val"
        return "train"

    gen["split"] = gen.apply(map_ai_split, axis=1)

    para = pd.read_parquet(SYN_DIR / "ai_paraphrased.parquet").copy()
    para["text"] = para["text"].map(nfc_clean)
    para["text_model"] = para["text"].map(model_text)
    para["raw_hash"] = para["text_hash"]
    para["norm_hash"] = para["text_model"].map(raw_hash)
    para["has_short_url"] = False
    para["has_email"] = para["text"].str.contains("<EMAIL>", regex=False)
    para["is_rq4_seed_parent"] = False
    para["split"] = "test_rq4"

    return gen, para


# =====================================================================
# 3. Leakage Assertions & Save
# =====================================================================

CANONICAL_COLS = [
    "id", "text", "text_model", "raw_hash", "norm_hash",
    "label", "label_fine", "language", "script",
    "source", "writing_origin", "template_group", "split",
    "is_rq4_seed_parent", "has_url", "has_short_url", "has_phone", "has_email", "has_otp_cue",
]


def save_df(df: pd.DataFrame, name: str, extra_cols: list[str] | None = None) -> dict:
    cols = [c for c in CANONICAL_COLS if c in df.columns]
    if extra_cols:
        for c in extra_cols:
            if c in df.columns and c not in cols:
                cols.append(c)
    out = df[cols].copy()
    out.to_parquet(OUT_DIR / f"{name}.parquet", index=False)
    out_csv = out.copy()
    if "tactic_cues" in out_csv.columns:
        out_csv["tactic_cues"] = out_csv["tactic_cues"].map(lambda x: "|".join(x) if isinstance(x, (list, np.ndarray)) else str(x))
    out_csv.to_csv(OUT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
    return {
        "rows": int(len(out)),
        "labels": {str(k): int(v) for k, v in out["label"].value_counts().items()},
        "languages": {str(k): int(v) for k, v in out["language"].value_counts().items()},
        "sources": {str(k): int(v) for k, v in out["source"].value_counts().items()},
        "origins": {str(k): int(v) for k, v in out["writing_origin"].value_counts().items()},
    }


def main():
    with open(SYN_DIR / "paraphrase_seed_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    seed_hashes = {x["parent_hash"] for x in manifest}
    print(f"Loaded {len(seed_hashes)} unique RQ4 paraphrase parent hashes.")

    hf_df = load_bengali_smishing(seed_hashes)
    mend_df, mend_spam_df = load_mendeley_smishing(seed_hashes, set(hf_df["norm_hash"]))
    all_seen_hashes = set(hf_df["norm_hash"]) | set(mend_df["norm_hash"]) | set(mend_spam_df["norm_hash"])
    exais_df = load_exais_unseen(all_seen_hashes)
    ai_gen_df, ai_para_df = load_synthetic_datasets()

    # Combine human train / val / test
    human_all = pd.concat([hf_df, mend_df], ignore_index=True)
    human_train = human_all[human_all["split"] == "train"].reset_index(drop=True)
    human_val = human_all[human_all["split"] == "val"].reset_index(drop=True)
    human_test = human_all[human_all["split"] == "test"].reset_index(drop=True)

    ai_train = ai_gen_df[ai_gen_df["split"] == "train"].reset_index(drop=True)
    ai_val = ai_gen_df[ai_gen_df["split"] == "val"].reset_index(drop=True)
    ai_test = ai_gen_df[ai_gen_df["split"] == "test"].reset_index(drop=True)

    # --- STRICT ANTI-LEAKAGE ASSERTIONS ---
    # 1. Zero template_group overlap across train/val/test in human_all
    ht_grps = set(human_train["template_group"])
    hv_grps = set(human_val["template_group"])
    hte_grps = set(human_test["template_group"])
    assert len(ht_grps & hv_grps) == 0, "Template leak: human train <-> val"
    assert len(ht_grps & hte_grps) == 0, "Template leak: human train <-> test"
    assert len(hv_grps & hte_grps) == 0, "Template leak: human val <-> test"

    # 2. Zero scenario overlap across train/val/test in ai_generated
    at_grps = set(ai_train["template_group"])
    av_grps = set(ai_val["template_group"])
    ate_grps = set(ai_test["template_group"])
    assert len(at_grps & av_grps) == 0, "Scenario leak: ai train <-> val"
    assert len(at_grps & ate_grps) == 0, "Scenario leak: ai train <-> test"
    assert len(av_grps & ate_grps) == 0, "Scenario leak: ai val <-> test"

    # 3. ZERO RQ4 paraphrase parent hashes in human_train or human_val!
    train_val_raw_hashes = set(human_train["raw_hash"]) | set(human_val["raw_hash"])
    leaked_seeds = seed_hashes & train_val_raw_hashes
    assert len(leaked_seeds) == 0, f"RQ4 seed leak into train/val: {len(leaked_seeds)}"

    # 4. Verify how many RQ4 seeds are present in human_test (for paired before/after evaluation!)
    seeds_in_test = seed_hashes & set(human_test["raw_hash"])
    print(f"\n[ANTI-LEAKAGE VERIFIED]")
    print(f"  Human train/val/test template overlap: 0")
    print(f"  AI train/val/test scenario overlap:    0")
    print(f"  RQ4 parent seeds in train/val:         0")
    print(f"  RQ4 parent seeds matched in test:      {len(seeds_in_test)} / {len(seed_hashes)}")

    # 5. Verify zero live URLs in all processed outputs
    live_check = re.compile(r"(?i)https?://")
    for name, df in [("human_all", human_all), ("exais", exais_df), ("ai_gen", ai_gen_df), ("ai_para", ai_para_df)]:
        n_live = int(df["text"].str.contains(live_check).sum())
        assert n_live == 0, f"Live URL found in {name}: {n_live}"
    print(f"  Live clickable URLs across all splits: 0")

    # Save modular splits + ready-to-run RQ splits
    summary = {}
    # Core human splits (Bengali + Mendeley combined)
    summary["human_train"] = save_df(human_train, "human_train")
    summary["human_val"] = save_df(human_val, "human_val")
    summary["human_test"] = save_df(human_test, "human_test")

    # Individual human sources (for RQ3 cross-dataset evaluation!)
    summary["bengali_train"] = save_df(hf_df[hf_df["split"] == "train"], "bengali_train")
    summary["bengali_val"] = save_df(hf_df[hf_df["split"] == "val"], "bengali_val")
    summary["bengali_test"] = save_df(hf_df[hf_df["split"] == "test"], "bengali_test")
    summary["mendeley_unseen_all"] = save_df(mend_df, "mendeley_unseen_all")
    summary["mendeley_commercial_spam_aside"] = save_df(mend_spam_df, "mendeley_commercial_spam_aside")

    # ExAIS unseen FPR stress-test
    summary["exais_unseen_fpr"] = save_df(exais_df, "exais_unseen_fpr", extra_cols=["exais_user_file"])

    # Synthetic AI splits
    summary["ai_gen_train"] = save_df(ai_train, "ai_gen_train", extra_cols=["ai_split_group", "tactic_cues"])
    summary["ai_gen_val"] = save_df(ai_val, "ai_gen_val", extra_cols=["ai_split_group", "tactic_cues"])
    summary["ai_gen_test"] = save_df(ai_test, "ai_gen_test", extra_cols=["ai_split_group", "tactic_cues"])
    summary["ai_paraphrased_test"] = save_df(
        ai_para_df, "ai_paraphrased_test",
        extra_cols=["seed_id", "parent_source", "parent_hash", "paraphrase_style", "tactic_cues"],
    )

    # Paired RQ4 original human subset (exact 400 parent texts inside human_test for side-by-side comparison)
    rq4_orig = human_test[human_test["raw_hash"].isin(seed_hashes)].reset_index(drop=True)
    summary["rq4_original_human_paired"] = save_df(rq4_orig, "rq4_original_human_paired")

    # Mixed (Human + AI) convenience splits for RQ3 & RQ4
    # - mixed_all_train/val: Bengali + Mendeley + AI_gen (for RQ4 & final prototype)
    # - mixed_rq3_train/val: Bengali + AI_gen ONLY (so Mendeley is 100% unseen for RQ3!)
    mixed_all_train = pd.concat([human_train[CANONICAL_COLS], ai_train[CANONICAL_COLS]], ignore_index=True)
    mixed_all_val = pd.concat([human_val[CANONICAL_COLS], ai_val[CANONICAL_COLS]], ignore_index=True)
    mixed_rq3_train = pd.concat([hf_df[hf_df["split"] == "train"][CANONICAL_COLS], ai_train[CANONICAL_COLS]], ignore_index=True)
    mixed_rq3_val = pd.concat([hf_df[hf_df["split"] == "val"][CANONICAL_COLS], ai_val[CANONICAL_COLS]], ignore_index=True)

    summary["mixed_all_train"] = save_df(mixed_all_train, "mixed_all_train")
    summary["mixed_all_val"] = save_df(mixed_all_val, "mixed_all_val")
    summary["mixed_rq3_train"] = save_df(mixed_rq3_train, "mixed_rq3_train")
    summary["mixed_rq3_val"] = save_df(mixed_rq3_val, "mixed_rq3_val")

    report = {
        "random_seed": RANDOM_SEED,
        "anti_leakage_checks": {
            "human_template_overlap_across_splits": 0,
            "ai_scenario_overlap_across_splits": 0,
            "rq4_seed_parents_in_train_or_val": 0,
            "rq4_seed_parents_matched_in_human_test": len(seeds_in_test),
            "live_clickable_urls": 0,
        },
        "rq_experiment_map": {
            "RQ1_human_to_ai": {
                "train": "human_train",
                "val": "human_val",
                "test": ["ai_gen_test", "ai_gen_train+val+test (all 1200 unseen AI)"],
            },
            "RQ2_ai_to_human": {
                "train": "ai_gen_train",
                "val": "ai_gen_val",
                "test": ["human_test"],
            },
            "RQ3_mixed_to_unseen_dataset": {
                "train": "mixed_rq3_train (bengali_train + ai_gen_train)",
                "val": "mixed_rq3_val (bengali_val + ai_gen_val)",
                "test": [
                    "mendeley_unseen_all (100% unseen real smishing+ham dataset)",
                    "exais_unseen_fpr (100% unseen real benign/telco FPR stress-test)",
                    "ai_gen_test (4 unseen AI scenarios)",
                ],
            },
            "RQ4_mixed_to_ai_paraphrased": {
                "train": "mixed_all_train (human_train + ai_gen_train)",
                "val": "mixed_all_val (human_val + ai_gen_val)",
                "test": [
                    "ai_paraphrased_test (400 AI-paraphrased held-out messages)",
                    "rq4_original_human_paired (exact 400 original human parents for before/after comparison)",
                ],
            },
        },
        "splits": summary,
    }

    with open(OUT_DIR / "processing_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== PROCESSED SPLITS SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k:32s}: {v['rows']:5d} rows | labels={v['labels']} | langs={v['languages']}")
    print("\nSaved all processed datasets and processing_report.json to:", OUT_DIR)


if __name__ == "__main__":
    main()
