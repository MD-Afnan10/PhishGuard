"""
Shared FP16 PyTorch fine-tuning & RQ1-RQ4 evaluation engine for Multilingual Transformers.

Designed for 6 GB VRAM GPUs (e.g., NVIDIA RTX 2060):
  - FP16 mixed precision (torch.amp.autocast + GradScaler)
  - Class-weighted CrossEntropyLoss for imbalanced splits
  - Best-epoch checkpoint selection on validation F1 (with FPR <= 0.05 guard)
  - Full RQ1, RQ2, RQ3, RQ4 evaluation using identical metrics as baselines
  - Saves test probability predictions for every RQ + final RQ4 model checkpoint for UI deployment
"""

from __future__ import annotations

import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.metrics import (
    evaluate_dataframe,
    load_split,
    save_results_summary,
    tune_threshold_on_val,
)

# Force offline mode during training (uses local pretrained cache)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int] | None, tokenizer, max_length: int = 128):
        self.enc = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.enc["input_ids"])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {k: v[idx] for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attention_mask = []
        token_type_ids = []
        has_tti = "token_type_ids" in batch[0]
        labels = []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
            attention_mask.append(x["attention_mask"] + [0] * pad_n)
            if has_tti:
                token_type_ids.append(x["token_type_ids"] + [0] * pad_n)
            if "labels" in x:
                labels.append(x["labels"])
        out = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
        if has_tti:
            out["token_type_ids"] = torch.tensor(token_type_ids, dtype=torch.long)
        if labels:
            out["labels"] = torch.tensor(labels, dtype=torch.long)
        return out

    return collate


@torch.no_grad()
def predict_probs(model, tokenizer, df: pd.DataFrame, device: torch.device, batch_size: int = 32, max_length: int = 128) -> np.ndarray:
    model.eval()
    ds = TextDataset(df["text_model"].tolist(), None, tokenizer, max_length=max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_collate_fn(tokenizer.pad_token_id))
    probs = []
    use_amp = device.type == "cuda"
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(**batch).logits
        p = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        probs.append(p)
    return np.concatenate(probs)


def train_one_rq(
    pretrained_dir: Path,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device: torch.device,
    epochs: int = 3,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 3e-5,
    max_length: int = 128,
    freeze_embeddings: bool = True,
    save_checkpoint_dir: Path | None = None,
    rq_label: str = "",
) -> tuple[Any, Any, float, dict[str, Any]]:
    seed_everything(42)
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(str(pretrained_dir), local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(pretrained_dir),
        num_labels=2,
        local_files_only=True,
    )
    if freeze_embeddings:
        base = getattr(model, model.base_model_prefix, None)
        if base is not None and hasattr(base, "embeddings"):
            for p in base.embeddings.parameters():
                p.requires_grad = False
    model = model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  [{rq_label}] Trainable params: {trainable/1e6:.1f}M / {total_params/1e6:.1f}M (freeze_embeddings={freeze_embeddings})", flush=True)

    train_labels = train_df["label"].to_numpy(dtype=int)
    n_neg = int((train_labels == 0).sum())
    n_pos = int((train_labels == 1).sum())
    # Mild balanced class weights (clamped so extreme imbalance doesn't destabilize precision)
    w_pos = min(3.0, max(1.0, n_neg / max(1, n_pos)))
    class_weights = torch.tensor([1.0, w_pos], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    train_ds = TextDataset(train_df["text_model"].tolist(), train_labels.tolist(), tokenizer, max_length=max_length)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    total_steps = max(1, (len(train_loader) // grad_accum + 1) * epochs)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_score = -1.0
    best_state = None
    best_th = 0.5
    best_val_metrics = None

    y_val = val_df["label"].to_numpy(dtype=int)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, 1):
            labels = batch.pop("labels").to(device, non_blocking=True)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(**batch).logits
                loss = criterion(logits, labels) / grad_accum
            scaler.scale(loss).backward()
            total_loss += float(loss.item()) * grad_accum

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = total_loss / max(1, len(train_loader))
        val_probs = predict_probs(model, tokenizer, val_df, device, max_length=max_length)
        th, val_m = tune_threshold_on_val(y_val, val_probs, max_fpr=0.05)
        # Composite selection score: val F1 + 0.1 * val ROC-AUC for smooth tie-breaking
        sel_score = val_m["f1"] + 0.1 * (val_m["roc_auc"] or 0.0)
        elapsed_ep = round(time.time() - t0, 1)
        print(
            f"  [{rq_label}] Epoch {epoch}/{epochs} ({elapsed_ep}s) | loss={avg_loss:.4f} | "
            f"val_F1={val_m['f1']:.4f} | val_FPR={val_m['fpr']:.4f} | val_AUC={val_m['roc_auc']:.4f} | th={th:.2f}",
            flush=True,
        )
        if sel_score > best_val_score:
            best_val_score = sel_score
            best_th = th
            best_val_metrics = {**val_m, "best_epoch": epoch}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    del optimizer, scheduler, scaler, train_loader, train_ds, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elapsed = round(time.time() - t0, 1)
    best_val_metrics["train_seconds"] = elapsed
    print(f"  [{rq_label}] Finished in {elapsed}s (best epoch={best_val_metrics['best_epoch']}, val_F1={best_val_metrics['f1']:.4f})")

    if save_checkpoint_dir is not None:
        save_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_checkpoint_dir)
        tokenizer.save_pretrained(save_checkpoint_dir)
        with open(save_checkpoint_dir / "phishguard_meta.json", "w", encoding="utf-8") as f:
            json.dump({"threshold": best_th, "val_metrics": best_val_metrics}, f, indent=2)

    return model, tokenizer, best_th, best_val_metrics


def run_all_rqs(
    model_key: str,
    model_description: str,
    pretrained_dir: Path,
    model_root_dir: Path,
    lr: float = 2e-5,
    batch_size: int = 16,
    grad_accum: int = 2,
    max_length: int = 128,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== {model_key} | Device: {device} | Pretrained: {pretrained_dir} ===")

    artifacts_dir = model_root_dir / "artifacts"
    preds_dir = model_root_dir / "predictions"
    results_dir = model_root_dir / "results"
    preds_dir.mkdir(parents=True, exist_ok=True)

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

    experiments: dict[str, Any] = {}

    def _save_preds(tag: str, df: pd.DataFrame, probs: np.ndarray, th: float) -> None:
        out = pd.DataFrame({
            "id": df["id"].values,
            "label": df["label"].values,
            "label_fine": df["label_fine"].values,
            "language": df["language"].values,
            "prob_scam": np.round(probs, 6),
            "pred": (probs >= th).astype(int),
        })
        out.to_parquet(preds_dir / f"{tag}.parquet", index=False)

    def _cleanup(model):
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # RQ1: Human -> AI
    print("\n--- RQ1: Human -> AI ---")
    m1, tok1, th1, val1 = train_one_rq(
        pretrained_dir, splits["human_train"], splits["human_val"], device,
        epochs=3, batch_size=batch_size, grad_accum=grad_accum, lr=lr, max_length=max_length, rq_label="RQ1",
    )
    p_ai_test = predict_probs(m1, tok1, splits["ai_gen_test"], device, max_length=max_length)
    p_ai_all = predict_probs(m1, tok1, ai_all_df, device, max_length=max_length)
    p_h_test = predict_probs(m1, tok1, splits["human_test"], device, max_length=max_length)
    _save_preds("rq1_ai_gen_all_1200", ai_all_df, p_ai_all, th1)
    experiments["RQ1_human_to_ai"] = {
        "val_tuned_threshold": round(th1, 4),
        "val_metrics": val1,
        "tests": {
            "ai_gen_test_unseen_scenarios": evaluate_dataframe(splits["ai_gen_test"], p_ai_test, th1),
            "ai_gen_all_1200": evaluate_dataframe(ai_all_df, p_ai_all, th1),
            "human_test_in_domain": evaluate_dataframe(splits["human_test"], p_h_test, th1),
        },
    }
    _cleanup(m1)

    # RQ2: AI -> Human (600 train rows -> 5 epochs)
    print("\n--- RQ2: AI -> Human ---")
    m2, tok2, th2, val2 = train_one_rq(
        pretrained_dir, splits["ai_gen_train"], splits["ai_gen_val"], device,
        epochs=5, batch_size=batch_size, grad_accum=grad_accum, lr=lr, max_length=max_length, rq_label="RQ2",
    )
    p_h_test2 = predict_probs(m2, tok2, splits["human_test"], device, max_length=max_length)
    p_ai_test2 = predict_probs(m2, tok2, splits["ai_gen_test"], device, max_length=max_length)
    _save_preds("rq2_human_test", splits["human_test"], p_h_test2, th2)
    experiments["RQ2_ai_to_human"] = {
        "val_tuned_threshold": round(th2, 4),
        "val_metrics": val2,
        "tests": {
            "human_test": evaluate_dataframe(splits["human_test"], p_h_test2, th2),
            "ai_gen_test_unseen_scenarios": evaluate_dataframe(splits["ai_gen_test"], p_ai_test2, th2),
        },
    }
    _cleanup(m2)

    # RQ3: Mixed (Bengali + AI_gen) -> Unseen Mendeley, ExAIS FPR, Unseen AI scenarios
    print("\n--- RQ3: Mixed -> Unseen Dataset ---")
    m3, tok3, th3, val3 = train_one_rq(
        pretrained_dir, splits["mixed_rq3_train"], splits["mixed_rq3_val"], device,
        epochs=3, batch_size=batch_size, grad_accum=grad_accum, lr=lr, max_length=max_length, rq_label="RQ3",
    )
    p_mend = predict_probs(m3, tok3, splits["mendeley_unseen_all"], device, max_length=max_length)
    p_exais = predict_probs(m3, tok3, splits["exais_unseen_fpr"], device, max_length=max_length)
    p_ai3 = predict_probs(m3, tok3, splits["ai_gen_test"], device, max_length=max_length)
    _save_preds("rq3_mendeley_unseen_all", splits["mendeley_unseen_all"], p_mend, th3)
    _save_preds("rq3_exais_unseen_fpr", splits["exais_unseen_fpr"], p_exais, th3)
    experiments["RQ3_mixed_to_unseen"] = {
        "val_tuned_threshold": round(th3, 4),
        "val_metrics": val3,
        "tests": {
            "mendeley_unseen_all": evaluate_dataframe(splits["mendeley_unseen_all"], p_mend, th3),
            "exais_unseen_fpr": evaluate_dataframe(splits["exais_unseen_fpr"], p_exais, th3, include_exais_fpr_only=True),
            "ai_gen_test_unseen_scenarios": evaluate_dataframe(splits["ai_gen_test"], p_ai3, th3),
        },
    }
    _cleanup(m3)

    # RQ4: Mixed All (Human + AI_gen) -> AI-Paraphrased vs Paired Original Human (+ save final checkpoint for UI!)
    print("\n--- RQ4: Mixed All -> AI-Paraphrased (Saving Final Checkpoint) ---")
    m4, tok4, th4, val4 = train_one_rq(
        pretrained_dir, splits["mixed_all_train"], splits["mixed_all_val"], device,
        epochs=3, batch_size=batch_size, grad_accum=grad_accum, lr=lr, max_length=max_length,
        save_checkpoint_dir=artifacts_dir / "rq4_mixed_all_best",
        rq_label="RQ4",
    )
    p_para = predict_probs(m4, tok4, splits["ai_paraphrased_test"], device, max_length=max_length)
    p_orig = predict_probs(m4, tok4, splits["rq4_original_human_paired"], device, max_length=max_length)
    p_h4 = predict_probs(m4, tok4, splits["human_test"], device, max_length=max_length)
    p_ai4 = predict_probs(m4, tok4, splits["ai_gen_test"], device, max_length=max_length)
    _save_preds("rq4_ai_paraphrased_test", splits["ai_paraphrased_test"], p_para, th4)
    _save_preds("rq4_original_human_paired", splits["rq4_original_human_paired"], p_orig, th4)
    experiments["RQ4_mixed_to_paraphrased"] = {
        "val_tuned_threshold": round(th4, 4),
        "val_metrics": val4,
        "tests": {
            "ai_paraphrased_test": evaluate_dataframe(splits["ai_paraphrased_test"], p_para, th4),
            "rq4_original_human_paired": evaluate_dataframe(splits["rq4_original_human_paired"], p_orig, th4),
            "human_test": evaluate_dataframe(splits["human_test"], p_h4, th4),
            "ai_gen_test_unseen_scenarios": evaluate_dataframe(splits["ai_gen_test"], p_ai4, th4),
        },
    }
    _cleanup(m4)

    results = {
        "model": model_key,
        "description": model_description,
        "hyperparams": {
            "lr": lr,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "max_length": max_length,
            "fp16": device.type == "cuda",
        },
        "experiments": experiments,
    }
    save_results_summary(results, results_dir, model_key)

    summary_df = pd.read_csv(results_dir / "rq1_to_rq4_summary.csv")
    print(f"\n=== {model_key.upper()} SUMMARY (RQ1-RQ4) ===")
    print(summary_df.to_string(index=False))
