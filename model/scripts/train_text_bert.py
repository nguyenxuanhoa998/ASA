"""
Nhanh text-only ASA (Giai doan 3 - Buoc 2): bert-base-uncased + attentive pooling + CORN ordinal
head + class reweighting, fine-tune toan bo BERT. Dung whisper_transcript (KHONG dung gold) de dung
dieu kien trien khai thuc te. Danh gia speaker-disjoint tren split co san trong metadata_whisper.csv.

Tai su dung cac ham thuan (khong phu thuoc audio) tu train_baseline_audio.py: AttentivePooling,
OrdinalCornHead, corn_loss, corn_predict, compute_class_weights, cac ham metric/format.
"""

import argparse
import gc
import json
import logging
import random
import sys
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_baseline_audio import (  # noqa: E402
    CEFR_BANDS,
    NUM_CLASSES,
    PROJECT_ROOT,
    AttentivePooling,
    OrdinalCornHead,
    compute_class_weights,
    compute_overall_metrics,
    compute_per_band_metrics,
    corn_loss,
    corn_predict,
    format_confusion_matrix,
    format_per_band_table,
)

METADATA_CSV = PROJECT_ROOT / "model" / "metadata_whisper.csv"


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    model_name: str = "bert-base-uncased"
    max_length: int = 512
    batch_size: int = 16
    grad_accum_steps: int = 2  # effective batch ~= batch_size * grad_accum_steps
    lr_head: float = 1e-4
    lr_bert: float = 2e-5
    weight_decay: float = 0.05
    max_epochs: int = 30
    patience: int = 5
    seed: int = 42
    fp16: bool = True
    num_workers: int = 0  # 0 = an toan RAM (giong nhanh audio)
    attn_hidden: int = 256
    dropout: float = 0.3
    smoke_test_batches: int = 2
    debug_max_samples: int = 0
    output_dir: str = "model/experiments/text_bert"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_splits(logger):
    # keep_default_na=False + na_values=[""]: tranh pandas hieu nham chuoi "NA" (nhan band cua ENS)
    # thanh gia tri thieu (NaN) - loi da gap phai o buoc sinh transcript Whisper truoc do.
    df = pd.read_csv(METADATA_CSV, dtype={"student_id": str}, keep_default_na=False, na_values=[""])
    df["is_native"] = df["is_native"].astype(str).str.strip() == "True"
    df = df[~df["is_native"]].copy()
    df["cefr_ordinal"] = df["cefr_ordinal"].astype(int)
    df["whisper_transcript"] = df["whisper_transcript"].fillna("").astype(str)

    n_empty = int((df["whisper_transcript"].str.strip() == "").sum())
    if n_empty:
        logger.warning(f"{n_empty} dong co whisper_transcript rong (van giu lai, BERT se nhan chuoi rong).")

    splits = {}
    for name in ("train", "val", "test"):
        splits[name] = df[df["split"] == name].reset_index(drop=True)
        logger.info(f"Split {name}: {len(splits[name])} mau")
    return splits


class ICNALETextDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.rows = df.reset_index(drop=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        return {
            "text": row["whisper_transcript"],
            "label": int(row["cefr_ordinal"]),
            "band": row["cefr"],
            "id": row["id"],
        }


class TextCollator:
    """Class-based (thay vi closure) de pickle duoc neu sau nay dung num_workers>0 tren Windows."""

    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch):
        texts = [b["text"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        encoded = self.tokenizer(
            texts,
            padding="longest",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": labels,
            "bands": [b["band"] for b in batch],
            "ids": [b["id"] for b in batch],
        }


def build_loader(df, config: Config, train: bool, tokenizer):
    ds = ICNALETextDataset(df)
    return DataLoader(
        ds,
        batch_size=config.batch_size,
        shuffle=train,
        num_workers=config.num_workers,
        collate_fn=TextCollator(tokenizer, config.max_length),
        drop_last=False,
    )


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class TextBertModel(nn.Module):
    def __init__(self, config: Config, num_classes: int):
        super().__init__()
        self.config = config
        self.bert = AutoModel.from_pretrained(
            config.model_name,
            hidden_dropout_prob=config.dropout,
            attention_probs_dropout_prob=config.dropout,
        )
        hidden_size = self.bert.config.hidden_size
        self.pooling = AttentivePooling(hidden_size, config.attn_hidden)
        self.head = OrdinalCornHead(hidden_size, num_classes, config.dropout)

    def head_parameters(self):
        return list(self.pooling.parameters()) + list(self.head.parameters())

    def forward(self, input_ids, attention_mask):
        hidden_states = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = self.pooling(hidden_states, attention_mask)
        return self.head(pooled)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, loader, device, config):
    model.eval()
    all_preds, all_labels, all_bands = [], [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
            logits = model(input_ids, attention_mask)
        preds = corn_predict(logits.float())
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(batch["labels"].tolist())
        all_bands.extend(batch["bands"])
        del batch, input_ids, attention_mask, logits, preds
    overall = compute_overall_metrics(all_labels, all_preds)
    per_band = compute_per_band_metrics(all_labels, all_preds, all_bands)
    cm_str, cm_list = format_confusion_matrix(all_labels, all_preds)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "overall": overall,
        "per_band": per_band,
        "confusion_matrix": cm_list,
        "confusion_matrix_str": cm_str,
    }


# --------------------------------------------------------------------------- #
# Smoke test + OOM fallback (chi can giam batch_size, khong co truc "do dai" nhu audio)
# --------------------------------------------------------------------------- #
def try_smoke_test(config: Config, splits, tokenizer, device, logger):
    train_small = splits["train"].iloc[: config.smoke_test_batches * config.batch_size].reset_index(drop=True)
    val_small = splits["val"].iloc[: config.batch_size].reset_index(drop=True)
    if len(train_small) == 0 or len(val_small) == 0:
        raise RuntimeError("Khong du du lieu de chay smoke test.")

    train_loader = build_loader(train_small, config, train=True, tokenizer=tokenizer)
    val_loader = build_loader(val_small, config, train=False, tokenizer=tokenizer)

    model = TextBertModel(config, NUM_CLASSES).to(device)
    class_weights = compute_class_weights(splits["train"]["cefr_ordinal"].values, NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.head_parameters(), "lr": config.lr_head},
            {"params": model.bert.parameters(), "lr": config.lr_bert},
        ],
        weight_decay=config.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config.fp16 and device.type == "cuda")

    model.train()
    for batch in train_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
            logits = model(input_ids, attention_mask)
            loss = corn_loss(logits, labels, class_weights, NUM_CLASSES)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    evaluate(model, val_loader, device, config)

    del model, optimizer, scaler, train_loader, val_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    logger.info(f"Smoke test OK voi batch_size={config.batch_size}")


def find_working_config(config: Config, splits, tokenizer, device, logger) -> Config:
    working = deepcopy(config)
    effective_batch_target = working.batch_size * working.grad_accum_steps
    while True:
        try:
            try_smoke_test(working, splits, tokenizer, device, logger)
            return working
        except torch.cuda.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if working.batch_size > 1:
                working.batch_size = max(1, working.batch_size // 2)
                working.grad_accum_steps = max(1, round(effective_batch_target / working.batch_size))
                logger.warning(f"OOM trong smoke test -> giam batch_size xuong {working.batch_size}, "
                                f"grad_accum_steps={working.grad_accum_steps}")
            else:
                raise RuntimeError("Khong tim duoc batch_size an toan ngay ca voi batch_size=1")


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(config: Config, splits, tokenizer, device, logger, output_dir: Path):
    train_loader = build_loader(splits["train"], config, train=True, tokenizer=tokenizer)
    val_loader = build_loader(splits["val"], config, train=False, tokenizer=tokenizer)
    test_loader = build_loader(splits["test"], config, train=False, tokenizer=tokenizer)

    model = TextBertModel(config, NUM_CLASSES).to(device)
    class_weights = compute_class_weights(splits["train"]["cefr_ordinal"].values, NUM_CLASSES).to(device)
    logger.info(f"Class weights (A2_0,B1_1,B1_2,B2_0): {class_weights.tolist()}")

    optimizer = torch.optim.AdamW(
        [
            {"params": model.head_parameters(), "lr": config.lr_head},
            {"params": model.bert.parameters(), "lr": config.lr_bert},
        ],
        weight_decay=config.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config.fp16 and device.type == "cuda")

    best_qwk = -float("inf")
    best_epoch = -1
    epochs_without_improve = 0
    history = []

    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = output_dir / "best_model.pt"

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        running_loss = 0.0
        n_steps = 0
        pending_grads = False
        optimizer.zero_grad()

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{config.max_epochs}",
            file=sys.stdout,
            dynamic_ncols=True,
            leave=False,
        )
        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
                logits = model(input_ids, attention_mask)
                loss = corn_loss(logits, labels, class_weights, NUM_CLASSES) / config.grad_accum_steps

            scaler.scale(loss).backward()
            batch_loss = loss.item() * config.grad_accum_steps
            running_loss += batch_loss
            n_steps += 1
            pending_grads = True
            pbar.set_postfix(loss=f"{batch_loss:.4f}", avg_loss=f"{running_loss / n_steps:.4f}")

            if (step + 1) % config.grad_accum_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                pending_grads = False

            del batch, input_ids, attention_mask, labels, logits, loss
            if (step + 1) % 100 == 0:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        pbar.close()
        del pbar

        if pending_grads:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        avg_train_loss = running_loss / max(1, n_steps)
        val_result = evaluate(model, val_loader, device, config)
        val_qwk = val_result["overall"]["qwk"]

        logger.info(f"Epoch {epoch}/{config.max_epochs} | train_loss={avg_train_loss:.4f} | "
                     f"val_qwk={val_qwk:.4f} | val_macro_acc={val_result['overall']['macro_accuracy']:.4f} | "
                     f"val_adjacent_acc={val_result['overall']['adjacent_accuracy']:.4f}")
        history.append({"epoch": epoch, "train_loss": avg_train_loss, "val_overall": val_result["overall"]})

        if val_qwk > best_qwk:
            best_qwk = val_qwk
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save({"model_state_dict": model.state_dict(), "config": asdict(config), "epoch": epoch},
                       best_ckpt_path)
            logger.info(f"  -> Checkpoint moi tot nhat (val_qwk={val_qwk:.4f}), da luu vao {best_ckpt_path}")
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= config.patience:
                logger.info(f"Early stopping tai epoch {epoch} (khong cai thien sau {config.patience} epoch).")
                break

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    checkpoint = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info(f"Da nap lai checkpoint tot nhat (epoch {checkpoint['epoch']}) de danh gia cuoi cung.")

    val_final = evaluate(model, val_loader, device, config)
    test_final = evaluate(model, test_loader, device, config)

    return {
        "best_epoch": best_epoch,
        "best_val_qwk": best_qwk,
        "history": history,
        "val": val_final,
        "test": test_final,
    }


def print_report(name, result):
    print(f"\n=== Ket qua tren {name} ===", flush=True)
    for k, v in result["overall"].items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}", flush=True)
    print(f"\nBang metric theo band ({name}):", flush=True)
    print(format_per_band_table(result["per_band"]), flush=True)
    print(f"\nConfusion matrix ({name}):", flush=True)
    print(result["confusion_matrix_str"], flush=True)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build_logger(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train_text_bert")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    file_handler = logging.FileHandler(output_dir / "train.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)
    return logger


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Train text-only ASA (BERT + CORN ordinal head)")
    default = Config()
    for field_name, field_value in asdict(default).items():
        arg_type = type(field_value)
        if arg_type is bool:
            parser.add_argument(f"--{field_name}", type=lambda v: v.lower() in ("1", "true", "yes"),
                                 default=field_value)
        else:
            parser.add_argument(f"--{field_name}", type=arg_type, default=field_value)
    args = parser.parse_args()
    return Config(**vars(args))


def main():
    config = parse_args()
    output_dir = Path(config.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    logger = build_logger(output_dir)
    set_seed(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    splits = load_splits(logger)
    if config.debug_max_samples > 0:
        for name in splits:
            splits[name] = splits[name].iloc[: config.debug_max_samples].reset_index(drop=True)
        logger.info(f"[DEBUG] Gioi han moi split toi da {config.debug_max_samples} mau.")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    logger.info("Chay smoke test truoc khi train full...")
    config = find_working_config(config, splits, tokenizer, device, logger)
    logger.info(f"Cau hinh cuoi cung: {asdict(config)}")

    result = train(config, splits, tokenizer, device, logger, output_dir)

    print_report("VAL", result["val"])
    print_report("TEST", result["test"])

    output = {
        "config": asdict(config),
        "best_epoch": result["best_epoch"],
        "best_val_qwk": result["best_val_qwk"],
        "history": result["history"],
        "val_metrics": result["val"]["overall"],
        "val_per_band": result["val"]["per_band"],
        "val_confusion_matrix": result["val"]["confusion_matrix"],
        "test_metrics": result["test"]["overall"],
        "test_per_band": result["test"]["per_band"],
        "test_confusion_matrix": result["test"]["confusion_matrix"],
    }
    results_path = output_dir / "results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    logger.info(f"Da ghi ket qua vao {results_path}")


if __name__ == "__main__":
    main()
