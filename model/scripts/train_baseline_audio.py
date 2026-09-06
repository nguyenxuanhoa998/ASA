"""
Baseline audio-only ASA (Automated Speaking Assessment) cho ICNALE SM.
wav2vec2-base (dong bang CNN + transformer) + attentive pooling + CORN ordinal head + class reweighting.
Danh gia speaker-disjoint tren split co san trong model/metadata.csv (khong chia lai).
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
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METADATA_CSV = PROJECT_ROOT / "model" / "metadata.csv"

CEFR_BANDS = ["A2_0", "B1_1", "B1_2", "B2_0"]
NUM_CLASSES = len(CEFR_BANDS)
AUDIO_SECONDS_FALLBACK = [45.0, 40.0, 30.0]  # thang giam khi OOM sau khi da giam batch_size xuong 1


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    model_name: str = "facebook/wav2vec2-base"
    unfreeze_top_n_layers: int = 0  # 0 = toan bo transformer dong bang; N>0 mo khoa N lop tren cung
    max_audio_seconds: float = 30.0
    sampling_rate: int = 16000
    batch_size: int = 4
    grad_accum_steps: int = 6  # effective batch ~= batch_size * grad_accum_steps
    lr_head: float = 1e-4
    lr_encoder: float = 1e-5
    weight_decay: float = 0.01
    max_epochs: int = 30
    patience: int = 6
    seed: int = 42
    fp16: bool = True
    gradient_checkpointing: bool = True
    num_workers: int = 0  # 0 = khong dung multiprocessing worker (an toan RAM tren May Windows RAM han che)
    attn_hidden: int = 256
    dropout: float = 0.1
    smoke_test_batches: int = 2
    debug_max_samples: int = 0  # 0 = dung toan bo du lieu; >0 chi de test nhanh pipeline
    output_dir: str = "model/experiments/baseline_audio"  # tuong doi so voi project root (hoac duong dan tuyet doi)

    # --- Data augmentation (chi ap dung khi train, tat khi eval) ---
    augment: bool = False
    spec_augment_time_prob: float = 0.08
    spec_augment_time_length: int = 10
    spec_augment_feature_prob: float = 0.08
    spec_augment_feature_length: int = 64
    noise_prob: float = 0.3
    noise_std: float = 0.005
    speed_perturb_prob: float = 0.3
    speed_perturb_range: float = 0.1  # +-10%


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
    df = pd.read_csv(METADATA_CSV, dtype={"student_id": str})
    df["is_native"] = df["is_native"].astype(str).str.strip() == "True"
    df = df[~df["is_native"]].copy()
    df["cefr_ordinal"] = df["cefr_ordinal"].astype(int)

    exists_mask = df["audio_path"].apply(lambda p: (PROJECT_ROOT / p).exists())
    n_missing = (~exists_mask).sum()
    if n_missing:
        logger.warning(f"Bo {n_missing} dong thieu file audio.")
    df = df[exists_mask].copy()

    splits = {}
    for name in ("train", "val", "test"):
        splits[name] = df[df["split"] == name].reset_index(drop=True)
        logger.info(f"Split {name}: {len(splits[name])} mau")
    return splits


def crop_or_pad(wav: np.ndarray, max_samples: int, random_crop: bool) -> np.ndarray:
    n = len(wav)
    if n > max_samples:
        start = random.randint(0, n - max_samples) if random_crop else (n - max_samples) // 2
        wav = wav[start:start + max_samples]
    elif n < max_samples:
        wav = np.pad(wav, (0, max_samples - n))
    return wav


def apply_speed_perturb(wav: np.ndarray, rate: float) -> np.ndarray:
    """Thay doi toc do (va cao do) bang resample tuyen tinh don gian, khong can librosa/torchaudio."""
    if rate == 1.0 or len(wav) < 2:
        return wav
    n_old = len(wav)
    n_new = max(1, int(round(n_old / rate)))
    old_idx = np.linspace(0, n_old - 1, num=n_old)
    new_idx = np.linspace(0, n_old - 1, num=n_new)
    return np.interp(new_idx, old_idx, wav).astype(np.float32)


def apply_waveform_augment(wav: np.ndarray, config: "Config") -> np.ndarray:
    """Speed perturbation +-X% va nhieu Gaussian nhe, chi goi khi train va config.augment=True."""
    if random.random() < config.speed_perturb_prob:
        rate = random.uniform(1 - config.speed_perturb_range, 1 + config.speed_perturb_range)
        wav = apply_speed_perturb(wav, rate)
    if random.random() < config.noise_prob:
        noise = np.random.randn(len(wav)).astype(np.float32) * config.noise_std
        wav = wav + noise
    return wav


class ICNALEAudioDataset(Dataset):
    def __init__(self, df: pd.DataFrame, config: Config, train: bool):
        self.rows = df.reset_index(drop=True)
        self.max_samples = int(config.max_audio_seconds * config.sampling_rate)
        self.train = train
        self.config = config

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        wav, _ = sf.read(str(PROJECT_ROOT / row["audio_path"]), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if self.train and self.config.augment:
            wav = apply_waveform_augment(wav, self.config)
        wav = crop_or_pad(wav, self.max_samples, random_crop=self.train)
        return {
            "waveform": wav,
            "label": int(row["cefr_ordinal"]),
            "band": row["cefr"],
            "id": row["id"],
        }


class Collator:
    """Class-based (thay vi closure) de pickle duoc khi DataLoader dung num_workers>0 tren Windows."""

    def __init__(self, feature_extractor: Wav2Vec2FeatureExtractor):
        self.feature_extractor = feature_extractor

    def __call__(self, batch):
        waveforms = [b["waveform"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        processed = self.feature_extractor(
            waveforms,
            sampling_rate=self.feature_extractor.sampling_rate,
            padding="longest",
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_values": processed["input_values"],
            "attention_mask": processed["attention_mask"],
            "labels": labels,
            "bands": [b["band"] for b in batch],
            "ids": [b["id"] for b in batch],
        }


def build_loader(df, config, train, feature_extractor):
    ds = ICNALEAudioDataset(df, config, train=train)
    return DataLoader(
        ds,
        batch_size=config.batch_size,
        shuffle=train,
        num_workers=config.num_workers,
        collate_fn=Collator(feature_extractor),
        drop_last=False,
    )


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class AttentivePooling(nn.Module):
    def __init__(self, hidden_size, attn_hidden):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1),
        )

    def forward(self, hidden_states, mask):
        scores = self.proj(hidden_states).squeeze(-1)
        scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        pooled = torch.bmm(weights.unsqueeze(1), hidden_states).squeeze(1)
        return pooled


class OrdinalCornHead(nn.Module):
    def __init__(self, hidden_size, num_classes, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes - 1),
        )

    def forward(self, x):
        return self.net(x)


class ASAAudioModel(nn.Module):
    def __init__(self, config: Config, num_classes: int):
        super().__init__()
        self.config = config
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(config.model_name)
        self.wav2vec2.freeze_feature_encoder()
        self._apply_layer_freezing(config.unfreeze_top_n_layers)

        if config.augment:
            # SpecAugment tich hop san cua HF: ap dung tren hidden_states (sau feature_projection,
            # truoc encoder), tu dong CHI bat khi model.training=True (xem Wav2Vec2Model._mask_hidden_states).
            self.wav2vec2.config.apply_spec_augment = True
            self.wav2vec2.config.mask_time_prob = config.spec_augment_time_prob
            self.wav2vec2.config.mask_time_length = config.spec_augment_time_length
            self.wav2vec2.config.mask_feature_prob = config.spec_augment_feature_prob
            self.wav2vec2.config.mask_feature_length = config.spec_augment_feature_length

        # transformers moi mac dinh gradient_checkpointing=True ngay tu from_pretrained() -> phai
        # TAT tuong minh khi encoder dong bang de tranh tinh toan thua/loi trong duong no_grad.
        if config.gradient_checkpointing and config.unfreeze_top_n_layers > 0:
            self.wav2vec2.gradient_checkpointing_enable()
        else:
            self.wav2vec2.gradient_checkpointing_disable()

        hidden_size = self.wav2vec2.config.hidden_size
        self.pooling = AttentivePooling(hidden_size, config.attn_hidden)
        self.head = OrdinalCornHead(hidden_size, num_classes, config.dropout)

    def _apply_layer_freezing(self, unfreeze_top_n):
        for p in self.wav2vec2.encoder.parameters():
            p.requires_grad = False
        for p in self.wav2vec2.feature_projection.parameters():
            p.requires_grad = False
        if unfreeze_top_n > 0:
            for layer in self.wav2vec2.encoder.layers[-unfreeze_top_n:]:
                for p in layer.parameters():
                    p.requires_grad = True

    @property
    def encoder_frozen(self):
        return self.config.unfreeze_top_n_layers == 0

    def encoder_trainable_parameters(self):
        return [p for p in self.wav2vec2.parameters() if p.requires_grad]

    def head_parameters(self):
        return list(self.pooling.parameters()) + list(self.head.parameters())

    def forward(self, input_values, attention_mask):
        if self.encoder_frozen:
            with torch.no_grad():
                hidden_states = self.wav2vec2(input_values, attention_mask=attention_mask).last_hidden_state
        else:
            hidden_states = self.wav2vec2(input_values, attention_mask=attention_mask).last_hidden_state

        feat_mask = self.wav2vec2._get_feature_vector_attention_mask(hidden_states.shape[1], attention_mask)
        pooled = self.pooling(hidden_states, feat_mask)
        return self.head(pooled)


# --------------------------------------------------------------------------- #
# CORN ordinal loss / prediction
# --------------------------------------------------------------------------- #
def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def corn_loss(logits: torch.Tensor, labels: torch.Tensor, class_weights: torch.Tensor, num_classes: int):
    total_loss = logits.new_zeros(())
    total_weight = logits.new_zeros(())
    for k in range(num_classes - 1):
        mask = labels > (k - 1)  # dieu kien y >= k
        if mask.sum() == 0:
            continue
        task_logits = logits[mask, k]
        task_targets = (labels[mask] > k).float()
        w = class_weights[labels[mask]]
        log_sig = F.logsigmoid(task_logits)
        log_one_minus_sig = log_sig - task_logits
        per_sample = -(task_targets * log_sig + (1 - task_targets) * log_one_minus_sig)
        total_loss = total_loss + (w * per_sample).sum()
        total_weight = total_weight + w.sum()
    return total_loss / total_weight.clamp(min=1e-8)


def corn_predict(logits: torch.Tensor):
    probs = torch.sigmoid(logits)
    cum_probs = torch.cumprod(probs, dim=1)  # P(y > k) qua chain rule
    preds = (cum_probs > 0.5).sum(dim=1)
    return preds.long()


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_overall_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(set(y_true.tolist())) > 1 and len(set(y_pred.tolist())) > 1:
        pcc = float(pearsonr(y_true, y_pred)[0])
    else:
        pcc = float("nan")
    return {
        "pcc": pcc,
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "macro_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "adjacent_accuracy": float(np.mean(np.abs(y_true - y_pred) <= 1)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=list(range(NUM_CLASSES)))),
    }


def compute_per_band_metrics(y_true, y_pred, bands):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    bands = np.asarray(bands)
    rows = []
    for band in CEFR_BANDS:
        idx = bands == band
        if idx.sum() == 0:
            continue
        yt, yp = y_true[idx], y_pred[idx]
        rows.append({
            "band": band,
            "n": int(idx.sum()),
            "accuracy": float(np.mean(yt == yp)),
            "adjacent_accuracy": float(np.mean(np.abs(yt - yp) <= 1)),
            "rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
        })
    return rows


def format_per_band_table(rows):
    header = f"{'band':<8}{'n':>6}{'accuracy':>10}{'adj_acc':>10}{'rmse':>8}"
    lines = [header]
    for r in rows:
        lines.append(f"{r['band']:<8}{r['n']:>6}{r['accuracy']:>10.3f}{r['adjacent_accuracy']:>10.3f}{r['rmse']:>8.3f}")
    return "\n".join(lines)


def format_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    header = f"{'true\\pred':<10}" + "".join(f"{b:>8}" for b in CEFR_BANDS)
    lines = [header]
    for i, band in enumerate(CEFR_BANDS):
        lines.append(f"{band:<10}" + "".join(f"{cm[i][j]:>8}" for j in range(NUM_CLASSES)))
    return "\n".join(lines), cm.tolist()


@torch.no_grad()
def evaluate(model, loader, device, config):
    model.eval()
    all_preds, all_labels, all_bands = [], [], []
    for batch in loader:
        input_values = batch["input_values"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
            logits = model(input_values, attention_mask)
        preds = corn_predict(logits.float())
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(batch["labels"].tolist())
        all_bands.extend(batch["bands"])
        del batch, input_values, attention_mask, logits, preds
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
# Smoke test + OOM fallback
# --------------------------------------------------------------------------- #
def try_smoke_test(config: Config, splits, feature_extractor, device, logger):
    train_small = splits["train"].iloc[: config.smoke_test_batches * config.batch_size].reset_index(drop=True)
    val_small = splits["val"].iloc[: config.batch_size].reset_index(drop=True)
    if len(train_small) == 0 or len(val_small) == 0:
        raise RuntimeError("Khong du du lieu de chay smoke test.")

    train_loader = build_loader(train_small, config, train=True, feature_extractor=feature_extractor)
    val_loader = build_loader(val_small, config, train=False, feature_extractor=feature_extractor)

    model = ASAAudioModel(config, NUM_CLASSES).to(device)
    class_weights = compute_class_weights(splits["train"]["cefr_ordinal"].values, NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.head_parameters(), "lr": config.lr_head},
            {"params": model.encoder_trainable_parameters(), "lr": config.lr_encoder},
        ],
        weight_decay=config.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config.fp16 and device.type == "cuda")

    model.train()
    for batch in train_loader:
        input_values = batch["input_values"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
            logits = model(input_values, attention_mask)
            loss = corn_loss(logits, labels, class_weights, NUM_CLASSES)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    evaluate(model, val_loader, device, config)

    del model, optimizer, scaler, train_loader, val_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    logger.info(f"Smoke test OK voi batch_size={config.batch_size}, max_audio_seconds={config.max_audio_seconds}")


def find_working_config(config: Config, splits, feature_extractor, device, logger) -> Config:
    working = deepcopy(config)
    effective_batch_target = working.batch_size * working.grad_accum_steps
    while True:
        try:
            try_smoke_test(working, splits, feature_extractor, device, logger)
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
                next_values = [v for v in AUDIO_SECONDS_FALLBACK if v < working.max_audio_seconds]
                if next_values:
                    working.max_audio_seconds = max(next_values)
                    logger.warning(f"OOM trong smoke test -> giam max_audio_seconds xuong {working.max_audio_seconds}")
                else:
                    raise RuntimeError(
                        f"Khong tim duoc cau hinh tranh OOM ngay ca voi batch_size=1 va "
                        f"max_audio_seconds={min(AUDIO_SECONDS_FALLBACK)}s"
                    )


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(config: Config, splits, feature_extractor, device, logger, output_dir: Path):
    train_loader = build_loader(splits["train"], config, train=True, feature_extractor=feature_extractor)
    val_loader = build_loader(splits["val"], config, train=False, feature_extractor=feature_extractor)
    test_loader = build_loader(splits["test"], config, train=False, feature_extractor=feature_extractor)

    model = ASAAudioModel(config, NUM_CLASSES).to(device)
    class_weights = compute_class_weights(splits["train"]["cefr_ordinal"].values, NUM_CLASSES).to(device)
    logger.info(f"Class weights (A2_0,B1_1,B1_2,B2_0): {class_weights.tolist()}")

    optimizer = torch.optim.AdamW(
        [
            {"params": model.head_parameters(), "lr": config.lr_head},
            {"params": model.encoder_trainable_parameters(), "lr": config.lr_encoder},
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
            input_values = batch["input_values"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
                logits = model(input_values, attention_mask)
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

            # giai phong tham chieu toi tensor/graph cua batch nay ngay, tranh tich tu qua nhieu step
            del batch, input_values, attention_mask, labels, logits, loss

            if (step + 1) % 100 == 0:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        pbar.close()
        del pbar

        # flush gradient con lai cuoi epoch (chi khi n_steps khong chia het cho grad_accum_steps)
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

        # don RAM/VRAM cuoi moi epoch, tranh tich tu qua nhieu epoch dai (nguyen nhan MemoryError truoc do)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # danh gia cuoi cung bang checkpoint tot nhat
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
    logger = logging.getLogger("train_baseline_audio")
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
    parser = argparse.ArgumentParser(description="Train baseline audio-only ASA (wav2vec2 + CORN ordinal head)")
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

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(config.model_name)

    logger.info("Chay smoke test truoc khi train full...")
    config = find_working_config(config, splits, feature_extractor, device, logger)
    logger.info(f"Cau hinh cuoi cung: {asdict(config)}")

    result = train(config, splits, feature_extractor, device, logger, output_dir)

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
