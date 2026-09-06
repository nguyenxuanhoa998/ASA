"""
Giai doan 3 - Buoc 3: multimodal fusion (audio wav2vec2 + text BERT tren whisper_transcript) qua
cross-modal attention -> CORN ordinal head + class reweighting -> du doan CEFR.

Hai tang cau hinh de an toan VRAM (6GB):
  Tier 1 (uu tien): chay dong thoi wav2vec2 + BERT (mac dinh dong bang ca hai encoder, chi train
    module fusion), fp16 + gradient checkpointing (khi co unfreeze) + batch nho, tu do smoke test.
  Tier 2 (fallback neu Tier 1 OOM ngay ca voi batch_size=1): dong bang encoder hoan toan, trich
    xuat truoc frame features (audio) + token features (text) cho toan bo du lieu, luu ra dia
    (fp16), roi chi train module fusion + head tren dac trung da cache - rat nhe VRAM.

Tai su dung cac ham/lop thuan tu train_baseline_audio.py: AttentivePooling, OrdinalCornHead,
corn_loss, corn_predict, compute_class_weights, cac ham metric/format, crop_or_pad.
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
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2Model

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
    crop_or_pad,
    format_confusion_matrix,
    format_per_band_table,
)

METADATA_CSV = PROJECT_ROOT / "model" / "metadata_whisper.csv"
AUDIO_SECONDS_FALLBACK = [45.0, 30.0]


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    audio_model_name: str = "facebook/wav2vec2-base"
    text_model_name: str = "bert-base-uncased"
    audio_checkpoint: str = "model/experiments/baseline_audio_ft_aug/best_model.pt"
    text_checkpoint: str = "model/experiments/text_bert/best_model.pt"

    max_audio_seconds: float = 60.0
    sampling_rate: int = 16000
    max_text_length: int = 512

    unfreeze_audio_top_n: int = 0  # 0 = wav2vec2 dong bang hoan toan
    unfreeze_text_top_n: int = 0  # 0 = BERT dong bang hoan toan

    batch_size: int = 2
    grad_accum_steps: int = 8  # effective batch ~= batch_size * grad_accum_steps
    lr_head: float = 1e-4
    lr_encoder: float = 1e-5
    weight_decay: float = 0.05
    dropout: float = 0.3
    attn_hidden: int = 256
    num_heads: int = 8

    max_epochs: int = 30
    patience: int = 5
    seed: int = 42
    fp16: bool = True
    gradient_checkpointing: bool = True
    num_workers: int = 0
    smoke_test_batches: int = 2
    debug_max_samples: int = 0
    output_dir: str = "model/experiments/multimodal_fusion"

    feature_cache_mode: bool = False  # tu dong bat neu Tier 1 OOM; co the ep bang tay de test
    force_feature_cache: bool = False  # co: ep dung Tier 2 ngay tu dau (debug)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- #
# Data (Tier 1 - joint: audio waveform + text tu dong xu ly)
# --------------------------------------------------------------------------- #
def load_splits(logger):
    df = pd.read_csv(METADATA_CSV, dtype={"student_id": str}, keep_default_na=False, na_values=[""])
    df["is_native"] = df["is_native"].astype(str).str.strip() == "True"
    df = df[~df["is_native"]].copy()
    df["cefr_ordinal"] = df["cefr_ordinal"].astype(int)
    df["whisper_transcript"] = df["whisper_transcript"].fillna("").astype(str)

    splits = {}
    for name in ("train", "val", "test"):
        splits[name] = df[df["split"] == name].reset_index(drop=True)
        logger.info(f"Split {name}: {len(splits[name])} mau")
    return splits


class ICNALEMultimodalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, config: Config, train: bool):
        self.rows = df.reset_index(drop=True)
        self.max_samples = int(config.max_audio_seconds * config.sampling_rate)
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        wav, _ = sf.read(str(PROJECT_ROOT / row["audio_path"]), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = crop_or_pad(wav, self.max_samples, random_crop=self.train)
        return {
            "waveform": wav,
            "text": row["whisper_transcript"],
            "label": int(row["cefr_ordinal"]),
            "band": row["cefr"],
            "id": row["id"],
        }


class MultimodalCollator:
    def __init__(self, feature_extractor: Wav2Vec2FeatureExtractor, tokenizer, max_text_length: int):
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer
        self.max_text_length = max_text_length

    def __call__(self, batch):
        waveforms = [b["waveform"] for b in batch]
        texts = [b["text"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        audio_proc = self.feature_extractor(
            waveforms, sampling_rate=self.feature_extractor.sampling_rate,
            padding="longest", return_attention_mask=True, return_tensors="pt",
        )
        text_proc = self.tokenizer(
            texts, padding="longest", truncation=True, max_length=self.max_text_length, return_tensors="pt",
        )
        return {
            "audio_input_values": audio_proc["input_values"],
            "audio_attention_mask": audio_proc["attention_mask"],
            "text_input_ids": text_proc["input_ids"],
            "text_attention_mask": text_proc["attention_mask"],
            "labels": labels,
            "bands": [b["band"] for b in batch],
            "ids": [b["id"] for b in batch],
        }


def build_joint_loader(df, config: Config, train: bool, feature_extractor, tokenizer):
    ds = ICNALEMultimodalDataset(df, config, train=train)
    return DataLoader(
        ds, batch_size=config.batch_size, shuffle=train, num_workers=config.num_workers,
        collate_fn=MultimodalCollator(feature_extractor, tokenizer, config.max_text_length),
        drop_last=False,
    )


# --------------------------------------------------------------------------- #
# Data (Tier 2 - dac trung da cache san tren dia)
# --------------------------------------------------------------------------- #
class CachedFeatureDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cache_dir: Path):
        self.ids = df["id"].tolist()
        self.cache_dir = cache_dir

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        return torch.load(self.cache_dir / f"{self.ids[idx]}.pt", weights_only=False)


class CachedFeatureCollator:
    def __call__(self, batch):
        return {
            "audio_hidden": torch.stack([b["audio_hidden"] for b in batch]).float(),
            "audio_mask": torch.stack([b["audio_mask"] for b in batch]),
            "text_hidden": torch.stack([b["text_hidden"] for b in batch]).float(),
            "text_mask": torch.stack([b["text_mask"] for b in batch]),
            "labels": torch.tensor([b["label"] for b in batch], dtype=torch.long),
            "bands": [b["band"] for b in batch],
            "ids": [b["id"] for b in batch],
        }


def build_cached_loader(df, config: Config, train: bool, cache_dir: Path):
    ds = CachedFeatureDataset(df, cache_dir)
    return DataLoader(
        ds, batch_size=max(config.batch_size, 8), shuffle=train, num_workers=config.num_workers,
        collate_fn=CachedFeatureCollator(), drop_last=False,
    )


# --------------------------------------------------------------------------- #
# Warm-start tu checkpoint da train rieng le
# --------------------------------------------------------------------------- #
def load_pretrained_submodule(target_module, checkpoint_path: Path, prefix: str, logger, strict=True):
    if not checkpoint_path.exists():
        logger.warning(f"Khong tim thay checkpoint {checkpoint_path}, dung trong so pretrained goc.")
        return False
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    sub_sd = {k[len(prefix) + 1:]: v for k, v in sd.items() if k.startswith(prefix + ".")}
    try:
        target_module.load_state_dict(sub_sd, strict=strict)
        logger.info(f"Da nap '{prefix}' tu {checkpoint_path} (epoch {ckpt.get('epoch')}).")
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Khong nap duoc '{prefix}' tu {checkpoint_path}: {e}")
        return False


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class CrossModalAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, dropout):
        super().__init__()
        self.a2t = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.t2a = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.audio_norm = nn.LayerNorm(hidden_size)
        self.text_norm = nn.LayerNorm(hidden_size)

    def forward(self, audio_h, audio_mask, text_h, text_mask):
        audio_kpm = audio_mask == 0  # True = vi tri padding (can bo qua trong attention)
        text_kpm = text_mask == 0
        audio_ctx, _ = self.a2t(audio_h, text_h, text_h, key_padding_mask=text_kpm)
        audio_fused = self.audio_norm(audio_h + audio_ctx)
        text_ctx, _ = self.t2a(text_h, audio_h, audio_h, key_padding_mask=audio_kpm)
        text_fused = self.text_norm(text_h + text_ctx)
        return audio_fused, text_fused


class FusionCore(nn.Module):
    """Cross-modal attention + pooling + head. Dung chung cho ca Tier 1 (dac trung tuoi) va Tier 2
    (dac trung da cache) vi chi can [B,T,H] hidden states + mask, khong quan tam nguon goc."""

    def __init__(self, hidden_size, attn_hidden, num_heads, num_classes, dropout):
        super().__init__()
        self.cross_attn = CrossModalAttention(hidden_size, num_heads, dropout)
        self.audio_pooling = AttentivePooling(hidden_size, attn_hidden)
        self.text_pooling = AttentivePooling(hidden_size, attn_hidden)
        self.fusion_proj = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head = OrdinalCornHead(hidden_size, num_classes, dropout)

    def forward(self, audio_h, audio_mask, text_h, text_mask):
        audio_fused, text_fused = self.cross_attn(audio_h, audio_mask, text_h, text_mask)
        audio_pooled = self.audio_pooling(audio_fused, audio_mask)
        text_pooled = self.text_pooling(text_fused, text_mask)
        combined = self.fusion_proj(torch.cat([audio_pooled, text_pooled], dim=-1))
        return self.head(combined)


class JointFusionModel(nn.Module):
    def __init__(self, config: Config, num_classes: int, logger):
        super().__init__()
        self.config = config
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(config.audio_model_name)
        self.wav2vec2.freeze_feature_encoder()
        self._freeze_wav2vec2(config.unfreeze_audio_top_n)

        self.bert = AutoModel.from_pretrained(config.text_model_name)
        self._freeze_bert(config.unfreeze_text_top_n)

        # transformers moi mac dinh gradient_checkpointing=True ngay tu from_pretrained() -> phai
        # TAT tuong minh khi encoder dong bang de tranh tinh toan thua/loi trong duong no_grad.
        if config.gradient_checkpointing and config.unfreeze_audio_top_n > 0:
            self.wav2vec2.gradient_checkpointing_enable()
        else:
            self.wav2vec2.gradient_checkpointing_disable()
        if config.gradient_checkpointing and config.unfreeze_text_top_n > 0:
            self.bert.gradient_checkpointing_enable()
        else:
            self.bert.gradient_checkpointing_disable()

        hidden_size = self.wav2vec2.config.hidden_size
        self.fusion = FusionCore(hidden_size, config.attn_hidden, config.num_heads, num_classes, config.dropout)

        load_pretrained_submodule(self.wav2vec2, PROJECT_ROOT / config.audio_checkpoint, "wav2vec2", logger)
        load_pretrained_submodule(self.bert, PROJECT_ROOT / config.text_checkpoint, "bert", logger)
        load_pretrained_submodule(self.fusion.audio_pooling, PROJECT_ROOT / config.audio_checkpoint, "pooling",
                                   logger, strict=True)
        load_pretrained_submodule(self.fusion.text_pooling, PROJECT_ROOT / config.text_checkpoint, "pooling",
                                   logger, strict=True)

    def _freeze_wav2vec2(self, n):
        for p in self.wav2vec2.encoder.parameters():
            p.requires_grad = False
        for p in self.wav2vec2.feature_projection.parameters():
            p.requires_grad = False
        if n > 0:
            for layer in self.wav2vec2.encoder.layers[-n:]:
                for p in layer.parameters():
                    p.requires_grad = True

    def _freeze_bert(self, n):
        for p in self.bert.parameters():
            p.requires_grad = False
        if n > 0:
            for layer in self.bert.encoder.layer[-n:]:
                for p in layer.parameters():
                    p.requires_grad = True

    @property
    def audio_frozen(self):
        return self.config.unfreeze_audio_top_n == 0

    @property
    def text_frozen(self):
        return self.config.unfreeze_text_top_n == 0

    def encode_audio(self, input_values, attention_mask):
        if self.audio_frozen:
            with torch.no_grad():
                out = self.wav2vec2(input_values, attention_mask=attention_mask)
        else:
            out = self.wav2vec2(input_values, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        feat_mask = self.wav2vec2._get_feature_vector_attention_mask(hidden.shape[1], attention_mask)
        return hidden, feat_mask

    def encode_text(self, input_ids, attention_mask):
        if self.text_frozen:
            with torch.no_grad():
                out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        else:
            out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state, attention_mask

    def forward(self, audio_input_values, audio_attention_mask, text_input_ids, text_attention_mask):
        audio_h, audio_mask = self.encode_audio(audio_input_values, audio_attention_mask)
        text_h, text_mask = self.encode_text(text_input_ids, text_attention_mask)
        return self.fusion(audio_h, audio_mask, text_h, text_mask)

    def encoder_trainable_parameters(self):
        params = [p for p in self.wav2vec2.parameters() if p.requires_grad]
        params += [p for p in self.bert.parameters() if p.requires_grad]
        return params

    def head_parameters(self):
        return list(self.fusion.parameters())


def joint_forward(model, batch, device, autocast_enabled):
    audio_input_values = batch["audio_input_values"].to(device)
    audio_attention_mask = batch["audio_attention_mask"].to(device)
    text_input_ids = batch["text_input_ids"].to(device)
    text_attention_mask = batch["text_attention_mask"].to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=autocast_enabled):
        logits = model(audio_input_values, audio_attention_mask, text_input_ids, text_attention_mask)
    return logits


def cached_forward(model, batch, device, autocast_enabled):
    audio_hidden = batch["audio_hidden"].to(device)
    audio_mask = batch["audio_mask"].to(device)
    text_hidden = batch["text_hidden"].to(device)
    text_mask = batch["text_mask"].to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=autocast_enabled):
        logits = model(audio_hidden, audio_mask, text_hidden, text_mask)
    return logits


# --------------------------------------------------------------------------- #
# Evaluation (dung chung Tier 1 / Tier 2 qua forward_fn)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, loader, device, config, forward_fn):
    model.eval()
    all_preds, all_labels, all_bands = [], [], []
    for batch in loader:
        logits = forward_fn(model, batch, device, config.fp16 and device.type == "cuda")
        preds = corn_predict(logits.float())
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(batch["labels"].tolist())
        all_bands.extend(batch["bands"])
        del batch, logits, preds
    overall = compute_overall_metrics(all_labels, all_preds)
    per_band = compute_per_band_metrics(all_labels, all_preds, all_bands)
    cm_str, cm_list = format_confusion_matrix(all_labels, all_preds)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"overall": overall, "per_band": per_band, "confusion_matrix": cm_list, "confusion_matrix_str": cm_str}


# --------------------------------------------------------------------------- #
# Tier 1: smoke test + tu dong dieu chinh / phat hien can chuyen Tier 2
# --------------------------------------------------------------------------- #
def try_joint_smoke_test(config: Config, splits, feature_extractor, tokenizer, device, logger):
    train_small = splits["train"].iloc[: config.smoke_test_batches * config.batch_size].reset_index(drop=True)
    val_small = splits["val"].iloc[: config.batch_size].reset_index(drop=True)
    if len(train_small) == 0 or len(val_small) == 0:
        raise RuntimeError("Khong du du lieu de chay smoke test.")

    train_loader = build_joint_loader(train_small, config, train=True, feature_extractor=feature_extractor,
                                       tokenizer=tokenizer)
    val_loader = build_joint_loader(val_small, config, train=False, feature_extractor=feature_extractor,
                                     tokenizer=tokenizer)

    model = JointFusionModel(config, NUM_CLASSES, logger).to(device)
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
        optimizer.zero_grad()
        logits = joint_forward(model, batch, device, config.fp16 and device.type == "cuda")
        loss = corn_loss(logits, batch["labels"].to(device), class_weights, NUM_CLASSES)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    evaluate(model, val_loader, device, config, joint_forward)

    del model, optimizer, scaler, train_loader, val_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    logger.info(f"[Tier 1] Smoke test OK voi batch_size={config.batch_size}, "
                f"max_audio_seconds={config.max_audio_seconds}")


def find_joint_working_config(config: Config, splits, feature_extractor, tokenizer, device, logger):
    """Tra ve (config, tier1_ok). Neu tier1_ok=False, script se chuyen sang Tier 2 (cache dac trung)."""
    if config.force_feature_cache:
        logger.info("[DEBUG] force_feature_cache=True -> bo qua Tier 1, dung Tier 2 luon.")
        return config, False

    working = deepcopy(config)
    effective_batch_target = working.batch_size * working.grad_accum_steps
    while True:
        try:
            try_joint_smoke_test(working, splits, feature_extractor, tokenizer, device, logger)
            return working, True
        except torch.cuda.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if working.batch_size > 1:
                working.batch_size = max(1, working.batch_size // 2)
                working.grad_accum_steps = max(1, round(effective_batch_target / working.batch_size))
                logger.warning(f"[Tier 1] OOM -> giam batch_size xuong {working.batch_size}, "
                                f"grad_accum_steps={working.grad_accum_steps}")
                continue
            next_vals = [v for v in AUDIO_SECONDS_FALLBACK if v < working.max_audio_seconds]
            if next_vals:
                working.max_audio_seconds = max(next_vals)
                logger.warning(f"[Tier 1] OOM -> giam max_audio_seconds xuong {working.max_audio_seconds}")
                continue
            logger.warning("[Tier 1] OOM ngay ca voi batch_size=1 va max_audio_seconds toi thieu -> "
                            "CHUYEN SANG TIER 2 (dong bang encoder hoan toan + cache dac trung ra dia).")
            return working, False


# --------------------------------------------------------------------------- #
# Tier 2: trich xuat + cache dac trung, roi chi train FusionCore
# --------------------------------------------------------------------------- #
def build_feature_cache(config: Config, splits, feature_extractor, tokenizer, device, cache_dir: Path, logger):
    cache_dir.mkdir(parents=True, exist_ok=True)

    wav2vec2 = Wav2Vec2Model.from_pretrained(config.audio_model_name).to(device).eval()
    wav2vec2.freeze_feature_encoder()
    bert = AutoModel.from_pretrained(config.text_model_name).to(device).eval()
    load_pretrained_submodule(wav2vec2, PROJECT_ROOT / config.audio_checkpoint, "wav2vec2", logger)
    load_pretrained_submodule(bert, PROJECT_ROOT / config.text_checkpoint, "bert", logger)
    for p in wav2vec2.parameters():
        p.requires_grad = False
    for p in bert.parameters():
        p.requires_grad = False

    all_rows = pd.concat([splits["train"], splits["val"], splits["test"]], ignore_index=True)
    max_samples = int(config.max_audio_seconds * config.sampling_rate)

    n_cached_already = sum(1 for r in all_rows.itertuples() if (cache_dir / f"{r.id}.pt").exists())
    logger.info(f"[Tier 2] Trich xuat + cache dac trung cho {len(all_rows)} mau vao {cache_dir} "
                f"({n_cached_already} da co san, se bo qua)...")

    pbar = tqdm(all_rows.itertuples(index=False), total=len(all_rows), file=sys.stdout, dynamic_ncols=True)
    with torch.no_grad():
        for i, row in enumerate(pbar):
            cache_path = cache_dir / f"{row.id}.pt"
            if cache_path.exists():
                continue

            wav, _ = sf.read(str(PROJECT_ROOT / row.audio_path), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = crop_or_pad(wav, max_samples, random_crop=False)
            audio_proc = feature_extractor([wav], sampling_rate=feature_extractor.sampling_rate,
                                            padding="longest", return_attention_mask=True, return_tensors="pt")
            audio_input_values = audio_proc["input_values"].to(device)
            audio_attn = audio_proc["attention_mask"].to(device)
            audio_out = wav2vec2(audio_input_values, attention_mask=audio_attn)
            audio_hidden = audio_out.last_hidden_state
            audio_feat_mask = wav2vec2._get_feature_vector_attention_mask(audio_hidden.shape[1], audio_attn)

            text = row.whisper_transcript if isinstance(row.whisper_transcript, str) else ""
            # padding="max_length" de moi mau co T co dinh -> stack truc tiep duoc khi train Tier 2
            text_proc = tokenizer([text], padding="max_length", truncation=True,
                                   max_length=config.max_text_length, return_tensors="pt")
            text_ids = text_proc["input_ids"].to(device)
            text_attn = text_proc["attention_mask"].to(device)
            text_hidden = bert(input_ids=text_ids, attention_mask=text_attn).last_hidden_state

            torch.save({
                "audio_hidden": audio_hidden.squeeze(0).half().cpu(),
                "audio_mask": audio_feat_mask.squeeze(0).cpu(),
                "text_hidden": text_hidden.squeeze(0).half().cpu(),
                "text_mask": text_attn.squeeze(0).cpu(),
                "label": int(row.cefr_ordinal),
                "band": row.cefr,
                "id": row.id,
            }, cache_path)

            del audio_proc, audio_input_values, audio_attn, audio_out, audio_hidden, audio_feat_mask
            del text_proc, text_ids, text_attn, text_hidden

            if (i + 1) % 100 == 0:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    pbar.close()

    del wav2vec2, bert
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    logger.info("[Tier 2] Da trich xuat xong toan bo dac trung.")


# --------------------------------------------------------------------------- #
# Training loop (dung chung cho Tier 1 / Tier 2 qua forward_fn + param_groups)
# --------------------------------------------------------------------------- #
def train(config: Config, model, param_groups, train_loader, val_loader, test_loader, forward_fn,
          class_weights, device, logger, output_dir: Path):
    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)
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

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.max_epochs}", file=sys.stdout,
                    dynamic_ncols=True, leave=False)
        for step, batch in enumerate(pbar):
            labels = batch["labels"].to(device)
            logits = forward_fn(model, batch, device, config.fp16 and device.type == "cuda")
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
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

            del batch, labels, logits, loss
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
        val_result = evaluate(model, val_loader, device, config, forward_fn)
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

    val_final = evaluate(model, val_loader, device, config, forward_fn)
    test_final = evaluate(model, test_loader, device, config, forward_fn)

    return {"best_epoch": best_epoch, "best_val_qwk": best_qwk, "history": history,
            "val": val_final, "test": test_final}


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
    logger = logging.getLogger("train_multimodal")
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
    parser = argparse.ArgumentParser(description="Train multimodal ASA (wav2vec2 + BERT cross-modal fusion)")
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

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(config.audio_model_name)
    tokenizer = AutoTokenizer.from_pretrained(config.text_model_name)

    logger.info("Chay smoke test Tier 1 (joint) truoc khi train full...")
    config, tier1_ok = find_joint_working_config(config, splits, feature_extractor, tokenizer, device, logger)
    logger.info(f"Cau hinh cuoi cung: {asdict(config)}")

    class_weights = compute_class_weights(splits["train"]["cefr_ordinal"].values, NUM_CLASSES).to(device)
    logger.info(f"Class weights (A2_0,B1_1,B1_2,B2_0): {class_weights.tolist()}")

    if tier1_ok:
        logger.info("==> Dung TIER 1: joint fine-tuning (audio + text dong thoi).")
        train_loader = build_joint_loader(splits["train"], config, train=True,
                                           feature_extractor=feature_extractor, tokenizer=tokenizer)
        val_loader = build_joint_loader(splits["val"], config, train=False,
                                         feature_extractor=feature_extractor, tokenizer=tokenizer)
        test_loader = build_joint_loader(splits["test"], config, train=False,
                                          feature_extractor=feature_extractor, tokenizer=tokenizer)
        model = JointFusionModel(config, NUM_CLASSES, logger).to(device)
        param_groups = [
            {"params": model.head_parameters(), "lr": config.lr_head},
            {"params": model.encoder_trainable_parameters(), "lr": config.lr_encoder},
        ]
        forward_fn = joint_forward
        mode_used = "tier1_joint"
    else:
        logger.info("==> Dung TIER 2: dong bang encoder hoan toan + cache dac trung ra dia.")
        cache_dir = output_dir / "feature_cache"
        build_feature_cache(config, splits, feature_extractor, tokenizer, device, cache_dir, logger)
        train_loader = build_cached_loader(splits["train"], config, train=True, cache_dir=cache_dir)
        val_loader = build_cached_loader(splits["val"], config, train=False, cache_dir=cache_dir)
        test_loader = build_cached_loader(splits["test"], config, train=False, cache_dir=cache_dir)
        model = FusionCore(768, config.attn_hidden, config.num_heads, NUM_CLASSES, config.dropout).to(device)
        param_groups = [{"params": model.parameters(), "lr": config.lr_head}]
        forward_fn = cached_forward
        mode_used = "tier2_feature_cache"

    result = train(config, model, param_groups, train_loader, val_loader, test_loader, forward_fn,
                    class_weights, device, logger, output_dir)

    print_report("VAL", result["val"])
    print_report("TEST", result["test"])

    output = {
        "config": asdict(config),
        "mode_used": mode_used,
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
    logger.info(f"Da ghi ket qua vao {results_path} (che do da dung: {mode_used})")


if __name__ == "__main__":
    main()
