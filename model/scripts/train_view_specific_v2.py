"""
Giai doan 4 - Buoc 1b: view-specific constraint learning v2 - SUA thiet ke v1.

Van de cua v1 (model/experiments/view_specific/): ep TOAN BO du doan holistic CEFR di qua bottleneck
chi 4 con so (4 trait score) -> QWK sup tu 0.344 (multimodal) xuong 0.051. Ly do: 4 chieu la qua it
thong tin de tai tao lai chat luong cua bieu dien multimodal day du (768*2 chieu truoc khi fusion).

Thiet ke v2: TACH RIENG hai duong hoan toan doc lap ve tham so (khong chia se layer nao):
  1. Duong HOLISTIC: giong het multimodal_fusion (cross-modal attention audio<->text, attentive
     pooling, fusion_proj, CORN head) -> du doan CEFR tu DAC TRUNG DAY DU, khong qua 4 so.
     Warm-start TRUC TIEP tu model/experiments/multimodal_fusion/best_model.pt (kien truc khop
     100%) de phuc hoi hieu nang gan 0.34 ngay tu dau.
  2. Duong TRAIT (giai thich, song song, KHONG gate holistic): pooling THUAN (khong qua cross-modal
     attention) rieng cho audio va text -> 4 trait head (audio->fluency/pronunciation,
     text->coherence/content). Cac trait nay CHI chiu anh huong cua diversity_loss (nho), khong co
     bat ky duong gradient nao noi nguoc ve nhanh holistic.

Vi hai duong khong chia se tham so, diversity_loss (chi cap nhat duong trait) KHONG THE lam hong
duong holistic ve mat toan hoc - day la diem khac biet cot loi so voi v1.

Loss = corn_loss(holistic) [trong so chinh] + diversity_weight * diversity_loss(trait) [nho].
"""

import argparse
import gc
import json
import logging
import random
import re
import string
import sys
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2Model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_baseline_audio import (  # noqa: E402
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
from train_multimodal import CrossModalAttention  # noqa: E402

METADATA_CSV = PROJECT_ROOT / "model" / "metadata_whisper.csv"
TRAIT_NAMES = ["fluency", "pronunciation", "coherence", "content"]
FILLER_WORDS = {"um", "uh", "erm", "hmm", "ah", "uhh", "umm", "uh-huh"}


def normalize_text(text) -> str:
    """Copy tai cho (thay vi import tu generate_whisper_transcripts.py) de tranh moi rang buoc
    module-level giua cac script - bai hoc tu loi PATH/cuDNN gap phai voi train_view_specific.py."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    audio_model_name: str = "facebook/wav2vec2-base"
    text_model_name: str = "bert-base-uncased"
    multimodal_checkpoint: str = "model/experiments/multimodal_fusion/best_model.pt"

    max_audio_seconds: float = 60.0
    sampling_rate: int = 16000
    max_text_length: int = 512

    unfreeze_audio_top_n: int = 0
    unfreeze_text_top_n: int = 0

    batch_size: int = 8
    grad_accum_steps: int = 2
    lr_head: float = 1e-4
    lr_encoder: float = 1e-5
    weight_decay: float = 0.05
    dropout: float = 0.3
    attn_hidden: int = 256
    trait_hidden: int = 128
    num_heads: int = 8
    diversity_weight: float = 0.02  # nho hon nhieu so voi v1 (0.1) - chi de "day" trait khac nhau

    max_epochs: int = 30
    patience: int = 5
    seed: int = 42
    fp16: bool = True
    gradient_checkpointing: bool = True
    num_workers: int = 0
    smoke_test_batches: int = 2
    debug_max_samples: int = 0
    output_dir: str = "model/experiments/view_specific_v2"
    n_examples: int = 8
    resume_from_checkpoint: str = ""


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- #
# Data (giong het v1)
# --------------------------------------------------------------------------- #
def load_splits(logger):
    df = pd.read_csv(METADATA_CSV, dtype={"student_id": str}, keep_default_na=False, na_values=[""])
    df["is_native"] = df["is_native"].astype(str).str.strip() == "True"
    df = df[~df["is_native"]].copy()
    df["cefr_ordinal"] = df["cefr_ordinal"].astype(int)
    df["whisper_transcript"] = df["whisper_transcript"].fillna("").astype(str)
    df["transcript"] = df["transcript"].fillna("").astype(str)

    splits = {}
    for name in ("train", "val", "test"):
        splits[name] = df[df["split"] == name].reset_index(drop=True)
        logger.info(f"Split {name}: {len(splits[name])} mau")
    return splits


class ICNALEViewSpecificDataset(Dataset):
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


class ViewSpecificCollator:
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


def build_loader(df, config: Config, train: bool, feature_extractor, tokenizer):
    ds = ICNALEViewSpecificDataset(df, config, train=train)
    return DataLoader(
        ds, batch_size=config.batch_size, shuffle=train, num_workers=config.num_workers,
        collate_fn=ViewSpecificCollator(feature_extractor, tokenizer, config.max_text_length),
        drop_last=False,
    )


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
class TraitHead(nn.Module):
    def __init__(self, hidden_size, trait_hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, trait_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(trait_hidden, 1),
        )

    def forward(self, x):
        return self.net(x)


class ViewSpecificV2Model(nn.Module):
    def __init__(self, config: Config, num_classes: int, logger):
        super().__init__()
        self.config = config
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(config.audio_model_name)
        self.wav2vec2.freeze_feature_encoder()
        self._freeze_wav2vec2(config.unfreeze_audio_top_n)

        self.bert = AutoModel.from_pretrained(config.text_model_name)
        self._freeze_bert(config.unfreeze_text_top_n)

        if config.gradient_checkpointing and config.unfreeze_audio_top_n > 0:
            self.wav2vec2.gradient_checkpointing_enable()
        else:
            self.wav2vec2.gradient_checkpointing_disable()
        if config.gradient_checkpointing and config.unfreeze_text_top_n > 0:
            self.bert.gradient_checkpointing_enable()
        else:
            self.bert.gradient_checkpointing_disable()

        hidden_size = self.wav2vec2.config.hidden_size  # 768

        # ---- Duong HOLISTIC: y het multimodal_fusion (FusionCore) ----
        self.cross_attn = CrossModalAttention(hidden_size, config.num_heads, config.dropout)
        self.audio_pooling_fused = AttentivePooling(hidden_size, config.attn_hidden)
        self.text_pooling_fused = AttentivePooling(hidden_size, config.attn_hidden)
        self.fusion_proj = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )
        self.holistic_head = OrdinalCornHead(hidden_size, num_classes, config.dropout)

        # ---- Duong TRAIT: pooling THUAN, song song, KHONG gate holistic ----
        self.audio_pooling_pure = AttentivePooling(hidden_size, config.attn_hidden)
        self.text_pooling_pure = AttentivePooling(hidden_size, config.attn_hidden)
        self.fluency_head = TraitHead(hidden_size, config.trait_hidden, config.dropout)
        self.pronunciation_head = TraitHead(hidden_size, config.trait_hidden, config.dropout)
        self.coherence_head = TraitHead(hidden_size, config.trait_hidden, config.dropout)
        self.content_head = TraitHead(hidden_size, config.trait_hidden, config.dropout)

        mm_ckpt = PROJECT_ROOT / config.multimodal_checkpoint
        load_pretrained_submodule(self.wav2vec2, mm_ckpt, "wav2vec2", logger)
        load_pretrained_submodule(self.bert, mm_ckpt, "bert", logger)
        # duong holistic: khop kien truc 100% voi multimodal_fusion -> warm-start day du
        load_pretrained_submodule(self.cross_attn, mm_ckpt, "fusion.cross_attn", logger)
        load_pretrained_submodule(self.audio_pooling_fused, mm_ckpt, "fusion.audio_pooling", logger)
        load_pretrained_submodule(self.text_pooling_fused, mm_ckpt, "fusion.text_pooling", logger)
        load_pretrained_submodule(self.fusion_proj, mm_ckpt, "fusion.fusion_proj", logger)
        load_pretrained_submodule(self.holistic_head, mm_ckpt, "fusion.head", logger)
        # duong trait: warm-start "best effort" tu pooling da train (khac ngu canh nhung van la
        # diem khoi dau hop ly hon random init)
        load_pretrained_submodule(self.audio_pooling_pure, mm_ckpt, "fusion.audio_pooling", logger)
        load_pretrained_submodule(self.text_pooling_pure, mm_ckpt, "fusion.text_pooling", logger)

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

        # --- Holistic: cross-modal attention fusion tren dac trung DAY DU ---
        audio_fused, text_fused = self.cross_attn(audio_h, audio_mask, text_h, text_mask)
        audio_pooled_fused = self.audio_pooling_fused(audio_fused, audio_mask)
        text_pooled_fused = self.text_pooling_fused(text_fused, text_mask)
        combined = self.fusion_proj(torch.cat([audio_pooled_fused, text_pooled_fused], dim=-1))
        holistic_logits = self.holistic_head(combined)

        # --- Trait: pooling THUAN, song song, doc lap tham so voi duong holistic ---
        audio_pooled_pure = self.audio_pooling_pure(audio_h, audio_mask)
        text_pooled_pure = self.text_pooling_pure(text_h, text_mask)
        fluency = self.fluency_head(audio_pooled_pure)
        pronunciation = self.pronunciation_head(audio_pooled_pure)
        coherence = self.coherence_head(text_pooled_pure)
        content = self.content_head(text_pooled_pure)
        trait_scores = torch.cat([fluency, pronunciation, coherence, content], dim=-1)

        return holistic_logits, trait_scores

    def encoder_trainable_parameters(self):
        params = [p for p in self.wav2vec2.parameters() if p.requires_grad]
        params += [p for p in self.bert.parameters() if p.requires_grad]
        return params

    def head_parameters(self):
        holistic_params = (list(self.cross_attn.parameters()) + list(self.audio_pooling_fused.parameters())
                            + list(self.text_pooling_fused.parameters()) + list(self.fusion_proj.parameters())
                            + list(self.holistic_head.parameters()))
        trait_params = (list(self.audio_pooling_pure.parameters()) + list(self.text_pooling_pure.parameters())
                         + list(self.fluency_head.parameters()) + list(self.pronunciation_head.parameters())
                         + list(self.coherence_head.parameters()) + list(self.content_head.parameters()))
        return holistic_params + trait_params


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def diversity_loss(trait_scores: torch.Tensor) -> torch.Tensor:
    b = trait_scores.shape[0]
    k = trait_scores.shape[1]
    if b < 2:
        return trait_scores.new_zeros(())
    centered = trait_scores - trait_scores.mean(dim=0, keepdim=True)
    std = centered.std(dim=0, keepdim=True).clamp(min=1e-6)
    normalized = centered / std
    corr = (normalized.t() @ normalized) / b
    mask = 1.0 - torch.eye(k, device=trait_scores.device)
    return (corr.pow(2) * mask).sum() / mask.sum()


def combined_loss(holistic_logits, trait_scores, labels, class_weights, config: Config):
    h_loss = corn_loss(holistic_logits, labels, class_weights, NUM_CLASSES)
    d_loss = diversity_loss(trait_scores.float())
    total = h_loss + config.diversity_weight * d_loss
    return total, h_loss, d_loss


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, loader, device, config, collect_traits=False):
    model.eval()
    all_preds, all_labels, all_bands, all_ids = [], [], [], []
    all_traits = [] if collect_traits else None
    for batch in loader:
        audio_input_values = batch["audio_input_values"].to(device)
        audio_attention_mask = batch["audio_attention_mask"].to(device)
        text_input_ids = batch["text_input_ids"].to(device)
        text_attention_mask = batch["text_attention_mask"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
            holistic_logits, trait_scores = model(audio_input_values, audio_attention_mask,
                                                    text_input_ids, text_attention_mask)
        preds = corn_predict(holistic_logits.float())
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(batch["labels"].tolist())
        all_bands.extend(batch["bands"])
        all_ids.extend(batch["ids"])
        if collect_traits:
            all_traits.extend(trait_scores.float().cpu().tolist())
        del batch, audio_input_values, audio_attention_mask, text_input_ids, text_attention_mask
        del holistic_logits, trait_scores, preds
    overall = compute_overall_metrics(all_labels, all_preds)
    per_band = compute_per_band_metrics(all_labels, all_preds, all_bands)
    cm_str, cm_list = format_confusion_matrix(all_labels, all_preds)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    result = {"overall": overall, "per_band": per_band, "confusion_matrix": cm_list, "confusion_matrix_str": cm_str}
    if collect_traits:
        result.update({"ids": all_ids, "traits": all_traits, "preds": all_preds,
                        "labels": all_labels, "bands": all_bands})
    return result


# --------------------------------------------------------------------------- #
# Smoke test + tu dong giam batch_size neu OOM
# --------------------------------------------------------------------------- #
def try_smoke_test(config: Config, splits, feature_extractor, tokenizer, device, logger):
    train_small = splits["train"].iloc[: config.smoke_test_batches * config.batch_size].reset_index(drop=True)
    val_small = splits["val"].iloc[: config.batch_size].reset_index(drop=True)
    if len(train_small) == 0 or len(val_small) == 0:
        raise RuntimeError("Khong du du lieu de chay smoke test.")

    train_loader = build_loader(train_small, config, train=True, feature_extractor=feature_extractor,
                                 tokenizer=tokenizer)
    val_loader = build_loader(val_small, config, train=False, feature_extractor=feature_extractor,
                               tokenizer=tokenizer)

    model = ViewSpecificV2Model(config, NUM_CLASSES, logger).to(device)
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
        audio_input_values = batch["audio_input_values"].to(device)
        audio_attention_mask = batch["audio_attention_mask"].to(device)
        text_input_ids = batch["text_input_ids"].to(device)
        text_attention_mask = batch["text_attention_mask"].to(device)
        labels = batch["labels"].to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
            holistic_logits, trait_scores = model(audio_input_values, audio_attention_mask,
                                                    text_input_ids, text_attention_mask)
            loss, _, _ = combined_loss(holistic_logits, trait_scores, labels, class_weights, config)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    evaluate(model, val_loader, device, config)

    del model, optimizer, scaler, train_loader, val_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    logger.info(f"Smoke test OK voi batch_size={config.batch_size}, max_audio_seconds={config.max_audio_seconds}")


def find_working_config(config: Config, splits, feature_extractor, tokenizer, device, logger) -> Config:
    working = deepcopy(config)
    effective_batch_target = working.batch_size * working.grad_accum_steps
    while True:
        try:
            try_smoke_test(working, splits, feature_extractor, tokenizer, device, logger)
            return working
        except torch.cuda.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if working.batch_size > 1:
                working.batch_size = max(1, working.batch_size // 2)
                working.grad_accum_steps = max(1, round(effective_batch_target / working.batch_size))
                logger.warning(f"OOM trong smoke test -> giam batch_size xuong {working.batch_size}, "
                                f"grad_accum_steps={working.grad_accum_steps}")
                continue
            if working.max_audio_seconds > 30:
                working.max_audio_seconds = 30.0
                logger.warning(f"OOM trong smoke test -> giam max_audio_seconds xuong {working.max_audio_seconds}")
                continue
            raise RuntimeError("Khong tim duoc cau hinh tranh OOM ngay ca voi batch_size=1 va max_audio_seconds=30s")


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(config: Config, splits, feature_extractor, tokenizer, device, logger, output_dir: Path):
    train_loader = build_loader(splits["train"], config, train=True, feature_extractor=feature_extractor,
                                 tokenizer=tokenizer)
    val_loader = build_loader(splits["val"], config, train=False, feature_extractor=feature_extractor,
                               tokenizer=tokenizer)
    test_loader = build_loader(splits["test"], config, train=False, feature_extractor=feature_extractor,
                                tokenizer=tokenizer)

    model = ViewSpecificV2Model(config, NUM_CLASSES, logger).to(device)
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
    start_epoch = 1

    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = output_dir / "best_model.pt"

    if config.resume_from_checkpoint:
        resume_path = Path(config.resume_from_checkpoint)
        if not resume_path.is_absolute():
            resume_path = PROJECT_ROOT / resume_path
        logger.info(f"Resume tu checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        best_qwk = ckpt.get("best_val_qwk", -float("inf"))
        best_epoch = ckpt["epoch"]
        start_epoch = ckpt["epoch"] + 1
        logger.info(f"Tiep tuc tu epoch {start_epoch} (checkpoint epoch {ckpt['epoch']}, "
                     f"best_val_qwk da ghi nhan={best_qwk:.4f}).")

    for epoch in range(start_epoch, config.max_epochs + 1):
        model.train()
        running_loss = 0.0
        running_h_loss = 0.0
        running_d_loss = 0.0
        n_steps = 0
        pending_grads = False
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.max_epochs}", file=sys.stdout,
                    dynamic_ncols=True, leave=False)
        for step, batch in enumerate(pbar):
            audio_input_values = batch["audio_input_values"].to(device)
            audio_attention_mask = batch["audio_attention_mask"].to(device)
            text_input_ids = batch["text_input_ids"].to(device)
            text_attention_mask = batch["text_attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
                holistic_logits, trait_scores = model(audio_input_values, audio_attention_mask,
                                                        text_input_ids, text_attention_mask)
                loss, h_loss, d_loss = combined_loss(holistic_logits, trait_scores, labels, class_weights, config)
                loss = loss / config.grad_accum_steps

            scaler.scale(loss).backward()
            batch_loss = loss.item() * config.grad_accum_steps
            running_loss += batch_loss
            running_h_loss += h_loss.item()
            running_d_loss += d_loss.item()
            n_steps += 1
            pending_grads = True
            pbar.set_postfix(loss=f"{batch_loss:.4f}", holistic=f"{h_loss.item():.4f}",
                              diversity=f"{d_loss.item():.4f}")

            if (step + 1) % config.grad_accum_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                pending_grads = False

            del batch, audio_input_values, audio_attention_mask, text_input_ids, text_attention_mask
            del labels, holistic_logits, trait_scores, loss, h_loss, d_loss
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
        avg_h_loss = running_h_loss / max(1, n_steps)
        avg_d_loss = running_d_loss / max(1, n_steps)
        val_result = evaluate(model, val_loader, device, config)
        val_qwk = val_result["overall"]["qwk"]

        logger.info(f"Epoch {epoch}/{config.max_epochs} | train_loss={avg_train_loss:.4f} "
                     f"(holistic={avg_h_loss:.4f}, diversity={avg_d_loss:.4f}) | "
                     f"val_qwk={val_qwk:.4f} | val_macro_acc={val_result['overall']['macro_accuracy']:.4f} | "
                     f"val_adjacent_acc={val_result['overall']['adjacent_accuracy']:.4f}")
        history.append({"epoch": epoch, "train_loss": avg_train_loss, "train_holistic_loss": avg_h_loss,
                         "train_diversity_loss": avg_d_loss, "val_overall": val_result["overall"]})

        if val_qwk > best_qwk:
            best_qwk = val_qwk
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save({"model_state_dict": model.state_dict(), "config": asdict(config), "epoch": epoch,
                        "best_val_qwk": best_qwk, "optimizer_state_dict": optimizer.state_dict(),
                        "scaler_state_dict": scaler.state_dict()}, best_ckpt_path)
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
    test_final = evaluate(model, test_loader, device, config, collect_traits=True)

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
# Phan tich dinh tinh: tuong quan proxy trait <-> dac trung dien giai duoc (giong het v1)
# --------------------------------------------------------------------------- #
def compute_interpretable_features(row, duration: float) -> dict:
    text = row["whisper_transcript"] if isinstance(row["whisper_transcript"], str) else ""
    words = text.split()
    n_words = len(words)
    speaking_rate = n_words / duration if duration > 0 else 0.0

    n_hesitations = sum(1 for w in words if w.lower().strip(string.punctuation) in FILLER_WORDS)
    hesitation_rate = n_hesitations / duration if duration > 0 else 0.0

    clean_words = [w.lower().strip(string.punctuation) for w in words if w.strip(string.punctuation)]
    ttr = len(set(clean_words)) / len(clean_words) if clean_words else 0.0

    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    avg_sentence_len = n_words / len(sentences) if sentences else 0.0

    gold = row["transcript"] if isinstance(row["transcript"], str) else ""
    gold_norm = normalize_text(gold)
    hyp_norm = normalize_text(text)
    wer = None
    if gold_norm.strip() and hyp_norm.strip():
        wer = jiwer.wer(gold_norm, hyp_norm)

    return {
        "n_words": n_words,
        "speaking_rate": speaking_rate,
        "n_hesitations": n_hesitations,
        "hesitation_rate": hesitation_rate,
        "ttr": ttr,
        "avg_sentence_len": avg_sentence_len,
        "wer": wer,
    }


def safe_pearsonr(df: pd.DataFrame, col_a: str, col_b: str):
    mask = df[col_a].notna() & df[col_b].notna()
    if mask.sum() < 3:
        return None
    r, p = pearsonr(df.loc[mask, col_a], df.loc[mask, col_b])
    return {"r": float(r), "p": float(p), "n": int(mask.sum())}


def run_qualitative_analysis(test_df: pd.DataFrame, test_result: dict, config: Config, logger, output_dir: Path):
    id_to_traits = dict(zip(test_result["ids"], test_result["traits"]))
    id_to_pred = dict(zip(test_result["ids"], test_result["preds"]))
    id_to_label = dict(zip(test_result["ids"], test_result["labels"]))

    records = []
    for _, row in test_df.iterrows():
        if row["id"] not in id_to_traits:
            continue
        duration = sf.info(str(PROJECT_ROOT / row["audio_path"])).duration
        feats = compute_interpretable_features(row, duration)
        traits = id_to_traits[row["id"]]
        records.append({
            "id": row["id"], "band": row["cefr"],
            "label": id_to_label[row["id"]], "pred": id_to_pred[row["id"]],
            "fluency": traits[0], "pronunciation": traits[1], "coherence": traits[2], "content": traits[3],
            **feats,
        })
    df = pd.DataFrame(records)
    df.to_csv(output_dir / "trait_scores_test.csv", index=False, encoding="utf-8")

    correlations = {
        "fluency_vs_speaking_rate": safe_pearsonr(df, "fluency", "speaking_rate"),
        "fluency_vs_hesitation_rate": safe_pearsonr(df, "fluency", "hesitation_rate"),
        "pronunciation_vs_wer": safe_pearsonr(df, "pronunciation", "wer"),
        "content_vs_ttr": safe_pearsonr(df, "content", "ttr"),
        "content_vs_n_words": safe_pearsonr(df, "content", "n_words"),
        "coherence_vs_avg_sentence_len": safe_pearsonr(df, "coherence", "avg_sentence_len"),
        "coherence_vs_n_words": safe_pearsonr(df, "coherence", "n_words"),
    }

    logger.info("\n=== Tuong quan proxy trait <-> dac trung dien giai duoc (TEST, khong co ground-truth "
                "analytic nen chi mang tinh tham khao dinh tinh) ===")
    for k, v in correlations.items():
        if v:
            logger.info(f"  {k}: r={v['r']:+.3f} (p={v['p']:.4f}, n={v['n']})")
        else:
            logger.info(f"  {k}: khong du du lieu de tinh")

    trait_corr = df[TRAIT_NAMES].corr()
    logger.info("\n=== Ma tran tuong quan cheo giua 4 trait (TEST) ===")
    logger.info(trait_corr.round(3).to_string())

    logger.info(f"\n=== Vi du {config.n_examples} hoc sinh kem 4 trait score (TEST) ===")
    sample = df.sample(n=min(config.n_examples, len(df)), random_state=42).sort_values(["band", "id"])
    for _, r in sample.iterrows():
        logger.info(f"ID={r['id']} band={r['band']} holistic(true={r['label']}, pred={r['pred']}) | "
                     f"fluency={r['fluency']:.3f} pronunciation={r['pronunciation']:.3f} "
                     f"coherence={r['coherence']:.3f} content={r['content']:.3f} | "
                     f"speaking_rate={r['speaking_rate']:.2f} wps, wer={r['wer']}")

    return correlations, trait_corr.round(4).to_dict()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build_logger(output_dir: Path, resume: bool = False):
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train_view_specific_v2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(output_dir / "train.log", mode="a" if resume else "w", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)
    return logger


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Train view-specific v2 (holistic full-fusion + trait song song, khong bottleneck)")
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
    logger = build_logger(output_dir, resume=bool(config.resume_from_checkpoint))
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

    logger.info("Chay smoke test truoc khi train full...")
    config = find_working_config(config, splits, feature_extractor, tokenizer, device, logger)
    logger.info(f"Cau hinh cuoi cung: {asdict(config)}")

    result = train(config, splits, feature_extractor, tokenizer, device, logger, output_dir)

    print_report("VAL", result["val"])
    print_report("TEST", result["test"])

    correlations, trait_corr_matrix = run_qualitative_analysis(
        splits["test"], result["test"], config, logger, output_dir
    )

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
        "trait_interpretability_correlations": correlations,
        "trait_cross_correlation_matrix": trait_corr_matrix,
    }
    results_path = output_dir / "results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    logger.info(f"Da ghi ket qua vao {results_path}")


if __name__ == "__main__":
    main()
