"""
Bo sung baseline con thieu theo thuyet minh (SS12 muc tieu #3): audio-only view-specific
constraint learning kieu Banno et al. (2022) - de so sanh TRUC TIEP chat luong holistic + trait
voi ban multimodal grounded (Giai doan 4 Buoc 2), cung dieu kien neo pronunciation bang
SpeechOcean762.

Kien truc: GIONG HET train_view_specific_v2.py + train_view_specific_grounded.py ve nguyen ly
(2 duong doc lap tham so: holistic vs trait, + pronunciation grounding tu SpeechOcean762) nhung
BO HOAN TOAN nhanh text/BERT - chi wav2vec2 audio:
  1. Duong HOLISTIC: audio_pooling_fused (AttentivePooling) + OrdinalCornHead (CORN), warm-start
     truc tiep tu model/experiments/baseline_audio/best_model.pt (kien truc khop 100% - day
     chinh la setup goc cua Banno et al. 2022: wav2vec2 dong bang + attentive pooling + head).
  2. Duong TRAIT (4 trait: fluency, pronunciation, coherence, content) - TAT CA deu doc tu
     audio_pooling_pure (rieng, doc lap tham so voi duong holistic), chi bi rang buoc boi
     diversity_loss (khong co gradient nguoc ve holistic - tranh loi bottleneck cua v1).
  3. pronunciation_head duoc neo THEM bang hoi quy MSE tren SpeechOcean762 (accuracy/10), giong
     het co che cua train_view_specific_grounded.py, de dam bao dieu kien so sanh dong nhat.

Danh gia: holistic 5 metric + per-band tren ICNALE test, tuong quan pronunciation vs SpeechOcean762
test (co ground-truth that). Cuoi cung in bang so sanh voi ket qua da luu cua
model/experiments/view_specific_grounded/results.json (multimodal).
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_baseline_audio import (  # noqa: E402
    NUM_CLASSES,
    PROJECT_ROOT,
    AttentivePooling,
    Collator,
    ICNALEAudioDataset,
    OrdinalCornHead,
    compute_class_weights,
    compute_overall_metrics,
    compute_per_band_metrics,
    corn_loss,
    corn_predict,
    format_confusion_matrix,
    format_per_band_table,
    load_splits,
)
from train_view_specific_v2 import TraitHead, diversity_loss, load_pretrained_submodule  # noqa: E402
from train_view_specific_grounded import (  # noqa: E402
    build_speechocean_loader,
    cycle_loader,
    evaluate_pronunciation_grounding,
    load_speechocean_splits,
)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    audio_model_name: str = "facebook/wav2vec2-base"
    baseline_audio_checkpoint: str = "model/experiments/baseline_audio/best_model.pt"

    # Giu bang max_audio_seconds/speechocean_max_audio_seconds voi ban multimodal grounded
    # (khong dung 30.0 mac dinh cua baseline_audio goc) de so sanh dong dieu kien nhat co the -
    # chi khac o cho co/khong co nhanh text.
    max_audio_seconds: float = 60.0
    sampling_rate: int = 16000

    unfreeze_audio_top_n: int = 0
    augment: bool = False  # ICNALEAudioDataset (tai su dung tu train_baseline_audio) doc field nay

    batch_size: int = 8
    grad_accum_steps: int = 2
    lr_head: float = 1e-4
    lr_encoder: float = 1e-5
    weight_decay: float = 0.05
    dropout: float = 0.3
    attn_hidden: int = 256
    trait_hidden: int = 128
    diversity_weight: float = 0.02

    speechocean_max_audio_seconds: float = 12.0
    pronunciation_weight: float = 1.0

    max_epochs: int = 30
    patience: int = 5
    seed: int = 42
    fp16: bool = True
    gradient_checkpointing: bool = True
    num_workers: int = 0
    smoke_test_batches: int = 2
    debug_max_samples: int = 0
    output_dir: str = "model/experiments/view_specific_audio_only"
    resume_from_checkpoint: str = ""


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_loader(df, config: Config, train: bool, feature_extractor):
    ds = ICNALEAudioDataset(df, config, train=train)
    return DataLoader(
        ds, batch_size=config.batch_size, shuffle=train, num_workers=config.num_workers,
        collate_fn=Collator(feature_extractor), drop_last=False,
    )


# --------------------------------------------------------------------------- #
# Model - kien truc Banno-style audio-only, 2 duong doc lap tham so
# --------------------------------------------------------------------------- #
class AudioOnlyViewSpecificModel(nn.Module):
    def __init__(self, config: Config, num_classes: int, logger):
        super().__init__()
        self.config = config
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(config.audio_model_name)
        self.wav2vec2.freeze_feature_encoder()
        self._freeze_wav2vec2(config.unfreeze_audio_top_n)

        if config.gradient_checkpointing and config.unfreeze_audio_top_n > 0:
            self.wav2vec2.gradient_checkpointing_enable()
        else:
            self.wav2vec2.gradient_checkpointing_disable()

        hidden_size = self.wav2vec2.config.hidden_size  # 768

        # ---- Duong HOLISTIC: giong het setup goc Banno et al. 2022 ----
        self.audio_pooling_fused = AttentivePooling(hidden_size, config.attn_hidden)
        self.holistic_head = OrdinalCornHead(hidden_size, num_classes, config.dropout)

        # ---- Duong TRAIT: pooling THUAN, doc lap tham so voi holistic, TAT CA tu audio ----
        self.audio_pooling_pure = AttentivePooling(hidden_size, config.attn_hidden)
        self.fluency_head = TraitHead(hidden_size, config.trait_hidden, config.dropout)
        self.pronunciation_head = TraitHead(hidden_size, config.trait_hidden, config.dropout)
        self.coherence_head = TraitHead(hidden_size, config.trait_hidden, config.dropout)
        self.content_head = TraitHead(hidden_size, config.trait_hidden, config.dropout)

        baseline_ckpt = PROJECT_ROOT / config.baseline_audio_checkpoint
        load_pretrained_submodule(self.wav2vec2, baseline_ckpt, "wav2vec2", logger)
        load_pretrained_submodule(self.audio_pooling_fused, baseline_ckpt, "pooling", logger)
        load_pretrained_submodule(self.holistic_head, baseline_ckpt, "head", logger)
        # duong trait: warm-start "best-effort" tu cung pooling da train (khac ngu canh nhung
        # van la diem khoi dau hop ly hon random init - dung logic voi train_view_specific_v2.py)
        load_pretrained_submodule(self.audio_pooling_pure, baseline_ckpt, "pooling", logger)

    def _freeze_wav2vec2(self, n):
        for p in self.wav2vec2.encoder.parameters():
            p.requires_grad = False
        for p in self.wav2vec2.feature_projection.parameters():
            p.requires_grad = False
        if n > 0:
            for layer in self.wav2vec2.encoder.layers[-n:]:
                for p in layer.parameters():
                    p.requires_grad = True

    @property
    def audio_frozen(self):
        return self.config.unfreeze_audio_top_n == 0

    def encode_audio(self, input_values, attention_mask):
        if self.audio_frozen:
            with torch.no_grad():
                out = self.wav2vec2(input_values, attention_mask=attention_mask)
        else:
            out = self.wav2vec2(input_values, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        feat_mask = self.wav2vec2._get_feature_vector_attention_mask(hidden.shape[1], attention_mask)
        return hidden, feat_mask

    def forward(self, input_values, attention_mask):
        audio_h, audio_mask = self.encode_audio(input_values, attention_mask)

        pooled_fused = self.audio_pooling_fused(audio_h, audio_mask)
        holistic_logits = self.holistic_head(pooled_fused)

        pooled_pure = self.audio_pooling_pure(audio_h, audio_mask)
        fluency = self.fluency_head(pooled_pure)
        pronunciation = self.pronunciation_head(pooled_pure)
        coherence = self.coherence_head(pooled_pure)
        content = self.content_head(pooled_pure)
        trait_scores = torch.cat([fluency, pronunciation, coherence, content], dim=-1)

        return holistic_logits, trait_scores

    def forward_pronunciation_only(self, input_values, attention_mask):
        audio_h, audio_mask = self.encode_audio(input_values, attention_mask)
        pooled_pure = self.audio_pooling_pure(audio_h, audio_mask)
        pronunciation = self.pronunciation_head(pooled_pure)
        return pronunciation.squeeze(-1)

    def encoder_trainable_parameters(self):
        return [p for p in self.wav2vec2.parameters() if p.requires_grad]

    def head_parameters(self):
        holistic_params = list(self.audio_pooling_fused.parameters()) + list(self.holistic_head.parameters())
        trait_params = (list(self.audio_pooling_pure.parameters()) + list(self.fluency_head.parameters())
                         + list(self.pronunciation_head.parameters()) + list(self.coherence_head.parameters())
                         + list(self.content_head.parameters()))
        return holistic_params + trait_params


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def combined_loss_audio_only(holistic_logits, trait_scores, labels, class_weights,
                              pred_pron, so_scores, config: Config):
    h_loss = corn_loss(holistic_logits, labels, class_weights, NUM_CLASSES)
    d_loss = diversity_loss(trait_scores.float())
    p_loss = F.mse_loss(pred_pron.float(), so_scores)
    total = h_loss + config.diversity_weight * d_loss + config.pronunciation_weight * p_loss
    return total, h_loss, d_loss, p_loss


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, loader, device, config, collect_traits=False):
    model.eval()
    all_preds, all_labels, all_bands, all_ids = [], [], [], []
    all_traits = [] if collect_traits else None
    for batch in loader:
        input_values = batch["input_values"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
            holistic_logits, trait_scores = model(input_values, attention_mask)
        preds = corn_predict(holistic_logits.float())
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(batch["labels"].tolist())
        all_bands.extend(batch["bands"])
        all_ids.extend(batch["ids"])
        if collect_traits:
            all_traits.extend(trait_scores.float().cpu().tolist())
        del batch, input_values, attention_mask, holistic_logits, trait_scores, preds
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


def print_report(name, result):
    print(f"\n=== Ket qua tren {name} ===", flush=True)
    for k, v in result["overall"].items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}", flush=True)
    print(f"\nBang metric theo band ({name}):", flush=True)
    print(format_per_band_table(result["per_band"]), flush=True)
    print(f"\nConfusion matrix ({name}):", flush=True)
    print(result["confusion_matrix_str"], flush=True)


# --------------------------------------------------------------------------- #
# Smoke test + tu dong giam batch_size neu OOM (ca ICNALE lan SpeechOcean)
# --------------------------------------------------------------------------- #
def try_smoke_test(config: Config, splits, so_splits, feature_extractor, device, logger):
    icnale_small = splits["train"].iloc[: config.smoke_test_batches * config.batch_size].reset_index(drop=True)
    val_small = splits["val"].iloc[: config.batch_size].reset_index(drop=True)
    so_small = so_splits["train"].iloc[: config.smoke_test_batches * config.batch_size].reset_index(drop=True)
    so_val_small = so_splits["test"].iloc[: config.batch_size].reset_index(drop=True)
    if len(icnale_small) == 0 or len(val_small) == 0 or len(so_small) == 0:
        raise RuntimeError("Khong du du lieu de chay smoke test.")

    icnale_loader = build_loader(icnale_small, config, train=True, feature_extractor=feature_extractor)
    val_loader = build_loader(val_small, config, train=False, feature_extractor=feature_extractor)
    so_loader = build_speechocean_loader(so_small, config, train=True, feature_extractor=feature_extractor)
    so_val_loader = build_speechocean_loader(so_val_small, config, train=False, feature_extractor=feature_extractor)

    model = AudioOnlyViewSpecificModel(config, NUM_CLASSES, logger).to(device)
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
    so_iter = cycle_loader(so_loader)
    for icnale_batch in icnale_loader:
        so_batch = next(so_iter)
        input_values = icnale_batch["input_values"].to(device)
        attention_mask = icnale_batch["attention_mask"].to(device)
        labels = icnale_batch["labels"].to(device)
        so_audio = so_batch["audio_input_values"].to(device)
        so_audio_mask = so_batch["audio_attention_mask"].to(device)
        so_scores = so_batch["scores"].to(device)

        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
            holistic_logits, trait_scores = model(input_values, attention_mask)
            pred_pron = model.forward_pronunciation_only(so_audio, so_audio_mask)
            loss, _, _, _ = combined_loss_audio_only(holistic_logits, trait_scores, labels, class_weights,
                                                       pred_pron, so_scores, config)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    evaluate(model, val_loader, device, config)
    evaluate_pronunciation_grounding(model, so_val_loader, device, config)

    del model, optimizer, scaler, icnale_loader, val_loader, so_loader, so_val_loader, so_iter
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    logger.info(f"Smoke test OK voi batch_size={config.batch_size}, max_audio_seconds={config.max_audio_seconds}, "
                f"speechocean_max_audio_seconds={config.speechocean_max_audio_seconds}")


def find_working_config(config: Config, splits, so_splits, feature_extractor, device, logger) -> Config:
    working = deepcopy(config)
    effective_batch_target = working.batch_size * working.grad_accum_steps
    while True:
        try:
            try_smoke_test(working, splits, so_splits, feature_extractor, device, logger)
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
                logger.warning(f"OOM trong smoke test -> giam max_audio_seconds (ICNALE) xuong "
                                f"{working.max_audio_seconds}")
                continue
            if working.speechocean_max_audio_seconds > 6:
                working.speechocean_max_audio_seconds = 6.0
                logger.warning(f"OOM trong smoke test -> giam speechocean_max_audio_seconds xuong "
                                f"{working.speechocean_max_audio_seconds}")
                continue
            raise RuntimeError("Khong tim duoc cau hinh tranh OOM ngay ca voi batch_size=1 va do dai toi thieu")


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(config: Config, splits, so_splits, feature_extractor, device, logger, output_dir: Path):
    train_loader = build_loader(splits["train"], config, train=True, feature_extractor=feature_extractor)
    val_loader = build_loader(splits["val"], config, train=False, feature_extractor=feature_extractor)
    test_loader = build_loader(splits["test"], config, train=False, feature_extractor=feature_extractor)

    so_train_loader = build_speechocean_loader(so_splits["train"], config, train=True,
                                                feature_extractor=feature_extractor)
    so_test_loader = build_speechocean_loader(so_splits["test"], config, train=False,
                                               feature_extractor=feature_extractor)

    model = AudioOnlyViewSpecificModel(config, NUM_CLASSES, logger).to(device)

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
        running_loss = running_h = running_d = running_p = 0.0
        n_steps = 0
        pending_grads = False
        optimizer.zero_grad()

        so_iter = cycle_loader(so_train_loader)
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.max_epochs}", file=sys.stdout,
                    dynamic_ncols=True, leave=False)
        for step, icnale_batch in enumerate(pbar):
            so_batch = next(so_iter)

            input_values = icnale_batch["input_values"].to(device)
            attention_mask = icnale_batch["attention_mask"].to(device)
            labels = icnale_batch["labels"].to(device)
            so_audio = so_batch["audio_input_values"].to(device)
            so_audio_mask = so_batch["audio_attention_mask"].to(device)
            so_scores = so_batch["scores"].to(device)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
                holistic_logits, trait_scores = model(input_values, attention_mask)
                pred_pron = model.forward_pronunciation_only(so_audio, so_audio_mask)
                loss, h_loss, d_loss, p_loss = combined_loss_audio_only(
                    holistic_logits, trait_scores, labels, class_weights, pred_pron, so_scores, config)
                loss = loss / config.grad_accum_steps

            scaler.scale(loss).backward()
            batch_loss = loss.item() * config.grad_accum_steps
            running_loss += batch_loss
            running_h += h_loss.item()
            running_d += d_loss.item()
            running_p += p_loss.item()
            n_steps += 1
            pending_grads = True
            pbar.set_postfix(loss=f"{batch_loss:.4f}", holistic=f"{h_loss.item():.4f}",
                              diversity=f"{d_loss.item():.4f}", pron=f"{p_loss.item():.4f}")

            if (step + 1) % config.grad_accum_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                pending_grads = False

            del icnale_batch, so_batch, input_values, attention_mask, labels
            del so_audio, so_audio_mask, so_scores
            del holistic_logits, trait_scores, pred_pron, loss, h_loss, d_loss, p_loss
            if (step + 1) % 100 == 0:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        pbar.close()
        del pbar, so_iter

        if pending_grads:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        avg_loss = running_loss / max(1, n_steps)
        avg_h = running_h / max(1, n_steps)
        avg_d = running_d / max(1, n_steps)
        avg_p = running_p / max(1, n_steps)
        val_result = evaluate(model, val_loader, device, config)
        val_qwk = val_result["overall"]["qwk"]
        so_val_result = evaluate_pronunciation_grounding(model, so_test_loader, device, config)

        logger.info(f"Epoch {epoch}/{config.max_epochs} | train_loss={avg_loss:.4f} "
                     f"(holistic={avg_h:.4f}, diversity={avg_d:.4f}, pron_mse={avg_p:.4f}) | "
                     f"val_qwk={val_qwk:.4f} | val_macro_acc={val_result['overall']['macro_accuracy']:.4f} | "
                     f"so_test_pron_r={so_val_result['pearson_r']:.4f} (mse={so_val_result['mse']:.4f})")
        history.append({"epoch": epoch, "train_loss": avg_loss, "train_holistic_loss": avg_h,
                         "train_diversity_loss": avg_d, "train_pronunciation_mse": avg_p,
                         "val_overall": val_result["overall"], "speechocean_test_grounding": so_val_result})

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
    so_test_final = evaluate_pronunciation_grounding(model, so_test_loader, device, config)

    return {"best_epoch": best_epoch, "best_val_qwk": best_qwk, "history": history,
            "val": val_final, "test": test_final, "speechocean_test": so_test_final}


# --------------------------------------------------------------------------- #
# So sanh voi ban multimodal grounded da luu ket qua
# --------------------------------------------------------------------------- #
def print_comparison_table(result, logger):
    grounded_results_path = PROJECT_ROOT / "model" / "experiments" / "view_specific_grounded" / "results.json"
    if not grounded_results_path.exists():
        logger.warning(f"Khong tim thay {grounded_results_path} de so sanh - bo qua buoc nay.")
        return None
    with grounded_results_path.open(encoding="utf-8") as f:
        grounded = json.load(f)

    ao_test = result["test"]["overall"]
    mm_test = grounded["test_metrics"]
    print("\n=== SO SANH: audio-only view-specific (Banno-style) vs multimodal grounded ===", flush=True)
    print(f"{'Metric':<20}{'Audio-only':>15}{'Multimodal':>15}", flush=True)
    for k in ["pcc", "rmse", "macro_accuracy", "adjacent_accuracy", "qwk"]:
        print(f"{k:<20}{ao_test[k]:>15.4f}{mm_test[k]:>15.4f}", flush=True)

    ao_band = {r["band"]: r for r in result["test"]["per_band"]}
    mm_band = {r["band"]: r for r in grounded["test_per_band"]}
    print("\nPer-band accuracy (TEST):", flush=True)
    print(f"{'Band':<10}{'Audio-only':>15}{'Multimodal':>15}", flush=True)
    for band in sorted(set(ao_band) | set(mm_band)):
        ao_acc = ao_band.get(band, {}).get("accuracy", float("nan"))
        mm_acc = mm_band.get(band, {}).get("accuracy", float("nan"))
        print(f"{band:<10}{ao_acc:>15.4f}{mm_acc:>15.4f}", flush=True)

    ao_pron = result["speechocean_test"]
    mm_pron = grounded["speechocean_pronunciation_grounding_test"]
    print("\nPronunciation grounding tren SpeechOcean762 TEST (co ground-truth THAT):", flush=True)
    print(f"{'':<20}{'Audio-only':>15}{'Multimodal':>15}", flush=True)
    print(f"{'pearson_r':<20}{ao_pron['pearson_r']:>15.4f}{mm_pron['pearson_r']:>15.4f}", flush=True)
    print(f"{'mse':<20}{ao_pron['mse']:>15.4f}{mm_pron['mse']:>15.4f}", flush=True)

    return {"audio_only": {"test_metrics": ao_test, "test_per_band": result["test"]["per_band"],
                            "speechocean_test": ao_pron},
            "multimodal_grounded": {"test_metrics": mm_test, "test_per_band": grounded["test_per_band"],
                                     "speechocean_test": mm_pron}}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build_logger(output_dir: Path, resume: bool = False):
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train_view_specific_audio_only")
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
    parser = argparse.ArgumentParser(description="Audio-only view-specific (Banno-style) + pronunciation grounding, "
                                                   "de so sanh voi multimodal grounded")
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
    so_splits = load_speechocean_splits(logger)
    if config.debug_max_samples > 0:
        for name in splits:
            splits[name] = splits[name].iloc[: config.debug_max_samples].reset_index(drop=True)
        for name in so_splits:
            so_splits[name] = so_splits[name].iloc[: config.debug_max_samples].reset_index(drop=True)
        logger.info(f"[DEBUG] Gioi han moi split toi da {config.debug_max_samples} mau.")

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(config.audio_model_name)

    logger.info("Chay smoke test truoc khi train full...")
    config = find_working_config(config, splits, so_splits, feature_extractor, device, logger)
    logger.info(f"Cau hinh cuoi cung: {asdict(config)}")

    result = train(config, splits, so_splits, feature_extractor, device, logger, output_dir)

    print_report("VAL (ICNALE holistic)", result["val"])
    print_report("TEST (ICNALE holistic)", result["test"])

    print("\n=== Pronunciation grounding tren SpeechOcean762 TEST (co ground-truth THAT) ===", flush=True)
    so_r = result["speechocean_test"]
    print(f"  Pearson r = {so_r['pearson_r']:.4f} (p={so_r['pearson_p']:.4g}, n={so_r['n']})", flush=True)
    print(f"  MSE = {so_r['mse']:.4f}", flush=True)

    comparison = print_comparison_table(result, logger)

    output = {
        "config": asdict(config),
        "best_epoch": result["best_epoch"],
        "best_val_qwk": result["best_val_qwk"],
        "history": result["history"],
        "val_metrics": result["val"]["overall"],
        "val_per_band": result["val"]["per_band"],
        "test_metrics": result["test"]["overall"],
        "test_per_band": result["test"]["per_band"],
        "test_confusion_matrix": result["test"]["confusion_matrix"],
        "speechocean_pronunciation_grounding_test": result["speechocean_test"],
        "comparison_with_multimodal_grounded": comparison,
    }
    results_path = output_dir / "results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    logger.info(f"Da ghi ket qua vao {results_path}")


if __name__ == "__main__":
    main()
