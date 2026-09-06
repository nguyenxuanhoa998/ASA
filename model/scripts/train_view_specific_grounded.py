"""
Giai doan 4 - Buoc 2b: neo (ground) trait pronunciation bang SpeechOcean762.

Xay truc tiep tren train_view_specific_v2.py (tai su dung ViewSpecificV2Model, pipeline ICNALE,
qualitative analysis khong doi) va them mot task phu: pronunciation_head (nhanh audio, dung chung
audio_pooling_pure voi 3 trait con lai) hoc THEM tac vu hoi quy diem pronunciation THAT tren
SpeechOcean762 (accuracy 0-10, chuan hoa ve [0,1]).

Moi buoc train tron 1 batch ICNALE (audio+text -> holistic CORN + 4 trait + diversity) voi 1 batch
SpeechOcean (chi audio -> pronunciation MSE). Chi wav2vec2 (dong bang, dung chung feature) va
pronunciation_head/audio_pooling_pure la duong dan chung giua 2 dataset; nhanh text (BERT) va 3
trait con lai KHONG bao gio thay du lieu SpeechOcean.

Loss = corn_loss(holistic, ICNALE) + diversity_weight * diversity_loss(ICNALE trait)
     + pronunciation_weight * MSE(pronunciation_head(SpeechOcean audio), diem accuracy that)

Danh gia: (1) holistic CEFR tren ICNALE test (giu ~0.34 nhu v2); (2) tuong quan pronunciation_head
voi diem accuracy THAT tren SpeechOcean test - lan dau tien co ground-truth THAT cho mot trait;
(3) 3 trait con lai + diversity tren ICNALE test, giong het v2.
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
import torch.nn.functional as F
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_baseline_audio import NUM_CLASSES, PROJECT_ROOT, compute_class_weights, corn_loss, crop_or_pad  # noqa: E402
from train_view_specific_v2 import (  # noqa: E402
    Config as V2Config,
)
from train_view_specific_v2 import (  # noqa: E402
    ViewSpecificV2Model,
    build_loader,
    diversity_loss,
    evaluate,
    load_splits,
    print_report,
    run_qualitative_analysis,
)

SPEECHOCEAN_CSV = PROJECT_ROOT / "model" / "speechocean_metadata.csv"


# --------------------------------------------------------------------------- #
# Config (ke thua toan bo field cua v2, them cac field cho SpeechOcean)
# --------------------------------------------------------------------------- #
@dataclass
class Config(V2Config):
    v2_checkpoint: str = "model/experiments/view_specific_v2/best_model.pt"  # warm-start TOAN BO tu day
    speechocean_max_audio_seconds: float = 12.0
    pronunciation_weight: float = 1.0
    output_dir: str = "model/experiments/view_specific_grounded"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- #
# Data - SpeechOcean762 (chi audio, khong dung text/BERT)
# --------------------------------------------------------------------------- #
def load_speechocean_splits(logger):
    df = pd.read_csv(SPEECHOCEAN_CSV)
    splits = {}
    for name in ("train", "test"):
        splits[name] = df[df["split"] == name].reset_index(drop=True)
        logger.info(f"SpeechOcean split {name}: {len(splits[name])} mau")
    return splits


class SpeechOceanDataset(Dataset):
    def __init__(self, df: pd.DataFrame, config: Config, train: bool):
        self.rows = df.reset_index(drop=True)
        self.max_samples = int(config.speechocean_max_audio_seconds * config.sampling_rate)
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        wav, _ = sf.read(str(PROJECT_ROOT / row["audio_path"]), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = crop_or_pad(wav, self.max_samples, random_crop=self.train)
        return {"waveform": wav, "score": float(row["accuracy"]) / 10.0, "id": row["id"]}


class SpeechOceanCollator:
    def __init__(self, feature_extractor: Wav2Vec2FeatureExtractor):
        self.feature_extractor = feature_extractor

    def __call__(self, batch):
        waveforms = [b["waveform"] for b in batch]
        scores = torch.tensor([b["score"] for b in batch], dtype=torch.float32)
        audio_proc = self.feature_extractor(
            waveforms, sampling_rate=self.feature_extractor.sampling_rate,
            padding="longest", return_attention_mask=True, return_tensors="pt",
        )
        return {
            "audio_input_values": audio_proc["input_values"],
            "audio_attention_mask": audio_proc["attention_mask"],
            "scores": scores,
            "ids": [b["id"] for b in batch],
        }


def build_speechocean_loader(df, config: Config, train: bool, feature_extractor):
    ds = SpeechOceanDataset(df, config, train=train)
    return DataLoader(
        ds, batch_size=config.batch_size, shuffle=train, num_workers=config.num_workers,
        collate_fn=SpeechOceanCollator(feature_extractor), drop_last=False,
    )


def cycle_loader(loader):
    """Sinh batch vo han, tu dong khoi tao lai iterator (va shuffle lai neu train=True) khi het."""
    while True:
        for batch in loader:
            yield batch


# --------------------------------------------------------------------------- #
# Model: chi them 1 method forward audio-only cho pronunciation grounding
# --------------------------------------------------------------------------- #
class GroundedModel(ViewSpecificV2Model):
    def forward_pronunciation_only(self, audio_input_values, audio_attention_mask):
        audio_h, audio_mask = self.encode_audio(audio_input_values, audio_attention_mask)
        audio_pooled_pure = self.audio_pooling_pure(audio_h, audio_mask)
        pronunciation = self.pronunciation_head(audio_pooled_pure)
        return pronunciation.squeeze(-1)


def load_v2_checkpoint_full(model: GroundedModel, checkpoint_path: Path, logger):
    if not checkpoint_path.exists():
        logger.warning(f"Khong tim thay v2 checkpoint {checkpoint_path}, giu warm-start tu "
                        f"multimodal_fusion (da chay trong __init__).")
        return
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    logger.info(f"Da nap TOAN BO trong so tu view_specific_v2 checkpoint {checkpoint_path} "
                f"(epoch {ckpt.get('epoch')}, khop kien truc 100%).")


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def combined_loss_grounded(holistic_logits, trait_scores, icnale_labels, class_weights,
                            pred_pron, so_scores, config: Config):
    h_loss = corn_loss(holistic_logits, icnale_labels, class_weights, NUM_CLASSES)
    d_loss = diversity_loss(trait_scores.float())
    p_loss = F.mse_loss(pred_pron.float(), so_scores)
    total = h_loss + config.diversity_weight * d_loss + config.pronunciation_weight * p_loss
    return total, h_loss, d_loss, p_loss


# --------------------------------------------------------------------------- #
# Danh gia pronunciation grounding tren SpeechOcean test (co ground-truth THAT)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_pronunciation_grounding(model, loader, device, config):
    model.eval()
    all_preds, all_targets, all_ids = [], [], []
    for batch in loader:
        audio_input_values = batch["audio_input_values"].to(device)
        audio_attention_mask = batch["audio_attention_mask"].to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
            pred = model.forward_pronunciation_only(audio_input_values, audio_attention_mask)
        all_preds.extend(pred.float().cpu().tolist())
        all_targets.extend(batch["scores"].tolist())
        all_ids.extend(batch["ids"])
        del batch, audio_input_values, audio_attention_mask, pred
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    preds_arr = np.array(all_preds)
    targets_arr = np.array(all_targets)
    mse = float(np.mean((preds_arr - targets_arr) ** 2))
    if len(set(all_preds)) > 1 and len(set(all_targets)) > 1:
        r, p = pearsonr(all_preds, all_targets)
    else:
        r, p = float("nan"), float("nan")
    return {"pearson_r": float(r), "pearson_p": float(p), "mse": mse, "n": len(all_preds)}


# --------------------------------------------------------------------------- #
# Smoke test + tu dong giam batch_size neu OOM (ca ICNALE lan SpeechOcean)
# --------------------------------------------------------------------------- #
def try_smoke_test(config: Config, splits, so_splits, feature_extractor, tokenizer, device, logger):
    icnale_small = splits["train"].iloc[: config.smoke_test_batches * config.batch_size].reset_index(drop=True)
    val_small = splits["val"].iloc[: config.batch_size].reset_index(drop=True)
    so_small = so_splits["train"].iloc[: config.smoke_test_batches * config.batch_size].reset_index(drop=True)
    so_val_small = so_splits["test"].iloc[: config.batch_size].reset_index(drop=True)
    if len(icnale_small) == 0 or len(val_small) == 0 or len(so_small) == 0:
        raise RuntimeError("Khong du du lieu de chay smoke test.")

    icnale_loader = build_loader(icnale_small, config, train=True, feature_extractor=feature_extractor,
                                  tokenizer=tokenizer)
    val_loader = build_loader(val_small, config, train=False, feature_extractor=feature_extractor,
                               tokenizer=tokenizer)
    so_loader = build_speechocean_loader(so_small, config, train=True, feature_extractor=feature_extractor)
    so_val_loader = build_speechocean_loader(so_val_small, config, train=False, feature_extractor=feature_extractor)

    model = GroundedModel(config, NUM_CLASSES, logger).to(device)
    load_v2_checkpoint_full(model, PROJECT_ROOT / config.v2_checkpoint, logger)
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
        audio_input_values = icnale_batch["audio_input_values"].to(device)
        audio_attention_mask = icnale_batch["audio_attention_mask"].to(device)
        text_input_ids = icnale_batch["text_input_ids"].to(device)
        text_attention_mask = icnale_batch["text_attention_mask"].to(device)
        labels = icnale_batch["labels"].to(device)
        so_audio = so_batch["audio_input_values"].to(device)
        so_audio_mask = so_batch["audio_attention_mask"].to(device)
        so_scores = so_batch["scores"].to(device)

        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
            holistic_logits, trait_scores = model(audio_input_values, audio_attention_mask,
                                                    text_input_ids, text_attention_mask)
            pred_pron = model.forward_pronunciation_only(so_audio, so_audio_mask)
            loss, _, _, _ = combined_loss_grounded(holistic_logits, trait_scores, labels, class_weights,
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


def find_working_config(config: Config, splits, so_splits, feature_extractor, tokenizer, device, logger) -> Config:
    working = deepcopy(config)
    effective_batch_target = working.batch_size * working.grad_accum_steps
    while True:
        try:
            try_smoke_test(working, splits, so_splits, feature_extractor, tokenizer, device, logger)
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
def train(config: Config, splits, so_splits, feature_extractor, tokenizer, device, logger, output_dir: Path):
    train_loader = build_loader(splits["train"], config, train=True, feature_extractor=feature_extractor,
                                 tokenizer=tokenizer)
    val_loader = build_loader(splits["val"], config, train=False, feature_extractor=feature_extractor,
                               tokenizer=tokenizer)
    test_loader = build_loader(splits["test"], config, train=False, feature_extractor=feature_extractor,
                                tokenizer=tokenizer)

    so_train_loader = build_speechocean_loader(so_splits["train"], config, train=True,
                                                feature_extractor=feature_extractor)
    so_test_loader = build_speechocean_loader(so_splits["test"], config, train=False,
                                               feature_extractor=feature_extractor)

    model = GroundedModel(config, NUM_CLASSES, logger).to(device)
    load_v2_checkpoint_full(model, PROJECT_ROOT / config.v2_checkpoint, logger)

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

            audio_input_values = icnale_batch["audio_input_values"].to(device)
            audio_attention_mask = icnale_batch["audio_attention_mask"].to(device)
            text_input_ids = icnale_batch["text_input_ids"].to(device)
            text_attention_mask = icnale_batch["text_attention_mask"].to(device)
            labels = icnale_batch["labels"].to(device)
            so_audio = so_batch["audio_input_values"].to(device)
            so_audio_mask = so_batch["audio_attention_mask"].to(device)
            so_scores = so_batch["scores"].to(device)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=config.fp16 and device.type == "cuda"):
                holistic_logits, trait_scores = model(audio_input_values, audio_attention_mask,
                                                        text_input_ids, text_attention_mask)
                pred_pron = model.forward_pronunciation_only(so_audio, so_audio_mask)
                loss, h_loss, d_loss, p_loss = combined_loss_grounded(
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

            del icnale_batch, so_batch, audio_input_values, audio_attention_mask, text_input_ids
            del text_attention_mask, labels, so_audio, so_audio_mask, so_scores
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
# Main
# --------------------------------------------------------------------------- #
def build_logger(output_dir: Path, resume: bool = False):
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train_view_specific_grounded")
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
    parser = argparse.ArgumentParser(description="Train view-specific grounded (v2 + SpeechOcean762 pronunciation grounding)")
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
    tokenizer = AutoTokenizer.from_pretrained(config.text_model_name)

    logger.info("Chay smoke test truoc khi train full...")
    config = find_working_config(config, splits, so_splits, feature_extractor, tokenizer, device, logger)
    logger.info(f"Cau hinh cuoi cung: {asdict(config)}")

    result = train(config, splits, so_splits, feature_extractor, tokenizer, device, logger, output_dir)

    print_report("VAL (ICNALE holistic)", result["val"])
    print_report("TEST (ICNALE holistic)", result["test"])

    print("\n=== Pronunciation grounding tren SpeechOcean762 TEST (co ground-truth THAT) ===", flush=True)
    so_r = result["speechocean_test"]
    print(f"  Pearson r = {so_r['pearson_r']:.4f} (p={so_r['pearson_p']:.4g}, n={so_r['n']})", flush=True)
    print(f"  MSE = {so_r['mse']:.4f}", flush=True)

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
        "speechocean_pronunciation_grounding_test": result["speechocean_test"],
        "trait_interpretability_correlations": correlations,
        "trait_cross_correlation_matrix": trait_corr_matrix,
    }
    results_path = output_dir / "results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    logger.info(f"Da ghi ket qua vao {results_path}")


if __name__ == "__main__":
    main()
