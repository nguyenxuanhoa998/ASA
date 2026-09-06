"""
Giai doan 4 - Buoc 3: danh gia generalization doc thoai (ICNALE SM) -> hoi thoai (ICNALE SD)
o muc TEXT-ONLY, khong xu ly audio/video - cach re & nhanh nhat de co tin hieu ban dau.

Quy trinh:
1. Doi chieu speaker (vung+ma so) giua SD va tap TRAIN cua SM (model/metadata.csv) - loai cac
   speaker trung khoi tap danh gia SD de giu dung speaker-disjoint (model text_bert da "thay"
   nhung nguoi nay luc train tren SM).
2. Nap model text_bert da train san (model/experiments/text_bert/best_model.pt), inference truc
   tiep tren transcript SD (gold transcript that, khong qua Whisper - vi khong xu ly audio o buoc
   nay). Luu y day la mot dang lech mien nhe so voi luc train (model duoc train tren whisper_transcript
   cua SM, gio danh gia tren gold transcript cua SD) - can luu y khi dien giai ket qua.
3. Danh gia 5 metric + per-band, so sanh voi hieu nang text_bert tren SM test (QWK=0.329).
"""

import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_baseline_audio import (  # noqa: E402
    NUM_CLASSES,
    PROJECT_ROOT,
    compute_overall_metrics,
    compute_per_band_metrics,
    corn_predict,
    format_confusion_matrix,
    format_per_band_table,
)
from train_text_bert import Config, TextBertModel, TextCollator  # noqa: E402

SM_METADATA_CSV = PROJECT_ROOT / "model" / "metadata.csv"
SD_METADATA_CSV = PROJECT_ROOT / "model" / "sd_text_metadata.csv"
TEXT_BERT_CHECKPOINT = PROJECT_ROOT / "model" / "experiments" / "text_bert" / "best_model.pt"
TEXT_BERT_RESULTS = PROJECT_ROOT / "model" / "experiments" / "text_bert" / "results.json"
OUTPUT_DIR = PROJECT_ROOT / "model" / "experiments" / "sd_generalization_text"


def log(msg: str):
    print(msg, flush=True)


class SDTextDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.rows = df.reset_index(drop=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        return {
            "text": row["transcript"],
            "label": int(row["cefr_ordinal"]),
            "band": row["cefr"],
            "id": row["id"],
        }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. Doi chieu speaker SD vs SM-TRAIN ----
    sm_df = pd.read_csv(SM_METADATA_CSV, dtype={"student_id": str}, keep_default_na=False, na_values=[""])
    sm_df["is_native"] = sm_df["is_native"].astype(str).str.strip() == "True"
    sm_train = sm_df[(~sm_df["is_native"]) & (sm_df["split"] == "train")]
    sm_train_speakers = set(zip(sm_train["region"], sm_train["student_id"]))
    log(f"So speaker (vung+ma so) trong SM TRAIN: {len(sm_train_speakers)}")

    sd_df = pd.read_csv(SD_METADATA_CSV, dtype={"student_id": str}, keep_default_na=False, na_values=[""])
    sd_df["is_native"] = sd_df["is_native"].astype(str).str.strip() == "True"
    sd_nonnative = sd_df[~sd_df["is_native"]].copy()
    log(f"Tong so mau SD (2 task PTJ_PIC+SMK_PIC, khong tinh ENS): {len(sd_nonnative)}")

    sd_nonnative["speaker_key"] = list(zip(sd_nonnative["region"], sd_nonnative["student_id"]))
    overlap_mask = sd_nonnative["speaker_key"].isin(sm_train_speakers)
    n_overlap = int(overlap_mask.sum())
    n_overlap_speakers = sd_nonnative.loc[overlap_mask, "speaker_key"].nunique()
    log(f"So mau SD co speaker TRUNG voi SM-TRAIN (se loai bo): {n_overlap} mau "
        f"({n_overlap_speakers} speaker khac nhau)")

    sd_eval = sd_nonnative[~overlap_mask].reset_index(drop=True)
    log(f"So mau SD dung de danh gia (speaker-disjoint voi SM-TRAIN): {len(sd_eval)}")
    log("\nPhan bo mau danh gia theo task x band:")
    log(sd_eval.groupby(["task", "cefr"]).size().to_string())

    # ---- 2. Nap model text_bert da train ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"\nDevice: {device}")
    checkpoint = torch.load(TEXT_BERT_CHECKPOINT, map_location=device, weights_only=False)
    config = Config(**checkpoint["config"])
    log(f"Da nap checkpoint text_bert (epoch {checkpoint.get('epoch')}), model_name={config.model_name}")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = TextBertModel(config, NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loader = DataLoader(
        SDTextDataset(sd_eval), batch_size=16, shuffle=False,
        collate_fn=TextCollator(tokenizer, config.max_length),
    )

    all_preds, all_labels, all_bands, all_ids = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(input_ids, attention_mask)
            preds = corn_predict(logits.float())
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch["labels"].tolist())
            all_bands.extend(batch["bands"])
            all_ids.extend(batch["ids"])

    # ---- 3. Danh gia ----
    overall = compute_overall_metrics(all_labels, all_preds)
    per_band = compute_per_band_metrics(all_labels, all_preds, all_bands)
    cm_str, cm_list = format_confusion_matrix(all_labels, all_preds)

    log("\n=== Ket qua text_bert tren SD (PTJ_PIC + SMK_PIC, speaker-disjoint voi SM-TRAIN) ===")
    for k, v in overall.items():
        log(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    log("\nBang metric theo band:")
    log(format_per_band_table(per_band))
    log("\nConfusion matrix:")
    log(cm_str)

    # so sanh voi SM test
    sm_test_metrics = None
    if TEXT_BERT_RESULTS.exists():
        with TEXT_BERT_RESULTS.open(encoding="utf-8") as f:
            sm_test_metrics = json.load(f)["test_metrics"]

    log("\n=== So sanh QWK: SM test (doc thoai) vs SD (hoi thoai) ===")
    sm_qwk = sm_test_metrics["qwk"] if sm_test_metrics else None
    sd_qwk = overall["qwk"]
    log(f"  SM test QWK : {sm_qwk}")
    log(f"  SD QWK      : {sd_qwk:.4f}")
    if sm_qwk is not None:
        log(f"  Chenh lech  : {sd_qwk - sm_qwk:+.4f} ({(sd_qwk - sm_qwk) / sm_qwk * 100:+.1f}% tuong doi)")

    output = {
        "n_sm_train_speakers": len(sm_train_speakers),
        "n_sd_samples_total": int(len(sd_nonnative)),
        "n_sd_samples_overlap_excluded": n_overlap,
        "n_sd_speakers_overlap_excluded": int(n_overlap_speakers),
        "n_sd_samples_evaluated": len(sd_eval),
        "sd_metrics": overall,
        "sd_per_band": per_band,
        "sd_confusion_matrix": cm_list,
        "sm_test_metrics_for_comparison": sm_test_metrics,
        "qwk_gap_sd_minus_sm": (sd_qwk - sm_qwk) if sm_qwk is not None else None,
        "note": "Danh gia tren gold transcript SD (khong qua Whisper), trong khi text_bert duoc "
                "train tren whisper_transcript cua SM - co lech mien nhe can luu y khi dien giai.",
    }
    results_path = OUTPUT_DIR / "results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    log(f"\nDa ghi ket qua vao {results_path}")


if __name__ == "__main__":
    main()
