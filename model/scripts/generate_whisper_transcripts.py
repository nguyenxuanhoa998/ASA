"""
Sinh transcript tu dong bang faster-whisper (large-v3, tu dong fallback medium neu OOM) cho toan bo
audio trong model/metadata.csv. Ghi ra model/metadata_whisper.csv (them cot whisper_transcript,
KHONG ghi de metadata.csv). Tinh WER (chuan hoa lowercase + bo dau cau) giua whisper_transcript va
transcript goc, tong the va theo band CEFR, luu vao model/experiments/whisper_asr/wer_results.json.
"""

import argparse
import gc
import json
import os
import re
import string
import sys
from pathlib import Path

import jiwer
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METADATA_CSV = PROJECT_ROOT / "model" / "metadata.csv"
OUTPUT_CSV = PROJECT_ROOT / "model" / "metadata_whisper.csv"
OUTPUT_DIR = PROJECT_ROOT / "model" / "experiments" / "whisper_asr"

MODEL_FALLBACK_CHAIN = ["large-v3", "medium"]
COMPUTE_TYPE = "int8_float16"
CEFR_BAND_ORDER = ["A2_0", "B1_1", "B1_2", "B2_0", "NA"]

def setup_ctranslate2_dll_dirs():
    """ctranslate2 (faster-whisper backend) tren Windows can cac DLL CUDA runtime nay; dam bao co
    the tim thay du chua cai dat kieu nao (PATH, cung thu muc package, ...).

    QUAN TRONG: chi goi ham nay khi thuc su chay faster-whisper (tu main(), khong o module scope).
    Neu chay o module-level thi moi script khac chi import tu file nay (vi du de dung lai
    normalize_text) se vo tinh chen thu muc DLL nvidia-cudnn-cu12 (ban standalone) len dau PATH,
    khien torch nap nham sublibrary cuDNN khac phien ban voi ban torch tu bundle -> loi
    CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH khi goi conv1d o cac script khac (da gap phai voi
    train_view_specific.py).
    """
    nvidia_site_packages = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    for sub in ("cublas", "cudnn", "cuda_nvrtc", "cuda_runtime", "nvjitlink"):
        bin_dir = nvidia_site_packages / sub / "bin"
        if bin_dir.is_dir():
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def log(msg: str):
    print(msg, flush=True)


def is_oom_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    keywords = [
        "out of memory", "cuda failed", "cuda_error_out_of_memory",
        "cudnn_status_alloc_failed", "cublas_status_alloc_failed", "failed to allocate",
    ]
    return any(k in msg for k in keywords)


def load_model_with_fallback(chain=MODEL_FALLBACK_CHAIN):
    from faster_whisper import WhisperModel
    last_exc = None
    for i, model_size in enumerate(chain):
        try:
            log(f"Dang nap model faster-whisper '{model_size}' (compute_type={COMPUTE_TYPE})...")
            model = WhisperModel(model_size, device="cuda", compute_type=COMPUTE_TYPE)
            log(f"Da nap model '{model_size}' thanh cong.")
            if i > 0:
                log(f"CANH BAO: da fallback tu '{chain[0]}' xuong '{model_size}' do OOM.")
            return model, model_size
        except Exception as e:  # noqa: BLE001 - can bat rong vi loi ctranslate2 khong co type rieng
            if is_oom_error(e) and model_size != chain[-1]:
                log(f"OOM khi nap model '{model_size}': {e}\nThu fallback xuong model nho hon...")
                last_exc = e
                gc.collect()
                continue
            raise
    raise RuntimeError(f"Khong the nap duoc model faster-whisper nao trong {chain}") from last_exc


def normalize_text(text) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def transcribe_one(model, audio_path: str) -> str:
    segments, _info = model.transcribe(audio_path, language="en", task="transcribe")
    return " ".join(seg.text.strip() for seg in segments).strip()


def parse_args():
    parser = argparse.ArgumentParser(description="Sinh transcript tu dong bang faster-whisper")
    parser.add_argument("--debug_max_samples", type=int, default=0,
                         help="0 = dung toan bo metadata.csv; >0 chi lay N dong dau de test nhanh")
    parser.add_argument("--output_csv", type=str, default=str(OUTPUT_CSV),
                         help="Duong dan file CSV dau ra (mac dinh model/metadata_whisper.csv)")
    parser.add_argument("--output_dir", type=str, default=str(OUTPUT_DIR),
                         help="Thu muc ghi wer_results.json")
    return parser.parse_args()


def main():
    setup_ctranslate2_dll_dirs()
    args = parse_args()
    output_csv = Path(args.output_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log(f"Doc metadata: {METADATA_CSV}")
    df = pd.read_csv(METADATA_CSV, dtype={"student_id": str}, keep_default_na=False, na_values=[""])
    if args.debug_max_samples > 0:
        df = df.iloc[: args.debug_max_samples].reset_index(drop=True)
        log(f"[DEBUG] Gioi han {args.debug_max_samples} dong dau.")
    log(f"Tong so mau: {len(df)}")

    model, model_size_used = load_model_with_fallback()
    oom_fallback_happened = model_size_used != MODEL_FALLBACK_CHAIN[0]

    whisper_transcripts = []
    n_missing_audio = 0
    n_transcribe_errors = 0

    pbar = tqdm(df.itertuples(index=False), total=len(df), file=sys.stdout, dynamic_ncols=True)
    for i, row in enumerate(pbar):
        audio_path = PROJECT_ROOT / row.audio_path
        text = ""
        if not audio_path.exists():
            n_missing_audio += 1
        else:
            try:
                text = transcribe_one(model, str(audio_path))
            except Exception as e:  # noqa: BLE001
                if is_oom_error(e):
                    log(f"\nOOM khi transcribe '{row.id}' bang model '{model_size_used}' -> "
                        f"fallback model nho hon giua chung...")
                    del model
                    gc.collect()
                    idx = MODEL_FALLBACK_CHAIN.index(model_size_used)
                    if idx + 1 < len(MODEL_FALLBACK_CHAIN):
                        from faster_whisper import WhisperModel
                        model_size_used = MODEL_FALLBACK_CHAIN[idx + 1]
                        model = WhisperModel(model_size_used, device="cuda", compute_type=COMPUTE_TYPE)
                        oom_fallback_happened = True
                        log(f"Da fallback sang '{model_size_used}', thu lai mau nay...")
                        try:
                            text = transcribe_one(model, str(audio_path))
                        except Exception as e2:  # noqa: BLE001
                            n_transcribe_errors += 1
                            log(f"Van loi sau fallback ('{row.id}'): {e2}")
                    else:
                        n_transcribe_errors += 1
                        log(f"OOM ngay ca voi model nho nhat trong danh sach ('{row.id}'), bo qua mau nay.")
                else:
                    n_transcribe_errors += 1
                    log(f"Loi transcribe '{row.id}': {e}")

        whisper_transcripts.append(text)
        pbar.set_postfix(model=model_size_used, missing=n_missing_audio, errors=n_transcribe_errors)

        del audio_path, text
        if (i + 1) % 100 == 0:
            gc.collect()
    pbar.close()

    df["whisper_transcript"] = whisper_transcripts
    df.to_csv(output_csv, index=False, encoding="utf-8")
    log(f"\nDa ghi {output_csv}")
    log(f"Model cuoi cung su dung: {model_size_used} (fallback do OOM: {oom_fallback_happened})")
    log(f"So file audio thieu: {n_missing_audio} | So loi transcribe: {n_transcribe_errors}")

    # ---- Verify: so transcript khop so file audio ----
    n_non_empty = int((df["whisper_transcript"].fillna("").str.len() > 0).sum())
    log(f"\n=== VERIFY ===")
    log(f"Tong so dong metadata_whisper.csv: {len(df)} (khop tong so audio trong metadata.csv goc)")
    log(f"So dong co whisper_transcript khong rong: {n_non_empty}/{len(df)} "
        f"(rong = thieu audio hoac loi transcribe, da liet ke o tren)")

    # ---- WER ----
    log("\nDang tinh WER...")
    gold = df["transcript"].fillna("")
    hyp = df["whisper_transcript"].fillna("")
    has_gold = gold.str.strip().astype(bool)
    has_hyp = hyp.str.strip().astype(bool)
    valid_mask = has_gold & has_hyp
    n_no_gold = int((~has_gold).sum())
    n_no_hyp = int((~has_hyp).sum())
    log(f"So dong khong co gold transcript (bo qua khi tinh WER): {n_no_gold}")
    log(f"So dong khong co whisper transcript (bo qua khi tinh WER): {n_no_hyp}")

    valid_df = df[valid_mask].copy()
    valid_df["_gold_norm"] = valid_df["transcript"].map(normalize_text)
    valid_df["_hyp_norm"] = valid_df["whisper_transcript"].map(normalize_text)

    overall_wer = jiwer.wer(valid_df["_gold_norm"].tolist(), valid_df["_hyp_norm"].tolist())
    log(f"WER tong the: {overall_wer:.4f} (tren {len(valid_df)} mau)")

    per_band = {}
    for band in CEFR_BAND_ORDER:
        band_df = valid_df[valid_df["cefr"] == band]
        if len(band_df) == 0:
            continue
        band_wer = jiwer.wer(band_df["_gold_norm"].tolist(), band_df["_hyp_norm"].tolist())
        per_band[band] = {"n": len(band_df), "wer": band_wer}
        log(f"  WER band {band}: {band_wer:.4f} (n={len(band_df)})")

    results = {
        "model_used": model_size_used,
        "compute_type": COMPUTE_TYPE,
        "oom_fallback_happened": oom_fallback_happened,
        "total_samples": len(df),
        "n_missing_audio": n_missing_audio,
        "n_transcribe_errors": n_transcribe_errors,
        "n_no_gold_transcript": n_no_gold,
        "n_no_whisper_transcript": n_no_hyp,
        "n_used_for_wer": len(valid_df),
        "overall_wer": overall_wer,
        "per_band_wer": per_band,
    }
    wer_path = output_dir / "wer_results.json"
    with wer_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log(f"Da ghi {wer_path}")

    # ---- Vi du de kiem mat ----
    log("\n=== Vi du (audio -> whisper -> gold) ===")
    sample_rows = valid_df.sample(n=min(5, len(valid_df)), random_state=42)
    for _, r in sample_rows.iterrows():
        log(f"\nID: {r['id']} (band={r['cefr']})")
        log(f"  audio:   {r['audio_path']}")
        log(f"  whisper: {r['whisper_transcript'][:200]}")
        log(f"  gold:    {r['transcript'][:200]}")

    gc.collect()
    log("\nHOAN TAT.")


if __name__ == "__main__":
    main()
