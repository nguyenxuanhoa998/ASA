"""
Giai doan 4 - Buoc 2a: gop du lieu SpeechOcean762 (diem pronunciation muc cau, co san) thanh
model/speechocean_metadata.csv, dung de neo (ground) trait pronunciation o Buoc 2b.

Nguon: dataset/speechocean762/speechocean762/
  - train/wav.scp, test/wav.scp: id -> duong dan wav (da co san split chinh thuc, 2500+2500)
  - resource/scores.json: diem muc cau da tong hop (accuracy/completeness/fluency/prosodic/total,
    thang 0-10) + text doc mau

Verify moi file audio la 16kHz/mono (SpeechOcean762 von phat hanh o dinh dang nay); file nao khong
dat thi convert bang ffmpeg ra thu muc WAVE_16K_MONO/ (giu nguyen cau truc SPEAKERxxxx/), audio_path
trong CSV se tro toi ban da convert cho nhung file do.
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SO_ROOT = PROJECT_ROOT / "dataset" / "speechocean762" / "speechocean762"
OUTPUT_CSV = PROJECT_ROOT / "model" / "speechocean_metadata.csv"
CONVERTED_DIR = SO_ROOT / "WAVE_16K_MONO"

TARGET_SR = 16000
TARGET_CHANNELS = 1


def log(msg: str):
    print(msg, flush=True)


def load_wav_scp(path: Path) -> dict:
    mapping = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            utt_id, rel_path = line.split(maxsplit=1)
            mapping[utt_id] = rel_path
    return mapping


def convert_to_16k_mono(src_path: Path, dst_path: Path):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src_path),
           "-ar", str(TARGET_SR), "-ac", str(TARGET_CHANNELS), "-c:a", "pcm_s16le", str(dst_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg loi khi convert {src_path}: {result.stderr.strip()}")


def main():
    log(f"Doc scores: {SO_ROOT / 'resource' / 'scores.json'}")
    with (SO_ROOT / "resource" / "scores.json").open(encoding="utf-8") as f:
        scores = json.load(f)
    log(f"Tong so utterance co diem: {len(scores)}")

    rows = []
    n_missing_score = 0
    for split_name in ("train", "test"):
        wav_scp = load_wav_scp(SO_ROOT / split_name / "wav.scp")
        log(f"Split {split_name}: {len(wav_scp)} utterance theo wav.scp")
        for utt_id, rel_path in wav_scp.items():
            if utt_id not in scores:
                n_missing_score += 1
                continue
            s = scores[utt_id]
            rows.append({
                "id": utt_id,
                "audio_path": rel_path,  # se cap nhat lai neu can convert
                "split": split_name,
                "accuracy": s["accuracy"],
                "fluency": s["fluency"],
                "prosody": s["prosodic"],
                "total": s["total"],
                "text": s.get("text", ""),
            })
    log(f"So utterance thieu diem (bo qua): {n_missing_score}")
    log(f"Tong so dong: {len(rows)}")

    # ---- Verify 16kHz/mono, convert neu can ----
    log("\nDang verify sample rate / so kenh cho tung file audio...")
    n_ok = 0
    n_converted = 0
    n_error = 0
    for row in tqdm(rows, file=sys.stdout, dynamic_ncols=True):
        abs_src = SO_ROOT / row["audio_path"]
        try:
            info = sf.info(str(abs_src))
        except Exception as e:  # noqa: BLE001
            log(f"Loi doc audio {abs_src}: {e}")
            n_error += 1
            continue

        if info.samplerate == TARGET_SR and info.channels == TARGET_CHANNELS:
            n_ok += 1
            # audio_path tuong doi so voi PROJECT_ROOT
            row["audio_path"] = str((SO_ROOT / row["audio_path"]).relative_to(PROJECT_ROOT)).replace("\\", "/")
            continue

        # can convert
        rel = Path(row["audio_path"])
        dst_abs = CONVERTED_DIR / rel.relative_to(rel.parts[0]) if rel.parts[0] == "WAVE" else CONVERTED_DIR / rel.name
        try:
            if not dst_abs.exists():
                convert_to_16k_mono(abs_src, dst_abs)
            row["audio_path"] = str(dst_abs.relative_to(PROJECT_ROOT)).replace("\\", "/")
            n_converted += 1
        except Exception as e:  # noqa: BLE001
            log(f"Loi convert {abs_src}: {e}")
            n_error += 1

    log(f"\n=== VERIFY ===")
    log(f"Da dat chuan 16kHz/mono san: {n_ok}")
    log(f"Da convert sang 16kHz/mono: {n_converted}")
    log(f"Loi (bo qua khoi CSV): {n_error}")

    rows = [r for r in rows if Path(PROJECT_ROOT / r["audio_path"]).exists()]

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    log(f"\nDa ghi {OUTPUT_CSV} ({len(df)} dong)")
    log(df["split"].value_counts().to_string())

    log("\n=== Vi du 3 dong ===")
    for _, r in df.head(3).iterrows():
        log(f"id={r['id']} split={r['split']} accuracy={r['accuracy']} fluency={r['fluency']} "
            f"prosody={r['prosody']} total={r['total']} audio_path={r['audio_path']}")
        log(f"  text: {r['text']}")


if __name__ == "__main__":
    main()
