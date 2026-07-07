"""
Convert audio ICNALE Spoken Monologues (.mp3) sang .wav 16kHz/mono/PCM16 bang ffmpeg,
giu nguyen cau truc thu muc theo vung.
"""

import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "model" / "data for tuning" / "ICNALE_SM_Audio"
DST_ROOT = PROJECT_ROOT / "model" / "data for tuning" / "ICNALE_SM_AUDIO_WAV"

REGIONS = ["CHN", "ENS", "HKG", "IDN", "JPN", "KOR", "PAK", "PHL", "SIN", "THA", "TWN"]

MAX_WORKERS = 6


def convert_one(mp3_path: Path, wav_path: Path):
    if wav_path.exists():
        return ("skipped", mp3_path, None)

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(mp3_path),
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return ("error", mp3_path, result.stderr.strip())
    return ("converted", mp3_path, None)


def main():
    if not SRC_ROOT.exists():
        print(f"Khong tim thay thu muc nguon: {SRC_ROOT}")
        sys.exit(1)

    tasks = []
    for region_dir in sorted(SRC_ROOT.iterdir()):
        if not region_dir.is_dir():
            continue
        name = region_dir.name
        if not any(f"_{r}_" in name for r in REGIONS):
            continue

        dst_dir = DST_ROOT / f"{name}_WAV"
        for mp3_path in sorted(region_dir.glob("*.mp3")):
            wav_path = dst_dir / (mp3_path.stem + ".wav")
            tasks.append((mp3_path, wav_path))

    total = len(tasks)
    print(f"Tong so file .mp3 tim thay: {total}")
    if total == 0:
        print("Khong co file nao de convert.")
        return

    converted = 0
    skipped = 0
    errors = []
    done_count = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(convert_one, mp3, wav): mp3 for mp3, wav in tasks}
        for future in as_completed(futures):
            status, mp3_path, err = future.result()
            done_count += 1
            if status == "converted":
                converted += 1
            elif status == "skipped":
                skipped += 1
            elif status == "error":
                errors.append((mp3_path, err))

            if done_count % 100 == 0 or done_count == total:
                print(f"Tien do: {done_count}/{total} "
                      f"(converted={converted}, skipped={skipped}, error={len(errors)})")

    print("\n=== KET QUA ===")
    print(f"Tong so file: {total}")
    print(f"Da convert: {converted}")
    print(f"Da bo qua (da ton tai): {skipped}")
    print(f"Loi: {len(errors)}")
    if errors:
        print("\nChi tiet loi:")
        for mp3_path, err in errors:
            print(f" - {mp3_path}: {err}")


if __name__ == "__main__":
    main()
