import csv
import random
import re
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUDIO_ROOT = PROJECT_ROOT / "model" / "data for tuning" / "ICNALE_SM_AUDIO_WAV"
TRANSCRIPT_ROOT = PROJECT_ROOT / "dataset" / "ICNALE_SM_2.1"
SM0_DIR = TRANSCRIPT_ROOT / "SM_0_Unclassified_Unmerged"
SM1_DIR = TRANSCRIPT_ROOT / "SM_1_Classified_Unmerged"
OUTPUT_CSV = PROJECT_ROOT / "model" / "metadata.csv"

VALID_REGIONS = {"CHN", "ENS", "HKG", "IDN", "JPN", "KOR", "PAK", "PHL", "SIN", "THA", "TWN"}
CEFR_ORDINAL = {"A2_0": 0, "B1_1": 1, "B1_2": 2, "B2_0": 3}
CEFR_BAND_ORDER = ["A2_0", "B1_1", "B1_2", "B2_0", "NA"]
SPLIT_ORDER = ["train", "val", "test", "native"]

RANDOM_SEED = 42
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15

# Some ICNALE filenames have a duplicate-take suffix like "(1)" that transcripts don't have.
DUP_SUFFIX_RE = re.compile(r"\(\d+\)$")


def build_transcript_index():
    """Returns (exact_index, fallback_index).

    exact_index maps the full cleaned stem (region_task_id_cefr) to a path.
    fallback_index maps (region, task, student_id) to the list of candidate
    paths sharing that key, used when the CEFR suffix differs between the
    audio release and the transcript release for the same recording.
    """
    exact_index = {}
    fallback_index = defaultdict(list)

    seen_stems_per_key = defaultdict(set)

    def add(txt_path):
        exact_index.setdefault(txt_path.stem, txt_path)
        _, _, _, _, clean = parse_wav_stem(txt_path.stem)
        key = tuple(clean.split("_")[1:4])
        if txt_path.stem not in seen_stems_per_key[key]:
            seen_stems_per_key[key].add(txt_path.stem)
            fallback_index[key].append(txt_path)

    for txt_path in SM0_DIR.glob("*.txt"):
        add(txt_path)
    for txt_path in SM1_DIR.rglob("*.txt"):
        add(txt_path)
    return exact_index, fallback_index


def parse_wav_stem(stem):
    clean = DUP_SUFFIX_RE.sub("", stem)
    parts = clean.split("_")
    region = parts[1]
    task = parts[2]
    student_id = parts[3]
    cefr_raw = "_".join(parts[4:])
    return region, task, student_id, cefr_raw, clean


def assign_splits(non_native_rows):
    groups = defaultdict(list)
    for row in non_native_rows:
        groups[(row["region"], row["student_id"])].append(row)

    groups_by_band = defaultdict(list)
    band_mismatches = []
    for key, group_rows in groups.items():
        bands = sorted({row["cefr"] for row in group_rows})
        if len(bands) > 1:
            band_mismatches.append((key, bands))
        groups_by_band[bands[0]].append((key, group_rows))

    rng = random.Random(RANDOM_SEED)
    for band, group_list in groups_by_band.items():
        group_list.sort(key=lambda item: item[0])  # deterministic order before shuffling
        rng.shuffle(group_list)
        total_samples = sum(len(rows) for _, rows in group_list)
        target_train = total_samples * TRAIN_RATIO
        target_val = total_samples * (TRAIN_RATIO + VAL_RATIO)

        running = 0
        for _, group_rows in group_list:
            if running < target_train:
                split = "train"
            elif running < target_val:
                split = "val"
            else:
                split = "test"
            for row in group_rows:
                row["split"] = split
            running += len(group_rows)

    return band_mismatches


def main():
    exact_index, fallback_index = build_transcript_index()

    wav_files = sorted(AUDIO_ROOT.glob("ICNALE_SM_*_WAV/*.wav"))

    rows = []
    missing_transcripts = []
    fallback_used = []

    for wav_path in wav_files:
        stem = wav_path.stem
        region, task, student_id, cefr_raw, clean_stem = parse_wav_stem(stem)

        if region not in VALID_REGIONS:
            print(f"CANH BAO: vung khong hop le '{region}' tu file {wav_path.name}, bo qua.")
            continue

        is_native = region == "ENS"
        cefr = "NA" if is_native else cefr_raw
        cefr_ordinal = -1 if is_native else CEFR_ORDINAL.get(cefr_raw)

        txt_path = exact_index.get(clean_stem)
        if txt_path is None:
            candidates = fallback_index.get((region, task, student_id), [])
            if len(candidates) == 1:
                txt_path = candidates[0]
                fallback_used.append((stem, txt_path.stem))

        if txt_path is not None:
            transcript = txt_path.read_text(encoding="utf-8-sig").strip()
        else:
            transcript = ""
            missing_transcripts.append(stem)

        rows.append({
            "id": stem,
            "audio_path": wav_path.relative_to(PROJECT_ROOT).as_posix(),
            "transcript": transcript,
            "region": region,
            "task": task,
            "student_id": student_id,
            "cefr": cefr,
            "cefr_ordinal": cefr_ordinal,
            "is_native": is_native,
            "split": None,
        })

    native_rows = [r for r in rows if r["is_native"]]
    non_native_rows = [r for r in rows if not r["is_native"]]

    for row in native_rows:
        row["split"] = "native"

    band_mismatches = assign_splits(non_native_rows)

    all_rows = native_rows + non_native_rows
    all_rows.sort(key=lambda r: r["id"])

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "audio_path", "transcript", "region", "task", "student_id",
                  "cefr", "cefr_ordinal", "is_native", "split"]
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Da ghi {OUTPUT_CSV}")
    print(f"Tong so dong: {len(all_rows)} | Tong so file .wav tim thay: {len(wav_files)}")

    if fallback_used:
        print(f"\n{len(fallback_used)} file khop transcript qua fallback "
              f"(nhan CEFR trong ten file audio khac voi transcript):")
        for wav_stem, txt_stem in fallback_used:
            print(f" - {wav_stem} -> {txt_stem}")

    if band_mismatches:
        print(f"\nCANH BAO: {len(band_mismatches)} sinh vien co nhan CEFR khong dong nhat giua cac task:")
        for key, bands in band_mismatches[:10]:
            print(f" - {key}: {bands}")

    print("\nPhan bo mau theo band CEFR x split:")
    table = defaultdict(int)
    for r in all_rows:
        table[(r["cefr"], r["split"])] += 1

    header = "band".ljust(8) + "".join(s.rjust(10) for s in SPLIT_ORDER) + "total".rjust(10)
    print(header)
    for band in CEFR_BAND_ORDER:
        counts = [table.get((band, s), 0) for s in SPLIT_ORDER]
        total = sum(counts)
        if total == 0:
            continue
        print(band.ljust(8) + "".join(str(c).rjust(10) for c in counts) + str(total).rjust(10))

    print(f"\nSo file thieu transcript: {len(missing_transcripts)}")
    if missing_transcripts:
        preview = missing_transcripts[:20]
        for name in preview:
            print(f" - {name}")
        if len(missing_transcripts) > len(preview):
            print(f" ... va {len(missing_transcripts) - len(preview)} file khac")


if __name__ == "__main__":
    main()
