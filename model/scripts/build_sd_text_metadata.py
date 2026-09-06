"""
Giai doan 4 - Buoc 3 (phu): build model/sd_text_metadata.csv tu ICNALE Spoken Dialogues (SD)
de danh gia generalization doc thoai (SM) -> hoi thoai (SD) o muc text-only, KHONG dung audio/video.

Chi lay 2 task khop chu de voi SM: Task_03_PTJ_Picture (part-time job) va Task_09_SMK_Picture
(smoking) - day la 2 task mo ta tranh lien tuc, cau truc gan voi doc thoai SM nhat trong so 10 task
cua bo hoi thoai SD (khac voi cac task hoi-dap/roleplay ngat quang).

Ten file: SD_<VUNG>_<SOTASK>_<MA_TASK>_xx_<MASV>_<CEFR>.txt
Luu y: nhan A2 trong SD ghi la "A2.0" (dau cham) thay vi "A2_0" (gach duoi nhu SM) - da chuan hoa.
"""

import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SD_ROOT = PROJECT_ROOT / "dataset" / "ICNALE_SD_1.4" / "SD_1_Classified_Unmerged"
OUTPUT_CSV = PROJECT_ROOT / "model" / "sd_text_metadata.csv"

TASK_FOLDERS = ["Task_03_PTJ_Picture", "Task_09_SMK_Picture"]

FILENAME_RE = re.compile(
    r"^SD_(?P<region>[A-Z]+)_(?P<tasknum>\d+)_(?P<taskcode>[A-Z]+_[A-Z]+)_xx_(?P<student_id>\d+)_(?P<cefr>.+)$"
)
CEFR_ORDINAL = {"A2_0": 0, "B1_1": 1, "B1_2": 2, "B2_0": 3}


def log(msg: str):
    print(msg, flush=True)


def main():
    rows = []
    n_unparsed = 0
    n_unknown_cefr = 0

    for folder_name in TASK_FOLDERS:
        folder = SD_ROOT / folder_name
        txt_files = sorted(folder.glob("*.txt"))
        log(f"{folder_name}: {len(txt_files)} file .txt")
        for txt_path in txt_files:
            m = FILENAME_RE.match(txt_path.stem)
            if not m:
                log(f"  CANH BAO: khong parse duoc ten file: {txt_path.name}")
                n_unparsed += 1
                continue
            d = m.groupdict()
            region = d["region"]
            task = d["taskcode"]
            student_id = d["student_id"]
            cefr_raw = d["cefr"].replace(".", "_")  # "A2.0" -> "A2_0"

            is_native = region == "ENS"
            if is_native:
                cefr = "NA"
                cefr_ordinal = -1
            else:
                cefr = cefr_raw
                cefr_ordinal = CEFR_ORDINAL.get(cefr_raw)
                if cefr_ordinal is None:
                    log(f"  CANH BAO: nhan CEFR la '{cefr_raw}' khong nhan dien duoc: {txt_path.name}")
                    n_unknown_cefr += 1
                    continue

            transcript = txt_path.read_text(encoding="utf-8-sig").strip()
            rows.append({
                "id": txt_path.stem,
                "region": region,
                "task": task,
                "student_id": student_id,
                "cefr": cefr,
                "cefr_ordinal": cefr_ordinal,
                "is_native": is_native,
                "transcript": transcript,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    log(f"\nDa ghi {OUTPUT_CSV} ({len(df)} dong)")
    log(f"So file khong parse duoc ten: {n_unparsed}")
    log(f"So file nhan CEFR la khong nhan dien duoc: {n_unknown_cefr}")

    log("\n=== Phan bo theo task x band ===")
    log(df.groupby(["task", "cefr"]).size().to_string())

    log(f"\n=== Phan bo is_native ===")
    log(df["is_native"].value_counts().to_string())


if __name__ == "__main__":
    main()
