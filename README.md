# ASA — Automated Speaking Assessment có giải thích (đa phương thức)

> File này viết cho cả người lẫn cho một phiên Claude Code mới bắt đầu — đọc xong là hiểu toàn bộ
> dự án, dữ liệu, kết quả đã có, và biết chạy tiếp từ đâu.

## 1. Tổng quan đề tài

Đề tài NCKH sinh viên (Khoa CNTT, Trường Đại học Hà Nội), chủ nhiệm Nguyễn Xuân Hòa, GVHD TS.
Nguyễn Xuân Thắng:

**"Nghiên cứu hệ thống chấm điểm kỹ năng nói tiếng Anh tự động có giải thích dựa trên mô hình đa
phương thức và học phân tích từ nhãn tổng thể"**

Mục tiêu: xây dựng hệ thống ASA (Automatic Speaking Assessment) đa phương thức — kết hợp encoder
âm thanh tự giám sát (wav2vec 2.0) với nhánh văn bản dựa trên transcript (Whisper + BERT) qua
cross-modal attention — có khả năng **giải thích** kết quả chấm (fluency, pronunciation,
coherence...) dù dữ liệu huấn luyện chỉ có holistic label, thông qua **view-specific constraint
learning**. Đánh giá theo giao thức **speaker-disjoint** trên các bộ dữ liệu công khai: ICNALE
Spoken Monologues (đang dùng), ICNALE Spoken Dialogues và SpeechOcean762 (chưa động tới).

### 5 giai đoạn theo thuyết minh (và trạng thái)

| # | Nội dung | Mốc | Trạng thái |
|---|---|---|---|
| 1 | Tổng quan tài liệu, setup môi trường, tải + tiền xử lý ICNALE (và SpeechOcean762) | T1–T2/2026 | ✅ Xong với ICNALE SM. ⚠️ SpeechOcean762 **chưa đụng tới** (có sẵn trong `dataset/speechocean762/` nhưng chưa tiền xử lý — có thể cần cho Giai đoạn 4, auxiliary pronunciation learning) |
| 2 | Baseline audio-only: wav2vec 2.0 + ordinal CEFR head | T3–T4/2026 | ✅ Xong — 3 thí nghiệm ablation (frozen/fine-tune/fine-tune+aug) |
| 3 | Nhánh text: Whisper ASR + BERT + cross-modal attention fusion | T5–T6/2026 | ✅ Xong — Whisper transcript, BERT text-only, multimodal fusion |
| 4 | View-specific constraint loss + auxiliary pronunciation (SpeechOcean762) + ablation | T7–T9/2026 | 🔜 **Đang bắt đầu** |
| 5 | Demo web app (FastAPI + Gradio) | T10/2026 | ⏳ Chưa bắt đầu |

**Lưu ý tiến độ:** theo mốc gốc, Giai đoạn 1–2 đáng lẽ xong trước tháng 4/2026; thực tế hoàn thành
đầu/giữa tháng 7/2026 (chậm ~2-3 tháng so với kế hoạch ban đầu). Giai đoạn 3 sau đó làm rất nhanh
(trong khoảng 1 tuần, 07/07 → 15/07/2026) nên phần nào bù được tiến độ.

## 2. Cấu trúc thư mục

```
dataset/                              # KHONG trong repo (xem muc 3) — gom ICNALE_SM_2.1 (transcript
                                       # goc), ICNALE_SD_1.4, L2_ARCTIC, speechocean762 (chua dung)
model/
  data for tuning/                    # KHONG trong repo (xem muc 3) — audio goc + wav da convert
  metadata.csv                        # KHONG trong repo (ban quyen transcript ICNALE) — xem muc 3
  metadata_whisper.csv                # KHONG trong repo (cung ly do) — metadata.csv + cot whisper_transcript
  scripts/
    convert_icnale_to_wav.py          # Giai doan 1: mp3 -> wav 16kHz/mono/PCM16
    build_metadata.py                 # Giai doan 1: gop audio+transcript+split -> metadata.csv
    generate_whisper_transcripts.py   # Giai doan 3: sinh whisper_transcript + tinh WER
    train_baseline_audio.py           # Giai doan 2: audio-only (frozen/fine-tune/fine-tune+aug qua co CLI)
    train_text_bert.py                # Giai doan 3: text-only (BERT tren whisper_transcript)
    train_multimodal.py               # Giai doan 3: multimodal fusion (audio+text, 2 tang Tier1/Tier2)
    evaluate_checkpoint.py            # Tien ich: danh gia lai 1 checkpoint co san, khong train them
    train_view_specific.py            # Giai doan 4: SAP CO — view-specific constraint loss (chua viet)
  experiments/
    baseline_audio/                   # Run 1: frozen (chi train pooling+head)
    baseline_audio_ft/                # Run 2: fine-tune 4 lop transformer tren cung
    baseline_audio_ft_aug/            # Run 3: fine-tune + augmentation + regularization manh hon (TOT NHAT audio-only)
    whisper_asr/                      # Ket qua sinh transcript Whisper + WER
    text_bert/                        # Text-only BERT
    multimodal_fusion/                # Fusion audio+text (TOT NHAT hien tai, xem muc 6)
    # moi thu muc: results.json (metric+config) + train.log (log sach) trong repo;
    # best_model.pt va train_console.log (tqdm) KHONG trong repo — xem muc 3
tài liệu/                             # thuyet minh de tai + tai lieu khao cuu ky thuat (docx)
                                       # (mot so file co thong tin ca nhan da bi loai khoi repo, xem .gitignore)
requirements.txt
.gitignore
```

## 3. Dữ liệu — không kèm trong repo

Dữ liệu âm thanh, `metadata.csv`/`metadata_whisper.csv` (chứa transcript có bản quyền ICNALE), và
mọi checkpoint (`*.pt`, ~380MB/file) **không** nằm trong repo GitHub (`.gitignore` loại trừ toàn
bộ — xem file đó để biết chính xác pattern nào bị loại). Để tái lập từ đầu:

1. Tải **ICNALE Spoken Monologues** (audio `.mp3` + transcript) từ trang chủ ICNALE:
   http://language.sakura.ne.jp/icnale/ (cần xin phép/đăng ký theo quy định của nhóm nghiên cứu).
2. Đặt audio gốc vào: `model/data for tuning/ICNALE_SM_Audio/ICNALE_SM_<VUNG>_N<xxx>/*.mp3`
   (11 vùng: CHN, ENS, HKG, IDN, JPN, KOR, PAK, PHL, SIN, THA, TWN — ENS là nhóm bản ngữ).
3. Đặt transcript (`SM_0_Unclassified_Unmerged/`, `SM_1_Classified_Unmerged/`, ...) vào:
   `dataset/ICNALE_SM_2.1/`.
4. Chạy pipeline ở mục 5 theo thứ tự để tái tạo `metadata.csv` → `metadata_whisper.csv` → các model.

### metadata.csv (Giai đoạn 1)

Sinh bởi `build_metadata.py`, 4413 dòng (khớp đúng tổng số file `.wav`). Cột: `id, audio_path,
transcript, region, task, student_id, cefr, cefr_ordinal, is_native, split`.

- `cefr_ordinal`: A2_0=0, B1_1=1, B1_2=2, B2_0=3, ENS (bản ngữ) = -1 và `cefr="NA"`.
  **⚠️ Bẫy pandas:** đọc CSV mặc định sẽ hiểu nhầm chuỗi `"NA"` là giá trị thiếu (NaN) — luôn đọc
  với `keep_default_na=False, na_values=[""]` (xem mục 7).
- Chia **train/val/test = 70/15/15**, **speaker-disjoint** (nhóm theo `student_id` trong cùng
  region, một sinh viên không bị tách giữa các tập), **stratified theo band CEFR**. Nhóm ENS tách
  riêng, `split="native"` (không dùng để train/eval CEFR — mọi script lọc `is_native=False`).

**Phân bố band CEFR:**

| Band | Train | Val | Test | Tổng |
|---|---|---|---|---|
| A2_0 | 281 | 61 | 61 | 403 |
| B1_1 | 623 | 133 | 129 | 885 |
| B1_2 | 1314 | 280 | 278 | 1872 |
| B2_0 | 461 | 96 | 96 | 653 |
| ENS (bản ngữ, `split="native"`) | — | — | — | 600 |
| **Tổng** | **2679** | **570** | **564** | **4413** |

Dữ liệu lệch mạnh về B1 (nhất là B1_2 ~42%), hai band biên A2_0/B2_0 ít mẫu nhất — nguyên nhân
chính gây hiện tượng "collapse" (mô hình luôn đoán về band giữa) quan sát được ở Giai đoạn 2.

### metadata_whisper.csv (Giai đoạn 3)

Sinh bởi `generate_whisper_transcripts.py` = `metadata.csv` + cột `whisper_transcript` (transcript
tự động sinh bằng Whisper `large-v3`, **KHÔNG dùng gold transcript** để đúng điều kiện triển khai
thực tế). WER tổng thể ~**26.2%** so với gold (xem mục 6). Nhánh text/multimodal dùng cột này làm
input.

## 4. Cài đặt môi trường

```bash
pip install -r requirements.txt
```

- **PyTorch**: cài bản CUDA khớp GPU của bạn theo https://pytorch.org/get-started/locally/. Máy
  dùng để phát triển: RTX 3050 Laptop 6GB VRAM, driver hỗ trợ CUDA 13.0 → dùng
  `--index-url https://download.pytorch.org/whl/cu130`.
- **ffmpeg** đã cài sẵn và có trong PATH.
- **faster-whisper**: xem lưu ý DLL ở mục 7 trước khi chạy `generate_whisper_transcripts.py` trên
  Windows.

## 5. Pipeline — thứ tự chạy từng script

```bash
# Giai doan 1: tien xu ly ICNALE
python "model/scripts/convert_icnale_to_wav.py"        # mp3 -> wav 16kHz/mono/PCM16
python "model/scripts/build_metadata.py"                # -> model/metadata.csv

# Giai doan 2: audio-only baseline (3 bien the qua co CLI, cung kien truc wav2vec2+CORN+class reweighting)
python "model/scripts/train_baseline_audio.py"          # Run 1: frozen (mac dinh)

python "model/scripts/train_baseline_audio.py" \        # Run 2: fine-tune
  --output_dir model/experiments/baseline_audio_ft \
  --unfreeze_top_n_layers 4 --max_audio_seconds 60 --patience 8

python "model/scripts/train_baseline_audio.py" \        # Run 3: fine-tune + augmentation (TOT NHAT audio-only)
  --output_dir model/experiments/baseline_audio_ft_aug \
  --unfreeze_top_n_layers 4 --max_audio_seconds 60 --patience 8 \
  --augment true --dropout 0.3 --weight_decay 0.05

# Giai doan 3: nhanh text + multimodal
python "model/scripts/generate_whisper_transcripts.py"  # -> model/metadata_whisper.csv + WER
python "model/scripts/train_text_bert.py"                # text-only BERT
python "model/scripts/train_multimodal.py"                # fusion audio+text (TOT NHAT hien tai)

# Tien ich: danh gia lai 1 checkpoint co san (khong train lai tu dau)
python "model/scripts/evaluate_checkpoint.py" \
  --checkpoint model/experiments/<ten_run>/best_model.pt \
  --output_dir model/experiments/<ten_run>
```

**Ghi chú chung cho mọi script train:**
- Đều tự chạy **smoke test** (vài batch) trước khi train full để dò `batch_size`/độ dài audio an
  toàn VRAM, tự động giảm nếu OOM và báo lại (log rõ cấu hình cuối cùng dùng).
- Đều có **early stopping theo val QWK**, seed cố định để tái lập.
- Đều dùng chung 5 metric đánh giá (PCC, RMSE, Macro Accuracy, Adjacent Accuracy ±1, QWK) + bảng
  per-band + confusion matrix, in ra cả val và test.
- Kết quả lưu vào `model/experiments/<output_dir>/{results.json, train.log, best_model.pt}`.
- Chạy lâu (audio: vài giờ; multimodal: ~1.5 giờ; Whisper large-v3 transcribe toàn bộ: **~7-9
  giờ**) → nên chạy nền + log ra file + tail live nếu cần theo dõi (xem mục 7).

### train_baseline_audio.py — các cờ CLI quan trọng

`--unfreeze_top_n_layers` (0=đóng băng hết, mặc định), `--max_audio_seconds` (mặc định 30, dùng 60
cho các run fine-tune), `--augment` (SpecAugment tích hợp sẵn của wav2vec2 + speed perturbation
±10% + Gaussian noise nhẹ, chỉ áp dụng khi train), `--dropout`, `--weight_decay`, `--patience`,
`--output_dir`. Toàn bộ field của `Config` dataclass trong file đều tự động thành cờ CLI.

### train_multimodal.py — cơ chế 2 tầng an toàn VRAM

Kết hợp wav2vec2 (warm-start từ `baseline_audio_ft_aug/best_model.pt`) + BERT (warm-start từ
`text_bert/best_model.pt`) qua cross-modal attention 2 chiều (audio↔text), attentive pooling mỗi
nhánh, concat, CORN head.

- **Tier 1 (ưu tiên, mặc định dùng nếu đủ VRAM):** chạy đồng thời cả 2 encoder (mặc định đóng băng
  hoàn toàn, chỉ train module fusion), fp16 + gradient checkpointing + batch nhỏ. Trên máy phát
  triển (RTX 3050 6GB), Tier 1 luôn thành công ngay ở cấu hình gốc (`batch_size=2,
  max_audio_seconds=60`), **chưa từng cần Tier 2**.
- **Tier 2 (fallback nếu Tier 1 OOM ngay cả ở `batch_size=1`):** đóng băng encoder hoàn toàn, trích
  xuất trước frame features (audio, ~3000 frame/mẫu) + token features (text, cố định 512 token) cho
  toàn bộ dữ liệu, lưu fp16 ra `model/experiments/multimodal_fusion/feature_cache/*.pt` (~5.4MB/mẫu,
  ~24GB toàn bộ), rồi chỉ train module fusion trên đặc trưng đã cache — rất nhẹ VRAM. Dùng
  `--force_feature_cache true` để ép test tầng này mà không cần đợi OOM thật.

## 6. Bảng kết quả tất cả experiment (tập TEST)

Đánh giá speaker-disjoint, 5 metric chuẩn + accuracy theo band. Chi tiết đầy đủ (per-band, confusion
matrix, config) trong `results.json` của từng thư mục experiment tương ứng.

| Metric | Frozen | Fine-tune | FT + Aug | Text-only (BERT) | **Multimodal** |
|---|---|---|---|---|---|
| PCC | 0.236 | 0.208 | 0.273 | 0.334 | **0.351** |
| RMSE | 0.902 | 1.145 | 0.958 | 1.055 | 1.004 |
| Macro Accuracy | 0.303 | 0.323 | 0.299 | 0.375 | **0.375** |
| Adjacent Accuracy (±1) | **0.908** | 0.785 | 0.895 | 0.863 | 0.876 |
| **QWK** | 0.202 | 0.202 | 0.261 | 0.329 | **0.344** |

**QWK progression: 0.202 → 0.202 → 0.261 → 0.329 → 0.344** — mỗi bước cải tiến kiến trúc đều tăng
QWK, multimodal (mô hình chính của đề tài) hiện là tốt nhất.

**Accuracy theo band (TEST):**

| Band | Frozen | Fine-tune | FT + Aug | Text-only | Multimodal |
|---|---|---|---|---|---|
| A2_0 | 0.000 | 0.262 | 0.082 | 0.082 | 0.082 |
| B1_1 | 0.512 | 0.372 | 0.519 | 0.558 | 0.419 |
| B1_2 | 0.701 | 0.522 | 0.543 | 0.317 | 0.446 |
| B2_0 | 0.000 | 0.135 | 0.052 | 0.542 | 0.552 |

**Whisper ASR (`large-v3`, `whisper_asr/wer_results.json`):** WER tổng thể **26.2%** (4412 mẫu, đã
chuẩn hóa lowercase + bỏ dấu câu). Theo band: A2_0=33.6%, B1_1=34.1%, B1_2=27.3%, B2_0=23.6%, ENS
(bản ngữ)=15.8% — WER giảm dần đều theo trình độ tăng, hợp lý về ngôn ngữ học.

### Phát hiện chính (để tham khảo khi viết báo cáo/bài báo)

- **Đánh đổi accuracy-tổng-thể vs. công bằng theo band**: bản frozen "ăn gian" điểm tổng bằng cách
  luôn đoán về band giữa (Adjacent Accuracy cao giả tạo) nhưng **collapse hoàn toàn** ở A2_0/B2_0
  (0% accuracy). Fine-tune phá được collapse (A2_0: 0%→26%, B2_0: 0%→14%) nhưng làm xấu chỉ số tổng
  thể. Augmentation kéo lại cân bằng hơn nhưng band biên tụt lại — **không có run nào thắng tuyệt
  đối trên mọi tiêu chí**, đây là nội dung ablation quan trọng cho báo cáo khoa học.
- **Audio vs. Text bổ trợ theo band khác nhau**: audio mạnh ở B1_2 (band đa số), text mạnh vượt trội
  ở B2_0 (0.052 vs 0.542!) — nội dung/từ vựng "lộ" trình độ cao tốt hơn tín hiệu prosody thuần audio
  cho band này. Cả hai yếu như nhau ở A2_0 (8.2%).
- **Multimodal**: vượt text-only về QWK/PCC/Macro Acc, **giữ được và cải thiện thêm** điểm mạnh B2_0
  của text (0.542→0.552), nhưng **chưa giữ trọn** điểm mạnh B1_2 của audio (0.543→0.446) — cross-modal
  attention cân bằng hơn giữa các band chứ chưa phải "cộng dồn điểm mạnh" hoàn hảo của cả hai nhánh.
  Đây chính là động lực cho Giai đoạn 4 (view-specific constraint learning).

## 7. Lưu ý môi trường & bài học (đọc trước khi chạy, tránh vấp lại)

- **Có 2 bản Python trên máy phát triển** — `C:\Users\hoa\AppData\Local\Python\pythoncore-3.14-64\`
  (Python 3.14, có đủ torch/transformers/faster-whisper...) và một bản Python 3.11 mới hơn xuất
  hiện sau trong PATH (`C:\Users\hoa\AppData\Local\Programs\Python\Python311\`, **không có gói nào**
  và không hỗ trợ vài cú pháp f-string mới). Lệnh `python` trần có thể trúng nhầm bản 3.11. Luôn
  gọi tường minh bản 3.14 (hoặc `py -3.14`) khi chạy script của repo này.
- **GPU**: RTX 3050 Laptop, 6GB VRAM — mọi script train đều có smoke test tự dò
  batch_size/độ dài input an toàn, không cần chỉnh tay trong điều kiện thông thường.
- **faster-whisper / ctranslate2 trên Windows**: lỗi `Library cublas64_12.dll is not found or
  cannot be loaded` dù đã cài `nvidia-cublas-cu12` — nguyên nhân là ctranslate2 gọi `LoadLibrary`
  trực tiếp trong code C++ nên **không** theo `os.add_dll_directory()`/`PATH` của Python một cách
  đáng tin cậy. Fix bền vững: copy thẳng `cublas64_12.dll` + `cublasLt64_12.dll` vào thư mục cài đặt
  package `ctranslate2` (site-packages/ctranslate2/) — Windows luôn ưu tiên tìm DLL cùng thư mục
  chứa module trước. `generate_whisper_transcripts.py` cũng tự thêm các thư mục DLL nvidia vào PATH
  lúc chạy như một lớp phòng thủ bổ sung.
- **DataLoader `num_workers=0` trên Windows**: dùng `num_workers>0` từng gây 2 lỗi — (1)
  `PicklingError` vì Windows dùng `spawn` nên hàm collate dạng closure không pickle được (đã sửa
  bằng class-based Collator, nhưng vẫn giữ `num_workers=0`); (2) `MemoryError` do mỗi worker
  process phải re-import toàn bộ torch/transformers (~1-2GB RAM/worker), dễ cạn RAM hệ thống. Mọi
  script đều mặc định `num_workers=0`.
- **pandas + chuỗi `"NA"`**: đọc CSV mặc định sẽ tự động hiểu chuỗi `"NA"` (nhãn band của nhóm ENS
  bản ngữ trong cột `cefr`) là giá trị thiếu (NaN), làm rớt cả nhóm ENS khỏi mọi groupby theo band.
  Luôn đọc `metadata.csv`/`metadata_whisper.csv` với
  `pd.read_csv(..., keep_default_na=False, na_values=[""])`.
  Bug này từng lọt vào `generate_whisper_transcripts.py` (WER theo band thiếu nhóm ENS) — đã phát
  hiện và sửa, các script sau đều áp dụng đúng ngay từ đầu.
- **RAM hệ thống, không phải VRAM**: 2 lần crash `MemoryError` giữa chừng training (không phải CUDA
  OOM) xảy ra khi RAM trống tụt xuống ~1.8GB (do Chrome/VS Code chiếm nhiều). Nên đóng bớt
  Chrome/ứng dụng nặng trước khi chạy train dài (nhiều giờ). Mọi script train đều có
  `gc.collect()` + `torch.cuda.empty_cache()` định kỳ (mỗi ~100 batch và cuối mỗi epoch) để giảm
  tích tụ bộ nhớ qua thời gian, nhưng không thay thế được việc có đủ RAM trống ban đầu.
- **Windows Smart App Control** từng chặn DLL của package `av` (PyAV, dependency của
  faster-whisper) vì bản quá mới chưa có "reputation". Xử lý bằng cách hạ về bản ổn định hơn
  (`av==17.1.0`), **không** tắt tính năng bảo mật của hệ điều hành (việc đó không thể đảo ngược nếu
  không cài lại Windows).
- **Chạy nền + xem log real-time**: mọi script train nên chạy với `python -u` (unbuffered) và log
  ra file; tqdm mặc định ghi đè bằng `\r` — PowerShell `Get-Content -Wait -Tail N` **coi `\r` là
  ranh giới dòng** (khác Unix `tail`, chỉ coi `\n`) nên vẫn hiện tiến trình live bình thường không
  cần cấu hình gì thêm.
- **GitHub repo**: chỉ chứa code + `results.json`/`train.log` (nhẹ), không chứa dữ liệu, checkpoint
  (`*.pt`), `metadata*.csv` (bản quyền), hay `train_console.log` (tqdm spam, trùng lặp `train.log`).
  Xem `.gitignore` để biết đầy đủ danh sách loại trừ — kiểm tra `git status`/`git diff --cached
  --stat` trước khi commit để chắc chắn không lọt file nặng/nhạy cảm.

## 8. Bước tiếp theo (Giai đoạn 4)

Theo thuyết minh: tích hợp **view-specific constraint loss** (dựa trên Bannò et al., 2022) để suy
ra các analytic sub-construct representations (fluency, pronunciation, coherence) từ holistic label
duy nhất, mở rộng sang cả 2 nhánh audio và text (khác với Bannò et al. chỉ áp dụng audio-only), có
thể kết hợp auxiliary pronunciation learning từ SpeechOcean762 (**chưa tiền xử lý** — cần làm trước
nếu dùng). Script dự kiến: `model/scripts/train_view_specific.py`. Sau đó là ablation study đầy đủ
và Giai đoạn 5 (demo web app FastAPI + Gradio).
