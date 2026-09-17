# Migration map — file `.py` hiện có → `train_asa.ipynb`

> Hiện trạng tại thời điểm viết (có thể lỗi thời khi code thay đổi — khác với
> `NOTEBOOK_CONVENTION.md`, file đó là luật chơi ổn định, file này là ảnh chụp hiện trạng).
> Đã xác minh bằng cách đọc trực tiếp từng import trong code, không suy đoán.

## ⚠️ CẢNH BÁO ĐỌC TRƯỚC — 4 file vừa là code nghiên cứu vừa là dependency runtime của web app

`Speaking Ielts Deploy/backend/src/services/scoring_service.py` (đang chạy thật trên Render,
chấm điểm học sinh) tự thêm `model/scripts/` vào `sys.path` rồi **import trực tiếp** class từ
đó — KHÔNG copy code, load y hệt lúc runtime. Chuỗi phụ thuộc đầy đủ (đã đọc từng file xác
nhận, xem mục "Bằng chứng" bên dưới):

```
scoring_service.py
 ├─ import Config, GroundedModel         từ train_view_specific_grounded.py
 └─ import CEFR_BANDS, NUM_CLASSES,
    PROJECT_ROOT, corn_predict,
    crop_or_pad                          từ train_baseline_audio.py

train_view_specific_grounded.py
 ├─ import NUM_CLASSES, PROJECT_ROOT, compute_class_weights,
 │  corn_loss, crop_or_pad               từ train_baseline_audio.py
 ├─ import Config, ViewSpecificV2Model, build_loader, diversity_loss,
 │  evaluate, load_splits, print_report,
 │  run_qualitative_analysis             từ train_view_specific_v2.py
 └─ class GroundedModel(ViewSpecificV2Model)   ← SUBCLASS THẬT

train_view_specific_v2.py
 ├─ import AttentivePooling, OrdinalCornHead, corn_loss, corn_predict, crop_or_pad,
 │  compute_class_weights, compute_overall_metrics, compute_per_band_metrics,
 │  format_confusion_matrix, format_per_band_table, NUM_CLASSES, PROJECT_ROOT
 │                                        từ train_baseline_audio.py
 └─ import CrossModalAttention           từ train_multimodal.py
```

**→ 4 file KHÔNG được coi là "chỉ dùng cho nghiên cứu": `train_baseline_audio.py`,
`train_multimodal.py`, `train_view_specific_v2.py`, `train_view_specific_grounded.py`.**
Đổi tên biến/tên class, đổi thứ tự layer, xoá "code không dùng" trong 4 file này mà không kiểm
tra kỹ = có thể sập tính năng chấm điểm thật trên web app. Notebook `train_asa.ipynb` sẽ COPY
logic của các file này (không import), nhưng **bản gốc `.py` phải giữ nguyên y hệt**, không
refactor song song với việc viết notebook.

Các file sau đã xác minh **không** nằm trong chuỗi trên (an toàn, thuần nghiên cứu):
`train_text_bert.py` (v2 tự import BERT trực tiếp từ `transformers`, không qua file này),
`train_view_specific.py` (v1), `train_view_specific_audio_only.py`, `evaluate_checkpoint.py`,
và toàn bộ script tiền xử lý (`convert_icnale_to_wav.py`, `build_metadata.py`,
`generate_whisper_transcripts.py`, `build_speechocean_metadata.py`,
`build_sd_text_metadata.py`, `eval_sd_generalization.py`).

### Bằng chứng (đường dẫn:dòng)

- `Speaking Ielts Deploy/backend/src/services/scoring_service.py:32-34`
- `model/scripts/train_view_specific_grounded.py:43-55`, class tại dòng 147
- `model/scripts/train_view_specific_v2.py:48-62`

---

## Nhóm 1 — Code nghiên cứu → notebook

| File `.py` | Section notebook | Vai trò | App phụ thuộc runtime? |
|---|---|---|---|
| `convert_icnale_to_wav.py` | 2-A | mp3 → wav 16kHz/mono/PCM16 (ICNALE SM) | Không |
| `build_metadata.py` | 2-B | Build `metadata.csv`, chia split speaker-disjoint | Không |
| `generate_whisper_transcripts.py` | 2-C | Sinh `whisper_transcript` + WER → `metadata_whisper.csv` | Không |
| `build_speechocean_metadata.py` | 2-D | Build `speechocean_metadata.csv` (auxiliary pronunciation) | Không |
| `build_sd_text_metadata.py` | 2-E | Build `sd_text_metadata.csv` (nguyên liệu Section 8) | Không |
| `train_baseline_audio.py` | 4-A/4-B (hằng số, `AttentivePooling`, `OrdinalCornHead`, CORN loss, `crop_or_pad`, `ASAAudioModel`) + 5-A | Audio baseline (3 biến thể) | **CÓ — nền tảng của toàn bộ chuỗi** |
| `train_text_bert.py` | 4-C (`TextBertModel`) + 5-B | Text-only BERT | Không |
| `train_multimodal.py` | 4-D (`CrossModalAttention`) + 5-C | Multimodal fusion (Tier1/Tier2) | **CÓ — `CrossModalAttention` được v2 tái sử dụng** |
| `train_view_specific_v2.py` | 4-E (`TraitHead`, `diversity_loss`, `ViewSpecificV2Model`) + 5-D | View-specific v2 (QWK 0.345) | **CÓ — `GroundedModel` kế thừa trực tiếp `ViewSpecificV2Model`** |
| `train_view_specific_grounded.py` | 5-E (model chính) | + pronunciation grounding (SpeechOcean762) → QWK 0.385, tốt nhất | **CÓ — đây chính là `GroundedModel` app đang load** |
| `train_view_specific_audio_only.py` | 5-F (ablation) | Audio-only + grounding | Không |
| `eval_sd_generalization.py` | 8 (Generalization Analysis) | text_bert chạy trên ICNALE SD (chưa từng train) | Không |

## Nhóm 2 — Web app, giữ nguyên `.py`

`Speaking Ielts Deploy/backend/src/` — `controllers/`, `routes/`, `models/`, `utils/database.py`,
toàn bộ `services/` **trừ việc `scoring_service.py` là điểm cầu nối sống sang `model/scripts/`**
như mô tả ở cảnh báo trên (chính bản thân `scoring_service.py` vẫn là code app, không copy vào
notebook — chỉ là nó *đọc* code nghiên cứu lúc chạy). Frontend JS/HTML không liên quan.

## Nhóm 3 — Trùng lặp/chết, CHƯA xoá gì

| File | Vì sao xếp vào đây | Có phải dependency app không? |
|---|---|---|
| `train_view_specific.py` (v1, QWK 0.051) | Không script nào khác import; ý tưởng đã bị thay bằng bản v2 (sửa đúng bug warm-start). `results.json`/`train.log` vẫn có giá trị ablation "negative result" — notebook chỉ trích số liệu có sẵn vào Section 8, không train lại. | Không — an toàn |
| `evaluate_checkpoint.py` | Chức năng (load checkpoint có sẵn, re-eval, không train) bị thay thế về ý tưởng bởi `RETRAIN=False` + `train_or_load_model()` dùng chung trong notebook — nhưng chỉ hỗ trợ audio baseline (hẹp hơn). | Không — an toàn |
| *(ngoài phạm vi notebook)* `evaluation_service.py` trong `Speaking Ielts Deploy` | Theo docstring `scoring_service.py`: "Thay thế HOÀN TOÀN cho evaluation_service.py (Gemini prompt-based scoring cũ)" — code chết sắp xảy ra bên app khi wiring xong `submission_controller.py`. | Thuộc app, không thuộc notebook — nêu ra để nhớ dọn sau |

---

## Ghi chú đã chốt cho Bước 3

- Section 2: thêm cờ `REBUILD_METADATA = False` và `RUN_WHISPER = False`, mặc định chỉ load
  CSV đã build sẵn; code tiền xử lý đủ 2-A→2-E vẫn copy nguyên vào nhưng bọc
  `if REBUILD_METADATA:`. Cuối Section 2 in bảng kiểm: số dòng mỗi CSV, audio thiếu file nào,
  verify split speaker-disjoint thật (không có `student_id` lặp giữa 2 split).
- Section 4: copy **chính xác tuyệt đối** từ file gốc (tên biến, thứ tự layer, không "cải
  tiến") — chia 4-A (hằng số/tiện ích) → 4-B (`ASAAudioModel`) → 4-C (`TextBertModel`) → 4-D
  (`CrossModalAttention`) → 4-E (`TraitHead`+`diversity_loss`+`ViewSpecificV2Model`+`GroundedModel`).
  Ngay sau 4-E: cell kiểm tra `load_state_dict(..., strict=True)` cho cả 6 checkpoint hiện có
  (baseline_audio, text_bert, multimodal_fusion, view_specific_v2, view_specific_grounded,
  view_specific_audio_only), load bằng `torch.load(path, map_location='cpu')` và xử lý được cả
  2 dạng checkpoint (state_dict thuần và dict bọc `model_state_dict`/`state_dict`), in bảng
  PASS/FAIL + số param — có FAIL thì dừng, báo ngay, không đi tiếp sang Section 5.

## AN TOÀN GHI FILE — không bao giờ ghi vào `model/experiments/`

`model/experiments/view_specific_grounded/best_model.pt` đang được `scoring_service.py` trên
Render load để chấm điểm học sinh THẬT — xem chuỗi dependency ở đầu file này. Do đó:

- Notebook chỉ **đọc** (`torch.load`, read-only) từ `model/experiments/`, không bao giờ ghi —
  kể cả khi `RETRAIN=True`.
- Mọi checkpoint/log/kết quả notebook tự tạo ra nằm ở thư mục riêng:
  `model/notebook_runs/<run_name>/` (local) hoặc `MyDrive/asa/notebook_runs/<run_name>/`
  (Colab) — không bao giờ trộn với `model/experiments/`.
- Section 1 của notebook định nghĩa `assert_safe_write(path)` chặn cứng (raise) mọi lần ghi
  nhắm vào `model/experiments/...`, gọi trong `atomic_save`/`atomic_json` trước khi ghi. Chi
  tiết đầy đủ xem `NOTEBOOK_CONVENTION.md` mục K1.
- Cảnh báo này lặp lại tường minh ở cell markdown header đầu `train_asa.ipynb`.

## NGOẠI LỆ DUY NHẤT khi copy verbatim: `PROJECT_ROOT` → `BASE_DIR`

`PROJECT_ROOT` (hardcode `Path(__file__).resolve().parents[2]`) trong `train_baseline_audio.py`
vô nghĩa trong notebook — đây là **thay đổi DUY NHẤT** được phép khi copy sang Section 4, thay
bằng biến `BASE_DIR` do Section 1 quyết định theo `IS_COLAB` (xem `NOTEBOOK_CONVENTION.md` mục
K2). Danh sách chính xác các dòng đã đổi sẽ được điền vào bảng dưới đây **khi thực hiện Bước 3**
(đọc trực tiếp từng file, không đoán trước):

Danh sách đầy đủ (in ra từ chính script build notebook, đọc trực tiếp từng file — không đoán):
mọi dòng dạng `X = PROJECT_ROOT / "..."` (định nghĩa `METADATA_CSV`, `SPEECHOCEAN_CSV`, `SRC_ROOT`,
`AUDIO_ROOT`, `SD_ROOT`...) và mọi dòng dùng `PROJECT_ROOT` để build đường dẫn audio/checkpoint lúc
chạy (`sf.read(str(PROJECT_ROOT / row["audio_path"]))`, `load_pretrained_submodule(..., PROJECT_ROOT
/ config.audio_checkpoint, ...)`, `output_dir = PROJECT_ROOT / output_dir`...). Tổng cộng
**~60 dòng trên 12 file** (6 file model + 6 file tiền xử lý/eval) — toàn bộ đã tự động thay bằng
`BASE_DIR` qua 1 hàm dùng chung (`verbatim_cell()` trong script build, không phải sửa tay từng
dòng). Riêng dòng **định nghĩa** `PROJECT_ROOT = Path(__file__).resolve().parents[N]` (6 dòng, 1
mỗi file) bị **xoá hẳn** (không đổi tên) vì vô nghĩa trong notebook. Số dòng chi tiết theo file:

| File | Số dòng dùng `PROJECT_ROOT` |
|---|---|
| train_baseline_audio.py | 5 |
| train_text_bert.py | 3 |
| train_multimodal.py | 11 |
| train_view_specific_v2.py | 7 |
| train_view_specific_grounded.py | 7 |
| train_view_specific_audio_only.py | 5 |
| convert_icnale_to_wav.py | 3 |
| build_metadata.py | 5 |
| build_speechocean_metadata.py | 7 |
| build_sd_text_metadata.py | 3 |
| generate_whisper_transcripts.py | 5 |
| eval_sd_generalization.py | 6 |

## Phát hiện thêm khi thực thi Bước 3 (không lường trước ở Bước 2) — `train` là trường hợp đặc biệt

Khi build và **chạy thử thật** `train_asa.ipynb` (với dữ liệu/checkpoint thật trên máy dev), phát
hiện `Config`/`evaluate`/`build_loader`/`load_splits`/`find_working_config`/`try_smoke_test` đổi
tên kiểu word-boundary (thay MỌI chỗ xuất hiện) là AN TOÀN — đã verify bằng grep: các tên này không
bao giờ được dùng lại làm biến/tham số ở nơi khác trong 6 file. Riêng **`train`** thì KHÔNG an toàn
theo cách đó: nó vừa là tên hàm chính (`def train(...)`) vừa là **tên tham số/biến bool** dùng khắp
`Dataset.__init__`, `build_loader(df, config, train, feature_extractor)`, và mọi lệnh gọi
`build_loader(..., train=True/False, ...)` bên trong `try_smoke_test`/`find_working_config` (164
lần xuất hiện/file, chỉ 1 lần là tên hàm cần đổi). Đổi tên kiểu word-boundary thẳng đã làm hỏng
tham số `train` thành `train_audio_fn` ở khắp nơi, gây lỗi `TypeError: build_loader_audio() got an
unexpected keyword argument 'train'` khi chạy thử thật (phat hien qua smoke test, khong phai doc
code suong). **Cách sửa**: thêm cơ chế đổi tên riêng "chỉ tại dòng khai báo" (regex neo vào
`^def train\(`), không đụng tới bất kỳ chỗ nào khác dùng chữ `train`. Bài học: mọi tên bị trùng
giữa nhiều file trước khi đưa vào rename map ĐỀU PHẢI grep kiểm tra xem có bị dùng lại làm biến/
tham số ở nơi khác không, không suy đoán theo cảm tính.

## Chống lệch `.py` ↔ notebook

Quy ước đầy đủ nằm ở `NOTEBOOK_CONVENTION.md` mục K3 (file `.py` là nguồn sự thật, notebook là
bản sao; mỗi cell Section 4 có comment `sha256` 8 ký tự đầu của file nguồn; cell kiểm tra ngay
sau Section 4 tính lại hash và cảnh báo nếu lệch, skip nếu chạy Colab không có file `.py`).

## Trạng thái Bước 3 (viết notebook) và Bước 4 (chạy thử)

`train_asa.ipynb` đã được viết (81 cell: 42 code, 39 markdown) bằng 1 script Python đọc trực tiếp
6 file `.py` gốc + tính sha256 thật (không gõ tay lại code, tránh đúng lỗi "gõ sai 1 tên") — script
build không phải một phần của notebook, chỉ dùng 1 lần để tạo file.

**Đã chạy thử thật (Bước 4) với dữ liệu + 6 checkpoint thật trên máy dev**, không phải chỉ đọc code:

- ✅ Section 1-2: setup, load 4 CSV (4413/4413/5000/850 dòng, **0 audio thiếu**), verify
  speaker-disjoint **thật** (không có `student_id` lặp giữa split) — PASS.
- ✅ Section 3: CFG in đúng.
- ✅ Section 4: cả 6 cell verbatim chạy không lỗi; cell so sánh sha256 — **6/6 khớp**; cell kiểm
  `load_state_dict(strict=True)` — **6/6 checkpoint PASS** (đây là bằng chứng mạnh nhất: kiến trúc
  copy sang notebook khớp 100% với checkpoint đã train, kể cả sau toàn bộ rename giải quyết trùng
  tên — xem mục "Phát hiện thêm" ở trên).
- ✅ Section 5: cả 6 model load thành công từ `EXPERIMENTS_DIR` (đọc-only), val_qwk in ra khớp với
  số liệu đã biết trong `results.json` của từng experiment.
- ⚠️ Section 6 (evaluate trên test set thật): **bắt đầu chạy đúng nhưng dừng giữa chừng vì hết RAM
  hệ thống** (máy dev lúc test chỉ còn ~1.2GB RAM trống/16GB — đúng kịch bản `MemoryError` đã ghi
  trong `README.md` mục 7, do các ứng dụng khác đang chiếm RAM, KHÔNG PHẢI lỗi trong notebook).
  Chưa xác nhận được bằng số liệu thật Section 6-8 (đóng bớt Chrome/VS Code rồi chạy lại `Run all`
  sẽ qua được, theo đúng kinh nghiệm đã ghi nhận trong dự án).
- ⏳ Section 7 (XAI) và Section 8 (failure analysis): cú pháp đã kiểm tra sạch (`ast.parse` toàn bộ
  42 code cell, 0 lỗi) nhưng **chưa chạy thật** (phụ thuộc Section 6 chạy xong).

**Việc còn lại trước khi coi Bước 4 hoàn tất**: đóng bớt ứng dụng nặng RAM, chạy `Run all` từ đầu
đến cuối 1 lần, xác nhận Section 6-8 ra số liệu hợp lý (QWK `view_specific_grounded` ≈ 0.385 khớp
README) và mọi file output nằm đúng trong `model/notebook_runs/`, không có gì lọt vào
`model/experiments/`.
