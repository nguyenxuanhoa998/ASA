# Chấm điểm nói tiếng Anh tự động — ICNALE

Đề tài NCKH: hệ thống chấm điểm kỹ năng nói tiếng Anh tự động **có giải thích**, dựa trên
**wav2vec 2.0** (chấm điểm CEFR từ audio) và **Whisper** (sinh transcript cho nhánh text).

## Chạy

| Notebook | Việc | Chạy ở đâu |
|---|---|---|
| **[01_tien_xu_ly_du_lieu](notebooks/01_tien_xu_ly_du_lieu.ipynb)** | Ghép audio + transcript + nhãn, chia train/val/test, chuyển WAV 16 kHz, tải audio GRA | Máy (không cần GPU) |
| **[02_finetune_wav2vec2](notebooks/02_finetune_wav2vec2.ipynb)** | Fine-tune wav2vec 2.0 chấm điểm CEFR — 3 biến thể ablation + 2 phép kiểm định | **Colab/Kaggle** (GPU) |

Notebook tự chứa, chạy tuần tự từ trên xuống. Chúng tự nhận môi trường: ở Colab thì gắn Google Drive
và cài thư viện cần thiết; ở máy thì chỉ báo thiếu công cụ.

Máy local chỉ có GTX 1060 3 GB và driver 430.91 (quá cũ cho PyTorch 2.x) nên notebook 02 cần chạy
trên cloud.

Mọi bước đều **chạy lại được** — phần đã làm sẽ bỏ qua, chỉ làm phần còn thiếu. Quan trọng nhất với
bước tải audio GRA (phụ thuộc mạng) và bước chuyển 4413 file audio.

### Công cụ ngoài

Chỉ cần cho bước **chuyển audio** và **tải audio GRA**:

```bash
python -m pip install --upgrade yt-dlp
winget install --id Gyan.FFmpeg -e
```

Sau khi cài ffmpeg phải **mở lại terminal** để PATH được cập nhật. Các bước còn lại chạy được bằng
thư viện chuẩn của Python — không cần pandas hay openpyxl (máy đang dùng Python 3.14, nhiều gói chưa
có bản cho phiên bản này).

## Dữ liệu

| Nguồn | Số lượng | Nhãn |
|---|---|---|
| ICNALE SM audio | 4413 file (~73 giờ), 1100 người nói | CEFR trong tên file |
| ICNALE SM transcript | 4400 file, 501.679 từ | — |
| ICNALE GRA | 140 bài × 10 trục × 80 giám khảo | **Analytic thật** |
| ICNALE SD | 4250 transcript + hồ sơ 425 người | CEFR |

GRA là phần duy nhất có nhãn analytic thật — nhãn CEFR chỉ cho một con số tổng, không kiểm chứng được
mô hình có đo đúng fluency hay pronunciation không.

## Kết quả tiền xử lý

```
data/
  manifests/
    sm.jsonl            4413 dòng — audio + transcript + nhãn CEFR + split
    sm_asr.jsonl        3606 dòng — dữ liệu ASR đã chuẩn hoá và lọc
    gra_samples.jsonl    140 dòng — điểm trung bình 10 trục mỗi bài nói
    gra_ratings.jsonl  11200 dòng — điểm thô từng giám khảo
    gra_audio.jsonl      140 dòng — đường dẫn WAV sau khi tải
  splits/speakers.json          — bảng chia cấp người nói, dùng chung toàn dự án
  audio16k/sm/<VÙNG>/*.wav
  audio16k/gra/*.wav
  logs/gra_audio_download.jsonl
```

## Cách chia dữ liệu

**Chia theo người nói, không chia theo file.** Mỗi người có 4 bài. Chia ngẫu nhiên theo file thì cùng
một người vừa nằm ở train vừa ở test — mô hình học nhận giọng thay vì đánh giá năng lực.

**Tỷ lệ 70/15/15**, phân tầng trong từng band CEFR (band A2_0 chỉ có 101 người, chia ngẫu nhiên toàn
cục rất dễ lệch).

**Neo toàn bộ 136 người có nhãn GRA vào tập test.** Nếu họ rơi vào train thì mất tập kiểm chứng duy
nhất có nhãn analytic.

Kết quả (seed 42, tái lập được):

| Band | Người | Train người/bài | Val | Test | GRA trong test |
|---|---|---|---|---|---|
| A2_0 | 101 | 71 / 287 | 15 / 60 | 15 / 60 | 8 |
| B1_1 | 219 | 147 / 591 | 33 / 134 | 39 / 156 | 39 |
| B1_2 | 467 | 327 / 1311 | 70 / 281 | 70 / 280 | 58 |
| B2_0 | 163 | 112 / 449 | 24 / 96 | 27 / 108 | 27 |
| **Non-native** | **950** | **2638 (69.2%)** | **571 (15.0%)** | **604 (15.8%)** | **132** |
| ENS bản ngữ | 150 | 416 | 92 | 92 | 4 |
| **Tổng** | **1100** | **3054** | **663** | **696** | **136** |

Test nhỉnh hơn 15% vì nhóm GRA ở band B1_1 chiếm 17.8% và B2_0 chiếm 16.6% số người của band, mà cả
136 người đó bắt buộc phải vào test. Đây là chủ ý.

**Nhóm ENS (bản ngữ)** vẫn được chia nhưng dùng khác nhau tuỳ model:
- wav2vec 2.0 chấm CEFR: **loại khỏi train/val/test** (không có band CEFR), giữ làm tập chẩn đoán —
  mô hình đúng phải chấm người bản ngữ ở mức cao
- Whisper ASR: **dùng bình thường** vì có transcript

## Vì sao Whisper dùng tập nhỏ hơn

Transcript ICNALE có ký hiệu của người gỡ băng, không phải lời nói:

| Ký hiệu | Xử lý |
|---|---|
| `[***]`, `[****]`, `[ph]`, `[Unclear]` | **Loại cả bài** — 806 bài |
| en-dash (ngập ngừng) — 21.705 lần | Gỡ bỏ, giữ bài |
| Ký tự điều khiển C0/C1 — 157 bài | **Xoá hẳn** |
| `uh`, `um` | **Giữ nguyên** — lời nói thật, model ASR nên học |

`[***]` là chất độc với ASR: audio có tiếng nói nhưng nhãn lại là dấu sao, dạy thẳng cho model thói
quen bịa. Để trong tập đo thì WER tính ra cũng vô nghĩa vì câu tham chiếu đã hỏng. Với wav2vec 2.0
thì không ảnh hưởng — nó chỉ cần audio và nhãn CEFR.

**Bẫy ký tự điều khiển:** 157 file có ký tự C1 lọt vào do lỗi bảng mã, nằm ngay *trước dấu nháy*:
`don<U+0081>'t`. Thay ký tự lạ bằng dấu cách sẽ biến nó thành `don 't` — tách một từ thành hai và làm
hỏng câu tham chiếu khi tính WER. Phải xoá hẳn, và phải làm **trước** bước xử lý dấu câu.

Còn lại: **2541 train / 552 val / 513 test** (3606 bài, 81.7%).

## Ghi chú về audio GRA

140 bài nói được chấm là **90 giây đầu của phần roleplay part-time job trong phỏng vấn SD**, không
phải bài độc thoại SM. Chúng chỉ có link YouTube, không nằm trong bộ dữ liệu tải về.

136/140 người đó cũng có audio SM trên đĩa. Khi báo cáo phải nói rõ: nhãn GRA gắn với bài roleplay SD,
dùng cho bài SM của cùng người là **tương quan ở mức người nói**, không phải nhãn trực tiếp của bài đó.

## Vấn đề đã biết trong dữ liệu

- **13 bản thu lại** có hậu tố `(1)` trong tên audio mà transcript không có → ghép dự phòng theo
  (vùng, task, mã sinh viên).
- **17 file** có band trong tên audio khác tên transcript → cũng ghép dự phòng.
- **1 file** không có transcript: `SM_JPN_SMK1_061_B1_1.mp3` → bị loại khỏi tập ASR.
- **2 người nói** (`TWN_080`, `TWN_090`) có bài ở hai band → chốt band đầu theo thứ tự chữ cái để một
  người chỉ thuộc một band.
- **4 người có nhãn GRA không có audio SM**: nhóm MYS (Malaysia) — SM không bao phủ vùng này.
- Console Windows dùng cp1252 nên không in được tiếng Việt có dấu → mọi câu `print` trong code viết
  không dấu; markdown thì có dấu bình thường vì hiển thị trên trình duyệt.

## Fine-tune wav2vec 2.0 (notebook 02)

**CORN ordinal head thay vì softmax 4 lớp.** Thang CEFR có thứ tự — softmax coi đoán nhầm A2 thành B2
cũng chỉ "sai một lần" như đoán nhầm A2 thành B1_1, trong khi sai đầu nghiêm trọng hơn nhiều.

**Class reweighting** vì B1_2 chiếm 49% dữ liệu non-native: không có bước này, mô hình chỉ cần đoán
B1_2 cho mọi thứ là đã đạt ~49% accuracy mà không học được gì.

Ba biến thể ablation: `frozen` → `finetune` (mở 4 lớp trên cùng) → `finetune_aug` (thêm SpecAugment +
speed perturb ±10% + nhiễu Gauss).

Hai phép kiểm định ngoài nhãn CEFR:
- **Nhóm ENS bản ngữ** (600 bài, chưa từng dùng để train) — mô hình đúng phải chấm họ ở mức cao
- **136 người có nhãn GRA** — tương quan với điểm chấm thật của 80 giám khảo trên 10 trục. Kỳ vọng
  tương quan với nhóm **Ngôn ngữ** (Fluency, Intelligibility) mạnh hơn nhóm **Thái độ** (Willingness,
  Involvement); nếu ngược lại thì mô hình đang bám vào tín hiệu sai.

## Bước tiếp theo

- **Whisper** (notebook 03): `whisper-small` + LoRA, đo WER zero-shot trước để có mốc so sánh
- **Nhánh text**: BERT trên transcript do Whisper sinh
- **Hợp nhất multimodal** + view-specific constraint learning

Kế hoạch chi tiết: `C:\Users\Admin\.claude\plans\glowing-juggling-goose.md`
