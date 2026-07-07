# ASA — Automated Speaking Assessment có giải thích (đa phương thức)

Đề tài NCKH sinh viên (Khoa CNTT, Trường Đại học Hà Nội):
**"Nghiên cứu hệ thống chấm điểm kỹ năng nói tiếng Anh tự động có giải thích dựa trên mô hình đa
phương thức và học phân tích từ nhãn tổng thể"**.

Mục tiêu: xây dựng hệ thống ASA (Automatic Speaking Assessment) đa phương thức — kết hợp encoder
âm thanh tự giám sát (wav2vec 2.0) với nhánh văn bản dựa trên transcript (Whisper + BERT) — có khả
năng **giải thích** kết quả chấm (fluency, pronunciation, coherence...) dù dữ liệu huấn luyện chỉ có
holistic label, thông qua **view-specific constraint learning**. Đánh giá theo giao thức
**speaker-disjoint** trên các bộ dữ liệu công khai: ICNALE Spoken Monologues, ICNALE Spoken
Dialogues, SpeechOcean762.

Repo này chứa phần **audio-only baseline** (giai đoạn 2 trong tiến độ đề tài): wav2vec2-base +
attentive pooling + ordinal CEFR head (CORN) + class reweighting, huấn luyện trên ICNALE Spoken
Monologues.

## Cấu trúc thư mục

```
model/
  scripts/
    convert_icnale_to_wav.py    # convert mp3 ICNALE -> wav 16kHz/mono/PCM16
    build_metadata.py           # gop audio + transcript + split -> model/metadata.csv
    train_baseline_audio.py     # train baseline wav2vec2 + CORN ordinal head
  experiments/
    baseline_audio/
      results.json             # metric (PCC, RMSE, Macro Acc, Adjacent Acc, QWK) + config
      train.log                # log qua trinh train
      # best_model.pt (~380MB) KHONG nam trong repo, xem muc "Checkpoint" ben duoi
  data for tuning/               # KHONG trong repo — xem muc "Du lieu"
dataset/                         # KHONG trong repo — xem muc "Du lieu"
tài liệu/                        # thuyet minh de tai, tai lieu tham khao (docx)
```

## Dữ liệu (không kèm trong repo)

Dữ liệu âm thanh/văn bản ICNALE và các checkpoint model **không** được đưa lên GitHub (dung lượng
lớn + ràng buộc bản quyền transcript). Để tái lập:

1. Tải **ICNALE Spoken Monologues** (audio `.mp3` + transcript) từ trang chủ ICNALE:
   http://language.sakura.ne.jp/icnale/ (cần xin phép/đăng ký theo quy định của nhóm nghiên cứu
   ICNALE).
2. Đặt audio gốc vào:
   `model/data for tuning/ICNALE_SM_Audio/ICNALE_SM_<VUNG>_N<xxx>/*.mp3`
   (11 vùng: CHN, ENS, HKG, IDN, JPN, KOR, PAK, PHL, SIN, THA, TWN)
3. Đặt transcript (`SM_0_Unclassified_Unmerged/`, `SM_1_Classified_Unmerged/`, ...) vào:
   `dataset/ICNALE_SM_2.1/`

## Cài đặt môi trường

```bash
pip install -r requirements.txt
```

PyTorch: cài bản CUDA phù hợp với GPU của bạn theo hướng dẫn tại
https://pytorch.org/get-started/locally/ (ví dụ với GPU 6-8GB VRAM đời RTX 30/40, dùng bản `cu126`
hoặc `cu128`). Ngoài ra cần **ffmpeg** đã cài sẵn và có trong PATH.

## Pipeline

```bash
# 1. Convert mp3 -> wav (16kHz, mono, PCM16)
python "model/scripts/convert_icnale_to_wav.py"

# 2. Gop audio + transcript + chia train/val/test (speaker-disjoint, stratified theo CEFR band)
python "model/scripts/build_metadata.py"

# 3. Train baseline audio-only (wav2vec2-base + attentive pooling + CORN ordinal head)
python "model/scripts/train_baseline_audio.py"
```

`train_baseline_audio.py` tự chạy smoke test (vài batch) trước khi train full để dò cấu hình
`batch_size` / độ dài audio phù hợp VRAM, tự động giảm nếu gặp OOM. Có thể override hyperparameter
qua CLI, ví dụ:

```bash
python "model/scripts/train_baseline_audio.py" --unfreeze_top_n_layers 2 --batch_size 2
```

Kết quả (checkpoint tốt nhất theo val QWK, `results.json`, `train.log`) được lưu vào
`model/experiments/baseline_audio/`.

## Kết quả baseline audio-only hiện tại

Xem chi tiết đầy đủ (per-band, confusion matrix) trong
[`model/experiments/baseline_audio/results.json`](model/experiments/baseline_audio/results.json).

| Metric | Val | Test |
|---|---|---|
| PCC | 0.174 | 0.236 |
| RMSE | 0.947 | 0.902 |
| Macro Accuracy | 0.291 | 0.303 |
| Adjacent Accuracy (±1 band) | 0.888 | 0.908 |
| QWK | 0.150 | 0.202 |

## Checkpoint

`best_model.pt` (~380MB) không nằm trong repo do vượt giới hạn file của GitHub. Chạy lại
`train_baseline_audio.py` để tái tạo checkpoint từ đầu (script cố định seed để đảm bảo tái lập).
