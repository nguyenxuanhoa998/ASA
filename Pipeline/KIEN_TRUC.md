# Kiến trúc hệ thống — chấm điểm nói tiếng Anh có giải thích

Tài liệu này mô tả kiến trúc tổng thể của đề tài: các model tham gia, vai trò của từng model, dữ liệu
đi qua chúng như thế nào, và cách kiểm chứng. Phần tiền xử lý và bảng chia dữ liệu xem ở
[README.md](README.md); kế hoạch thực hiện chi tiết ở `C:\Users\Admin\.claude\plans\glowing-juggling-goose.md`.

Trạng thái hiện tại: **nhánh âm thanh đã có notebook** ([02](notebooks/02_finetune_wav2vec2.ipynb)),
các nhánh còn lại là **kế hoạch** và được đánh dấu rõ trong từng mục.

## 1. Tổng quan

```
                    ┌──────────────┐   attentive    ┌───────────┐
audio 16 kHz ──┬──► │ wav2vec 2.0  │ ──  pooling ──► │ CORN head │ ──► band CEFR (nhánh âm thanh)
               │    └──────────────┘                └───────────┘
               │
               │    ┌──────────────┐                ┌───────────┐
               └──► │   Whisper    │ ── transcript ─► │   BERT    │ ──► nhánh text
                    └──────────────┘   + timestamp   └───────────┘
                                                          │
                              ┌───────────────────────────┘
                              ▼
                    ┌────────────────────┐    ┌──────────────────────────────┐
                    │  hợp nhất đa thể   │ ──► │ điểm CEFR + trait giải thích │
                    │ (cross-modal attn) │    │ fluency / pronunciation /    │
                    └────────────────────┘    │ coherence / ...              │
                                              └──────────────────────────────┘
```

| Thành phần | Đầu vào | Đầu ra | Chấm gì | Trạng thái |
|---|---|---|---|---|
| **wav2vec 2.0** | audio | band CEFR | Trực tiếp từ âm thanh: fluency, pronunciation, prosody | Notebook 02 |
| **Whisper** | audio | transcript + timestamp từng từ | **Không chấm gì** — chỉ sinh đầu vào cho nhánh text | Kế hoạch (notebook 03) |
| **BERT** | transcript Whisper | biểu diễn ngôn ngữ | Content, coherence, vocab, grammar | Kế hoạch |
| **Hợp nhất** | hai nhánh trên | điểm CEFR + trait | Kết hợp và tách trait để giải thích | Kế hoạch |

Ba nguyên tắc xuyên suốt, không nhánh nào được vi phạm:

1. **Một bảng chia duy nhất** `data/splits/speakers.json`, chia theo **người nói**, dùng cho mọi
   model. Whisper train trên người nằm trong tập test của model chấm điểm thì transcript tập test
   "sạch bất thường" → điểm nhánh text bị thổi phồng.
2. **Whisper không chấm điểm.** Nó là ASR thuần. Mọi phán đoán về năng lực đến từ wav2vec 2.0, BERT và
   tầng hợp nhất.
3. **Nhánh text train trên transcript do Whisper sinh**, không train trên transcript người gỡ băng.
   Lúc triển khai chỉ có audio, nên transcript ASR có lỗi là điều kiện thật. Train trên transcript
   sạch rồi test trên transcript ASR là lệch phân phối train–test.

## 2. Luồng dữ liệu

```
ICNALE SM (4413 mp3 + 4400 transcript, nhãn CEFR trong tên file)
   │
   ├─ notebook 01 ─► data/manifests/sm.jsonl        4413 dòng: audio + transcript + band + split
   │               ► data/manifests/sm_asr.jsonl    3606 dòng: transcript đã chuẩn hoá, lọc [***]
   │               ► data/splits/speakers.json      bảng chia người nói, seed 42
   │               ► data/audio16k/sm/<VÙNG>/*.wav  16 kHz mono PCM16
   │
ICNALE GRA (140 bài × 10 trục × 80 giám khảo)
   │
   └─ notebook 01 ─► data/manifests/gra_samples.jsonl   điểm trung bình 10 trục
                   ► data/manifests/gra_ratings.jsonl   11.200 lượt chấm thô
                   ► data/audio16k/gra/*.wav            90 giây roleplay, tải từ YouTube
```

Hai model đọc cùng WAV 16 kHz nhưng dùng tập khác nhau:

| | wav2vec 2.0 | Whisper |
|---|---|---|
| Nguồn | `sm.jsonl` | `sm_asr.jsonl` |
| Nhãn | band CEFR | transcript đã chuẩn hoá |
| Nhóm ENS bản ngữ | **Loại** khỏi train/val/test (không có band), giữ làm tập chẩn đoán | **Dùng** bình thường (có transcript) |
| Bài có `[***]` | Giữ (chỉ cần audio + band) | **Loại** — nhãn hỏng |
| Train / Val / Test | 2638 / 571 / 604 bài non-native | 2541 / 552 / 513 bài |

## 3. Nhánh âm thanh — wav2vec 2.0 (notebook 02)

```
audio → CNN feature extractor (đóng băng) → 12 lớp transformer (mở 4 lớp trên cùng)
      → attentive pooling → MLP → 3 logit CORN → band
```

**Encoder:** `facebook/wav2vec2-base` (95M). Không dùng `large` vì 73 giờ dữ liệu lệch nặng gần như
chắc chắn overfit. CNN feature extractor luôn đóng băng — nó học đặc trưng âm học cấp thấp, fine-tune
trên dữ liệu nhỏ chỉ làm hỏng. Encoder học chậm hơn head 10 lần (`lr_encoder` 1e-5 vs `lr_head` 1e-4).

**Attentive pooling** thay vì lấy trung bình: học trọng số cho từng khung thời gian để mô hình tự tập
trung vào đoạn mang thông tin (chỗ ngập ngừng, chỗ phát âm sai). Trung bình đơn thuần làm loãng những
đoạn ngắn nhưng quan trọng.

**CORN ordinal head** cho ra `K − 1 = 3` logit, mỗi logit trả lời một câu hỏi nhị phân *có điều kiện*:

| Logit | Câu hỏi | Huấn luyện trên |
|---|---|---|
| k=0 | y > A2_0 ? | tất cả mẫu |
| k=1 | y > B1_1 ? | chỉ mẫu có y ≥ B1_1 |
| k=2 | y > B1_2 ? | chỉ mẫu có y ≥ B1_2 |

Dự đoán: P(y>k) = tích sigmoid từ 0 đến k; band = số ngưỡng vượt 0.5. Điều kiện lọc làm xác suất
tích luỹ luôn giảm dần, không bao giờ mâu thuẫn — khác với softmax vốn coi đoán A2 thành B2 "sai một
lần" như đoán A2 thành B1_1.

**Class reweighting** nghịch đảo tần suất, vì B1_2 chiếm 49% dữ liệu non-native. Không có nó, mô hình
đoán B1_2 cho mọi thứ vẫn đạt ~49% accuracy.

**Ba biến thể ablation** — cùng split, cùng seed, chỉ khác cấu hình:

| Biến thể | Encoder | Augmentation | Dropout |
|---|---|---|---|
| `frozen` | Đóng băng hết, chỉ train pooling + head | — | 0.1 |
| `finetune` | Mở 4 lớp transformer trên cùng | — | 0.1 |
| `finetune_aug` | Mở 4 lớp | Speed perturb ±10%, nhiễu Gauss ~30 dB SNR, SpecAugment | 0.3 |

Huấn luyện trên T4 16 GB: batch 8 × grad accum 2, cắt audio tối đa 60 giây (train cắt ngẫu nhiên, đánh
giá cắt từ đầu), fp16, gradient checkpointing, early stopping theo **val QWK** (không theo loss),
patience 5–8. Notebook tự hạ `batch_size` rồi `max_audio_seconds` khi hết VRAM.

## 4. Nhánh ASR — Whisper (kế hoạch, notebook 03)

**Mục tiêu:** hạ WER trên giọng người học châu Á để nhánh text nhận transcript sạch hơn. Whisper gốc
hay "sửa lỗi" cho người học (thêm mạo từ, chỉnh ngữ pháp) — làm mất chính tín hiệu về trình độ mà
nhánh text cần. WER trước/sau là kết quả phụ để báo cáo.

**Vì sao cần Whisper khi ICNALE đã có transcript người?** Vì lúc triển khai thật, người dùng mới chỉ có
audio. Transcript người trong ICNALE là **nhãn để fine-tune và đo WER**, không phải đầu vào của hệ
thống.

**Model:** `whisper-small` (244M) + LoRA trên các lớp attention (r=16), đóng băng phần còn lại. Không
đụng `large-v3` (fine-tune cần >24 GB). Batch 4–8 với grad accum, fp16, lr 1e-5 → 1e-4, 2–3 epoch —
dữ liệu chỉ ~42 giờ một miền (độc thoại 1 phút, hai chủ đề), nhiều epoch sẽ làm model quên năng lực
tổng quát.

**Bước 0 bắt buộc: đo WER zero-shot** trên đúng tập test đã lọc (513 bài), tách theo band và vùng.
Không có mốc này thì con số sau fine-tune vô nghĩa. Kỳ vọng WER giảm dần khi band tăng và ENS thấp
nhất — sai quy luật này là có lỗi ở khâu chuẩn hoá văn bản.

**Đầu ra dùng cho các nhánh sau:**
- Transcript cho **toàn bộ 4400 bài** (kể cả 806 bài bị loại khỏi tập ASR — chúng vẫn cần transcript
  để nhánh text chấm)
- **Timestamp từng từ** → tốc độ nói, độ dài và số lần ngập ngừng. Đây là feature fluency giải thích
  được, không cần thêm model.

## 5. Nhánh text — BERT (kế hoạch)

**Đầu vào:** transcript do Whisper đã fine-tune sinh ra, *không phải* transcript người gỡ băng (xem
nguyên tắc 3 ở mục 1). Có thể dùng thêm 4250 transcript ICNALE SD để tăng dữ liệu, nhưng SD là hội
thoại phỏng vấn, khác miền với độc thoại SM — cần thí nghiệm riêng.

**Chấm gì:** mặt ngôn ngữ và nội dung mà audio không nhìn thấy trực tiếp — độ phong phú từ vựng, độ
chính xác ngữ pháp, mạch lạc, mức độ trả lời đúng đề. Đối chiếu với nhóm trục **Content** của GRA
(Comprehensibility, Logicality, Sophistication, Purposefulness).

**Head:** cùng CORN ordinal head và class reweighting như nhánh âm thanh để hai nhánh so sánh được
trên cùng thang đo.

## 6. Hợp nhất đa thể và trait giải thích (kế hoạch)

**Cross-modal attention** giữa chuỗi khung của wav2vec 2.0 và chuỗi token của BERT, thay vì chỉ nối
hai vector. Mục đích: cho phép mô hình gắn "chỗ ngập ngừng trong audio" với "từ nào trong transcript".

**View-specific constraint learning:** tách trait (fluency, pronunciation, coherence, ...) từ nhãn
holistic. Nhãn CEFR chỉ là một con số tổng cho mỗi người, nên trait không có nhãn trực tiếp — mô hình
học chúng qua ràng buộc: trait fluency phải rút từ nhánh âm thanh, trait coherence từ nhánh text, và
tổng các trait phải khớp band. **Tương quan với 10 trục GRA** (mục 7) là thước đo duy nhất cho phần
này.

## 7. Đánh giá

**Chỉ số chính: QWK** — phạt sai lệch theo bình phương khoảng cách band. Kèm PCC, RMSE, Macro Accuracy,
Adjacent Accuracy (±1). **Bắt buộc báo cáo accuracy theo từng band** — chỉ số tổng che mất hiện tượng
collapse về B1_2; Adjacent Accuracy đặc biệt dễ gây ảo tưởng.

Hai phép kiểm định ngoài nhãn CEFR, dùng chung cho mọi nhánh:

| Kiểm định | Tập | Kỳ vọng |
|---|---|---|
| **ENS bản ngữ** | 600 bài, chưa từng vào train/val/test | Chấm ở mức cao (B1_2/B2_0). Chấm A2 là sai về bản chất dù QWK đẹp |
| **Tương quan GRA** | 136 người trong test có điểm 80 giám khảo trên 10 trục | Tương quan với nhóm **Language** (Fluency, Intelligibility) mạnh hơn nhóm **Attitude** (Willingness, Involvement). Ngược lại là mô hình bám tín hiệu sai |

10 trục GRA chia ba nhóm:

| Nhóm | Trục | Nhánh kỳ vọng tương quan |
|---|---|---|
| Language | Intelligibility, Complexity, Accuracy, Fluency | Âm thanh (Intelligibility, Fluency), text (Complexity, Accuracy) |
| Content | Comprehensibility, Logicality, Sophistication, Purposefulness | Text |
| Attitude | Willingness, Involvement | Không nhánh nào — tương quan mạnh ở đây là dấu hiệu xấu |

**Giới hạn phải nêu trong báo cáo:** nhãn GRA chấm cho 90 giây roleplay trong phỏng vấn SD, còn mô
hình dự đoán trên bài độc thoại SM của cùng người. Đây là tương quan **ở mức người nói**, không phải
nhãn trực tiếp của bài. Tương tự, nhãn CEFR là mức người nói, gán chung cho cả 4 bài — đặc điểm của
ICNALE, không sửa được.

## 8. Thứ tự thực hiện

Thứ tự này bị ràng buộc bởi phụ thuộc dữ liệu, không đổi được:

1. **Notebook 01** — manifest, split, WAV 16 kHz, GRA. *Đã xong.*
2. **Notebook 02** — wav2vec 2.0, 3 biến thể + 2 kiểm định. *Đã có notebook, chạy trên Colab.*
3. **Notebook 03** — Whisper: WER zero-shot → LoRA → sinh transcript cho 4400 bài. Phải xong **trước**
   nhánh text vì BERT train trên transcript này.
4. **Nhánh text** — BERT trên transcript Whisper.
5. **Hợp nhất** + trait giải thích, đo bằng tương quan GRA.

Mỗi bước train đều chạy thử ở chế độ rút gọn (vài chục mẫu, 1 epoch) để bắt lỗi cấu hình trước, và
lưu checkpoint xuống Drive sau mỗi lần cải thiện để phiên Colab bị ngắt vẫn chạy tiếp được.
