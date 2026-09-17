# Quy ước notebook NCKH (rút từ `train_durian_overnight.ipynb`)

> Bước 1/4 theo yêu cầu của thầy: đọc kỹ notebook mẫu (44 cell), tóm tắt quy ước để cả nhóm
> dùng chung trước khi viết `train_asa.ipynb`. File này KHÔNG phải bản dịch — mọi mục dưới
> đây đã được đối chiếu lại với từng cell thật của file mẫu.

## A. Cấu trúc tổng thể

**Cell markdown đầu tiên** — header giới thiệu, đúng 4 dòng bold + block Quick Start + dòng
Default mode:

```
# <Tên pipeline>
**Models:** <liệt kê các model theo đúng thứ tự sẽ train/load, mũi tên chỉ quan hệ warm-start/KD>
**Dataset:** <tên bộ dữ liệu + đặc điểm chính>
**Goal:** <mục tiêu notebook làm gì>
**Experiment stance:** <cam kết trung thực — báo cáo đúng số đo được, không tô hồng>

## Quick Start
1. Data ở đâu (đường dẫn Drive)
2. Checkpoint ở đâu (đường dẫn Drive)
3. Giữ RETRAIN=False để load + evaluate + XAI
4. Khi nào bật RETRAIN=True
5. Runtime -> Change runtime type -> GPU, rồi Run all

---
**Default mode:** <mô tả hành vi mặc định bằng 1-2 câu>
```

**8 section đánh số, mỗi section một cell markdown riêng** (không gộp code+markdown trong 1
cell):

1. Setup & Environment
2. Dataset Setup & Preprocessing
3. Training Configuration
4. Model, Loss & Optimizer
5. Model Loading & Optional Training — chia sub-section `5-A`, `5-B`, `5-C`... **mỗi
   sub-section là 1 cell markdown tiêu đề + 1 cell code ngắn riêng**, không gộp nhiều model
   vào 1 cell.
6. Evaluation & Model Comparison
7. XAI / Interpretability Methodology
8. Failure Analysis & Paper Assets

## B. Section 1 — Setup & Environment (4 cell riêng biệt)

1. **Cell cài package**: dùng `subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
   *pkgs], capture_output=True, text=True)`, check `result.returncode != 0` → in stderr rồi
   `raise RuntimeError`. Không dùng `!pip install` trực tiếp (để bắt lỗi được).
2. **Cell mount Drive + path constants**: `drive.mount(...)`, rồi gom hết path vào biến hằng
   (`*_DIR`), `mkdir(parents=True, exist_ok=True)` cho từng thư mục, in ra toàn bộ path.
3. **Cell import gộp + seed**: import hết thư viện 1 chỗ, `matplotlib.use('Agg')` (chạy qua
   đêm, không cần hiển thị), định nghĩa `SEED`, `USE_AMP = torch.cuda.is_available()`,
   `DEVICE`, hàm `seed_everything(seed)` set cả `PYTHONHASHSEED`, `random`, `numpy`, `torch`,
   `torch.cuda`, và `cudnn.deterministic=True/benchmark=False`. Định nghĩa `_AMP` = context
   manager chạy được cả CPU (nullcontext) lẫn GPU (autocast).
4. In version `torch`, thư viện chính, tên GPU (`torch.cuda.get_device_name(0)` nếu có).

## C. Section 3 — RETRAIN flag + CFG dict

- `RETRAIN = False` đặt riêng, có comment giải thích rõ: `False` = load checkpoint có sẵn +
  evaluate + XAI (không train); `True` = train/resume train.
- `CFG` là **một dict duy nhất** chứa toàn bộ hyperparameter, **mỗi dòng có comment ngắn giải
  thích lý do chọn giá trị đó** (không chỉ liệt kê suông).
- Cuối cell: in "Execution mode" (RETRAIN true/false + ý nghĩa) rồi in toàn bộ `CFG` thẳng
  cột (`for k, v in CFG.items(): print(f'  {k:<28s}: {v}')`).

## D. Hạ tầng checkpoint (cell riêng trong Section 5, dùng chung cho mọi model)

Bộ hàm bắt buộc, đúng hợp đồng hành vi:

| Hàm | Việc làm |
|---|---|
| `atomic_save(payload, path)` | `torch.save` ra `.tmp` rồi `.replace()` — chống hỏng file khi mất kết nối giữa chừng |
| `atomic_json(path, data)` | Tương tự nhưng ghi JSON (`default=_json_default` để serialize numpy/tensor) |
| `load_checkpoint(path)` | `torch.load(path, map_location='cpu', weights_only=False)` (fallback nếu bản torch cũ không có tham số `weights_only`); phải xử lý được cả 2 dạng checkpoint: state_dict thuần (`{param_name: tensor, ...}`) và dict bọc (`{'model_state_dict': ...}` hoặc `{'state_dict': ...}`, tuỳ script gốc đặt tên key gì) — thử `payload.get('model_state_dict') or payload.get('state_dict') or payload` theo thứ tự đó |
| `train_one_epoch` / `evaluate` | 1 epoch train / eval, trả dict metric + (khi eval) `y_true/y_pred/y_probs` để tái dùng cho XAI, không phải tính lại |
| `train_model(...)` | **Resumable thật sự**: nếu `checkpoint_last.pth` tồn tại → load lại model+optimizer+scheduler+scaler+epoch+patience_counter+history rồi train tiếp đúng từ đó; early-stopping theo 1 metric val cố định; mỗi epoch ghi `checkpoint_last.pth` (để resume) và `checkpoint_best.pth` (khi cải thiện) + ghi `training_history.csv` full lại (không append) |
| `checkpoint_dir/checkpoint_candidates/load_history/best_val_from_history` | Tiện ích cho nhánh load (không train) |
| `load_trained_model(...)` | Thử lần lượt `checkpoint_best.pth` rồi `checkpoint_last.pth`; không thấy file nào → `FileNotFoundError` với thông báo rõ cách khắc phục (upload checkpoint hoặc bật RETRAIN) |
| `train_or_load_model(...)` | Hàm tổng: `if RETRAIN: train_model(...) else: load_trained_model(...)` — đây là hàm DUY NHẤT các cell model gọi tới |

## E. Mỗi model = 1 cặp cell (markdown tiêu đề + code ngắn)

Cell code chỉ ~10 dòng: set seed, đặt tên biến/run_name, gọi `train_or_load_model(...)`, in 1
dòng kết quả dạng `"<tên model> <trained/loaded>  val_<metric1>=...  val_<metric2>=..."`.
**Không** copy-paste lại vòng lặp train trong từng cell — mọi logic train nằm trong hạ tầng ở
mục D.

## F. Section 6 — Evaluation & Model Comparison

- `full_evaluation(model, test_df, ..., run_name)`: dùng chung cho MỌI model, lưu vào
  `RESULTS_DIR/<run_name>/`: classification/metric report, confusion matrix (raw + normalized,
  2 file `.png`), số tham số + kích thước model (+ GFLOPs nếu đo được), tất cả gộp vào
  `metrics.json` (qua `atomic_json`). In 1 dòng tóm tắt thẳng cột cho mỗi model.
- 1 bảng so sánh tất cả model (`comparison_table.csv` + in ra `to_string(index=False)`).
- `plot_history(history_df, title, save_path)`: vẽ loss + metric theo epoch, tự bỏ qua nếu
  không có history (trường hợp load, không train).

## G. Section 7 — XAI / Interpretability

Nguyên tắc chung (không phải cơ chế Grad-CAM cụ thể — cái đó riêng cho ảnh):

- Method áp dụng **có hệ thống** cho toàn bộ tập test (hoặc toàn bộ tập được chọn theo tiêu
  chí rõ ràng), không phải vài ví dụ chọn tay ngẫu hứng.
- Có **seed riêng cho XAI** (`XAI_SEED`), tách khỏi seed train.
- Chọn mẫu theo **nhóm có ý nghĩa** (đúng cả 3 model / model bất đồng / dễ đúng / khó đúng...),
  ghi rõ lý do chọn (`xai_selection_reason`) — không chọn ngẫu nhiên vô căn cứ.
- Mọi kết quả trung gian lưu ra file có cấu trúc dưới `RESULTS_DIR/xai/`: bảng dự đoán tổng
  hợp mọi model (`prediction_table`), manifest chi tiết từng lần giải thích, bảng tổng hợp số
  liệu theo (model, method), log runtime từng bước, cấu hình XAI (`xai_config.json`).
- Có kiểm tra tính hợp lệ input (`validate_xai_image_path`-kiểu) trước khi đưa vào pipeline.

## H. Section 8 — Failure Analysis & Paper Assets

- Lưu **prediction đầy đủ của mọi model** ra CSV riêng (không chỉ để trong RAM).
- `failure_cases`: lọc các dự đoán sai, sort theo confidence giảm dần, lấy top-N mỗi nhóm/lớp
  → để hiểu model sai "tự tin" ở đâu.
- **Bootstrap CI** cho metric chính (seed cố định theo hash tên run — tái lập được), số lần lặp
  lấy từ `CFG['bootstrap_repeats']`.
- **Calibration**: ECE, NLL, Brier score + reliability diagram (`.png`) mỗi model.
- Cell cuối cùng: gom mọi thứ (metric, bootstrap CI, calibration, XAI summary, checklist) vào
  `final_summary.json` (qua `atomic_json`), rồi in:
  - Bảng **FINAL RESULTS SUMMARY** thẳng cột.
  - **CHECKLIST** dạng `[x]`/`[ ]` — tự kiểm tra từng file/điều kiện có tồn tại/đạt hay không,
    không phải liệt kê tay.
  - Đường dẫn `RESULTS_DIR` / `CHECKPOINT_DIR` (và `XAI_DIR` nếu có).
  - Dòng cuối cùng: `Pipeline COMPLETE!`

## I. Nguyên tắc xuyên suốt toàn bộ notebook

1. **Idempotent**: mọi cell nặng đều tự kiểm tra output đã tồn tại chưa trước khi làm lại
   (`if path.exists(): ... return`), in rõ "loaded from cache"/"reusing..." khi bỏ qua.
2. **Atomic write**: không bao giờ ghi thẳng vào file cuối — luôn ghi `.tmp` rồi `replace()`
   (áp dụng cho cả checkpoint `.pth` lẫn `.json`), vì notebook có thể bị ngắt kết nối bất cứ
   lúc nào (đặc thù chạy qua đêm trên Colab).
3. **Resumable từ epoch dở dang**, không phải chỉ resumable ở mức "chạy lại từ đầu nhưng có
   cache" — checkpoint `_last` lưu đủ state (optimizer/scheduler/scaler/patience) để tiếp tục
   huấn luyện đúng nghĩa.
4. **1 nguồn sự thật cho hyperparameter** (`CFG`) — không hardcode số ở rải rác trong các cell
   khác.
5. **Không có cell "mồ côi"** — mọi hàm nặng đều được định nghĩa trong 1 cell hạ tầng rồi các
   cell sau chỉ *gọi*, không viết logic mới lặp lại.

---

## J. Điều chỉnh khi áp dụng cho bài toán ASA (khác biệt so với mẫu, không phải "quy ước")

Bài toán của chúng ta là **regression/ordinal** (điểm nói CEFR), không phải classification ảnh
6 lớp — nên các phần sau đổi nội dung nhưng **giữ nguyên khung/nguyên tắc** ở mục A-I:

- **Metric chính (Section 6)**: PCC (Pearson), Spearman, MSE/RMSE, QWK (quadratic weighted
  kappa), Macro Accuracy theo band, Adjacent Accuracy (±1 band) — thay cho
  Accuracy/Macro-F1/GFLOPs của ảnh. Confusion matrix vẫn giữ, nhưng theo 4 band CEFR
  (A2_0/B1_1/B1_2/B2_0) thay vì 6 lớp bệnh lá.
- **XAI (Section 7)**: thay Grad-CAM/HiResCAM/LayerCAM (chỉ hợp với ảnh/CNN) bằng 3 kỹ thuật
  hợp với speech + kiến trúc view-specific hiện có:
  - Occlusion theo cửa sổ thời gian trên waveform (che từng đoạn audio, đo độ lệch điểm dự
    đoán) — tương đương vai trò deletion/insertion curve của mẫu.
  - Integrated Gradients trên feature audio/text.
  - Attention weight của lớp cross-modal fusion — model dựa vào nhánh audio hay text nhiều
    hơn cho từng mẫu/band.
  Vẫn giữ nguyên tinh thần: seed riêng, áp dụng có hệ thống trên toàn test set, lưu manifest +
  summary CSV + checklist giống mẫu, không chỉ vài ví dụ minh hoạ.
- **Section 8**: giữ nguyên bootstrap CI (áp cho PCC/QWK thay vì Accuracy/F1) và failure case
  (sort theo độ lệch |pred - true| lớn nhất thay vì "sai mà tự tin"). Bỏ phần calibration
  ECE/Brier (dành cho classification xác suất rời rạc) — thay bằng phân tích residual
  (pred - true) theo band, vì đây là bài toán hồi quy có thứ tự.
- **Đa môi trường (không có trong mẫu — mẫu chỉ chạy Colab)**: thêm
  `IS_COLAB = 'google.colab' in sys.modules` ngay đầu Section 1, rẽ nhánh mount Drive (Colab)
  hoặc trỏ thẳng path local `D:\Hoa\...` (local). `CFG` có 2 preset `colab_t4` / `local_3050`
  (khác `batch_size`, `grad_accum_steps`, `fp16`, `num_workers` — local Windows luôn
  `num_workers=0`, xem lý do trong `README.md` mục 7), chọn theo `IS_COLAB` tự động.
- **Mỗi model trong Section 5** ứng với 1 checkpoint đã có sẵn trong `model/experiments/`:
  5-A audio baseline, 5-B text BERT, 5-C multimodal fusion, 5-D view-specific (v2/grounded) —
  bảng mapping chi tiết sẽ làm ở Bước 2.

## K1. AN TOÀN CHECKPOINT PRODUCTION — tuyệt đối không ghi đè

`model/experiments/view_specific_grounded/best_model.pt` (và mọi checkpoint khác trong
`model/experiments/`) không chỉ là kết quả nghiên cứu — `scoring_service.py` trong
`Speaking Ielts Deploy` đang **load trực tiếp file này lúc runtime** để chấm điểm học sinh
thật trên Render (xem `MIGRATION_MAP.md`, mục cảnh báo dependency). Vì vậy:

- Notebook chỉ **ĐỌC** (`torch.load`) từ `model/experiments/` — không bao giờ ghi vào đó, kể cả
  khi `RETRAIN=True` và kể cả để "cập nhật kết quả mới hơn".
- Mọi output notebook tự tạo ra (checkpoint mới khi train lại, `training_history.csv`,
  `results.json`, hình...) phải nằm dưới thư mục **RIÊNG, tách biệt hoàn toàn**:
  - Local: `model/notebook_runs/<run_name>/`
  - Colab: `MyDrive/asa/notebook_runs/<run_name>/`
  Không bao giờ trỏ `CHECKPOINT_DIR`/`RESULTS_DIR` của notebook vào `model/experiments/`.
- Section 1 phải định nghĩa hàm chặn cứng:
  ```python
  def assert_safe_write(path):
      resolved = Path(path).resolve()
      if 'experiments' in resolved.parts and 'model' in resolved.parts:
          # chặn mọi đường dẫn có tổ tiên là .../model/experiments/...
          idx = resolved.parts.index('model')
          if resolved.parts[idx:idx+2] == ('model', 'experiments'):
              raise RuntimeError(
                  f"REFUSED: '{resolved}' nam trong model/experiments/ - day la checkpoint "
                  "PRODUCTION dang duoc scoring_service.py tren Render load de cham diem hoc "
                  "sinh that. Notebook CHI DUOC DOC tu day, khong duoc ghi. Doi output sang "
                  "model/notebook_runs/ (local) hoac MyDrive/asa/notebook_runs/ (Colab)."
              )
  ```
  Gọi hàm này ở đầu mọi hàm ghi file (`atomic_save`, `atomic_json`) trước khi ghi.
- Dòng cảnh báo này phải xuất hiện tường minh ở **cell markdown header đầu notebook**
  (không chỉ nằm trong code) — người đọc lướt qua phải thấy ngay.

## K2. NGOẠI LỆ DUY NHẤT của quy tắc "copy chính xác tuyệt đối": `PROJECT_ROOT`

Mục D/E của convention này yêu cầu copy verbatim, không đổi tên biến. `PROJECT_ROOT` là NGOẠI
LỆ DUY NHẤT được phép đổi: nó là hằng số đường dẫn hardcode kiểu
`Path(__file__).resolve().parents[2]` trong `train_baseline_audio.py`, chỉ đúng khi chạy như
file `.py` tại chỗ — vô nghĩa trong notebook (đặc biệt trên Colab). Mọi chỗ dùng `PROJECT_ROOT`
khi copy vào notebook phải đổi thành `BASE_DIR` (biến do Section 1 quyết định theo
`IS_COLAB`). Đây là thay đổi DUY NHẤT được phép — tên class, tên hàm, tên biến khác, thứ tự
layer, logic bên trong: giữ nguyên 100%. Danh sách chính xác những dòng đã đổi vì lý do này
phải liệt kê trong `MIGRATION_MAP.md`, không được đổi âm thầm.

## K3. Chống lệch giữa `.py` gốc và bản copy trong notebook

- **File `.py` trong `model/scripts/` là NGUỒN SỰ THẬT (source of truth) về kiến trúc.**
  Notebook chỉ là bản sao để chạy trên Colab/báo cáo. Muốn sửa kiến trúc (thêm layer, đổi
  hyperparameter cấu trúc...) → sửa ở file `.py` gốc trước, chạy lại đảm bảo checkpoint cũ vẫn
  tương thích hoặc train lại, RỒI MỚI đồng bộ thay đổi sang notebook. Không bao giờ sửa kiến
  trúc trong notebook rồi mới mang ngược về `.py`.
- Mỗi cell copy verbatim trong Section 4 mở đầu bằng comment:
  ```python
  # COPIED VERBATIM FROM model/scripts/<file>.py  (sha256: <8 ky tu dau>)
  # DO NOT EDIT HERE - sua o file .py goc roi dong bo lai.
  ```
- Ngay sau Section 4 có 1 cell tự kiểm tra: nếu chạy local (file `.py` nguồn tồn tại trên đĩa),
  tính lại sha256 từng file nguồn, so với hash ghi trong comment phía trên — lệch thì in
  **CẢNH BÁO to** kèm tên file (không `raise`, chỉ cảnh báo, vì có thể người dùng đang cố tình
  sửa `.py` và chưa kịp đồng bộ). Trên Colab không có file `.py` gốc để so → in
  `"skipped (no source files)"`, không coi là lỗi.

## K. Ràng buộc cứng (nhắc lại từ yêu cầu, không được vi phạm khi viết notebook)

- 1 file `.ipynb` duy nhất, tự chứa, KHÔNG `import` từ file `.py` trong repo — mọi hàm cần
  thiết (model class, dataset class, metric...) phải được **viết lại/copy trực tiếp vào
  notebook**, chạy top-to-bottom là ra kết quả.
- Không đụng vào code app FastAPI/MySQL/Whisper/Groq (`Speaking Ielts Deploy/`) — giữ nguyên
  `.py`.
- Không xoá/ghi đè bất kỳ file `.py` nào hiện có trong `model/scripts/` — notebook là bản song
  song, không thay thế.
- Mọi cell nặng phải idempotent (mục I.1).
