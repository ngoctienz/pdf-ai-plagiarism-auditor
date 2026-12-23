# Benchmark độ chính xác

Không có ngưỡng nào đáng tin nếu chưa đo trên dữ liệu có nhãn. Thư mục này chứa
harness đo để mọi thay đổi ngưỡng/trọng số đều có số liệu đi kèm.

## Chạy nhanh

```bash
# Mẫu phân tầng 500 bài từ ICCIES-2025 (tin tức tiếng Việt, CC BY 4.0),
# chấm bằng lớp stylometry (không cần GPU)
python benchmarks/benchmark.py --source iccsies --scorer stylometry \
    --out benchmarks/results_iccsies_stylometry.json

# Dữ liệu riêng (JSONL/CSV: text + label, 0 = người, 1 = AI).
# Nếu có, cung cấp thêm split_group/source_id/document_id/article_id/original_id
# để giữ mẫu cùng bài/nguồn ở cùng một tập.
python benchmarks/benchmark.py --data my_data.jsonl --scorer stylometry

# Chạy hiệu chuẩn thật các lớp neural trên Google Colab GPU và xuất điểm thô
# (sẽ báo lỗi RuntimeError rõ ràng nếu thiếu PyTorch/Binoculars, không im lặng trả 0.5)
python benchmarks/benchmark.py --source iccsies --scorer ensemble \
    --dump-scores benchmarks/scores_iccsies_neural.jsonl \
    --out benchmarks/results_iccsies_ensemble.json

# Dùng lại file điểm thô đã xuất để đánh giá/hiệu chuẩn ngoại tuyến không cần GPU
python benchmarks/benchmark.py --data benchmarks/scores_iccsies_neural.jsonl \
    --scorer column:bino_prob_unshrunk

# Fit midpoint/slope + shrinkage_k + trọng số Ensemble từ file --dump-scores
# (in drop_in_snippet và so sánh pipeline mặc định vs đã fit trên holdout)
python benchmarks/fit_calibration.py --scores benchmarks/scores_iccsies_neural.jsonl \
    --out benchmarks/calibration_fit.json

# Benchmark tầng đạo văn (4A nguyên văn, 4B ngữ nghĩa) trên cặp câu/đoạn có nhãn
python benchmarks/benchmark_plagiarism.py \
    --data benchmarks/plagiarism_seed_pairs.jsonl --engine tfidf
```

Khi chạy `--scorer binoculars`, `--scorer fastdetect` hoặc `--scorer ensemble`, harness sẽ tự khớp và in ra `suggested_binoculars_calibration` / `suggested_fastdetect_calibration` (`midpoint`, `slope`) trên **tập hiệu chuẩn** riêng, đồng thời lưu toàn bộ điểm thô (`bino_raw`, `fastdetect_raw`, `stylometry_prob`, `ensemble_prob`) vào file `--dump-scores`.

Harness báo cáo AUROC, **PR-AUC**, ECE/Brier, **khoảng tin cậy 95% bootstrap**
(`--bootstrap`, mặc định 300 lần), và các điểm vận hành: ngưỡng được chọn trên
**tập hiệu chuẩn** theo FPR mục tiêu (1%/5%/10%) rồi đánh giá trên **tập kiểm tra**
riêng — không chọn ngưỡng trên tập báo cáo. Tên `calibration_fpr_target=...` là
mục tiêu trên tập hiệu chuẩn; FPR được báo trong kết quả test có thể cao hơn mục
tiêu này.

Kết quả còn có `length_slices` (3 bucket: `<120 từ`, `120-250 từ`, `>250 từ`) và
`domain_slices` (theo trường `domain`), mỗi lát cắt gồm `n`, `n_human`, `n_ai`,
`auroc`, `pr_auc`, cờ `reliable` (cả hai lớp ≥ 5 mẫu) và TPR/FPR tại các ngưỡng
vận hành toàn cục. Lát cắt có quá ít mẫu ở một lớp (ví dụ lệch phân bố độ dài
AI/người của ICCIES) sẽ bị đánh dấu `reliable=false` và không nên đọc AUROC.

Khi dữ liệu có ID nhóm (`split_group`, `source_id`, `document_id`, `article_id`
hoặc `original_id`), harness giữ các mẫu cùng nhóm cùng một tập. Nếu không có ID
nhóm, kết quả sẽ cảnh báo rằng việc chia ngẫu nhiên không loại trừ rò rỉ giữa
các mẫu liên quan. Dữ liệu ICCIES hiện tại không được coi là group-safe nếu không
có metadata nguồn phù hợp.

## Nguồn dữ liệu gợi ý

- **ICCIES-2025-DetectAI/vietnamese_news_human_ai** (Hugging Face, CC BY 4.0):
  200.000 bài tin tức 200–400 từ, 100k người viết (Thanh Niên/VnExpress),
  100k AI viết lại (GPT-4o Mini, Gemini Flash 1.5, Llama 3.3, DeepSeek).
  Lưu ý: dataset sắp xếp AI trước, người sau; harness lấy mẫu phân tầng theo
  offset. Bài AI dài hơn bài người một cách hệ thống nên **không** dùng độ dài
  làm đặc trưng.
- **ViDetect** (arXiv:2405.03206): 6.800 bài văn tiếng Việt (3.400 người /
  3.400 LLM), gần miền luận văn học sinh hơn tin tức.
- Dữ liệu tự thu thập theo đúng miền sử dụng (luận văn, báo cáo) vẫn là chuẩn
  nhất: gồm văn người viết trang trọng, văn dịch, văn AI nguyên bản và văn AI
  đã qua chỉnh sửa của người.

## Kết quả hiện tại

`results_iccsies_stylometry.json`: lớp stylometry (heuristic + logistic 13 đặc
trưng) trên mẫu phân tầng 500 bài ICCIES **khác** mẫu đã dùng để huấn luyện
hệ số logistic. Kết quả hiện tại:

- AUROC test **0,9486** (CI 95% bootstrap 0,9163–0,9750), PR-AUC test **0,9472**.
- ECE **0,0297**, Brier 0,0867.
- Ngưỡng 75: TPR 78,4% / FPR 5,6%. Ngưỡng chọn trên tập hiệu chuẩn theo FPR mục tiêu 1% (82,1): TPR 72,8% / FPR 3,2% trên test.
- Bản trước (6 đặc trưng, ngưỡng 65): AUROC test 0,9106, TPR 61,6% / FPR 2,4%, ECE 0,0903.
- Mẫu kiểm chứng mở rộng 2.000 bài (1.000/lớp, các đoạn khác của ICCIES): AUROC 0,9393, ECE 0,031.
- Cảnh báo lát cắt: bucket `120-250 từ` có 77 bài người nhưng chỉ 1 bài AI (AI viết dài hơn hệ thống) → `reliable=false`, không đọc AUROC/PR-AUC của lát cắt này.

Hệ số logistic được sinh lại bằng `benchmarks/train_stylometry.py` (trích đúng
13 đặc trưng của module suy luận, fit z-score + L2, giữ nhóm theo `split_group`).
Đây là số đo của riêng lớp văn phong trên miền tin tức, không phải độ chính xác
của toàn hệ thống và không suy ra được cho luận văn.

`seed_dataset.jsonl` chỉ là 8 ví dụ tổng hợp để kiểm tra harness chạy được,
không dùng để kết luận độ chính xác. `plagiarism_seed_pairs.jsonl` tương tự (25 cặp).

### Minh bạch các ngưỡng chưa có số đo trên miền luận văn

- **Binoculars (`midpoint=0.91, slope=18.0`)**, **Fast-DetectGPT (`midpoint=1.45, slope=1.8`)**, **trọng số Ensemble (`45/40/15`)**, và **soi cấp câu (`midpoint+0.35`)**: hiện vẫn là ngưỡng khởi tạo, cần chạy lệnh `--scorer ensemble --dump-scores ...` ở trên trên Colab GPU với dữ liệu tiếng Việt (và tốt nhất là dữ liệu luận văn có nhãn) để cập nhật bằng số đo thật.
- **BGE-M3 (`0.85`)**, **TF-IDF (`0.35`)**, **Web Check (`55%`)**: chưa có tập chuẩn đạo văn luận văn tiếng Việt có nhãn để benchmark riêng; cần kiểm chứng trực tiếp trên các mẫu thực tế của cơ sở đào tạo.
- **Stylometry logistic**: trích đặc trưng bằng tokenizer cố định (khớp 100% lúc huấn luyện) để tránh lệch phân phối giữa máy có và không có `pyvi`; hệ số 13 đặc trưng đã được huấn luyện lại trên mẫu ICCIES lớn hơn (vẫn miền **tin tức**), ngưỡng vote lớp nâng lên 70. Cần chạy `benchmarks/train_stylometry.py` trên dữ liệu miền đích khi có.
- **`fit_calibration.py`**: tự động fit midpoint/slope/shrinkage_k/trọng số từ điểm thô neural (`--dump-scores`), nhưng chưa có file điểm neural thật trong repo — cần chạy một lần trên Colab GPU để có số đo thay cho ngưỡng khởi tạo.
- **Lớp thứ 4 supervised (PhoBERT/XLM-R)**: chưa triển khai; cần dữ liệu luận văn có nhãn và GPU để huấn luyện/đo trước khi thêm vào ensemble.

## Bộ dữ liệu miền đích (luận văn/báo cáo)

Mẫu `domain_dataset_template.jsonl` mô tả đúng định dạng cần thu thập. Mục tiêu
tối thiểu ~500 đoạn, mỗi lớp có đủ lát cắt độ dài:

- **Người (label=0):** văn luận văn/báo cáo trang trọng, văn dịch, văn kỹ thuật,
  danh sách bullet; nên có đoạn ngắn 60–120 từ.
- **AI (label=1):** đầu ra từ ≥ 4 họ mô hình (GPT-4o, Gemini, Claude, Llama/Qwen/DeepSeek)
  với nhiều prompt; ghi rõ `ai_model`.
- **AI đã được người chỉnh sửa (label=0, `ai_edited_by_human=true`):** loại khó nhất
  và sát thực tế gian lận; cần có để đo độ nhạy thực.
- **Chống rò rỉ:** mọi đoạn cùng một tài liệu/bài gốc (bản người và bản AI viết lại)
  phải chung `split_group`; harness sẽ giữ nguyên nhóm trong cùng một tập.
- **Không dùng độ dài làm đặc trưng**: bài AI thường dài hơn bài người một cách hệ
  thống nên độ dài là tín hiệu giả (bias).

Chạy lại khi có dữ liệu:

```bash
python benchmarks/benchmark.py --data benchmarks/domain_thesis.jsonl --scorer stylometry \
    --bootstrap 500 --out benchmarks/results_domain_thesis_stylometry.json
```

## Benchmark đạo văn (`benchmark_plagiarism.py`)

Đo riêng từng tín hiệu trên cặp `(source, candidate, label)`:

- `lexical`: Winnowing 4A (độ phủ chuỗi khớp, 0..100%) — chỉ bắt chép nguyên văn.
- `tfidf`: Cosine TF-IDF dự phòng (0..100%) — bắt trùng từ vựng, yếu với paraphrase đồng nghĩa.
- `bge`: Cosine `BAAI/bge-m3` (thang 0..100%) khi cài `sentence-transformers`.
- `semantic`: bge nếu có, ngược lại tfidf (đúng tín hiệu mà tầng 4B dùng).
- `hybrid`: `max(semantic, lexical)` — ứng viên cho quyết định gắn cờ.
- `snippet`: độ khớp câu–đoạn trích của Tầng 4C Web.

Script báo AUROC/PR-AUC/operating point theo FPR mục tiêu cho từng tín hiệu, tách
`by_positive_type` (verbatim vs paraphrase) và gợi ý ngưỡng `*_threshold_fpr5`
chọn trên tập hiệu chuẩn. `plagiarism_seed_pairs.jsonl` chỉ gồm 25 cặp tổng hợp để
kiểm tra harness chạy được — **không dùng để kết luận độ chính xác**; cần tập
paraphrase tiếng Việt cùng miền (luận văn) do người tạo.

## Quy tắc khi đổi ngưỡng/trọng số

1. Chạy benchmark trước và sau thay đổi, ghi lại AUROC + FPR/TPR ở điểm vận hành.
2. Ưu tiên giữ FPR thấp: gắn cờ nhầm văn người viết gây hậu quả nặng hơn bỏ sót.
3. Kiểm tra riêng các lát cắt: văn ngắn, văn trang trọng, văn dịch, văn kỹ thuật.
