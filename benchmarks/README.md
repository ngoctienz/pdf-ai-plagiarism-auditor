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
```

Khi chạy `--scorer binoculars`, `--scorer fastdetect` hoặc `--scorer ensemble`, harness sẽ tự khớp và in ra `suggested_binoculars_calibration` / `suggested_fastdetect_calibration` (`midpoint`, `slope`) trên **tập hiệu chuẩn** riêng, đồng thời lưu toàn bộ điểm thô (`bino_raw`, `fastdetect_raw`, `stylometry_prob`, `ensemble_prob`) vào file `--dump-scores`.

Harness báo cáo AUROC, ECE/Brier, AUROC theo độ dài văn bản, và các điểm vận
hành: ngưỡng được chọn trên **tập hiệu chuẩn** theo FPR mục tiêu (1%/5%/10%)
rồi đánh giá trên **tập kiểm tra** riêng — không chọn ngưỡng trên tập báo cáo. Tên
`calibration_fpr_target=...` là mục tiêu trên tập hiệu chuẩn; FPR được báo trong
kết quả test có thể cao hơn mục tiêu này.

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

`results_iccsies_stylometry.json`: lớp stylometry (heuristic + logistic hiệu
chuẩn) trên mẫu phân tầng 500 bài ICCIES **khác** mẫu đã dùng để huấn luyện
hệ số logistic. Đây là số đo của riêng lớp văn phong trên miền tin tức, không
phải độ chính xác của toàn hệ thống và không suy ra được cho luận văn.

`seed_dataset.jsonl` chỉ là 8 ví dụ tổng hợp để kiểm tra harness chạy được,
không dùng để kết luận độ chính xác.

### Minh bạch các ngưỡng chưa có số đo trên miền luận văn

- **Binoculars (`midpoint=0.91, slope=18.0`)**, **Fast-DetectGPT (`midpoint=1.45, slope=1.8`)**, **trọng số Ensemble (`45/40/15`)**, và **soi cấp câu (`midpoint+0.35`)**: hiện vẫn là ngưỡng khởi tạo, cần chạy lệnh `--scorer ensemble --dump-scores ...` ở trên trên Colab GPU với dữ liệu tiếng Việt (và tốt nhất là dữ liệu luận văn có nhãn) để cập nhật bằng số đo thật.
- **BGE-M3 (`0.85`)**, **TF-IDF (`0.35`)**, **Web Check (`55%`)**: chưa có tập chuẩn đạo văn luận văn tiếng Việt có nhãn để benchmark riêng; cần kiểm chứng trực tiếp trên các mẫu thực tế của cơ sở đào tạo.
- **Stylometry logistic**: trích đặc trưng bằng tokenizer cố định (khớp 100% lúc huấn luyện) để tránh lệch phân phối giữa máy có và không có `pyvi`, nhưng trọng số hiện vẫn thuộc miền **tin tức** (ICCIES-2025).

## Quy tắc khi đổi ngưỡng/trọng số

1. Chạy benchmark trước và sau thay đổi, ghi lại AUROC + FPR/TPR ở điểm vận hành.
2. Ưu tiên giữ FPR thấp: gắn cờ nhầm văn người viết gây hậu quả nặng hơn bỏ sót.
3. Kiểm tra riêng các lát cắt: văn ngắn, văn trang trọng, văn dịch, văn kỹ thuật.
