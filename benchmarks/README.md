# Benchmark độ chính xác

Không có ngưỡng nào đáng tin nếu chưa đo trên dữ liệu có nhãn. Thư mục này chứa
harness đo để mọi thay đổi ngưỡng/trọng số đều có số liệu đi kèm.

## Chạy nhanh

```bash
# Mẫu phân tầng 500 bài từ ICCIES-2025 (tin tức tiếng Việt, CC BY 4.0),
# chấm bằng lớp stylometry (không cần GPU)
python benchmarks/benchmark.py --source iccsies --scorer stylometry \
    --out benchmarks/results_iccsies_stylometry.json

# Dữ liệu riêng (JSONL/CSV: text + label, 0 = người, 1 = AI)
python benchmarks/benchmark.py --data my_data.jsonl --scorer stylometry

# Điểm ensemble/neural đã chấm trên Colab, xuất JSONL có cột score (0-100)
python benchmarks/benchmark.py --data scores.jsonl --scorer column:score
```

Harness báo cáo AUROC, ECE/Brier, AUROC theo độ dài văn bản, và các điểm vận
hành: ngưỡng được chọn trên **tập hiệu chuẩn** theo FPR mục tiêu (1%/5%/10%)
rồi đánh giá trên **tập kiểm tra** riêng — không chọn ngưỡng trên tập báo cáo.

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

## Quy tắc khi đổi ngưỡng/trọng số

1. Chạy benchmark trước và sau thay đổi, ghi lại AUROC + FPR/TPR ở điểm vận hành.
2. Ưu tiên giữ FPR thấp: gắn cờ nhầm văn người viết gây hậu quả nặng hơn bỏ sót.
3. Kiểm tra riêng các lát cắt: văn ngắn, văn trang trọng, văn dịch, văn kỹ thuật.
