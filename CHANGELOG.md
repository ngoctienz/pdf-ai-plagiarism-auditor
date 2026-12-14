# Changelog

Mọi thay đổi đáng chú ý của dự án được ghi nhận tại đây theo chuẩn [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Changed
- Gom số phiên bản về một nguồn duy nhất `src/pdf_auditor/_version.py`; `pyproject.toml` đọc động, banner CLI, tiêu đề HTML và User-Agent Wikipedia tự đồng bộ.
- Đồng bộ tài liệu: cây thư mục README bổ sung `benchmarks/` và `_version.py`; CONTRIBUTING bổ sung hướng dẫn tăng phiên bản và hiệu chuẩn; tiêu đề Bước 2 của notebook Colab bỏ phiên bản cứng `v3.0`.

## [3.1.0] - 2026-12-14

### Added
- Benchmark harness (`benchmarks/benchmark.py`): AUROC, ECE/Brier, lát cắt theo độ dài, chọn ngưỡng theo FPR mục tiêu trên tập hiệu chuẩn riêng; hỗ trợ mẫu phân tầng ICCIES-2025 và dữ liệu JSONL/CSV tự cung cấp.
- Độ tin cậy/abstain cho từng đoạn: đoạn quá ngắn hoặc nhiều số liệu/công thức không gắn cờ đỏ, hiển thị trong HTML/CSV và KPI tổng.

### Changed
- Chuẩn hóa Unicode NFC/ligature/zero-width và che tham chiếu `[1]`, URL/DOI trước mọi lớp chấm điểm.
- Lớp neural chấm theo cửa sổ ngữ cảnh ~170 từ (ghép đoạn kề cùng trang), khử trùng lặp cửa sổ giống nhau, hiệu chuẩn xác suất theo độ dài; soi cấp câu chặt hơn.
- Stylometry trộn heuristic với mô hình logistic hiệu chuẩn trên mẫu phân tầng ICCIES-2025 (AUROC kiểm chứng chéo 0,91; held-out 0,907 trên 500 bài tin tức), trọng số tăng theo độ dài.
- Đạo văn ngữ nghĩa: cửa sổ chồng lấp ~100 từ cho cả đích và tham chiếu, ngưỡng TF-IDF riêng (0,35) kèm n-gram ký tự.
- Đạo văn nguyên văn bỏ qua khác biệt dấu câu/Unicode; ngưỡng gắn cờ đoạn chặt hơn. Độ khớp web tính theo chuỗi từ liên tiếp, chọn câu đặc trưng để truy vấn.

## [3.0.1] - 2026-12-14

### Fixed
- Loại trừ trích dẫn trong ngoặc kép nay áp dụng nhất quán cho cả lớp AI và tầng ngữ nghĩa (trước đây chỉ tầng nguyên văn/web), kèm test hồi quy.
- Cài đặt tối thiểu không còn crash khi thiếu PyTorch: tự hạ xuống Stylometry và thông báo rõ.
- Nhãn KPI trong HTML/CLI phân biệt rõ "điểm AI trung bình có trọng số" với tỷ lệ từ thuộc đoạn bị gắn cờ; ngưỡng/engine ngữ nghĩa hiển thị theo cấu hình thực tế thay vì ghi cứng BGE-M3 ≥85%.
- Chống CSV formula injection và chặn liên kết `javascript:` trong báo cáo HTML.

### Changed
- Quét nguồn Internet (Tầng 4C) mặc định **tắt** (opt-in bằng `--web-check`) vì câu trích từ tài liệu được gửi tới DuckDuckGo/Wikipedia.
- Giảm báo động giả Stylometry: cụm nối học thuật phổ biến tính trọng số thấp; mức AI "cao" yêu cầu ít nhất một lớp neural đồng thuận.
- Thêm kiểm tra hợp lệ cấu hình (`AuditConfig`) và thông báo lỗi CLI gọn thay vì traceback.
- Bổ sung disclaimer trong README/báo cáo HTML; gỡ các tuyên bố "chuẩn thương mại/chuẩn Turnitin" khi chưa có benchmark độ chính xác.
- Tính tương đồng ngữ nghĩa theo khối để giảm bộ nhớ với tài liệu dài.

## [3.0.0] - 2026-12-14

### Added
- Chuyển đổi toàn bộ hệ thống từ Notebook nguyên khối sang gói Python chuẩn mã nguồn mở (`src/pdf_auditor/`) theo PEP 621 (`pyproject.toml`).
- Tách rõ từng tầng chức năng thành các module độc lập:
  - `extractor.py`, `text_utils.py`, `runtime.py`, `annotator.py`
  - `ai_detectors/` (Binoculars, Fast-DetectGPT 128-token + soi cấp câu, Stylometry-VN, Calibration/Ensemble)
  - `plagiarism/` (4A CopyDetect/Winnowing, 4B BGE-M3/TF-IDF, 4C DuckDuckGo + Wikipedia VN)
  - `reporting/` (Summary KPI, CSV UTF-8 BOM, HTML Dashboard & CSS/JS assets)
  - `pipeline.py` và CLI `pdf-auditor` (`python -m pdf_auditor`).
- Tạo notebook Colab gọn nhẹ tại `notebooks/PDF_AI_Plagiarism_Auditor_Colab.ipynb` hỗ trợ mở trực tiếp qua liên kết GitHub (1-click Open in Colab).
- Bổ sung bộ kiểm thử tự động `pytest` (`tests/`), GitHub Actions CI, `README.md`, `CONTRIBUTING.md` và giấy phép `MIT`.
