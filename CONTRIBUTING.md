# Hướng dẫn Đóng góp & Phát triển (Contributing)

Cảm ơn bạn đã quan tâm phát triển **PDF AI & Plagiarism Auditor**! Dự án được tổ chức theo hướng module hóa để việc chỉnh sửa, thay thế mô hình hoặc thêm tính năng mới trở nên đơn giản và an toàn.

## 1. Thiết lập môi trường phát triển

```bash
git clone https://github.com/ngoctienz/pdf-ai-plagiarism-auditor.git
cd pdf-ai-plagiarism-auditor
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

## 2. Bản đồ chỉnh sửa nhanh cho nhà phát triển

| Bạn muốn thay đổi gì? | File cần chỉnh sửa |
| --- | --- |
| Đổi model AI / Embedding, bảng màu PDF, danh sách cụm từ nối AI | `src/pdf_auditor/constants.py` |
| Thay đổi ngưỡng mặc định, thêm tham số cấu hình mới | `src/pdf_auditor/models.py` + `src/pdf_auditor/cli.py` |
| Cải thiện lọc trang bìa, mục lục, tài liệu tham khảo, trích dẫn | `src/pdf_auditor/text_utils.py` & `src/pdf_auditor/extractor.py` |
| Chỉnh trọng số Ensemble hoặc công thức quy đổi xác suất | `src/pdf_auditor/ai_detectors/calibration.py` |
| Nâng cấp Lớp 1 / Lớp 2 / Lớp 3 AI | `src/pdf_auditor/ai_detectors/{binoculars,fastdetect,stylometry}_layer.py` |
| Nâng cấp Tầng 4A / 4B / 4C Đạo văn | `src/pdf_auditor/plagiarism/{verbatim,semantic,web}.py` |
| Chỉnh giao diện (CSS/JS) hoặc bố cục Dashboard HTML | `src/pdf_auditor/reporting/assets.py` & `html_report.py` |
| Thay đổi cột báo cáo CSV hoặc ghi chú trên PDF | `src/pdf_auditor/reporting/csv_report.py` & `annotator.py` |
| Thay đổi cấu trúc xuất dữ liệu JSON | `src/pdf_auditor/reporting/json_report.py` |
| Tăng phiên bản phát hành (chỉ sửa 1 chỗ duy nhất) | `src/pdf_auditor/_version.py` + ghi mục mới trong `CHANGELOG.md` |
| Hiệu chuẩn lại ngưỡng / đo độ chính xác | `benchmarks/benchmark.py`, `benchmarks/fit_calibration.py`, `benchmarks/benchmark_plagiarism.py` (xem `benchmarks/README.md`) |
| Preset độ nhạy / ngưỡng mặc định | `_SENSITIVITY_PRESETS` trong `src/pdf_auditor/models.py` + `--sensitivity` trong `cli.py` |

## 3. Quy trình gửi Pull Request

1. Tạo nhánh mới từ `main`: `git checkout -b feat/ten-tinh-nang` hoặc `fix/mo-ta-loi`.
2. Viết mã sạch, có type hints và docstring rõ ràng; không đưa logic nặng vào notebook Colab.
3. Bổ sung hoặc cập nhật unit/integration tests trong `tests/` và đảm bảo `pytest -v` vượt qua 100%.
4. Tạo Pull Request mô tả rõ thay đổi và kết quả kiểm thử.
