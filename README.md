# PDF AI & Plagiarism Auditor (v3.3.0)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ngoctienz/pdf-ai-plagiarism-auditor/blob/main/notebooks/PDF_AI_Plagiarism_Auditor_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/ngoctienz/pdf-ai-plagiarism-auditor/actions/workflows/ci.yml/badge.svg)](https://github.com/ngoctienz/pdf-ai-plagiarism-auditor/actions/workflows/ci.yml)

Công cụ mã nguồn mở **hỗ trợ sàng lọc văn bản AI & đạo văn tiếng Việt** cho tài liệu PDF — tối ưu chạy trên **Google Colab GPU T4 15GB** (đỉnh khoảng 7GB VRAM, các model nạp tuần tự) cũng như máy cục bộ qua CLI hoặc Python API.

Cách tiếp cận lấy từ các phương pháp mã nguồn mở được dùng nhiều nhất và đã được đo lại trên dữ liệu tiếng Việt: **Binoculars** (Hans et al., ICML 2024) và **Fast-DetectGPT** (Bao et al., ICLR 2024) làm tín hiệu chính, **BAAI/bge-m3** để tìm văn viết lại nguồn. Mỗi nhãn gắn trên báo cáo đều đi kèm căn cứ (mô hình nào, khối ngữ cảnh bao nhiêu từ, bao nhiêu câu khớp nguồn).

> ⚠️ **Lưu ý quan trọng:** Kết quả chỉ để sàng lọc và ưu tiên rà soát thủ công, **không phải bằng chứng** gian lận học thuật. Điểm mạnh và điểm yếu đã đo trên 2.890 đoạn có nhãn (xem mục [Độ chính xác](#độ-chính-xác--benchmark)): văn do AI viết mới bị bắt 98–100%, nhưng **văn người được AI viết lại chỉ bắt được 53–69%** — đây là giới hạn của mọi detector zero-shot, không chỉ của công cụ này.

---

## Tính năng nổi bật

1. **Phát hiện AI bằng mô hình chấm tổng hợp trên cả đoạn lẫn khối ngữ cảnh**
   - **Tín hiệu neural:** một lượt forward của cặp model `Qwen/Qwen2.5-1.5B` (base) + `Qwen2.5-1.5B-Instruct` cho đồng thời Binoculars (PPL / X-PPL), tỉ lệ log-likelihood base/instruct và Fast-DetectGPT trên cả hai model; model phụ `SeaLLMs/SeaLLMs-v3-1.5B` cộng thêm một điểm Fast-DetectGPT độc lập.
   - **Khối ngữ cảnh 110–280 từ:** mỗi đoạn được chấm trong khối gồm các đoạn kề nhau. Đo lường cho thấy nhiễu cấp đoạn lớn (AUROC 0,86) còn cấp khối nhỏ hơn nhiều (0,92) — khối ngữ cảnh là tín hiệu mạnh nhất.
   - **Mô hình chấm:** hồi quy logistic trên 6–12 tín hiệu đã chuẩn hóa, 6 bộ hệ số theo tín hiệu có sẵn (đoạn + khối, chỉ đoạn, chỉ khối). Hệ số khớp lại bằng `benchmarks/fit_ai_model.py`, kiểm chứng chéo theo tài liệu.
   - **Stylometry tiếng Việt** (13 đặc trưng, 0 GB VRAM) làm tín hiệu phụ và sinh **gợi ý chỉnh sửa cụ thể**.
   - **Đánh giá toàn tài liệu** theo tỉ lệ số từ nằm trong đoạn bị gắn cờ, hiển thị ngay trên thẻ KPI của báo cáo.
2. **Kiểm tra đạo văn 3 tầng, có xác minh**
   - **Tầng 4A — Copy nguyên văn:** `copydetect` (`filter=False` giữ nguyên dấu tiếng Việt, tự dự phòng thuật toán Winnowing).
   - **Tầng 4B — Viết lại / dịch lại nguồn:** `BAAI/bge-m3` sàng lọc ứng viên (cosine ≥ 0,65) rồi **xác minh** bằng khớp cấp câu và bằng chứng bề mặt (bigram nội dung, chuỗi trùng). Chỉ cosine cao thì không đủ: văn cùng chủ đề cũng đạt 0,70–0,83. Dự phòng TF-IDF khi không có GPU.
   - **Tầng 4C — Quét nguồn Internet miễn phí:** `ddgs` (DuckDuckGo) + API Wikipedia tiếng Việt, tải trang nguồn về để xác minh cả nguyên văn lẫn viết lại, gắn thẳng URL.
   - **Chế độ nội bộ (self, khi không có `--ref-dir`) chống báo giả:** chỉ coi là đạo văn khi copy một khối văn xuôi thực chất đủ dài (`self_plagiarism_min_span_chars=120`, `self_plagiarism_para_pct_threshold=30`); tự bỏ qua boilerplate thể chế, tiêu đề bảng Use Case, danh sách chức năng BFD/DFD, bảng đặc tả CSDL.
3. **Loại trừ trích dẫn & phần phụ trợ** (áp dụng nhất quán cho cả lớp AI, ngữ nghĩa, nguyên văn và web)
   - Tự động che trích dẫn hợp lệ trong ngoặc kép (`“...”`, `"..."`, `«...»`) mà không lệch offset ký tự.
   - Tự động bỏ qua trang bìa, trang front-matter (lời cảm ơn, cam đoan, nhận xét của GVHD, mục lục, danh mục), chú thích hình/bảng, bảng số liệu và mục Tài liệu tham khảo / Phụ lục.
   - **OCR tùy chọn (`--ocr`)** cho PDF dạng ảnh scan qua Tesseract (`vie+eng`); nếu chưa cài Tesseract sẽ cảnh báo và bỏ qua trang như bình thường.
4. **Đầu ra trực quan 4 định dạng**
   - `*_annotated.pdf`: File PDF gốc được tô sáng trực tiếp theo **5 mã màu** (không tô chồng kép) kèm chú thích chi tiết.
   - `*_report.html`: Dashboard tương tác tự chứa (biểu đồ rủi ro theo trang, bảng ưu tiên biên tập, bộ lọc đa tầng, gạch chân câu nghi AI, tô đậm từ nối sáo rỗng và gợi ý sửa, thông báo minh bạch khi thiếu model).
   - `*_report.csv`: Bảng điểm chi tiết từng trang và từng đoạn (UTF-8 BOM mở trực tiếp trên Excel).
   - `*_report.json`: Dữ liệu kết quả có cấu trúc đầy đủ để tích hợp API/Web/LMS.

### Bảng mã màu trực quan

| Màu | Ý nghĩa | Tiêu chí (preset `balanced`) |
| --- | --- | --- |
| 🔴 Đỏ nhạt | AI Mức cao | Xác suất AI của mô hình tổng hợp $\ge 85\%$ |
| 🟡 Vàng nhạt | AI Trung bình | Xác suất AI $60\text{–}84.9\%$ |
| 🟣 Tím nhạt | Copy nguyên văn | Khớp chuỗi trực tiếp từ Tầng 4A, hoặc ≥ 50% bigram nội dung trùng nguồn |
| 🔵 Xanh dương nhạt | Viết lại / dịch lại nguồn | Cosine bge-m3 ≥ 0,85, hoặc ≥ 50% số câu khớp nguồn với tương đồng câu TB ≥ 0,74 (≥ 0,70 nếu đoạn và nguồn khác ngôn ngữ) |
| 🟠 Cam nhạt | Trùng nguồn Internet | Trang nguồn từ DuckDuckGo / Wikipedia VN khớp sau xác minh (kèm URL) |

Mức của **trang** là trung bình theo số từ của xác suất các đoạn; một đoạn đỏ chiếm từ 15% số từ của trang cũng đủ nâng trang lên vàng.

---

## Chạy nhanh trên Google Colab (chỉ cần 1 link)

1. Nhấn nút **Open in Colab** ở đầu trang (hoặc mở trực tiếp liên kết):
   ```text
   https://colab.research.google.com/github/ngoctienz/pdf-ai-plagiarism-auditor/blob/main/notebooks/PDF_AI_Plagiarism_Auditor_Colab.ipynb
   ```
2. Chọn `Runtime -> Change runtime type -> T4 GPU`.
3. Chạy **Bước 1** (tự động `git clone` repo này và cài gói `pdf-ai-plagiarism-auditor`).
4. Chạy **Bước 2** để tải PDF lên, chạy sàng lọc và tự động tải gói báo cáo `.zip`. Muốn đối chiếu đạo văn với tài liệu tham khảo, nén các file `.pdf`/`.docx`/`.txt` thành một `.zip`, tải lên và điền thư mục đã giải nén vào `REF_DIR`.

> **Khi deploy lên repo GitHub của riêng bạn:** chỉ cần thay `ngoctienz/pdf-ai-plagiarism-auditor` trong nút Open in Colab ở `README.md` và tham số `REPO_URL` tại Cell 1 của [notebooks/PDF_AI_Plagiarism_Auditor_Colab.ipynb](notebooks/PDF_AI_Plagiarism_Auditor_Colab.ipynb) bằng `<username>/<repo-name>` của bạn.

### Dùng với Private Repository trên Google Colab

Nếu bạn giữ repo ở chế độ **Private**, chỉ cần làm 1 lần duy nhất 2 bước bảo mật sau (không bao giờ lưu token trong code):

1. **Cho phép Colab mở notebook từ Private Repo:**
   Vào [colab.research.google.com](https://colab.research.google.com) → chọn tab **GitHub** → tích chọn **Include private repos** → xác thực GitHub. Sau đó mở trực tiếp link Colab như bình thường.
2. **Thêm `GITHUB_TOKEN` vào Colab Secrets (để Bước 1 tự động `git clone`/`git pull`):**
   - Trên GitHub: vào **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
   - Chọn **Only select repositories** → chọn `pdf-ai-plagiarism-auditor`, cấp duy nhất quyền **Repository permissions → Contents: Read-only**.
   - Trên Google Colab: nhấn biểu tượng chìa khóa 🔑 (**Secrets**) ở thanh bên trái → thêm secret tên `GITHUB_TOKEN`, dán token và bật **Notebook access**.
   - *(Nếu chưa tạo Secret, Bước 1 sẽ tự hiện ô nhập token ẩn ký tự khi phát hiện repo Private; token được truyền qua HTTP header tạm thời, không ghi vào `.git/config`.)*

---

## Cài đặt & Sử dụng cục bộ (CLI & Python API)

### 1. Cài đặt

```bash
git clone https://github.com/ngoctienz/pdf-ai-plagiarism-auditor.git
cd pdf-ai-plagiarism-auditor

# Cài đặt tối thiểu (trích xuất PDF, Stylometry, Winnowing/TF-IDF; thiếu PyTorch sẽ tự bỏ qua lớp neural)
pip install -e .

# Hoặc cài đặt đầy đủ cho máy có GPU/PyTorch
pip install -e ".[full]"
```

### 2. Chạy qua dòng lệnh (CLI)

```bash
# Kiểm tra AI + đạo văn đối chiếu tài liệu tham khảo (web check mặc định TẮT)
pdf-auditor --pdf path/to/report.pdf --ref-dir path/to/tai_lieu_mau --out-dir ./ket_qua_kiem_tra

# Bật quét nguồn Internet (lưu ý: câu trích từ tài liệu sẽ được gửi tới DuckDuckGo/Wikipedia)
pdf-auditor --pdf path/to/report.pdf --out-dir ./ket_qua_kiem_tra --web-check

# Hoặc gọi qua module Python
python -m pdf_auditor --pdf path/to/report.pdf --out-dir ./ket_qua_kiem_tra

# (Tùy chọn) OCR trang PDF scan — cần cài Tesseract kèm gói ngôn ngữ vie + eng
pdf-auditor --pdf path/to/scan.pdf --out-dir ./ket_qua_kiem_tra --ocr

# Chạy thử nhanh không cần GPU / không tải model (chế độ giả lập để kiểm thử luồng)
pdf-auditor --pdf path/to/report.pdf --out-dir ./ket_qua_kiem_tra --mock-ai --no-web-check
```

### 3. Sử dụng như thư viện Python

```python
from pdf_auditor import AuditConfig, run_pipeline

config = AuditConfig(
    pdf_path="report.pdf",
    ref_dir="./tai_lieu_mau",
    out_dir="./ket_qua_kiem_tra",
    enable_web_check=False,  # bật True sẽ gửi câu trích lên DuckDuckGo/Wikipedia
    exclude_quotes=True,
    exclude_references=True,
)
result = run_pipeline(config)
print(result["summary"])
print(result["html_report"])
```

### Chế độ độ nhạy (preset) & hiệu chuẩn

Ba preset trong `AuditConfig.sensitivity` (giá trị tùy chỉnh tường minh luôn được ưu tiên):

| Preset | Mục tiêu | Ngưỡng đỏ / vàng | Soi cấp câu từ | Đoạn tin cậy thấp (< 40 từ, nhiều số liệu) |
| --- | --- | --- | --- | --- |
| `strict` | Giảm dương tính giả | 92 / 70 | 70% | không được lên vàng |
| `balanced` | Mặc định | 85 / 60 | 55% | tối đa vàng, không bao giờ đỏ |
| `screening` | Tăng độ nhạy sàng lọc | 80 / 45 | 45% | tối đa vàng, không bao giờ đỏ |

```bash
pdf-auditor --pdf report.pdf --out-dir ./ket_qua --sensitivity screening   # rà soát thủ công toàn bộ tài liệu
pdf-auditor --pdf report.pdf --out-dir ./ket_qua --sensitivity strict      # chỉ cần cảnh báo chắc chắn
```

Hệ số mô hình chấm (`src/pdf_auditor/ai_detectors/coefficients.py`) gắn với đúng cặp model mặc định. Khi đổi model chấm, chạy môi trường khác Colab T4, hoặc muốn dùng số đo của riêng mình:

```bash
# Tự hiệu chuẩn thang điểm lúc chạy trên mẫu tin tức có nhãn (cần mạng, ~2 phút trên T4)
pdf-auditor --pdf report.pdf --bino-observer Qwen/Qwen2.5-3B --bino-performer Qwen/Qwen2.5-3B-Instruct --auto-calibrate

# Hoặc khớp lại toàn bộ hệ số từ tín hiệu đã đo (xem benchmarks/README.md):
python benchmarks/fit_ai_model.py --data benchmarks/data/signals_ai_vietnamese.jsonl \
    --write-coefficients src/pdf_auditor/ai_detectors/coefficients.py
```

### Tham số CLI chính

| Tham số | Mặc định | Mô tả |
| --- | --- | --- |
| `--pdf` | *(bắt buộc)* | Đường dẫn file PDF đầu vào |
| `--ref-dir` | `None` | Thư mục chứa file `.pdf`/`.docx`/`.txt` tham khảo (để trống = đối chiếu nội bộ) |
| `--out-dir` | *(cùng file PDF)* | Thư mục lưu PDF tô màu, HTML Dashboard, CSV và JSON |
| `--min-words` | `40` | Số từ tối thiểu của mỗi đoạn văn hợp lệ |
| `--semantic-threshold` | `0.85` | Cosine bge-m3 để ghi nhận viết lại nguồn không cần khớp câu (các cặp ≥ 0,65 vẫn được xác minh cấp câu) |
| `--web-max-queries` | `25` | Số câu đại diện tối đa quét nguồn Internet (Tầng 4C) |
| `--web-fetch-pages` | `3` | Số trang nguồn tải đầy đủ để xác minh mỗi truy vấn |
| `--web-check` / `--no-web-check` | `False` (tắt) | Bật/tắt quét nguồn Internet — mặc định tắt vì lý do riêng tư |
| `--no-exclude-quotes` | `False` | Không loại trừ trích dẫn trong ngoặc kép |
| `--no-exclude-references` | `False` | Không loại trừ mục Tài liệu tham khảo / Phụ lục |
| `--no-sentence-drilldown` | `False` | Tắt soi chi tiết cấp câu cho đoạn nghi AI |
| `--sensitivity` | `balanced` | Preset độ nhạy: `strict` / `balanced` / `screening` |
| `--ai-high` / `--ai-medium` | theo preset | Ghi đè ngưỡng đỏ / vàng (xác suất AI % của mô hình tổng hợp) |
| `--drilldown-min-prob` | theo preset (balanced `55`) | Ngưỡng nghi AI (%) để bật soi chi tiết cấp câu |
| `--bino-observer` / `--bino-performer` | Qwen2.5-1.5B (+Instruct) | Đổi cặp model chấm (kèm `--auto-calibrate`, tốt nhất là khớp lại hệ số) |
| `--fd-model` | SeaLLMs-v3-1.5B | Model chấm phụ Fast-DetectGPT; `none` để tắt (tiết kiệm ~3GB VRAM) |
| `--auto-calibrate` / `--no-auto-calibrate` | tắt | Tự hiệu chuẩn thang điểm trên mẫu tin tức có nhãn lúc chạy |
| `--ocr` | `False` | Bật OCR (Tesseract `vie+eng`) cho trang PDF dạng ảnh scan |
| `--device` | `auto` | Thiết bị chạy mô hình (`auto`, `cuda`, `cpu`) |
| `--skip-ai` / `--skip-plagiarism` | `False` | Bỏ qua riêng nhánh AI hoặc nhánh Đạo văn |
| `--mock-ai` | `False` | Chạy chế độ giả lập nhẹ (không cần GPU/tải model) |

---

## Kiến trúc & Cấu trúc mã nguồn

Dự án được tổ chức theo cấu trúc gói Python chuẩn `src/` với các module tách biệt rõ trách nhiệm, giúp bạn dễ dàng thay thế mô hình, tinh chỉnh ngưỡng, hoặc mở rộng thêm tầng kiểm tra mới:

```text
pdf-ai-plagiarism-auditor/
├── notebooks/
│   └── PDF_AI_Plagiarism_Auditor_Colab.ipynb  # Notebook Colab gọn nhẹ (clone & chạy package)
├── src/pdf_auditor/
│   ├── __init__.py                            # API công khai
│   ├── _version.py                            # Nguồn phiên bản duy nhất (__version__)
│   ├── __main__.py                            # Hỗ trợ `python -m pdf_auditor`
│   ├── constants.py                           # ID mô hình, 5 màu PDF, regex & danh sách cụm AI
│   ├── models.py                              # Toàn bộ Dataclasses (AuditConfig, PageResult, ...)
│   ├── runtime.py                             # Quản lý GPU/VRAM & bảo vệ HF cache cục bộ
│   ├── text_utils.py                          # Chuẩn hóa văn bản, che trích dẫn, lọc nhiễu
│   ├── extractor.py                           # Module 1: Trích xuất PDF thông minh (PyMuPDF, OCR tùy chọn)
│   ├── ai_detectors/                          # Module 2: Phát hiện AI
│   │   ├── neural.py                          # Một lượt forward cho Binoculars + Fast-DetectGPT + soi cấp câu
│   │   ├── binoculars_layer.py                # Nạp model ngôn ngữ fp16 và công thức Binoculars
│   │   ├── fastdetect_layer.py                # Fast-DetectGPT chuẩn hóa cửa sổ 128 token
│   │   ├── stylometry_layer.py                # Stylometry tiếng Việt (pyvi) + gợi ý sửa
│   │   ├── scorer.py                          # Mô hình chấm tổng hợp (6 bộ theo phạm vi tín hiệu)
│   │   ├── coefficients.py                    # Hệ số đã khớp (TỰ SINH bởi benchmarks/fit_ai_model.py)
│   │   ├── ensemble.py                        # Dựng đoạn/khối ngữ cảnh, điều phối, tổng hợp cấp trang
│   │   ├── calibration.py                     # Quy đổi điểm thô từng tín hiệu sang xác suất hiển thị
│   │   ├── autocalibrate.py                   # Tự hiệu chuẩn thang điểm lúc chạy
│   │   └── metrics.py                         # AUROC / TPR / FPR dùng chung cho benchmark
│   ├── plagiarism/                            # Module 3: Đạo văn 3 tầng
│   │   ├── verbatim.py                        # Tầng 4A: CopyDetect & Winnowing dự phòng
│   │   ├── semantic.py                        # Tầng 4B: sàng lọc bge-m3 rồi xác minh
│   │   ├── verification.py                    # Quy tắc quyết định sao chép / viết lại (dùng chung 4B, 4C)
│   │   ├── evidence.py                        # Bằng chứng bề mặt: bigram nội dung, chuỗi trùng
│   │   ├── embedder.py                        # Bộ nhúng dùng chung (bge-m3, dự phòng TF-IDF)
│   │   ├── web.py                             # Tầng 4C: DuckDuckGo (ddgs) + Wikipedia VN
│   │   └── __init__.py                        # Điều phối 3 tầng đạo văn
│   ├── annotator.py                           # Module 4: Tô sáng 5 màu trực tiếp lên PDF
│   ├── reporting/                             # Module 5: Xuất báo cáo
│   │   ├── summary.py                         # Tính chỉ số KPI tổng quan + đánh giá toàn tài liệu
│   │   ├── csv_report.py                      # Xuất bảng điểm CSV (UTF-8 BOM)
│   │   ├── json_report.py                     # Xuất dữ liệu có cấu trúc JSON
│   │   ├── assets.py                          # CSS & JavaScript tách riêng của Dashboard
│   │   └── html_report.py                     # Kết xuất Dashboard HTML tương tác
│   ├── pipeline.py                            # Điều phối trọn gói 5 module (hỗ trợ progress callback)
│   └── cli.py                                 # Phân tích tham số & điểm khởi chạy CLI
├── tests/                                     # Bộ kiểm thử tự động (pytest)
├── benchmarks/                                # Đo độ chính xác & khớp hệ số
├── pyproject.toml                             # Cấu hình đóng gói PEP 621 & entry point
├── requirements.txt                           # Danh sách thư viện đầy đủ
├── CONTRIBUTING.md                            # Hướng dẫn đóng góp & phát triển mở rộng
├── CHANGELOG.md                               # Lịch sử phiên bản
└── LICENSE                                    # Giấy phép mã nguồn mở MIT
```

---

## Kiểm thử (Testing)

```bash
pip install -e ".[dev]"
pytest -v
```

Bộ test (97 bài) chạy CPU ở chế độ mock, không tải model: dựng khối ngữ cảnh, mô hình chấm và hệ số giao kèm, quy tắc xác minh đạo văn (kể cả bản dịch), Fast-DetectGPT từ thống kê token, trích đoạn trang nguồn web, loại trừ trích dẫn, stylometry, đạo văn dự phòng (Winnowing/TF-IDF), báo cáo và pipeline. Các đường chạy model thật (Binoculars, Fast-DetectGPT, BGE-M3, copydetect) và quét web **không** được CI bao phủ — cần kiểm chứng trên GPU/Colab trước khi dựa vào kết quả (kết quả lần kiểm chứng gần nhất: [benchmarks/README.md](benchmarks/README.md)).

---

## Đóng góp & Giấy phép

- Mọi đóng góp (PR, báo lỗi, đề xuất cải tiến) đều được hoan nghênh — xem chi tiết tại [CONTRIBUTING.md](CONTRIBUTING.md).
- Dự án được phát hành theo giấy phép **MIT License** — xem chi tiết tại [LICENSE](LICENSE).

## Độ chính xác & benchmark

Mọi con số dưới đây là **kiểm chứng chéo 5-fold theo tài liệu nguồn** (mọi biến thể của cùng một đoạn gốc nằm cùng một fold), ngưỡng mặc định `balanced` (đỏ ≥ 85%, vàng ≥ 60%). Chi tiết cách đo và cách tái lập: [benchmarks/README.md](benchmarks/README.md).

**Phát hiện AI — 2.890 đoạn** (1.315 đoạn tin tức ICCIES-2025; 1.575 đoạn luận văn: 345 đoạn người viết thu thập trên GitHub + bản AI viết mới và bản AI viết lại đúng đoạn đó bởi Qwen2.5-3B-Instruct, Qwen2.5-1.5B-Instruct, Phi-4-mini-instruct):

| Lớp văn bản | AUROC | Đỏ | Bị gắn cờ (đỏ + vàng) |
| --- | --- | --- | --- |
| AI viết mới — Qwen-3B / Qwen-1.5B / Phi-4-mini | 0,994 / 0,999 / 0,990 | 94% / 98% / 92% | 99% / 100% / 98% |
| Tin tức AI (ICCIES: GPT-4o mini, Gemini Flash, Llama 3.3, DeepSeek) | 0,965 | 74% | 87% |
| **AI viết lại đoạn người** — Qwen-1.5B / Phi-4-mini / Qwen-3B | 0,928 / 0,853 / 0,852 | 45% / 33% / 22% | **69% / 56% / 53%** |
| Người viết — tin tức | — | 0,0% | 1,3% |
| Người viết — luận văn | — | 1,2% | 7,5% |

- Trên cùng tập tin tức, pipeline trước đó (ensemble 3 lớp, trọng số cố định) chỉ bắt đỏ 25% văn AI với 9,5% văn người bị gắn cờ.
- Chỉ riêng đoạn (không có khối ngữ cảnh) AUROC toàn tập là 0,86; chỉ riêng khối ngữ cảnh là 0,92; gộp cả hai là 0,93 — trong đó lớp "viết lại" kéo xuống chủ yếu vì nội dung là của người (số liệu, thuật ngữ).
- **Cấp tài liệu** (tài liệu có ≥ 3 đoạn được chấm): tài liệu do AI viết → 100% lên cảnh báo (93–100% đỏ); tài liệu bị AI viết lại toàn bộ → 71–86% lên cảnh báo; tài liệu người viết → 2–3% lên cảnh báo, 0% đỏ.
- Văn người bị gắn cờ nhiều nhất là lời cảm ơn văn mẫu, văn dịch máy móc và danh sách số — pipeline đã loại trang lời cảm ơn/cam đoan ở đầu tài liệu.

**Đạo văn ngữ nghĩa — 7.888 cặp (đoạn kiểm tra, nguồn)** cùng miền luận văn:

- Bắt bản AI viết lại nguồn: **97–99%** (Qwen-3B 99,1%, Qwen-1.5B 97,2%, Phi-4-mini 99,1%); chỉ dùng `cosine ≥ 0,85` như trước là 86–97%.
- Bắt được cả bản dịch sang tiếng Anh (gần như không trùng từ, cosine chỉ 0,78–0,84) nhờ bằng chứng khớp cấp câu.
- Quét web miễn phí chỉ tìm được một phần (trên mẫu thử: 1/3 đoạn chép từ Wikipedia VN bị bắt, kèm URL nguồn): DuckDuckGo hay chặn IP datacenter, nên có API key Serper/Brave sẽ đầy đủ hơn.
- Văn người so với tài liệu khác: 3,8% bị gắn cờ; kiểm tay 13 trường hợp thì 11 là **trùng lặp thật** (cùng một bài viết xuất hiện trong 2 repo), 2 còn lại là lời cảm ơn văn mẫu.
- So sánh cặp model chấm: Qwen2.5-3B không tốt hơn Qwen2.5-1.5B trên tập này nên giữ model nhỏ (nhanh và tốn ít VRAM hơn).

**Giới hạn cần biết:** văn người được AI viết lại nhẹ hoặc AI viết xong người chỉnh kỹ vẫn có thể lọt; văn dịch, văn kỹ thuật nhiều thuật ngữ có thể bị gắn cờ nhầm; mọi số đo mới chỉ trên 3 họ model sinh (Qwen, Phi, và các model của ICCIES) — chưa đo với các model kín mới nhất (GPT-5, Claude, Gemini).

Chạy lại benchmark hoặc đo trên dữ liệu của bạn:

```bash
# Chấm tín hiệu neural trên Colab GPU và xuất điểm thô từng đoạn/khối
python benchmarks/benchmark.py --source iccsies --scorer ensemble --dump-scores signals_iccsies.jsonl

# Khớp lại hệ số từ đúng file tín hiệu đã đo (2.890 đoạn; chỉ chứa số, không có văn bản gốc; không cần GPU)
# -> sinh lại y hệt coefficients.py hiện tại
python benchmarks/fit_ai_model.py --data benchmarks/data/signals_ai_vietnamese.jsonl \
    --out benchmarks/data/fit_report_ai_model.json --write-coefficients src/pdf_auditor/ai_detectors/coefficients.py

# Baseline stylometry trên ICCIES (không cần GPU)
python benchmarks/benchmark.py --source iccsies --scorer stylometry \
    --bootstrap 300 --out benchmarks/results_iccsies_stylometry.json

# Benchmark tầng đạo văn trên cặp câu/đoạn có nhãn
python benchmarks/benchmark_plagiarism.py --data benchmarks/plagiarism_seed_pairs.jsonl --engine tfidf
```
