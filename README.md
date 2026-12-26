# PDF AI & Plagiarism Auditor (v3.2.0)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ngoctienz/pdf-ai-plagiarism-auditor/blob/main/notebooks/PDF_AI_Plagiarism_Auditor_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/ngoctienz/pdf-ai-plagiarism-auditor/actions/workflows/ci.yml/badge.svg)](https://github.com/ngoctienz/pdf-ai-plagiarism-auditor/actions/workflows/ci.yml)

Công cụ mã nguồn mở **hỗ trợ sàng lọc văn bản AI 3 lớp & đạo văn 3 tầng chuyên biệt tiếng Việt** cho tài liệu PDF — tối ưu chạy trên **Google Colab GPU T4 15GB** (mục tiêu đỉnh VRAM `< 7GB`) cũng như máy cục bộ qua CLI hoặc Python API.

> ⚠️ **Lưu ý quan trọng:** Kết quả chỉ để sàng lọc và ưu tiên rà soát thủ công, **không phải bằng chứng** gian lận học thuật. Lớp văn phong đã được hiệu chuẩn/đo trên dữ liệu tin tức tiếng Việt có nhãn (xem mục Độ chính xác), nhưng toàn hệ thống chưa có benchmark trên luận văn; văn người viết trang trọng/văn dịch/văn kỹ thuật vẫn có thể bị gắn cờ nhầm, và văn AI đã chỉnh sửa có thể lọt lưới.

---

## Tính năng nổi bật

1. **Phát hiện AI 3 lớp độc lập (Ensemble 45% + 40% + 15%)**
   - **Lớp 1 — Binoculars (`Qwen/Qwen2.5-1.5B` & `Qwen2.5-1.5B-Instruct`, fp16):** So sánh tỷ lệ Perplexity / Cross-Perplexity tiếng Việt.
   - **Lớp 2 — Fast-DetectGPT chuẩn hóa cửa sổ 128 token (`SeaLLMs/SeaLLMs-v3-1.5B`, fallback `Qwen/Qwen2.5-3B`):** Loại bỏ lệch điểm theo độ dài $\sqrt{L}$ + **Soi chi tiết cấp câu** cho các đoạn nghi AI.
   - **Lớp 3 — Stylometry tiếng Việt (13 đặc trưng, 0 GB VRAM):** Burstiness, MATTR/TTR, mật độ từ nối sáo rỗng, từ chức năng, đa dạng từ mở đầu câu, tỷ lệ câu mở đầu bằng từ nối, câu dài/ngắn, độ dài từ trung bình… (logistic hiệu chuẩn + heuristic) và sinh **gợi ý chỉnh sửa cụ thể**.
2. **Kiểm tra Đạo văn 3 tầng toàn diện**
   - **Tầng 4A — Copy nguyên văn:** `copydetect` (`filter=False` giữ nguyên dấu tiếng Việt, tự dự phòng thuật toán Winnowing).
   - **Tầng 4B — Paraphrase / Ngữ nghĩa:** `BAAI/bge-m3` (Cosine similarity $\ge 0.85$, tự dự phòng TF-IDF).
   - **Tầng 4C — Quét nguồn Internet miễn phí:** `ddgs` (DuckDuckGo) + API Wikipedia tiếng Việt, gắn thẳng URL nguồn trùng.
   - **Chế độ nội bộ (self, khi không có `--ref-dir`) chống báo giả:** chỉ coi là đạo văn khi copy một khối văn xuôi thực chất đủ dài (`self_plagiarism_min_span_chars=120`, `self_plagiarism_para_pct_threshold=30`); tự bỏ qua boilerplate thể chế (tên trường/khoa/bộ môn, tên học phần/đề tài), tiêu đề bảng Use Case, danh sách chức năng BFD/DFD, bảng đặc tả CSDL và định nghĩa chuẩn lặp lại. Tầng 4B self chỉ hiển thị độ tương đồng khi có cặp thực sự vượt ngưỡng. Chế độ external (có tài liệu tham khảo) giữ nguyên ngưỡng gốc.
3. **Loại trừ trích dẫn & phần phụ trợ** (áp dụng nhất quán cho cả lớp AI, ngữ nghĩa, nguyên văn và web)
   - Tự động che trích dẫn hợp lệ trong ngoặc kép (`“...”`, `"..."`, `«...»`) mà không lệch offset ký tự.
   - Tự động bỏ qua trang bìa, trang front-matter (lời cảm ơn, cam đoan, nhận xét của GVHD, mục lục, danh mục), chú thích hình/bảng, bảng số liệu và mục Tài liệu tham khảo / Phụ lục.
   - **OCR tùy chọn (`--ocr`)** cho PDF dạng ảnh scan qua Tesseract (`vie+eng`); nếu chưa cài Tesseract sẽ cảnh báo và bỏ qua trang như bình thường.
4. **Đầu ra trực quan 4 định dạng**
   - `*_annotated.pdf`: File PDF gốc được tô sáng trực tiếp theo **5 mã màu** (không tô chồng kép) kèm chú thích chi tiết.
   - `*_report.html`: Dashboard tương tác tự chứa (biểu đồ rủi ro theo trang, bảng ưu tiên biên tập, bộ lọc đa tầng, gạch chân câu nghi AI, tô đậm từ nối sáo rỗng và gợi ý sửa).
   - `*_report.csv`: Bảng điểm chi tiết từng trang và từng đoạn (UTF-8 BOM mở trực tiếp trên Excel).
   - `*_report.json`: Dữ liệu kết quả có cấu trúc đầy đủ để tích hợp API/Web/LMS.

### Bảng mã màu trực quan

| Màu | Ý nghĩa | Tiêu chí |
| --- | --- | --- |
| 🔴 Đỏ nhạt | AI Mức cao | Điểm tổng hợp $\ge 75\%$ **VÀ** $\ge 2/3$ lớp AI cảnh báo |
| 🟡 Vàng nhạt | AI Trung bình | Điểm tổng hợp $50\text{–}74.9\%$ **HOẶC** 1 lớp AI báo động mạnh |
| 🟣 Tím nhạt | Copy nguyên văn | Khớp chuỗi trực tiếp từ Tầng 4A (`copydetect`) |
| 🔵 Xanh dương nhạt | Paraphrase / Trùng ý | Độ tương đồng ngữ nghĩa `BAAI/bge-m3` $\ge 0.85$ |
| 🟠 Cam nhạt | Trùng nguồn Internet | Khớp câu với kết quả DuckDuckGo / Wikipedia VN (kèm URL) |

---

## Chạy nhanh trên Google Colab (chỉ cần 1 link)

1. Nhấn nút **Open in Colab** ở đầu trang (hoặc mở trực tiếp liên kết):
   ```text
   https://colab.research.google.com/github/ngoctienz/pdf-ai-plagiarism-auditor/blob/main/notebooks/PDF_AI_Plagiarism_Auditor_Colab.ipynb
   ```
2. Chọn `Runtime -> Change runtime type -> T4 GPU`.
3. Chạy **Bước 1** (tự động `git clone` repo này, cài đặt gói `pdf-ai-plagiarism-auditor` + `Binoculars`).
4. Chạy **Bước 2** để tải PDF lên, chạy sàng lọc và tự động tải gói báo cáo `.zip`.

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

# Cài thêm Binoculars (Lớp 1) không xung đột phiên bản phụ thuộc
git clone https://github.com/ahans30/Binoculars.git
pip install -e ./Binoculars --no-deps
```

### 2. Chạy qua dòng lệnh (CLI)

```bash
# Kiểm tra AI 3 lớp + đạo văn đối chiếu tài liệu tham khảo (web check mặc định TẮT)
pdf-auditor --pdf path/to/report.pdf --out-dir ./ket_qua_kiem_tra

# Bật quét nguồn Internet (lưu ý: câu trích từ tài liệu sẽ được gửi tới DuckDuckGo/Wikipedia)
pdf-auditor --pdf path/to/report.pdf --out-dir ./ket_qua_kiem_tra --web-check

# Hoặc gọi qua module Python
python -m pdf_auditor --pdf path/to/report.pdf --ref-dir ./tai_lieu_mau --out-dir ./ket_qua_kiem_tra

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

| Preset | Mục tiêu | Thay đổi so với `balanced` |
| --- | --- | --- |
| `strict` | Giảm dương tính giả | `ai_high_threshold=80`, `ai_medium_threshold=62`, `shrinkage_k=60` |
| `balanced` | Mặc định hiện hành | `ai_high_threshold=75`, `ai_medium_threshold=50`, `shrinkage_k=25`, soi câu từ 45%, đoạn tin cậy thấp chỉ lên **vàng** |
| `screening` | Tăng độ nhạy sàng lọc | `ai_medium_threshold=45`, `shrinkage_k=15`, soi câu từ 40%, đoạn tin cậy thấp (<40 từ/bullet) chỉ được lên **vàng**, không bao giờ lên đỏ |

```bash
# Chế độ ưu tiên độ nhạy khi rà soát thủ công toàn bộ tài liệu
pdf-auditor --pdf report.pdf --out-dir ./ket_qua --sensitivity screening

# Chế độ thận trọng khi chỉ muốn cảnh báo chắc chắn
pdf-auditor --pdf report.pdf --out-dir ./ket_qua --sensitivity strict
```

Muốn cập nhật `midpoint/slope`, `shrinkage_k`, trọng số Ensemble bằng số đo thật (không đoán tay):

```bash
# 1) Chạy trên Colab GPU để xuất điểm thô từng lớp
python benchmarks/benchmark.py --source iccsies --scorer ensemble \
  --dump-scores benchmarks/scores_iccsies_neural.jsonl --out benchmarks/results_iccsies_ensemble.json
# 2) Fit hiệu chuẩn + trọng số ngoại tuyến (không cần GPU)
python benchmarks/fit_calibration.py --scores benchmarks/scores_iccsies_neural.jsonl \
  --out benchmarks/calibration_fit.json
```

> Script in ra `drop_in_snippet` gồm `midpoint/slope/shrinkage_k` và trọng số Ensemble gợi ý để cập nhật `models.py`, kèm so sánh AUROC/PR-AUC/log-loss trên tập holdout giữa pipeline mặc định và pipeline đã fit.

### Tham số CLI chính

| Tham số | Mặc định | Mô tả |
| --- | --- | --- |
| `--pdf` | *(bắt buộc)* | Đường dẫn file PDF đầu vào |
| `--ref-dir` | `None` | Thư mục chứa file `.pdf`/`.docx`/`.txt` tham khảo (để trống = đối chiếu nội bộ) |
| `--out-dir` | *(cùng file PDF)* | Thư mục lưu PDF tô màu, HTML Dashboard, CSV và JSON |
| `--min-words` | `40` | Số từ tối thiểu của mỗi đoạn văn hợp lệ |
| `--semantic-threshold` | `0.85` | Ngưỡng Cosine BGE-M3 để gắn cờ Paraphrase |
| `--web-max-queries` | `25` | Số câu đại diện tối đa quét nguồn Internet (Tầng 4C) |
| `--web-check` / `--no-web-check` | `False` (tắt) | Bật/tắt quét nguồn Internet — mặc định tắt vì lý do riêng tư |
| `--no-exclude-quotes` | `False` | Không loại trừ trích dẫn trong ngoặc kép |
| `--no-exclude-references` | `False` | Không loại trừ mục Tài liệu tham khảo / Phụ lục |
| `--no-sentence-drilldown` | `False` | Tắt soi chi tiết cấp câu cho đoạn nghi AI |
| `--sensitivity` | `balanced` | Preset độ nhạy: `strict` (giảm dương tính giả) / `balanced` / `screening` (ưu tiên độ nhạy sàng lọc) |
| `--window-agg` | `mean` | Gộp điểm Fast-DetectGPT qua các cửa sổ 128 token (`mean` / `p75` / `max`) |
| `--drilldown-min-prob` | theo preset (balanced `45`, screening `40`, strict `55`) | Ngưỡng nghi AI (%) để bật soi chi tiết cấp câu |
| `--sentence-signal` / `--no-sentence-signal` | `False` | Tín hiệu cấp câu thử nghiệm: nâng đoạn trộn người+AI lên mức vàng (không bao giờ lên đỏ) |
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
│   ├── ai_detectors/                          # Module 2: Phát hiện AI 3 lớp
│   │   ├── calibration.py                     # Hiệu chuẩn xác suất & biểu quyết Ensemble
│   │   ├── binoculars_layer.py                # Lớp 1: Binoculars (Qwen2.5-1.5B fp16)
│   │   ├── fastdetect_layer.py                # Lớp 2: Fast-DetectGPT 128-token + soi cấp câu
│   │   ├── stylometry_layer.py                # Lớp 3: Stylometry tiếng Việt (pyvi) + gợi ý sửa
│   │   └── ensemble.py                        # Điều phối 3 lớp AI & tổng hợp cấp trang
│   ├── plagiarism/                            # Module 3: Đạo văn 3 tầng
│   │   ├── verbatim.py                        # Tầng 4A: CopyDetect & Winnowing dự phòng
│   │   ├── semantic.py                        # Tầng 4B: BGE-M3 ngữ nghĩa & TF-IDF dự phòng
│   │   ├── web.py                             # Tầng 4C: DuckDuckGo (ddgs) + Wikipedia VN
│   │   └── __init__.py                        # Điều phối 3 tầng đạo văn
│   ├── annotator.py                           # Module 4: Tô sáng 5 màu trực tiếp lên PDF
│   ├── reporting/                             # Module 5: Xuất báo cáo
│   │   ├── summary.py                         # Tính chỉ số KPI tổng quan (`AuditSummary`)
│   │   ├── csv_report.py                      # Xuất bảng điểm CSV (UTF-8 BOM)
│   │   ├── json_report.py                     # Xuất dữ liệu có cấu trúc JSON
│   │   ├── assets.py                          # CSS & JavaScript tách riêng của Dashboard
│   │   └── html_report.py                     # Kết xuất Dashboard HTML tương tác
│   ├── pipeline.py                            # Điều phối trọn gói 5 module (hỗ trợ progress callback)
│   └── cli.py                                 # Phân tích tham số & điểm khởi chạy CLI
├── tests/                                     # Bộ kiểm thử tự động (pytest)
├── benchmarks/                                # Đo độ chính xác & dữ liệu hiệu chuẩn ngưỡng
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

Bộ test hiện tại kiểm chứng logic loại trừ trích dẫn, ensemble, stylometry, đạo văn dự phòng (Winnowing/TF-IDF), báo cáo và pipeline ở chế độ mock. Các đường chạy model thật (Binoculars, Fast-DetectGPT, BGE-M3, copydetect) và quét web **chưa** được bao phủ bởi CI — cần kiểm chứng thủ công trên GPU/Colab trước khi dựa vào kết quả.

---

## Đóng góp & Giấy phép

- Mọi đóng góp (PR, báo lỗi, đề xuất cải tiến) đều được hoan nghênh — xem chi tiết tại [CONTRIBUTING.md](CONTRIBUTING.md).
- Dự án được phát hành theo giấy phép **MIT License** — xem chi tiết tại [LICENSE](LICENSE).

## Độ chính xác & benchmark

Các cơ chế giảm sai số hiện có:

- **Chuẩn hóa Unicode NFC** (dấu tiếng Việt dạng tổ hợp trong PDF), ligature và ký tự zero-width trước mọi lớp chấm; che trích dẫn, tham chiếu `[1]`, URL/DOI.
- **Cửa sổ ngữ cảnh ~170 từ** cho lớp neural: đoạn ngắn được ghép đoạn kề cùng trang thay vì chấm riêng lẻ đầy nhiễu; xác suất neural được kéo về trung tính khi văn ngắn (hiệu chuẩn theo độ dài).
- **Độ tin cậy/abstain:** đoạn quá ngắn hoặc nhiều số liệu/công thức bị đánh dấu độ tin cậy thấp và không gắn cờ đỏ.
- **Stylometry hiệu chuẩn lại trên dữ liệu thật (13 đặc trưng):** mô hình logistic (không dùng độ dài văn bản làm đặc trưng) huấn luyện trên ~3.000 bài/lớp của ICCIES-2025, trộn theo độ dài với heuristic cũ (từ ~220 từ dùng hoàn toàn logistic); ngưỡng vote lớp nâng từ 65 lên **70** để giữ FPR thấp.
- **Đạo văn:** chunk tham chiếu/đích dạng cửa sổ chồng lấp ~100 từ, ngưỡng riêng cho TF-IDF dự phòng, đối chiếu nguyên văn bỏ qua khác biệt dấu câu, độ khớp web tính theo chuỗi từ liên tiếp.
- **Preset độ nhạy** (`--sensitivity strict|balanced|screening`), cờ `--window-agg mean|p75|max` cho Fast-DetectGPT và thống kê cấp câu (xem mục Chế độ độ nhạy).

Số đo hiện có (riêng lớp stylometry, miền tin tức, mẫu ICCIES-2025 500 bài 200–400 từ **khác** mẫu huấn luyện; `benchmarks/results_iccsies_stylometry.json`):

- **AUROC test 0,9486** (CI 95% bootstrap: 0,9163–0,9750); **PR-AUC test 0,9472**; **ECE 0,0297** / Brier 0,0867.
- Tại ngưỡng 75: bắt được **78,4%** bài AI với **5,6%** bài người bị gắn cờ nhầm; ngưỡng chọn theo FPR mục tiêu 1% (82,1) đạt TPR 72,8% / FPR 3,2% trên test (FPR mục tiêu tính trên tập hiệu chuẩn).
- Bản trước khi huấn luyện lại (6 đặc trưng, ngưỡng 65): AUROC test 0,9106, TPR 61,6% / FPR 2,4%, ECE 0,0903.
- Trên mẫu kiểm tra lớn hơn 2.000 bài (1.000/lớp, lấy từ các đoạn khác của ICCIES): AUROC 0,9393, ECE 0,031 → kết luận tương đương.
- Lưu ý lát cắt độ dài: bucket `120-250 từ` chỉ có 1 bài AI (bài AI của ICCIES dài hơn một cách hệ thống) nên bị đánh dấu `reliable=false`; không đọc AUROC của lát cắt này.

Đây **không phải** độ chính xác toàn hệ thống và không suy ra cho luận văn. Chạy lại benchmark hoặc đo trên dữ liệu miền đích:

```bash
# Baseline stylometry trên ICCIES (tự tải mẫu, có retry/backoff)
python benchmarks/benchmark.py --source iccsies --scorer stylometry \
    --bootstrap 300 --out benchmarks/results_iccsies_stylometry.json

# Chấm điểm thô 2 lớp neural trên Colab GPU rồi fit hiệu chuẩn/trọng số ngoại tuyến
python benchmarks/benchmark.py --source iccsies --scorer ensemble \
    --dump-scores benchmarks/scores_iccsies_neural.jsonl --out benchmarks/results_iccsies_ensemble.json
python benchmarks/fit_calibration.py --scores benchmarks/scores_iccsies_neural.jsonl

# Huấn luyện lại hệ số stylometry (dùng tập nhãn miền đích)
python benchmarks/train_stylometry.py --data benchmarks/domain_thesis.jsonl

# Benchmark tầng đạo văn trên cặp câu/đoạn có nhãn
python benchmarks/benchmark_plagiarism.py --data benchmarks/plagiarism_seed_pairs.jsonl --engine tfidf
```

Mẫu thu thập tập nhãn miền đích: `benchmarks/domain_dataset_template.jsonl`. Chi tiết nguồn dữ liệu, ý nghĩa từng chỉ số và quy tắc đổi ngưỡng: [benchmarks/README.md](benchmarks/README.md).
