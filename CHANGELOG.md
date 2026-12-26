# Changelog

Mọi thay đổi đáng chú ý của dự án được ghi nhận tại đây theo chuẩn [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Changed
- **Tăng độ nhạy check AI ở mặc định `balanced`** (phản hồi thực tế: check AI bỏ sót nhiều, phạm vi kết luận quá hẹp): ngưỡng vàng 55 → 50, `shrinkage_k` 40 → 25, soi cấp câu từ 45%, đoạn tin cậy thấp được lên tối đa vàng (không bao giờ đỏ) ngay ở `balanced`; cổng độ tin cậy thấp hạ 60 → 40 từ hiệu dụng; tín hiệu cấp câu và gộp cửa sổ Fast-DetectGPT `p75` (chống pha loãng đoạn trộn) bật mặc định. Preset `screening` nhạy hơn nữa (vàng từ 45, `shrinkage_k=15`, soi câu từ 40%); `strict` giữ nguyên thận trọng. Ngưỡng đỏ 75 và yêu cầu 2/3 lớp đồng thuận không đổi để bảo vệ precision. Notebook Colab thêm tham số chọn độ nhạy.

### Added
- OCR tùy chọn (`--ocr`, `AuditConfig.enable_ocr`, `extractor.py`, notebook Colab): dùng Tesseract `vie+eng` qua PyMuPDF cho trang PDF dạng ảnh scan không có lớp văn bản; thiếu Tesseract sẽ cảnh báo một lần và bỏ qua trang thay vì lỗi.
- Preset độ nhạy `AuditConfig.sensitivity` (`strict` | `balanced` | `screening`) và cờ CLI `--sensitivity`: `screening` hạ ngưỡng cảnh báo vàng (`ai_medium_threshold=50`), giảm shrinkage văn ngắn (`shrinkage_k=25`), soi cấp câu từ 45% và cho phép đoạn tin cậy thấp chỉ lên mức vàng (không bao giờ lên đỏ); `strict` nâng ngưỡng đỏ/vàng để giảm dương tính giả. Giá trị tùy chỉnh tường minh luôn được ưu tiên.
- Hiệu chuẩn bổ sung trong `AuditConfig`: `shrinkage_k` (fit bằng script), `fastdetect_window_agg` (`mean` | `p75` | `max`, hàm thuần Python `aggregate_window_scores`) và cờ CLI `--window-agg`.
- Thống kê cấp câu (`sentence_ai_mean`, `sentence_ai_max`, `sentence_ai_ratio_high`) được ghi vào JSON report; ngưỡng soi câu cấu hình `sentence_drilldown_min_prob` (`--drilldown-min-prob`); tín hiệu cấp câu thử nghiệm `use_sentence_signal` (`--sentence-signal`, mặc định tắt) chỉ nâng đoạn trộn người+AI lên mức vàng.
- `benchmarks/benchmark.py`: thêm PR-AUC (`average_precision`), khoảng tin cậy 95% bootstrap (`--bootstrap`, `--seed`), AUROC O(n log n) xử lý ties, lát cắt độ dài 3 bucket (`<120`, `120-250`, `>250` từ) và lát cắt theo miền, cờ `reliable` cho lát cắt quá ít mẫu một lớp, TPR/FPR theo lát cắt tại ngưỡng vận hành toàn cục, và retry/backoff khi datasets-server trả 429.
- `benchmarks/fit_calibration.py`: fit midpoint/slope từng lớp neural (Platt scaling), lưới `shrinkage_k`, trọng số Ensemble trên simplex (logistic loss trong không gian xác suất) trên tập phát triển, đánh giá một lần trên holdout so với pipeline mặc định, in `drop_in_snippet`.
- `benchmarks/benchmark_plagiarism.py` + `benchmarks/plagiarism_seed_pairs.jsonl`: đo riêng từng tín hiệu đạo văn (Winnowing 4A, TF-IDF, BGE-M3 nếu có, hybrid, snippet web), AUROC/PR-AUC/operating point, tách verbatim vs paraphrase, gợi ý ngưỡng theo FPR.
- `benchmarks/domain_dataset_template.jsonl`: mẫu thu thập tập nhãn miền luận văn/báo cáo (gồm loại AI đã được người chỉnh sửa, `split_group` chống rò rỉ, `ai_model`).

### Changed
- **Stylometry huấn luyện lại với 13 đặc trưng** (thêm từ chức năng, đa dạng từ mở đầu câu, tỷ lệ câu mở đầu bằng từ nối, câu dài/ngắn, dấu phẩy/câu, độ dài từ trung bình) trên ~3.000 bài/lớp ICCIES-2025; từ ~220 từ trở lên dùng hoàn toàn logistic (bỏ trộn heuristic). Trên mẫu 500 bài tách riêng: AUROC test 0,9106 → **0,9486**, PR-AUC 0,9472, ECE 0,0903 → **0,0297**, TPR tại ngưỡng 75: 43,2% → 78,4% (FPR 5,6%); trên mẫu kiểm chứng 2.000 bài: AUROC 0,9393, ECE 0,031. Ngưỡng vote mặc định của lớp nâng 65 → **70**.
- `run_ai_detectors`: hạ mức cảnh báo theo độ tin cậy đi qua helper `_finalize_level`; đoạn tin cậy thấp mặc định vẫn `insufficient`, ở `screening` được lên tối đa mức vàng. Thêm `--use-sentence-signal` qua `--sentence-signal` (mặc định tắt).
- `benchmarks/train_stylometry.py`: script huấn luyện lại hệ số logistic từ JSONL/CSV hoặc mẫu ICCIES, in `_LOGI_MU/_LOGI_SD/_LOGI_W/_LOGI_B`, báo AUROC/PR-AUC/ECE và operating point.
- Tài liệu: README, `benchmarks/README.md`, `CONTRIBUTING.md` cập nhật preset độ nhạy, quy trình fit hiệu chuẩn, benchmark đạo văn và mẫu dữ liệu miền đích.
- `benchmarks/results_iccsies_stylometry.json` được sinh lại với PR-AUC, bootstrap CI, lát cắt mới (số liệu AUROC không đổi).
- Đồng bộ thuật ngữ toàn dự án: **Lớp 1–3** cho phát hiện AI, **Tầng 4A–4C** cho đạo văn; thống nhất mô tả CLI (`--ref-dir` hỗ trợ `.pdf`/`.docx`/`.txt`), `requirements.txt` khớp extras `[full]`, notebook Colab còn 3 ô và tài liệu README/CONTRIBUTING không còn tham chiếu giao diện Web.
- Tầng 4C (web) chọn tối đa 3 câu đặc trưng/trang và xoay vòng giữa các trang (thay vì 1 câu/trang) trong giới hạn `--web-max-queries`, tăng recall mà không tăng số truy vấn.
- Tầng 4B vẫn ghi nhận tín hiệu Paraphrase trên đoạn đã bị gắn cờ nguyên văn (4A) thay vì bỏ qua toàn bộ đoạn.

### Removed
- Gỡ bỏ giao diện Web kéo-thả Gradio (`src/pdf_auditor/web_ui.py`, lệnh `pdf-auditor-ui`, extras `[ui]` và phụ thuộc `gradio` trong `[colab]`/`requirements.txt`, ô Bước 2A trong notebook Colab) — dự án chỉ còn CLI (`pdf-auditor`) và Python API (`run_pipeline`).

### Fixed
- Sửa hiệu chuẩn cấp trang: điểm Ensemble/neural cấp trang nay là trung bình có trọng số **xác suất đã hiệu chuẩn** của từng đoạn (đoạn tin cậy thấp giảm nửa trọng số), không hiệu chuẩn lại điểm thô trung bình theo tổng số từ trang — tránh khử mất shrinkage của đoạn ngắn và thổi phồng điểm AI cấp trang.
- Đoạn có 0 từ hiệu dụng (toàn bộ nội dung bị che trích dẫn) được kéo về trung tính 50% thay vì giữ nguyên xác suất neural.
- Stylometry không còn tự đẩy mức "trung bình" khi cả hai lớp neural đều thấp; chỉ lớp neural báo động mạnh mới kích hoạt mức trung bình ngoài ngưỡng Ensemble.
- Gắn trạng thái "chưa đủ bằng chứng" khi thiếu neural coverage hoặc văn bản có độ tin cậy thấp; loại đoạn không có từ hiệu dụng khỏi trọng số AI cấp trang/báo cáo.
- Không âm thầm chuyển đường dẫn tham khảo sai sang chế độ tự đối chiếu; thư mục có tồn tại nhưng trống được cảnh báo và chạy nội bộ. Không tô highlight lên dòng không khớp văn bản.
- Rút notebook Colab còn ba ô (hướng dẫn, Bước 1 và Bước 2), gỡ ô benchmark khỏi luồng người dùng.
- Benchmark giữ các mẫu cùng `split_group` ở cùng tập và gọi rõ FPR mục tiêu hiệu chuẩn, không nhầm với FPR đo trên test.
- **Sửa dương tính giả đạo văn ở chế độ NỘI BỘ (self)** — nguyên nhân khiến báo cáo BTL bị "chấm sai":
  - Loại trang front-matter đầu bài (lời cảm ơn, cam đoan, cảm tạ, nhận xét của GVHD, mục lục, danh mục) khỏi trích xuất (`is_front_matter_start`), nên lời cảm ơn không còn bị báo là đạo văn.
  - Tầng 4A self bỏ qua mảnh khớp ngắn (`self_plagiarism_min_span_chars=120`) và boilerplate/cấu trúc (`is_boilerplate_or_structural`): tên trường/khoa/bộ môn, tên học phần/đề tài, tiêu đề bảng Use Case, danh sách chức năng BFD/DFD đánh số, bảng đặc tả CSDL. Ngưỡng gắn cờ riêng cho self (`self_plagiarism_para_pct_threshold=30` AND span đủ dài); chế độ external giữ nguyên ngưỡng cũ.
  - Tầng 4B self không gắn cờ paraphrase cho đoạn cấu trúc bảng/danh sách/boilerplate (`is_structural_paragraph`) và chỉ hiển thị `semantic_max_pct` khi có cặp thực sự vượt ngưỡng — hết cảnh bày con số tương đồng 70–85% gây hiểu nhầm dù không có phát hiện.
  - Thêm `tests/test_self_mode_false_positives.py` (9 test) tái hiện các ca báo giả và bảo đảm copy văn xuôi thực chất đủ dài vẫn bị phát hiện ở cả self lẫn external.
- **Log gọn, hết dòng trông như lỗi khi chạy Colab:** thêm `configure_runtime_env()` (gọi khi import gói và đầu `run_pipeline`) đặt `USE_TF=0`, `TF_CPP_MIN_LOG_LEVEL=3`, `TRANSFORMERS_VERBOSITY=error`, `TOKENIZERS_PARALLELISM=false` để tắt log TensorFlow (`absl::InitializeLog`, `cpu_feature_guard`) và ẩn cảnh báo deprecation `` `torch_dtype` is deprecated `` do `binoculars`/`transformers` phát ra lúc nạp mô hình. Các cảnh báo này vốn vô hại (báo cáo vẫn chạy xong), chỉ gây hiểu nhầm là lỗi. Thêm `tests/test_runtime_env.py`.
- **Sửa lỗi bố cục Dashboard HTML bị chồng chữ:** `.main { margin-top:-22px }` từng kéo khối thẻ KPI đè lên banner cảnh báo (`disclaimer`) nằm ngay phía trên khi có thông báo "Có N đoạn chưa đủ bằng chứng neural". Đổi thành `margin-top:14px` để khối KPI nằm dưới banner, không đè chữ. Thêm `tests/test_html_layout.py`.

## [3.2.0] - 2026-12-14

### Added
- Giao diện Web kéo-thả Gradio (`src/pdf_auditor/web_ui.py`, lệnh `pdf-auditor-ui`, extras `[ui]` và `[colab]`): kéo-thả PDF & nhiều tài liệu tham khảo (`.pdf`, `.docx`, `.txt`), thanh tiến độ trực tiếp, xem trước Dashboard HTML trong trình duyệt và tải gói `.zip` 1-click.
- Bước 2A (Giao diện Web kéo-thả Gradio) và Bước 3 (Benchmark & hiệu chuẩn Neural 1-click trên GPU T4) trong notebook Colab.
- Hỗ trợ đọc tài liệu tham khảo định dạng Microsoft Word (`.docx`) đầy đủ: thân bài, bảng (`<w:tbl>`), textbox (`<w:txbxContent>`, bỏ `<mc:Fallback>` tránh lặp), header, footnote, endnote và tách đúng `<w:tab/>`/`<w:br/>` (chỉ dùng thư viện chuẩn Python).
- Xuất thêm báo cáo JSON có cấu trúc (`*_report.json`), hỗ trợ `progress_callback` trong `run_pipeline`, và theo dõi minh bạch số đoạn ngắn `< min_words` bị loại (`omitted_short_paragraphs` / `omitted_short_words`).
- Nâng cấp `benchmarks/benchmark.py`: hỗ trợ `--scorer binoculars|fastdetect|ensemble` có kiểm tra fail-fast (báo `RuntimeError` nếu thiếu PyTorch/Binoculars hoặc thiếu 1 trong 2 lớp neural khi chạy `ensemble`, có cờ `--allow-partial-ensemble`), thêm `--dump-scores` xuất điểm thô và tự gợi ý `midpoint`/`slope` trên tập hiệu chuẩn.

### Changed
- Ghim đầy đủ commit SHA thật của cả 5 model Hugging Face (`MODEL_REVISIONS` trong `constants.py`) cùng cảnh báo tường minh nếu môi trường fallback sang bản không ghim revision (Binoculars / BGE-M3).
- Hỗ trợ tự động nhận diện và sắp xếp đúng thứ tự đọc cho **PDF 2 cột kể cả có bảng/khối rộng nằm giữa trang** (Horizontal Band Segmentation); gộp câu dẫn ngắn trước danh sách bullet kèm giữ ngắt dòng `\n` và gắn `confidence="low"` cho khối dạng bullet.
- Sửa shrinkage xác suất AI luôn tính theo độ dài hiệu dụng thật của chính đoạn (`para.effective_word_count`) thay vì độ dài cửa sổ gộp; thu hẹp ghép ngữ cảnh Binoculars xuống đoạn `< 50` từ và dùng `prefix_contexts` cho Fast-DetectGPT.
- Cố định cùng một tokenizer tách khoảng trắng cho toàn bộ Lớp 3 Stylometry (cả heuristic lẫn logistic) để sai lệch giữa máy có/không có `pyvi` bằng `0.0`.
- Xóa bước gọi thừa `CopyDetector.run()` trong `plagiarism/verbatim.py` (tăng tốc ~2x Tầng 4A) và bảo toàn độ dài ký tự 1:1 chống lệch offset highlight.
- Khử tô chồng kép quad highlight trong `annotator.py` (bước nhảy không chồng lấp + `_dedupe_quads`).
- Khóa khoảng phiên bản phụ thuộc (`pyproject.toml`, `requirements.txt`) và ghim commit `Binoculars@c8ae2f90` trên Colab.
- Gom số phiên bản về một nguồn duy nhất `src/pdf_auditor/_version.py` (`pyproject.toml`, CLI, HTML, Wikipedia User-Agent tự đồng bộ).

## [3.1.0] - 2026-12-14

### Added
- Benchmark harness (`benchmarks/benchmark.py`): AUROC, ECE/Brier, lát cắt theo độ dài, chọn ngưỡng theo FPR mục tiêu trên tập hiệu chuẩn riêng; hỗ trợ mẫu phân tầng ICCIES-2025 và dữ liệu JSONL/CSV tự cung cấp.
- Độ tin cậy/abstain cho từng đoạn: đoạn quá ngắn hoặc nhiều số liệu/công thức không gắn cờ đỏ, hiển thị trong HTML/CSV và KPI tổng.

### Changed
- Chuẩn hóa Unicode NFC/ligature/zero-width và che tham chiếu `[1]`, URL/DOI trước mọi lớp chấm điểm.
- Lớp neural chấm theo cửa sổ ngữ cảnh ~170 từ (ghép đoạn kề cùng trang), khử trùng lặp cửa sổ giống nhau, hiệu chuẩn xác suất theo độ dài; soi cấp câu chặt hơn.
- Stylometry trộn heuristic với mô hình logistic hiệu chuẩn trên mẫu ICCIES-2025. Kết quả lưu trong benchmark hiện có AUROC 0,9106 trên tập test giữ lại của 500 bài tin tức; chưa có bằng chứng cross-validation hoặc khả năng chuyển giao sang luận văn.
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
