# Benchmark độ chính xác

Không có ngưỡng nào đáng tin nếu chưa đo trên dữ liệu có nhãn. Thư mục này chứa
harness đo và công cụ khớp hệ số để mọi thay đổi ngưỡng/trọng số đều có số liệu đi kèm.

## Số đo hiện tại (tóm tắt)

Toàn bộ số liệu dưới đây là **kiểm chứng chéo 5-fold theo tài liệu nguồn**: mọi biến thể
cùng một đoạn gốc (bản người, bản AI viết lại, bản AI viết mới) nằm cùng một fold.

### Phát hiện AI — 2.890 đoạn

| Miền | Người viết | AI | Nguồn |
| --- | --- | --- | --- |
| Tin tức | 602 | 713 | ICCIES-2025 (GPT-4o mini, Gemini Flash 1.5, Llama 3.3, DeepSeek) |
| Luận văn / báo cáo | 345 | 1.230 | đoạn người thu thập trên GitHub + bản viết mới / viết lại bởi Qwen2.5-3B-Instruct (676), Qwen2.5-1.5B-Instruct (329), Phi-4-mini-instruct (225) |

Mỗi đoạn có tín hiệu riêng (`p_`) và tín hiệu của khối ngữ cảnh 110–280 từ (`b_`). Kết quả
khớp bằng `fit_ai_model.py`, ngưỡng mặc định `balanced` (đỏ ≥ 85, vàng ≥ 60):

| Lớp văn bản | AUROC | Đỏ | Cờ |
| --- | --- | --- | --- |
| AI viết mới — Qwen-3B / Qwen-1.5B / Phi-4-mini | 0,994 / 0,999 / 0,990 | 94% / 98% / 92% | 99% / 100% / 98% |
| Tin tức AI | 0,965 | 74% | 87% |
| AI viết lại đoạn người — Qwen-1.5B / Phi-4-mini / Qwen-3B | 0,928 / 0,853 / 0,852 | 45% / 33% / 22% | 69% / 56% / 53% |
| Người viết — tin tức | — | 0,0% | 1,3% |
| Người viết — luận văn | — | 1,2% | 7,5% |

AUROC toàn tập (gộp mọi lớp, không trọng số): 12 tín hiệu đoạn + khối **0,930**; chỉ khối
ngữ cảnh 0,925; chỉ riêng đoạn 0,857. Pipeline trước đó (ensemble 3 lớp, trọng số cố định)
trên cùng tập tin tức: đỏ 25,1% / cờ 77,7% với văn người bị cờ 9,5%.

Cấp tài liệu (quy tắc tỉ lệ số từ của `reporting/summary.py`, file có ≥ 3 đoạn được chấm):
tài liệu do AI viết → 100% lên cảnh báo (93–100% đỏ); tài liệu bị AI viết lại toàn bộ →
71–86% lên cảnh báo; tài liệu người viết → 2–3% lên cảnh báo, 0% đỏ.

Nhận định rút ra:

- **Khối ngữ cảnh là tín hiệu mạnh nhất.** Chấm từng đoạn lẻ thì nhiễu lớn; gộp các đoạn kề
  thành khối 110–280 từ rồi chấm cả hai và kết hợp bằng logistic là cách duy nhất trong các
  phương án đã thử nâng TPR@FPR1% từ ~43% lên ~85% trên tin tức.
- **AI viết lại văn người là lớp khó.** Nội dung (số liệu, thuật ngữ) là của người nên mô
  hình ngôn ngữ không thấy "quá trơn"; các detector zero-shot đều giới hạn ở đây.
- **`llr` (log-likelihood base/instruct) là tín hiệu đơn lẻ mạnh nhất** nhưng lệch họ model
  sinh: cao với văn do model cùng họ với cặp model chấm. Thêm Phi-4-mini vào tập huấn luyện
  để hệ số không dựa hẳn vào tín hiệu này.
- So cặp model chấm trên cùng tập (tín hiệu riêng đoạn): Qwen2.5-3B + Instruct **không** tốt
  hơn Qwen2.5-1.5B — AUROC lớp viết lại 0,755–0,800 so với 0,787–0,871 — nên giữ model nhỏ.

### Đạo văn ngữ nghĩa — 7.888 cặp (đoạn kiểm tra × nguồn) có tín hiệu bge-m3

Cùng miền luận văn: bản AI viết lại đúng nguồn (phải bắt), nội dung AI viết mới cùng chủ
đề, đoạn người với các đoạn người khác trong bộ sưu tập (không được bắt nhầm). Tín hiệu:
cosine bge-m3, % câu của đoạn có câu nguồn đạt cosine ≥ 0,70, tương đồng câu trung bình,
% bigram nội dung trùng. Các cặp chỉ đo bằng bộ nhúng thử nghiệm khác (không dùng) bị loại.

| Quy tắc ghi nhận "viết lại nguồn" | Bắt bản viết lại Qwen-3B / Qwen-1.5B / Phi-4 | Văn người bị cờ với tài liệu khác |
| --- | --- | --- |
| `cosine ≥ 0,85` (cách cũ) | 93,3% / 85,8% / 97,4% | 3,8% |
| `cosine ≥ 0,85` **hoặc** (`cosine ≥ 0,65` và ≥ 50% câu khớp và tương đồng câu TB ≥ 0,74) | **99,1% / 97,2% / 99,1%** | 3,8% |

13 văn người bị gắn cờ: kiểm tay 11 là trùng lặp thật (cùng một bài viết xuất hiện trong 2
repo), 2 còn lại là lời cảm ơn văn mẫu (pipeline đã loại trang lời cảm ơn ở đầu tài liệu).
Số đo từng cặp (chỉ số và chỉ số nguồn, không có văn bản) lưu ở
`benchmarks/data/pairs_plagiarism_vietnamese.jsonl` để đánh lại các quy tắc ứng viên.
Nhánh thứ hai bắt được bản dịch tiếng Anh (cosine 0,78–0,84, không trùng từ). Với cặp khác ngôn ngữ,
cosine câu-câu của bge-m3 thấp hơn hẳn (bản dịch đo được 0,72–0,83) nên ngưỡng tương đồng câu hạ xuống
0,70 (`semantic_cross_lingual_sentence_mean`). Khi đối chiếu cả trang web (Tầng 4C) dùng cùng quy tắc
nhưng ngưỡng tương đồng câu 0,76: bắt 95–99%, văn người 0,3%.

### Kiểm chứng end-to-end với model thật (Colab T4)

Chạy `python -m pdf_auditor` trên PDF dựng từ chính các đoạn có nhãn ở trên (mỗi file ~85 giây kể cả
nạp model; đỉnh VRAM ~6,5GB):

| PDF mẫu | Kỳ vọng | Kết quả |
| --- | --- | --- |
| 12 đoạn người viết của một luận văn | không gắn cờ AI | 0 đỏ, 1 vàng (68,6%); đánh giá toàn tài liệu THẤP |
| 10 đoạn AI viết mới (Qwen-3B) | gắn cờ đỏ | 10/10 đỏ (89–100%); đánh giá CAO |
| 10 đoạn AI viết lại nguồn (Phi-4-mini / Qwen-3B) | gắn cờ | 7/10 bị cờ (đánh giá TRUNG BÌNH) / 1/10 (THẤP) |
| 6 đoạn người + 4 đoạn AI viết mới (Qwen-1.5B) | bắt đúng 4 đoạn AI | 4/4 AI đỏ (99–100%); 1/6 đoạn người bị vàng |
| 6 đoạn người + 4 đoạn AI viết mới (Qwen-1.5B), `--auto-calibrate` | như trên, hiệu chuẩn thang điểm lúc chạy | 4/4 AI đỏ (99,8–100%), hiệu chuẩn chạy xong không ảnh hưởng phần chấm điểm |
| 6 đoạn chép nguyên văn + 4 đoạn luận văn khác, `--ref-dir` | bắt 6 đoạn chép | 6/6 NGUYÊN VĂN 100% (chuỗi trùng dài nhất 135 từ); 4 đoạn khác không bị cờ |
| 6 đoạn AI viết lại nguồn + 4 đoạn luận văn khác, `--ref-dir` | bắt 6 bản viết lại | 6/6 "viết lại nguồn" kèm nhãn bằng chứng; 4 đoạn khác không bị cờ |
| 5 bản dịch tiếng Anh của nguồn, `--ref-dir` | bắt bản dịch | 5/5 "bản dịch của nguồn" |
| 3 đoạn lấy từ Wikipedia VN + 2 đoạn người, `--web-check --web-max-queries 6` | bắt đoạn có nguồn web | 1/3 đoạn Wikipedia bị gắn WEB 100% kèm URL nguồn; 2 đoạn người không bị cờ |

Quét web miễn phí chỉ tìm được một phần: DuckDuckGo hay chặn IP datacenter (như Colab) và tìm
kiếm Wikipedia không trả kết quả cho mọi câu — có API key Serper/Brave và ngân sách truy vấn
mặc định (25 câu) thì recall cao hơn.

Lỗi chỉ xuất hiện với model/dữ liệu thật và đã sửa kèm test hồi quy: đối chiếu nội bộ crash với
đoạn dài nhiều cửa sổ (`IndexError`); `--auto-calibrate` làm sập toàn bộ lớp neural; Tầng 4C
crash ngay khi tìm thấy trang nguồn thật (`_excerpt` đọc khối trùng như đối tượng).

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

# Chấm tín hiệu neural trên Google Colab GPU và xuất điểm thô từng đoạn/khối
python benchmarks/benchmark.py --source iccsies --scorer ensemble \
    --dump-scores signals_iccsies.jsonl --out benchmarks/results_iccsies_ensemble.json

# Dùng lại file điểm thô đã xuất để đánh giá ngoại tuyến không cần GPU
python benchmarks/benchmark.py --data signals_iccsies.jsonl --scorer column:p_xppl

# Khớp hệ số mô hình chấm từ một hoặc nhiều file tín hiệu và ghi lại coefficients.py
python benchmarks/fit_ai_model.py --data signals_iccsies.jsonl signals_luan_van.jsonl \
    --out benchmarks/fit_report.json \
    --write-coefficients src/pdf_auditor/ai_detectors/coefficients.py

# Benchmark tầng đạo văn (4A nguyên văn, 4B ngữ nghĩa) trên cặp câu/đoạn có nhãn
python benchmarks/benchmark_plagiarism.py \
    --data benchmarks/plagiarism_seed_pairs.jsonl --engine tfidf
```

Khi chạy `--scorer binoculars`, `--scorer fastdetect` hoặc `--scorer ensemble`, harness sẽ tự
khớp và in ra `suggested_binoculars_calibration` / `suggested_fastdetect_calibration`
(`midpoint`, `slope`) trên **tập hiệu chuẩn** riêng, đồng thời lưu toàn bộ điểm thô
(`signals`, `bino_raw`, `fastdetect_raw`, `stylometry_prob`) vào file `--dump-scores`.

Harness báo cáo AUROC, **PR-AUC**, ECE/Brier, **khoảng tin cậy 95% bootstrap**
(`--bootstrap`, mặc định 300 lần), và các điểm vận hành: ngưỡng được chọn trên
**tập hiệu chuẩn** theo FPR mục tiêu (1%/5%/10%) rồi đánh giá trên **tập kiểm tra**
riêng — không chọn ngưỡng trên tập báo cáo. Tên `calibration_fpr_target=...` là
mục tiêu trên tập hiệu chuẩn; FPR được báo trong kết quả test có thể cao hơn mục
tiêu này.

Kết quả còn có `length_slices` (3 bucket: `<120 từ`, `120-250 từ`, `>250 từ`) và
`domain_slices` (theo trường `domain`), mỗi lát cắt gồm `n`, `n_human`, `n_ai`,
`auroc`, `pr_auc`, cờ `reliable` (cả hai lớp ≥ 5 mẫu) và TPR/FPR tại các ngưỡng
vận hành toàn cục. Lát cắt có quá ít mẫu ở một lớp sẽ bị đánh dấu `reliable=false`
và không nên đọc AUROC.

Khi dữ liệu có ID nhóm (`split_group`, `source_id`, `document_id`, `article_id`
hoặc `original_id`), harness giữ các mẫu cùng nhóm cùng một tập. Nếu không có ID
nhóm, kết quả sẽ cảnh báo rằng việc chia ngẫu nhiên không loại trừ rò rỉ giữa
các mẫu liên quan.

## Khớp hệ số mô hình chấm AI (`fit_ai_model.py`)

Đầu vào: một hoặc nhiều file JSONL, mỗi dòng một đoạn đã chấm tín hiệu::

    {"label": 0, "group": "doc-17", "domain": "academic", "gen": "qwen3b", "words": 150,
     "p": {"xppl": 0.88, "llr": 1.03, "fd_base": 1.4, "fd_ins": 1.2, "fd_sea": 1.3, "stylo": 71.0},
     "b": {"xppl": 0.87, "llr": 1.03, "fd_base": 1.5, "fd_ins": 1.3, "fd_sea": 1.4, "stylo": 70.0}}

- `p` = tín hiệu của chính đoạn, `b` = của khối ngữ cảnh (có thể thiếu).
- `group` là id tài liệu nguồn: mọi biến thể của cùng một đoạn gốc phải cùng fold, nếu
  không kiểm chứng chéo bị rò rỉ và lạc quan hơn thực tế.
- `domain` (tin tức / học thuật) và `gen` (model sinh) dùng để cân bằng trọng số: trong mỗi
  miền tổng trọng số AI = người, mỗi model sinh nặng bằng nhau.
- Tín hiệu có ý nghĩa đúng như lúc chạy: `xppl` thô (thấp = AI), `llr` = LL(observer)/LL(performer).

Script khớp 6 bộ hệ số (`full12`, `full10`, `own6`, `own5`, `ctx6`, `ctx5` — xem
`ai_detectors/scorer.py`), in AUROC / TPR@FPR1% / FPR@TPR80% của từng bộ và điểm vận hành
trên xác suất kiểm chứng chéo, rồi tự sinh `coefficients.py` khi có `--write-coefficients`.
File này là mã tự sinh — **không sửa tay**.

File tín hiệu đã đo nằm ngay trong repo: `benchmarks/data/signals_ai_vietnamese.jsonl` (2.890 dòng,
chỉ chứa nhãn, nhóm, id tài liệu và các tín hiệu số — không có văn bản gốc) cùng
`benchmarks/data/fit_report_ai_model.json`. Lệnh sau sinh lại đúng `coefficients.py` hiện tại:

```bash
python benchmarks/fit_ai_model.py --data benchmarks/data/signals_ai_vietnamese.jsonl \
    --out benchmarks/data/fit_report_ai_model.json \
    --write-coefficients src/pdf_auditor/ai_detectors/coefficients.py
```

Các script Colab đã dùng để dựng tập dữ liệu, chấm tín hiệu, đo đạo văn, đánh giá quy tắc và
sinh PDF kiểm chứng nằm ở [`benchmarks/colab_measure/`](colab_measure/README.md) (có bảng thứ tự chạy).

## Nguồn dữ liệu

- **ICCIES-2025-DetectAI/vietnamese_news_human_ai** (Hugging Face, CC BY 4.0):
  200.000 bài tin tức 200–400 từ, 100k người viết (Thanh Niên/VnExpress),
  100k AI viết lại (GPT-4o Mini, Gemini Flash 1.5, Llama 3.3, DeepSeek).
  Lưu ý: dataset sắp xếp AI trước, người sau; harness lấy mẫu phân tầng theo
  offset. Bài AI dài hơn bài người một cách hệ thống nên **không** dùng độ dài
  làm đặc trưng.
- **Tập học thuật đồng chủ đề** (dùng cho các số đo ở trên): 345 đoạn văn xuôi người
  viết lấy từ các khóa luận/luận văn/bài giảng công khai trên GitHub. Với mỗi đoạn gốc,
  cho một model sinh (Qwen2.5-3B-Instruct, Qwen2.5-1.5B-Instruct, Phi-4-mini-instruct) làm
  hai việc: *viết lại* giữ ý (vừa là văn AI vừa là đạo văn viết lại) và *viết đoạn mới*
  cùng chủ đề. Cách dựng này cho cặp dương tính biết chắc nguồn, và nhân bản cùng một
  nguồn cho cả hai bài toán AI và đạo văn.
- **ViDetect** (arXiv:2405.03206): 6.800 bài văn tiếng Việt (3.400 người /
  3.400 LLM), gần miền luận văn học sinh hơn tin tức.
- Dữ liệu tự thu thập theo đúng miền sử dụng (luận văn, báo cáo) vẫn là chuẩn
  nhất: gồm văn người viết trang trọng, văn dịch, văn AI nguyên bản và văn AI
  đã qua chỉnh sửa của người.

Văn bản gốc của tập học thuật **chưa được đưa vào repo** (lấy từ GitHub, cần kiểm tra lại giấy
phép từng tài liệu trước khi phát hành); chỉ có tín hiệu đã đo (số) được lưu ở
`benchmarks/data/`. Muốn tái lập từ đầu, dựng tập theo cách trên và ghi nhận bằng
`benchmarks/domain_dataset_template.jsonl`.

## Kết quả riêng lớp stylometry

`results_iccsies_stylometry.json`: lớp stylometry (heuristic + logistic 13 đặc
trưng) trên mẫu phân tầng 500 bài ICCIES **khác** mẫu đã dùng để huấn luyện
hệ số logistic:

- AUROC test **0,9486** (CI 95% bootstrap 0,9163–0,9750), PR-AUC test **0,9472**.
- ECE **0,0297**, Brier 0,0867.
- Ngưỡng 75: TPR 78,4% / FPR 5,6%. Ngưỡng chọn trên tập hiệu chuẩn theo FPR mục tiêu 1% (82,1): TPR 72,8% / FPR 3,2% trên test.
- Mẫu kiểm chứng mở rộng 2.000 bài (1.000/lớp, các đoạn khác của ICCIES): AUROC 0,9393, ECE 0,031.
- Cảnh báo lát cắt: bucket `120-250 từ` có 77 bài người nhưng chỉ 1 bài AI (AI viết dài hơn hệ thống) → `reliable=false`.

Hệ số logistic được sinh lại bằng `benchmarks/train_stylometry.py`. Trong mô hình tổng hợp
hiện nay, stylometry chỉ là một trong các tín hiệu (trọng số nhỏ hơn tín hiệu khối ngữ cảnh);
đây là số đo của riêng lớp văn phong trên miền tin tức.

`seed_dataset.jsonl` chỉ là 8 ví dụ tổng hợp để kiểm tra harness chạy được,
không dùng để kết luận độ chính xác. `plagiarism_seed_pairs.jsonl` tương tự (25 cặp).

## Những gì CHƯA có số đo

- **Tầng 4C (web):** ngưỡng khớp chuỗi `web_min_similarity=55%` và số trang tải về chưa có
  tập chuẩn có nhãn; quy tắc xác minh ngữ nghĩa dùng chung với Tầng 4B (đã đo).
- **Dự phòng TF-IDF** (`tfidf_semantic_threshold=0.35`): chỉ để máy không có GPU vẫn chạy
  được; không bắt được văn viết lại.
- **Họ model sinh chưa đo:** GPT-5, Claude, Gemini thế hệ mới, DeepSeek viết luận văn.
  Hệ số hiện có của Qwen, Phi và các model của ICCIES.
- **Văn AI đã được người chỉnh sửa kỹ:** chưa có tập nhãn; đây là loại khó nhất và sát
  thực tế gian lận nhất.
- **Lớp thứ 4 supervised (PhoBERT/XLM-R):** chưa triển khai; cần dữ liệu luận văn có nhãn
  và GPU để huấn luyện/đo trước khi thêm vào mô hình chấm.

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
- `semantic`: bge nếu có, ngược lại tfidf (đúng tín hiệu mà tầng 4B dùng để sàng lọc).
- `hybrid`: `max(semantic, lexical)`.
- `snippet`: độ khớp câu–đoạn trích của Tầng 4C Web.

Script báo AUROC/PR-AUC/operating point theo FPR mục tiêu cho từng tín hiệu, tách
`by_positive_type` (verbatim vs paraphrase) và gợi ý ngưỡng `*_threshold_fpr5`
chọn trên tập hiệu chuẩn. `plagiarism_seed_pairs.jsonl` chỉ gồm 25 cặp tổng hợp để
kiểm tra harness chạy được — **không dùng để kết luận độ chính xác**.

Lưu ý: quyết định cuối cùng của Tầng 4B không phải một ngưỡng cosine mà là quy tắc kết hợp
trong `plagiarism/verification.py` (cosine + khớp cấp câu + bằng chứng bề mặt); để đo quy
tắc này cần thêm tín hiệu cấp câu vào `--data` của tập cặp.

## Quy tắc khi đổi ngưỡng/trọng số

1. Chạy benchmark trước và sau thay đổi, ghi lại AUROC + FPR/TPR ở điểm vận hành.
2. Ưu tiên giữ FPR thấp: gắn cờ nhầm văn người viết gây hậu quả nặng hơn bỏ sót.
3. Kiểm tra riêng các lát cắt: văn ngắn, văn trang trọng, văn dịch, văn kỹ thuật.
4. Đổi model chấm hoặc hệ số thì phải khớp lại bằng `fit_ai_model.py` và chạy `pytest`
   (có test kiểm tra bộ hệ số giao kèm chấm đúng chiều).
