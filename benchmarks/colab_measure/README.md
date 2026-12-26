# Script đo lường chạy trên Colab (T4)

Đây là các script Python dùng để dựng tập dữ liệu có nhãn và đo các con số trong
`benchmarks/README.md`. Chúng chạy trực tiếp trên VM Colab (đường dẫn `/content/...`),
với bản clone repo ở `/content/pdf-ai-plagiarism-auditor` (cài `pip install -e .` +
`pip install -e ".[colab]"`) và `HF_HOME=/content/hf_cache_local`.

Thư mục này **không** được package import, không nằm trong bộ test.

## Thứ tự chạy

| Bước | Script | Đọc | Ghi | Việc |
| --- | --- | --- | --- | --- |
| 1 | `theses3.py` | GitHub API | `human_github.json` | Lấy đoạn văn xuôi người viết (345 đoạn) từ repo luận văn/đồ án tạo trước 2023 |
| 2 | `gen_pairs.py` → `gen_phi.py` | `human_github.json` | `gen_pairs.jsonl` | Sinh bản AI *viết lại* (`para`) và *viết mới* (`new`) bằng Qwen2.5-3B/1.5B-Instruct; `gen_phi.py` thêm Phi-4-mini-instruct (gen `phi`) |
| 3a | `signals.py` | ICCIES-2025 | `signals_A.jsonl` (khối), `signals_D.jsonl` (đoạn) | Tín hiệu Binoculars / Fast-DetectGPT / stylometry trên tin tức (`/content/phase.txt` ghi `A`) |
| 3b | `score_acad.py` | `gen_pairs.jsonl`, `human_github.json` | `score_acad.jsonl` | Tín hiệu cấp đoạn cho tập học thuật (đặt `phase.txt` nếu cần) |
| 3c | `score_sect.py` | như trên | `score_sect.jsonl` | Tín hiệu cấp khối ngữ cảnh (2 đoạn kề) cho tập học thuật |
| 4 | `plag_acad.py` | `gen_pairs.jsonl`, `human_github.json` | `plag_acad.jsonl` | Cặp (truy vấn, nguồn) với cosine bge-m3, khớp cấp câu, bằng chứng bề mặt |
| 5 | `build_rows.py` | các file ở 3 | `ai_rows.jsonl` | Đổi sang dạng dòng của `benchmarks/fit_ai_model.py` (đã có sẵn bản rút gọn trong `benchmarks/data/`) |
| 6 | `run_analyze.py`, `doclevel2.py`, `pairs_cmp.py` | `ai_rows.jsonl` | stdout | Chuyển miền tin tức → học thuật, AUROC từng lớp, cấp tài liệu, so cặp model chấm |
| 7 | `plaghard4.py`, `plaghard5.py` | `plag_acad.jsonl` | stdout | Đánh giá quy tắc đạo văn ứng viên theo lớp (viết lại / viết mới / người) và cấp trang |
| 8 | `mk_samples.py`, `e2e_summary.py` | dữ liệu ở trên | `e2e/*.pdf`, tóm tắt | Dựng PDF mẫu và đối chiếu kết quả chạy thật (bảng trong `benchmarks/README.md`) |

`signals.py` là module dùng chung (`import signals as S`) cho `score_acad.py`, `score_sect.py`,
`combo.py` nên phải giữ đúng tên file; các module còn lại được import theo tên (`analyze`,
`combo`, `analyze_acad`, `build_rows`, `signals`) nên chạy chúng từ cùng một thư mục (vd. sao
chép vào `/content/`).

## Quy ước đã dùng khi đo

- `group`/`doc` để chia fold kiểm chứng chéo là **đoạn nguồn** (`A{i}`, `N{article}`): mọi biến
  thể của cùng một đoạn gốc (người, `para`, `new`) nằm cùng fold.
- Tín hiệu lưu ở dạng thô như lúc chạy: `xppl` thấp = AI; `llr` = LL(base)/LL(instruct).
- Tập học thuật ưu tiên mẫu trước 2023 để tránh văn người viết có lẫn văn AI.
