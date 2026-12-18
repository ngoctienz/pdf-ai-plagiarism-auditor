"""Xuất bảng điểm chi tiết theo trang và từng đoạn văn ra file CSV (UTF-8 BOM cho Excel)."""

from __future__ import annotations

import csv
import os
from typing import List

from ..models import PageResult

CSV_HEADERS = [
    "Cap_do",
    "Trang_PDF",
    "Thu_tu_doan",
    "Trang_thai_trang",
    "So_tu",
    "Binoculars_Raw",
    "Binoculars_%",
    "FastDetectGPT_Raw",
    "FastDetectGPT_%",
    "Stylometry_%",
    "Burstiness_Std",
    "TTR_Pyvi",
    "So_tu_noi_AI",
    "AI_Tong_hop_%",
    "So_lop_AI_bao_dong",
    "Muc_do_AI",
    "Do_tin_cay",
    "So_tu_hieu_dung",
    "CopyDetect_%",
    "Nguon_CopyDetect",
    "Semantic_%",
    "Nguon_Paraphrase",
    "Web_Plag_%",
    "Nguon_Web_URL",
    "Goi_y_sua_AI",
    "Trich_doan_van_ban",
]


def _safe_cell(value):
    """Chống CSV formula injection khi mở bằng Excel/Sheets."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def generate_csv_report(pages: List[PageResult], output_csv_path: str) -> str:
    """Ghi báo cáo chi tiết từng trang và từng đoạn văn ra file CSV."""
    os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
    ai_lbl = {
        "high": "Cao (Do)",
        "medium": "Trung binh (Vang)",
        "low": "Chua co dau hieu",
        "insufficient": "Chua du bang chung neural",
    }

    with open(output_csv_path, "w", newline="", encoding="utf-8-sig") as f:
        _raw_writer = csv.writer(f)

        class _SafeWriter:
            def writerow(self, row):
                _raw_writer.writerow([_safe_cell(c) for c in row])

        writer = _SafeWriter()
        writer.writerow(CSV_HEADERS)
        for p in pages:
            if not p.is_valid:
                writer.writerow(
                    ["Trang", p.page_num, 0, f"Bo qua: {p.skip_reason}", p.word_count]
                    + [""] * 20
                    + [p.opening_excerpt]
                )
                continue

            writer.writerow(
                [
                    "Trang",
                    p.page_num,
                    0,
                    "Hop le",
                    p.word_count,
                    "" if p.bino_raw_score is None else p.bino_raw_score,
                    "" if p.bino_ai_prob is None else p.bino_ai_prob,
                    "" if p.fastdetect_raw_score is None else p.fastdetect_raw_score,
                    "" if p.fastdetect_ai_prob is None else p.fastdetect_ai_prob,
                    "" if p.stylometry_ai_prob is None else p.stylometry_ai_prob,
                    p.burstiness_std,
                    p.ttr_value,
                    p.cliche_hits,
                    p.ensemble_ai_prob,
                    f"{p.model_votes}/{p.active_models}",
                    ai_lbl.get(p.ai_level, "An toan"),
                    p.confidence,
                    sum(pa.effective_word_count for pa in p.paragraphs),
                    p.plagiarism_pct,
                    "; ".join(p.plagiarism_sources),
                    p.semantic_max_pct,
                    "; ".join(p.semantic_sources),
                    p.web_max_pct,
                    "; ".join(p.web_sources),
                    "",
                    p.opening_excerpt,
                ]
            )
            for pa in p.paragraphs:
                cd_s = list(dict.fromkeys(m.source_label for m in pa.plagiarism_matches))
                sem_s = [f"{sm.source_label} ({sm.similarity_pct:.1f}%)" for sm in pa.semantic_matches]
                web_s = [f"{wm.url} ({wm.similarity_pct:.1f}%)" for wm in pa.web_matches]
                writer.writerow(
                    [
                        "Doan_van",
                        p.page_num,
                        pa.para_index,
                        "Hop le",
                        pa.word_count,
                        "" if pa.bino_raw_score is None else pa.bino_raw_score,
                        "" if pa.bino_ai_prob is None else pa.bino_ai_prob,
                        "" if pa.fastdetect_raw_score is None else pa.fastdetect_raw_score,
                        "" if pa.fastdetect_ai_prob is None else pa.fastdetect_ai_prob,
                        "" if pa.stylometry_ai_prob is None else pa.stylometry_ai_prob,
                        pa.burstiness_std,
                        pa.ttr_value,
                        pa.cliche_hits,
                        pa.ensemble_ai_prob,
                        f"{pa.model_votes}/{pa.active_models}",
                        ai_lbl.get(pa.ai_level, "An toan"),
                        pa.confidence,
                        pa.effective_word_count,
                        pa.plagiarism_pct,
                        "; ".join(cd_s),
                        pa.semantic_max_pct,
                        "; ".join(sem_s),
                        pa.web_max_pct,
                        "; ".join(web_s),
                        " | ".join(pa.edit_suggestions),
                        pa.text[:220],
                    ]
                )
    return output_csv_path
