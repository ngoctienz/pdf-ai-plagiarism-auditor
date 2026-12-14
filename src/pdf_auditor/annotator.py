"""Module 4: Tô màu trực tiếp 5 lớp cảnh báo và gắn chú thích lên file PDF."""

from __future__ import annotations

import os
from typing import Any, List, Optional, Tuple

from tqdm import tqdm

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:
    import fitz  # type: ignore

from .constants import (
    COLOR_PDF_AI_HIGH,
    COLOR_PDF_AI_MEDIUM,
    COLOR_PDF_PARAPHRASE,
    COLOR_PDF_PLAGIARISM,
    COLOR_PDF_WEB_PLAG,
)
from .models import AuditConfig, PageResult


def _dedupe_quads(quads: List[Any], tol: float = 2.0) -> List[Any]:
    """Khử các quad trùng lặp hoặc gần trùng nhau để tránh tô đè đậm 2 lớp trên cùng một chữ."""
    unique: List[Any] = []
    seen_rects: List[Tuple[float, float, float, float]] = []
    for q in quads:
        r = q.rect if hasattr(q, "rect") else fitz.Rect(q)
        box = (float(r.x0), float(r.y0), float(r.x1), float(r.y1))
        if any(
            abs(box[0] - s[0]) <= tol
            and abs(box[1] - s[1]) <= tol
            and abs(box[2] - s[2]) <= tol
            and abs(box[3] - s[3]) <= tol
            for s in seen_rects
        ):
            continue
        seen_rects.append(box)
        unique.append(q)
    return unique


def locate_text_quads(
    page: Any,
    target_text: str,
    clip_bbox: Tuple[float, float, float, float],
    fallback_line_bboxes: Optional[List[Tuple[float, float, float, float]]] = None,
) -> List[Any]:
    """Tìm tọa độ quads chính xác của đoạn văn bản trong vùng clip trên trang PDF (không tô đè kép)."""
    clip_rect = fitz.Rect(clip_bbox[0] - 8.0, clip_bbox[1] - 8.0, clip_bbox[2] + 8.0, clip_bbox[3] + 8.0)
    quads: List[Any] = []
    words = target_text.split()
    if not words:
        return []

    # Chia cụm 8 từ không chồng lấp; cụm nào không khớp mới chia nhỏ tiếp thành 4 từ.
    chunks = (
        [target_text]
        if len(words) <= 8
        else [" ".join(words[i : i + 8]) for i in range(0, len(words), 8)]
    )
    for chunk in chunks:
        if len(chunk) < 6:
            continue
        found = page.search_for(chunk, clip=clip_rect, quads=True)
        if found:
            quads.extend(found)
        else:
            c_words = chunk.split()
            if len(c_words) >= 4:
                for j in range(0, len(c_words), 4):
                    sub = " ".join(c_words[j : j + 4])
                    if len(sub) >= 6:
                        sub_found = page.search_for(sub, clip=clip_rect, quads=True)
                        if sub_found:
                            quads.extend(sub_found)
    if not quads and fallback_line_bboxes:
        quads = [fitz.Rect(lb).quad for lb in fallback_line_bboxes]
    return _dedupe_quads(quads)


def _add_safe_highlight(
    pdf_page: Any,
    quads: List[Any],
    fallback_lines: List[Tuple[float, float, float, float]],
    color: Tuple[float, float, float],
    opacity: float,
    title: str,
    subject: str,
    content: str,
) -> None:
    if not quads:
        return
    try:
        annot = pdf_page.add_highlight_annot(quads)
        annot.set_colors(stroke=color)
        annot.set_opacity(opacity)
        annot.set_info(title=title, subject=subject, content=content)
        annot.update()
    except Exception:
        for lb in fallback_lines:
            try:
                annot = pdf_page.add_highlight_annot(fitz.Rect(lb))
                annot.set_colors(stroke=color)
                annot.set_opacity(opacity)
                annot.set_info(title=title, subject=subject, content=content)
                annot.update()
            except Exception:
                pass


def generate_annotated_pdf(
    pdf_path: str,
    pages: List[PageResult],
    output_pdf_path: str,
    config: AuditConfig,
) -> str:
    """
    Xuất bản sao PDF được tô sáng trực tiếp theo 5 mã màu:
      - Đỏ nhạt: AI mức cao
      - Vàng nhạt: AI mức trung bình
      - Tím nhạt: Copy nguyên văn (CopyDetect)
      - Xanh dương nhạt: Paraphrase / trùng ý (ngữ nghĩa)
      - Cam nhạt: Trùng nguồn Internet (Tầng 4C)
    """
    del config  # Reserved for future visual styling options
    doc = fitz.open(pdf_path)
    page_map = {p.page_num: p for p in pages if p.is_valid}

    try:
        for idx in tqdm(range(len(doc)), desc="Xuất PDF tô màu", unit="trang"):
            p_res = page_map.get(idx + 1)
            if p_res is None:
                continue
            pdf_page = doc[idx]

            for para in p_res.paragraphs:
                if para.ai_level in ("high", "medium"):
                    color = COLOR_PDF_AI_HIGH if para.ai_level == "high" else COLOR_PDF_AI_MEDIUM
                    title = (
                        f"AI Mức Cao ({para.ensemble_ai_prob:.0f}%)"
                        if para.ai_level == "high"
                        else f"AI Trung Bình ({para.ensemble_ai_prob:.0f}%)"
                    )
                    lines = [
                        f"[KIỂM TRA AI — {'MỨC CAO' if para.ai_level == 'high' else 'MỨC TRUNG BÌNH'}]",
                        f"• Tổng hợp: {para.ensemble_ai_prob:.1f}% ({para.model_votes}/{para.active_models} lớp)",
                        (
                            f"• Binoculars: {para.bino_raw_score} (~{para.bino_ai_prob}%) | "
                            f"Fast-DetectGPT: {para.fastdetect_raw_score} (~{para.fastdetect_ai_prob}%) | "
                            f"Stylometry: {para.stylometry_ai_prob}%"
                        ),
                    ]
                    if para.edit_suggestions:
                        lines.append("• Gợi ý sửa: " + " ".join(para.edit_suggestions[:2]))
                    quads = locate_text_quads(pdf_page, para.text, para.bbox, para.line_bboxes)
                    _add_safe_highlight(
                        pdf_page, quads, para.line_bboxes, color, 0.42, title, "AI Detection", "\n".join(lines)
                    )

                if para.is_plagiarized and para.plagiarism_matches:
                    for m in para.plagiarism_matches:
                        m_quads = locate_text_quads(pdf_page, m.matched_text, para.bbox) or [
                            fitz.Rect(lb).quad for lb in para.line_bboxes[:2]
                        ]
                        comment = (
                            f"[COPY NGUYÊN VĂN — COPYDETECT]\n"
                            f"• Nguồn: {m.source_label}\n"
                            f"• Tỷ lệ đoạn: {para.plagiarism_pct:.1f}%\n"
                            f"• Đoạn trùng: \"{m.matched_text[:150]}\""
                        )
                        _add_safe_highlight(
                            pdf_page,
                            m_quads,
                            para.line_bboxes[:2],
                            COLOR_PDF_PLAGIARISM,
                            0.48,
                            f"Copy nguyên văn ({para.plagiarism_pct:.0f}%)",
                            "Verbatim Plagiarism",
                            comment,
                        )

                if para.is_paraphrased and para.semantic_matches:
                    sm = para.semantic_matches[0]
                    p_quads = locate_text_quads(pdf_page, para.text, para.bbox, para.line_bboxes)
                    comment = (
                        f"[PARAPHRASE / NGỮ NGHĨA]\n"
                        f"• Trùng ý với: {sm.source_label}\n"
                        f"• Độ tương đồng Cosine: {sm.similarity_pct:.1f}%\n"
                        f"• Tham chiếu: \"{sm.matched_excerpt[:150]}\""
                    )
                    _add_safe_highlight(
                        pdf_page,
                        p_quads,
                        para.line_bboxes,
                        COLOR_PDF_PARAPHRASE,
                        0.42,
                        f"Paraphrase ngữ nghĩa ({sm.similarity_pct:.1f}%)",
                        "Semantic Paraphrase",
                        comment,
                    )

                if para.is_web_plagiarized and para.web_matches:
                    wm = para.web_matches[0]
                    w_quads = locate_text_quads(pdf_page, wm.matched_sentence, para.bbox) or [
                        fitz.Rect(lb).quad for lb in para.line_bboxes[:2]
                    ]
                    comment = (
                        f"[TRÙNG NGUỒN INTERNET — TẦNG 4C]\n"
                        f"• Nguồn: {wm.title}\n"
                        f"• URL: {wm.url}\n"
                        f"• Mức độ khớp: {wm.similarity_pct:.1f}%"
                    )
                    _add_safe_highlight(
                        pdf_page,
                        w_quads,
                        para.line_bboxes[:2],
                        COLOR_PDF_WEB_PLAG,
                        0.48,
                        f"Trùng Web ({wm.similarity_pct:.0f}%)",
                        "Web Plagiarism",
                        comment,
                    )

        os.makedirs(os.path.dirname(os.path.abspath(output_pdf_path)), exist_ok=True)
        doc.save(output_pdf_path, garbage=3, deflate=True)
    finally:
        doc.close()

    return output_pdf_path
