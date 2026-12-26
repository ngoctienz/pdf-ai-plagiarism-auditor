"""Tổng hợp chỉ số thống kê toàn bài báo cáo (`AuditSummary`)."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from ..models import AuditConfig, AuditSummary, PageResult


def plagiarism_scope_text(config: AuditConfig, plag_mode: str, ref_files_count: int) -> str:
    """Nói rõ thực tế đã đối chiếu đạo văn với nguồn nào — tránh hiểu nhầm "sạch" khi không có nguồn để so."""
    parts: List[str] = []
    if plag_mode == "external":
        parts.append(f"đối chiếu {ref_files_count} tài liệu tham khảo")
    else:
        parts.append("chỉ đối chiếu nội bộ trong tài liệu")
    if config.enable_web_check:
        parts.append("quét nguồn Internet")
    if plag_mode == "self" and not config.enable_web_check:
        return (
            parts[0] + " — CHƯA kiểm tra được nguồn bên ngoài "
            "(để trống --ref-dir và quét web đang tắt)"
        )
    if plag_mode == "external" and not config.enable_web_check:
        return parts[0] + " (chưa quét nguồn Internet)"
    return " + ".join(parts)


AI_DOC_RED_SHARE = 0.5  # >= 50% số từ nằm trong đoạn đỏ -> cảnh báo cao toàn tài liệu
AI_DOC_FLAG_SHARE = 0.4  # >= 40% số từ nằm trong đoạn đỏ/vàng -> cảnh báo trung bình
AI_DOC_RED_SHARE_MEDIUM = 0.2  # >= 20% số từ trong đoạn đỏ -> cảnh báo trung bình
AI_DOC_MIN_WORDS = 300  # dưới mức này không đủ văn bản để đánh giá toàn tài liệu


def document_ai_verdict(
    paragraphs: List[Any],
) -> Tuple[str, str, float, float]:
    """Đánh giá AI toàn tài liệu theo tỷ lệ SỐ TỪ nằm trong các đoạn bị gắn cờ.

    Điểm từng đoạn vẫn nhiễu (AUROC ~0,96), nhưng tỷ lệ số từ trên cả tài liệu ổn định hơn nhiều:
    một vài đoạn bị báo nhầm không đủ đẩy tài liệu lên cảnh báo. Trả
    `(mức, diễn giải, % từ trong đoạn đỏ, % từ trong đoạn đỏ+vàng)`.
    """
    scored = [pa for pa in paragraphs if pa.ai_level != "insufficient" and pa.effective_word_count > 0]
    scored_words = sum(pa.effective_word_count for pa in scored)
    if scored_words < AI_DOC_MIN_WORDS:
        return (
            "insufficient",
            f"Chỉ có {scored_words} từ được chấm (<{AI_DOC_MIN_WORDS}) — chưa đủ văn bản để đánh giá toàn tài liệu.",
            0.0,
            0.0,
        )
    red_words = sum(pa.effective_word_count for pa in scored if pa.ai_level == "high")
    flag_words = sum(pa.effective_word_count for pa in scored if pa.ai_level in ("high", "medium"))
    red_pct = round(100.0 * red_words / scored_words, 1)
    flag_pct = round(100.0 * flag_words / scored_words, 1)
    if red_pct >= 100.0 * AI_DOC_RED_SHARE:
        text = (
            f"{red_pct:.0f}% số từ nằm trong đoạn cảnh báo đỏ — phần lớn văn bản mang dấu hiệu do AI sinh."
        )
        return "high", text, red_pct, flag_pct
    if red_pct >= 100.0 * AI_DOC_RED_SHARE_MEDIUM or flag_pct >= 100.0 * AI_DOC_FLAG_SHARE:
        text = (
            f"{red_pct:.0f}% số từ nằm trong đoạn đỏ, {flag_pct:.0f}% trong đoạn đỏ/vàng — "
            "có phần đáng kể văn bản nghi do AI sinh."
        )
        return "medium", text, red_pct, flag_pct
    text = (
        f"{flag_pct:.0f}% số từ nằm trong đoạn bị cảnh báo ({red_pct:.0f}% đỏ) — không thấy dấu hiệu AI "
        "đáng kể; đây không phải khẳng định 100% người viết."
    )
    return "low", text, red_pct, flag_pct


def build_audit_summary(
    pages: List[PageResult],
    config: AuditConfig,
    plag_mode: str,
    plag_engine: str,
    semantic_engine: str,
    web_engine: str,
    fastdetect_model_used: str,
    ref_files_count: int,
    active_models: List[str],
    elapsed_seconds: float,
    ai_calibration: Optional[Dict[str, Any]] = None,
    neural_layers: Optional[Dict[str, bool]] = None,
) -> AuditSummary:
    """Tính toán bộ chỉ số KPI tổng quan từ danh sách trang đã phân tích."""
    valid_pages = [p for p in pages if p.is_valid]
    skipped_pages = [p for p in pages if not p.is_valid]
    all_paras = [pa for p in valid_pages for pa in p.paragraphs]
    tot_w = sum(pa.word_count for pa in all_paras)

    if tot_w > 0:
        # Điểm AI tổng: trọng số theo từ hiệu dụng, đoạn độ tin cậy thấp giảm nửa trọng số.
        ai_weights = [
            pa.effective_word_count * (0.5 if pa.confidence == "low" else 1.0)
            if pa.ai_level != "insufficient" else 0.0
            for pa in all_paras
        ]
        overall_ai = round(
            sum(pa.ensemble_ai_prob * w for pa, w in zip(all_paras, ai_weights))
            / max(1.0, sum(ai_weights)),
            1,
        )
        overall_plag = round(sum(pa.plagiarism_pct * pa.word_count for pa in all_paras) / tot_w, 1)
        overall_para = round(sum(pa.word_count for pa in all_paras if pa.is_paraphrased) / tot_w * 100.0, 1)
        overall_web = round(sum(pa.word_count for pa in all_paras if pa.is_web_plagiarized) / tot_w * 100.0, 1)
    else:
        overall_ai = overall_plag = overall_para = overall_web = 0.0

    ai_verdict, ai_verdict_text, high_word_pct, flagged_word_pct = document_ai_verdict(all_paras)

    return AuditSummary(
        pdf_filename=os.path.basename(config.pdf_path),
        pdf_path=os.path.abspath(config.pdf_path),
        scan_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        elapsed_seconds=round(elapsed_seconds, 1),
        plagiarism_mode=plag_mode,
        plagiarism_engine=plag_engine,
        semantic_engine=semantic_engine,
        web_engine=web_engine,
        fastdetect_model_used=fastdetect_model_used,
        ref_files_count=ref_files_count,
        total_pdf_pages=len(pages),
        valid_pages_count=len(valid_pages),
        skipped_pages_count=len(skipped_pages),
        excluded_quotes_total=sum(pa.excluded_quotes_count for pa in all_paras),
        total_paragraphs=len(all_paras),
        total_valid_words=tot_w,
        overall_ai_pct=overall_ai,
        overall_plagiarism_pct=overall_plag,
        overall_paraphrase_pct=overall_para,
        overall_web_pct=overall_web,
        high_ai_paragraphs=sum(1 for pa in all_paras if pa.ai_level == "high"),
        medium_ai_paragraphs=sum(1 for pa in all_paras if pa.ai_level == "medium"),
        plagiarized_paragraphs=sum(1 for pa in all_paras if pa.is_plagiarized),
        paraphrased_paragraphs=sum(1 for pa in all_paras if pa.is_paraphrased),
        web_plagiarized_paragraphs=sum(1 for pa in all_paras if pa.is_web_plagiarized),
        clean_paragraphs=sum(
            1
            for pa in all_paras
            if pa.ai_level == "low"
            and not pa.is_plagiarized
            and not pa.is_paraphrased
            and not pa.is_web_plagiarized
        ),
        high_ai_pages=sum(
            1 for p in valid_pages if p.ai_level == "high" or any(pa.ai_level == "high" for pa in p.paragraphs)
        ),
        medium_ai_pages=sum(
            1 for p in valid_pages
            if p.ai_level == "medium" and not any(pa.ai_level == "high" for pa in p.paragraphs)
        ),
        active_ai_models=active_models,
        low_confidence_paragraphs=sum(1 for pa in all_paras if pa.confidence == "low"),
        omitted_short_paragraphs=sum(p.omitted_short_paragraphs for p in valid_pages),
        omitted_short_words=sum(p.omitted_short_words for p in valid_pages),
        insufficient_ai_paragraphs=sum(1 for pa in all_paras if pa.ai_level == "insufficient"),
        ai_scored_paragraphs=sum(1 for pa in all_paras if pa.ai_level != "insufficient"),
        neural_layers=dict(neural_layers or {}),
        ai_calibration=dict(ai_calibration or {}),
        plagiarism_scope=plagiarism_scope_text(config, plag_mode, ref_files_count),
        ai_verdict=ai_verdict,
        ai_verdict_text=ai_verdict_text,
        high_ai_word_pct=high_word_pct,
        flagged_ai_word_pct=flagged_word_pct,
    )
