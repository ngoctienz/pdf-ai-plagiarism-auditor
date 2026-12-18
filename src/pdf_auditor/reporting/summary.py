"""Tổng hợp chỉ số thống kê toàn bài báo cáo (`AuditSummary`)."""

from __future__ import annotations

import os
from datetime import datetime
from typing import List

from ..models import AuditConfig, AuditSummary, PageResult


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
            1
            for p in valid_pages
            if p.ai_level == "medium" and not any(pa.ai_level == "high" for pa in p.paragraphs)
        ),
        active_ai_models=active_models,
        low_confidence_paragraphs=sum(1 for pa in all_paras if pa.confidence == "low"),
        omitted_short_paragraphs=sum(p.omitted_short_paragraphs for p in valid_pages),
        omitted_short_words=sum(p.omitted_short_words for p in valid_pages),
        insufficient_ai_paragraphs=sum(1 for pa in all_paras if pa.ai_level == "insufficient"),
        ai_scored_paragraphs=sum(1 for pa in all_paras if pa.ai_level != "insufficient"),
    )
