"""Xuất báo cáo JSON có cấu trúc đầy đủ để tích hợp API hoặc hệ thống chấm tự động."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Any, Dict, List

from .._version import __version__
from ..models import AuditSummary, PageResult


def generate_json_report(
    pages: List[PageResult],
    summary: AuditSummary,
    output_json_path: str,
) -> str:
    """Ghi kết quả kiểm tra đầy đủ (summary + chi tiết trang/đoạn) ra file JSON UTF-8."""
    os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
    payload: Dict[str, Any] = {
        "schema_version": __version__,
        "summary": asdict(summary),
        "pages": [
            {
                "page_num": p.page_num,
                "is_valid": p.is_valid,
                "skip_reason": p.skip_reason,
                "word_count": p.word_count,
                "opening_excerpt": p.opening_excerpt,
                "ai": {
                    "ensemble_prob": p.ensemble_ai_prob,
                    "level": p.ai_level,
                    "confidence": p.confidence,
                    "model_votes": p.model_votes,
                    "active_models": p.active_models,
                    "binoculars_raw": p.bino_raw_score,
                    "binoculars_prob": p.bino_ai_prob,
                    "fastdetect_raw": p.fastdetect_raw_score,
                    "fastdetect_prob": p.fastdetect_ai_prob,
                    "stylometry_prob": p.stylometry_ai_prob,
                },
                "plagiarism": {
                    "verbatim_pct": p.plagiarism_pct,
                    "verbatim_sources": p.plagiarism_sources,
                    "semantic_max_pct": p.semantic_max_pct,
                    "paraphrase_count": p.paraphrase_count,
                    "semantic_sources": p.semantic_sources,
                    "web_max_pct": p.web_max_pct,
                    "web_match_count": p.web_match_count,
                    "web_sources": p.web_sources,
                },
                "paragraphs": [
                    {
                        "para_index": pa.para_index,
                        "word_count": pa.word_count,
                        "effective_word_count": pa.effective_word_count,
                        "excluded_quotes_count": pa.excluded_quotes_count,
                        "text": pa.text,
                        "ai": {
                            "ensemble_prob": pa.ensemble_ai_prob,
                            "level": pa.ai_level,
                            "confidence": pa.confidence,
                            "confidence_reasons": pa.confidence_reasons,
                            "scorer_pattern": pa.ai_pattern,
                            "context_word_count": pa.context_word_count,
                            "model_votes": pa.model_votes,
                            "active_models": pa.active_models,
                            "binoculars_raw": pa.bino_raw_score,
                            "binoculars_prob": pa.bino_ai_prob,
                            "fastdetect_raw": pa.fastdetect_raw_score,
                            "fastdetect_prob": pa.fastdetect_ai_prob,
                            "stylometry_prob": pa.stylometry_ai_prob,
                            "burstiness_std": pa.burstiness_std,
                            "ttr_value": pa.ttr_value,
                            "cliche_hits": pa.cliche_hits,
                            "matched_cliches": pa.matched_cliches,
                            "flagged_sentences": [asdict(s) for s in pa.flagged_sentences],
                            "sentence_ai_mean": pa.sentence_ai_mean,
                            "sentence_ai_max": pa.sentence_ai_max,
                            "sentence_ai_ratio_high": pa.sentence_ai_ratio_high,
                            "edit_suggestions": pa.edit_suggestions,
                        },
                        "plagiarism": {
                            "verbatim_pct": pa.plagiarism_pct,
                            "is_plagiarized": pa.is_plagiarized,
                            "matches": [asdict(m) for m in pa.plagiarism_matches],
                            "semantic_max_pct": pa.semantic_max_pct,
                            "is_paraphrased": pa.is_paraphrased,
                            "semantic_matches": [asdict(m) for m in pa.semantic_matches],
                            "web_max_pct": pa.web_max_pct,
                            "is_web_plagiarized": pa.is_web_plagiarized,
                            "web_matches": [asdict(m) for m in pa.web_matches],
                        },
                    }
                    for pa in p.paragraphs
                ],
            }
            for p in pages
        ],
    }

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return output_json_path
