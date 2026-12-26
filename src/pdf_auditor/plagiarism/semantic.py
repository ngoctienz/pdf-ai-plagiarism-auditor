"""Tầng 4B: Đạo văn ngữ nghĩa (viết lại / dịch lại nguồn) — sàng lọc bằng bge-m3 rồi XÁC MINH.

Chỉ dựa vào cosine bge-m3 >= 0.85 là không đủ: đo trên ~10.500 cặp đoạn luận văn, ngưỡng đó bỏ sót
3-14% bản AI viết lại, trong khi văn không liên quan cũng đạt cosine tới ~0,73 (bách phân vị 90).
Tầng này làm hai bước:

  1. Sàng lọc: mọi cặp (đoạn, nguồn) có cosine >= `semantic_candidate_threshold` (thấp, ưu tiên
     _recall_) trở thành ứng viên.
  2. Xác minh (`verification.py`): đối chiếu cấp câu và cụm từ; chỉ ghi nhận khi có bằng chứng
     "sao chép nguyên văn" hoặc "viết lại nguồn", kèm nhãn nói rõ căn cứ.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..models import AuditConfig, PageResult, SemanticMatch
from ..text_utils import analysis_text, is_structural_paragraph
from .embedder import SemanticEmbedder, tfidf_fallback_embeddings
from .verification import (
    KIND_VERBATIM,
    PairEvidence,
    build_evidence,
    classify,
    sliding_windows,
    split_content_sentences,
)


def self_match_accepted(evidence: PairEvidence, config: AuditConfig) -> bool:
    """Chế độ NỘI BỘ chỉ ghi nhận khi có bằng chứng bề mặt rõ ràng (tránh báo nhầm đoạn cùng chủ đề)."""
    if evidence.kind == KIND_VERBATIM:
        return True
    return (
        evidence.longest_run >= config.self_plagiarism_min_run_tokens
        and evidence.matched_pct >= config.self_plagiarism_min_matched_pct
    )


def run_semantic_bge_layer(
    valid_pages: List[PageResult],
    mode: str,
    ref_chunks: List[Dict[str, Any]],
    config: AuditConfig,
    embedder: Optional[SemanticEmbedder] = None,
) -> str:
    """Chạy Tầng 4B. Trả tên bộ nhúng đã dùng (bge-m3 / tfidf-fallback / skipped / failed)."""
    all_paras = [pa for p in valid_pages for pa in p.paragraphs]
    if not all_paras or (mode == "self" and len(valid_pages) < 2) or (mode == "external" and not ref_chunks):
        return "skipped"

    target_windows: List[Tuple[int, str]] = []  # (chỉ số đoạn, văn bản cửa sổ)
    for idx, para in enumerate(all_paras):
        text = analysis_text(para.text, config.exclude_quotes)
        for window in sliding_windows(text):
            target_windows.append((idx, window))
    target_texts = [w for _, w in target_windows]
    ref_texts = [rc["text"] for rc in ref_chunks] if mode == "external" else []

    own_embedder = embedder is None
    if embedder is None:
        embedder = SemanticEmbedder(config)
    if config.mock_ai:
        engine_used = "tfidf-fallback (Mock)"
    else:
        embedder.load()
        engine_used = embedder.engine
    neural = embedder.is_neural
    target_embs = ref_embs = None
    try:
        if neural:
            target_embs = embedder.encode(target_texts, show_progress=True)
            ref_embs = embedder.encode(ref_texts, show_progress=True) if mode == "external" else target_embs
        else:
            comb = tfidf_fallback_embeddings(target_texts + ref_texts)
            target_embs = comb[: len(target_texts)]
            ref_embs = comb[len(target_texts) :] if mode == "external" else target_embs
    except Exception as exc:
        print(f"⚠️  Lỗi Tầng 4B ({engine_used}): {exc}")
        return "failed"
    finally:
        if own_embedder:
            embedder.release()
    if target_embs is None or ref_embs is None or ref_embs.shape[0] == 0:
        return engine_used

    # TF-IDF và bge-m3 khác thang cosine: ngưỡng riêng cho dự phòng.
    cos_thr = config.tfidf_semantic_threshold if not neural else config.semantic_threshold
    cand_thr = config.semantic_candidate_threshold if neural else cos_thr
    structural = [is_structural_paragraph(pa.text) for pa in all_paras]

    # Bước 1 — sàng lọc: theo khối hàng để tránh ma trận N x M khổng lồ trong RAM.
    candidates: Dict[int, Dict[int, float]] = {}  # chỉ số đoạn -> {chỉ số nguồn: cosine cao nhất}
    for start in range(0, len(target_windows), 256):
        block = np.matmul(target_embs[start : start + 256], ref_embs.T)
        for r in range(block.shape[0]):
            para_idx = target_windows[start + r][0]
            row = block[r]
            if mode == "self":
                mask = np.ones(row.shape[0], dtype=bool)
                for j, (other_idx, _w) in enumerate(target_windows):
                    other = all_paras[other_idx]
                    if other_idx == para_idx or other.page_num == all_paras[para_idx].page_num or structural[other_idx]:
                        mask[j] = False
                row = np.where(mask, row, -1.0)
            cols = np.where(row >= cand_thr)[0]
            if cols.size:
                best = candidates.setdefault(para_idx, {})
                for j in cols:
                    j = int(j)
                    # Chế độ nội bộ: cột j là một CỬA SỔ của chính tài liệu (một đoạn dài có thể
                    # có nhiều cửa sổ) -> phải quy về chỉ số đoạn, không dùng j làm chỉ số đoạn.
                    key = target_windows[j][0] if mode == "self" else j
                    best[key] = max(best.get(key, -1.0), float(row[j]))

    # Bước 2 — xác minh từng cặp ứng viên.
    verified: Dict[int, List[Tuple[float, str, str, PairEvidence]]] = {}
    pair_cache: Dict[Tuple[int, int], Tuple[str, PairEvidence]] = {}
    for para_idx, cands in candidates.items():
        if mode == "self" and structural[para_idx]:
            continue
        para = all_paras[para_idx]
        query = analysis_text(para.text, config.exclude_quotes)
        query_sents = split_content_sentences(query)
        for j, sim in sorted(cands.items(), key=lambda kv: -kv[1])[: max(1, config.semantic_max_candidates)]:
            if mode == "self" and j == para_idx:
                continue
            key = (para_idx, j)
            if key not in pair_cache:
                source = (
                    ref_chunks[j]["text"]
                    if mode == "external"
                    else analysis_text(all_paras[j].text, config.exclude_quotes)
                )
                evidence = build_evidence(query, source, sim, config, embedder if neural else None, query_sents)
                kind, label = classify(evidence, config, cos_thr)
                evidence.kind, evidence.label = kind, label
                if mode == "self" and not self_match_accepted(evidence, config):
                    # Trùng ý không kèm bằng chứng bề mặt: có thể chỉ là cùng chủ đề -> không ghi nhận.
                    kind, evidence.kind, evidence.label = "", "", ""
                pair_cache[key] = (kind, evidence)
            kind, evidence = pair_cache[key]
            if not kind:
                continue
            if mode == "self":
                lbl, excerpt = f"Trang PDF {all_paras[j].page_num} (Trùng ý nội bộ)", all_paras[j].text[:180]
            else:
                lbl = ref_chunks[j]["label"]
                excerpt = evidence.source_excerpt or ref_chunks[j]["text"][:180]
            verified.setdefault(para_idx, []).append((sim, lbl, excerpt, evidence))

    for i, para in enumerate(all_paras):
        if mode == "self" and structural[i]:
            para.semantic_max_pct = 0.0
            continue
        items = sorted(verified.get(i, []), key=lambda x: -x[0])
        seen = set()
        for sim, lbl, excerpt, evidence in items:
            if lbl in seen:
                continue
            seen.add(lbl)
            para.semantic_matches.append(
                SemanticMatch(
                    lbl,
                    round(min(100.0, sim * 100.0), 1),
                    excerpt,
                    sentence_coverage=evidence.sentence_coverage,
                    lexical_overlap_pct=evidence.bigram_pct,
                    evidence=evidence.label,
                )
            )
            if len(para.semantic_matches) >= 3:
                break
        if para.semantic_matches:
            para.is_paraphrased = True
            para.semantic_max_pct = para.semantic_matches[0].similarity_pct
        else:
            para.semantic_max_pct = 0.0

    for p in valid_pages:
        p.semantic_max_pct = max((pa.semantic_max_pct for pa in p.paragraphs), default=0.0)
        p.paraphrase_count = sum(1 for pa in p.paragraphs if pa.is_paraphrased)
        srcs: List[str] = []
        for pa in p.paragraphs:
            for sm in pa.semantic_matches:
                if sm.source_label not in srcs:
                    srcs.append(sm.source_label)
        p.semantic_sources = srcs[:6]

    return engine_used
