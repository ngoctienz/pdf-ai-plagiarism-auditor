"""Module 3: Điều phối hệ thống kiểm tra Đạo văn 3 tầng (4A CopyDetect + 4B Ngữ nghĩa + 4C Web)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from ..models import AuditConfig, PageResult, ParagraphResult
from ..text_utils import mask_quoted_segments_same_len, normalize_unicode
from .embedder import SemanticEmbedder
from .semantic import run_semantic_bge_layer, tfidf_fallback_embeddings
from .verbatim import (
    extract_spans_from_marked_text,
    lookup_ref_page,
    merge_intervals,
    read_reference_file,
    run_verbatim_plagiarism_layer,
    winnowing_fallback_compare,
)
from .web import compute_sentence_snippet_similarity, run_web_plagiarism_layer


def run_plagiarism_check(
    pages: List[PageResult],
    ref_dir: Optional[str],
    config: AuditConfig,
) -> Tuple[str, str, str, str, int]:
    """Chạy đầy đủ 3 tầng đạo văn: 4A CopyDetect + 4B BGE-M3 + 4C Nguồn Internet."""
    if config.skip_plagiarism:
        return "skipped", "skipped", "skipped", "skipped", 0

    valid_pages = [p for p in pages if p.is_valid and p.paragraphs]
    if not valid_pages:
        return "skipped", "skipped", "skipped", "skipped", 0

    input_pdf_resolved = Path(config.pdf_path).resolve()
    ref_files: List[Path] = []
    if ref_dir:
        if not os.path.isdir(ref_dir):
            raise ValueError(f"Thư mục tài liệu tham khảo không tồn tại hoặc không truy cập được: {ref_dir}")
        for root, _, files in os.walk(ref_dir):
            for fname in sorted(files):
                if fname.startswith("."):
                    continue
                fpath = Path(root) / fname
                if fpath.suffix.lower() in (".pdf", ".txt", ".docx") and fpath.resolve() != input_pdf_resolved:
                    ref_files.append(fpath)
        if not ref_files:
            print(
                "⚠️  Thư mục tham khảo không có PDF/TXT/DOCX; "
                "chuyển sang chế độ đối chiếu nội bộ giữa các trang."
            )

    mode = "external" if ref_files else "self"
    print(
        f"\n📚 Chế độ Đạo văn 3 tầng ({'BÊN NGOÀI: ' + str(len(ref_files)) + ' file' if mode == 'external' else 'NỘI BỘ'}) "
        f"[Exclude Quotes={'Bật' if config.exclude_quotes else 'Tắt'}]..."
    )

    page_para_spans: Dict[int, List[Tuple[ParagraphResult, int, int]]] = {}
    page_texts_masked: Dict[int, str] = {}
    for p in valid_pages:
        parts, spans, cursor = [], [], 0
        for para in p.paragraphs:
            norm_text = normalize_unicode(para.text)
            if norm_text != para.text:
                para.text = norm_text
            s, e = cursor, cursor + len(para.text)
            spans.append((para, s, e))
            masked = mask_quoted_segments_same_len(para.text)[0] if config.exclude_quotes else para.text
            parts.append(masked)
            cursor = e + 2
        page_texts_masked[p.page_num] = "\n\n".join(parts)
        page_para_spans[p.page_num] = spans

    ref_docs, all_ref_chunks = [], []
    if mode == "external":
        for idx, rpath in enumerate(tqdm(ref_files, desc="Đọc tài liệu tham khảo", unit="file")):
            rtext, roffsets, rchunks = read_reference_file(rpath, min_words=max(25, config.min_words - 10))
            if len(rtext) >= config.noise_t:
                ref_docs.append({"id": idx, "name": rpath.name, "text": rtext, "offsets": roffsets})
                all_ref_chunks.extend(rchunks)
        if not ref_docs:
            raise ValueError("Không đọc được nội dung tham khảo đủ dài để đối chiếu; kiểm tra các file đầu vào.")

    # Bộ nhúng ngữ nghĩa nạp MỘT lần, dùng chung cho Tầng 4B (đối chiếu tham khảo) và 4C (web).
    embedder = SemanticEmbedder(config)
    try:
        verbatim_engine = run_verbatim_plagiarism_layer(
            valid_pages, page_texts_masked, page_para_spans, mode, ref_docs, config
        )
        semantic_engine = run_semantic_bge_layer(valid_pages, mode, all_ref_chunks, config, embedder=embedder)
        web_engine = run_web_plagiarism_layer(valid_pages, config, embedder=embedder)
    finally:
        embedder.release()

    return mode, verbatim_engine, semantic_engine, web_engine, len(ref_docs)


__all__ = [
    "run_plagiarism_check",
    "merge_intervals",
    "extract_spans_from_marked_text",
    "lookup_ref_page",
    "winnowing_fallback_compare",
    "tfidf_fallback_embeddings",
    "compute_sentence_snippet_similarity",
]
