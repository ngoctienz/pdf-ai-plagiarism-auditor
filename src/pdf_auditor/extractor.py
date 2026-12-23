"""Module 1: Trích xuất nội dung PDF & lọc nhiễu, loại trừ trích dẫn/TLTK."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List

from tqdm import tqdm

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:
    import fitz  # type: ignore

from .models import AuditConfig, PageResult, ParagraphResult
from .text_utils import (
    alpha_ratio,
    count_words,
    detect_noise_page,
    is_caption_block,
    is_front_matter_start,
    is_margin_artifact,
    is_references_or_appendix_start,
    mask_quoted_segments_same_len,
    normalize_whitespace,
    split_long_paragraph,
    union_bbox,
)


_BULLET_START_RE = re.compile(r"^\s*(?:[-•●▪◦*–—]|(?:\d+|[a-zA-Z])[\.\)])\s+")


def _sort_blocks_reading_order(blocks: List[Dict[str, Any]], page_w: float) -> List[Dict[str, Any]]:
    """
    Sắp xếp khối văn bản theo đúng thứ tự đọc tự nhiên (hỗ trợ cả bố cục 1 cột và 2 cột,
    kể cả trường hợp có bảng/hình/tiêu đề vắt ngang nằm GIỮA trang).

    Cách phân dải ngang (Horizontal Band Segmentation):
      - Các khối rộng vắt ngang (`wide_blocks`) sắp theo trục Y đóng vai trò vách ngăn ngang.
      - Với mỗi khối rộng `wb`, phát hết cột trái phía trên `wb` -> cột phải phía trên `wb` -> `wb`.
      - Cuối cùng phát cột trái -> cột phải nằm dưới khối rộng cuối cùng.
    """
    if len(blocks) < 4 or page_w <= 0:
        return blocks

    left_blocks: List[Dict[str, Any]] = []
    right_blocks: List[Dict[str, Any]] = []
    wide_blocks: List[Dict[str, Any]] = []

    for b in blocks:
        x0, _, x1, _ = b["bbox"]
        w = x1 - x0
        if w <= page_w * 0.48 and x1 <= page_w * 0.54:
            left_blocks.append(b)
        elif w <= page_w * 0.48 and x0 >= page_w * 0.46:
            right_blocks.append(b)
        else:
            wide_blocks.append(b)

    narrow_total = len(left_blocks) + len(right_blocks)
    if len(left_blocks) >= 2 and len(right_blocks) >= 2 and narrow_total / len(blocks) >= 0.50:
        left_rem = sorted(left_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
        right_rem = sorted(right_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
        wide_sorted = sorted(wide_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))

        ordered: List[Dict[str, Any]] = []
        for wb in wide_sorted:
            wb_top = wb["bbox"][1] + 4.0
            # Khối cột có tâm dọc nằm phía trên đỉnh khối rộng thuộc dải phía trên
            l_above = [b for b in left_rem if (b["bbox"][1] + b["bbox"][3]) * 0.5 < wb_top]
            r_above = [b for b in right_rem if (b["bbox"][1] + b["bbox"][3]) * 0.5 < wb_top]
            if l_above:
                ordered.extend(l_above)
                l_ids = {id(x) for x in l_above}
                left_rem = [b for b in left_rem if id(b) not in l_ids]
            if r_above:
                ordered.extend(r_above)
                r_ids = {id(x) for x in r_above}
                right_rem = [b for b in right_rem if id(b) not in r_ids]
            ordered.append(wb)

        ordered.extend(left_rem)
        ordered.extend(right_rem)
        return ordered

    return blocks


def _page_has_text_blocks(page_dict: Dict[str, Any]) -> bool:
    """Kiểm tra trang có khối văn bản thực hay không (phân biệt trang scan ảnh)."""
    for blk in page_dict.get("blocks", []):
        if blk.get("type", 1) != 0:
            continue
        for ln in blk.get("lines", []):
            if "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip():
                return True
    return False


def extract_pdf(pdf_path: str, config: AuditConfig) -> List[PageResult]:
    """
    Trích xuất từng trang và đoạn văn hợp lệ từ file PDF.

    Tự động bỏ qua:
      - Header/footer, số trang, chú thích hình/bảng.
      - Trang bìa, mục lục, trang bảng số liệu / ít chữ.
      - Mục Tài liệu tham khảo / Phụ lục ở cuối bài (nếu `config.exclude_references=True`).

    Khi `config.enable_ocr=True`, trang không có lớp văn bản (ảnh scan) sẽ được OCR
    bằng Tesseract qua PyMuPDF (`vie+eng`) trước khi trích xuất; nếu thiếu Tesseract
    sẽ cảnh báo một lần và bỏ qua trang như bình thường.
    """
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"Không tìm thấy file PDF đầu vào: {pdf_path}")

    doc = fitz.open(pdf_path)
    results: List[PageResult] = []
    in_references_section = False
    ocr_available: Any = None  # None = chưa thử, True/False = đã thử

    try:
        total_pages = len(doc)
        for idx in tqdm(range(total_pages), desc="Trích xuất PDF", unit="trang"):
            page_num = idx + 1
            page = doc[idx]
            page_w, page_h = float(page.rect.width), float(page.rect.height)
            page_dict = page.get_text("dict", sort=True)
            if config.enable_ocr and not _page_has_text_blocks(page_dict) and ocr_available is not False:
                try:
                    ocr_tp = page.get_textpage_ocr(language="vie+eng", dpi=200, full=True)
                    page_dict = page.get_text("dict", sort=True, textpage=ocr_tp)
                    ocr_available = True
                except Exception as exc:
                    ocr_available = False
                    print(
                        f"⚠️  Không thể OCR trang PDF scan ({type(exc).__name__}: {exc}). "
                        "Cần cài Tesseract kèm gói ngôn ngữ `vie` và `eng` để bật --ocr."
                    )

            raw_page_lines: List[str] = []
            candidate_blocks: List[Dict[str, Any]] = []
            non_caption_words = 0

            for blk in page_dict.get("blocks", []):
                if blk.get("type", 1) != 0:
                    continue
                blk_bbox = tuple(float(v) for v in blk["bbox"])
                lines_text, lines_bboxes = [], []
                for ln in blk.get("lines", []):
                    spans_txt = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
                    if spans_txt:
                        lines_text.append(spans_txt)
                        lines_bboxes.append(tuple(float(v) for v in ln["bbox"]))
                if not lines_text:
                    continue

                blk_norm = normalize_whitespace("\n".join(lines_text))
                if is_margin_artifact(blk_bbox, blk_norm, page_h):
                    continue
                raw_page_lines.extend(lines_text)
                if is_caption_block(blk_norm):
                    continue
                w_cnt = count_words(blk_norm)
                if w_cnt == 0:
                    continue
                non_caption_words += w_cnt
                candidate_blocks.append(
                    {
                        "text": blk_norm,
                        "raw_lines": lines_text,
                        "bbox": blk_bbox,
                        "line_bboxes": lines_bboxes,
                        "word_count": w_cnt,
                    }
                )

            opening_excerpt = normalize_whitespace(" ".join(raw_page_lines))[:150]

            # Loại trừ mục Tài liệu tham khảo / Phụ lục ở cuối bài (Exclude Bibliography)
            if config.exclude_references:
                if not in_references_section and is_references_or_appendix_start(
                    raw_page_lines, page_num, total_pages
                ):
                    in_references_section = True
                if in_references_section:
                    results.append(
                        PageResult(
                            page_num=page_num,
                            page_width=page_w,
                            page_height=page_h,
                            full_text="",
                            opening_excerpt=opening_excerpt or "(Tài liệu tham khảo / Phụ lục)",
                            word_count=non_caption_words,
                            is_valid=False,
                            skip_reason="Mục Tài liệu tham khảo / Phụ lục (Exclude References)",
                        )
                    )
                    continue

            skip_reason = detect_noise_page(page_num, raw_page_lines, non_caption_words, config.min_words)
            if skip_reason is None and is_front_matter_start(raw_page_lines, page_num, total_pages):
                skip_reason = "Trang front-matter (lời cảm ơn / cam đoan / nhận xét / mục lục)"
            if skip_reason is not None:
                results.append(
                    PageResult(
                        page_num=page_num,
                        page_width=page_w,
                        page_height=page_h,
                        full_text="",
                        opening_excerpt=opening_excerpt or "(Trang trống / chỉ chứa hình ảnh)",
                        word_count=non_caption_words,
                        is_valid=False,
                        skip_reason=skip_reason,
                    )
                )
                continue

            candidate_blocks = _sort_blocks_reading_order(candidate_blocks, page_w)
            merged_blocks: List[Dict[str, Any]] = []
            for blk in candidate_blocks:
                if merged_blocks:
                    prev = merged_blocks[-1]
                    v_gap = blk["bbox"][1] - prev["bbox"][3]
                    same_col = abs(blk["bbox"][0] - prev["bbox"][0]) < page_w * 0.22
                    prev_incomplete = not re.search(r"[.!?:\"”)]$", prev["text"])
                    is_bullet = bool(_BULLET_START_RE.match(blk["text"]))
                    both_short = (
                        prev["word_count"] < config.min_words
                        and blk["word_count"] < config.min_words
                        and -5.0 <= v_gap <= 22.0
                        and same_col
                    )
                    bullet_chain = (
                        is_bullet
                        and blk["word_count"] < config.min_words
                        and prev["word_count"] < 220
                        and -5.0 <= v_gap <= 22.0
                        and same_col
                    )
                    short_intro_before_bullet = (
                        is_bullet
                        and prev["word_count"] < config.min_words
                        and -5.0 <= v_gap <= 24.0
                        and same_col
                    )
                    if (
                        (-5.0 <= v_gap <= 14.0 and same_col and prev_incomplete)
                        or both_short
                        or bullet_chain
                        or short_intro_before_bullet
                    ):
                        # Giữ ngắt dòng '\n' trước mỗi mục bullet để lớp Stylometry tách câu đúng từng mục
                        sep = "\n" if is_bullet else " "
                        prev["text"] = f"{prev['text']}{sep}{blk['text']}".strip()
                        prev["raw_lines"].extend(blk["raw_lines"])
                        prev["line_bboxes"].extend(blk["line_bboxes"])
                        prev["bbox"] = union_bbox([prev["bbox"], blk["bbox"]])
                        prev["word_count"] = count_words(prev["text"])
                        continue
                merged_blocks.append(blk)

            paragraphs: List[ParagraphResult] = []
            para_idx = 0
            omitted_short_paragraphs = 0
            omitted_short_words = 0
            for blk in merged_blocks:
                for sub_text, sub_lines, sub_bbox, sub_lbboxes in split_long_paragraph(
                    blk["text"], blk["raw_lines"], blk["bbox"], blk["line_bboxes"]
                ):
                    w_cnt = count_words(sub_text)
                    if w_cnt < config.min_words or alpha_ratio(sub_text) < 0.45:
                        if w_cnt > 0 and alpha_ratio(sub_text) >= 0.45:
                            omitted_short_paragraphs += 1
                            omitted_short_words += w_cnt
                        continue
                    para_idx += 1
                    _, q_cnt = mask_quoted_segments_same_len(sub_text)
                    paragraphs.append(
                        ParagraphResult(
                            page_num=page_num,
                            para_index=para_idx,
                            text=sub_text,
                            word_count=w_cnt,
                            bbox=sub_bbox,
                            line_bboxes=sub_lbboxes,
                            raw_lines=sub_lines,
                            excluded_quotes_count=q_cnt if config.exclude_quotes else 0,
                        )
                    )

            if not paragraphs and candidate_blocks:
                comb_txt = " ".join(b["text"] for b in candidate_blocks).strip()
                comb_w = count_words(comb_txt)
                if comb_w >= config.min_words and alpha_ratio(comb_txt) >= 0.45:
                    omitted_short_paragraphs = 0
                    omitted_short_words = 0
                    _, q_cnt = mask_quoted_segments_same_len(comb_txt)
                    paragraphs.append(
                        ParagraphResult(
                            page_num=page_num,
                            para_index=1,
                            text=comb_txt,
                            word_count=comb_w,
                            bbox=union_bbox([b["bbox"] for b in candidate_blocks]),
                            line_bboxes=[lb for b in candidate_blocks for lb in b["line_bboxes"]],
                            raw_lines=[ln for b in candidate_blocks for ln in b["raw_lines"]],
                            excluded_quotes_count=q_cnt if config.exclude_quotes else 0,
                        )
                    )

            if not paragraphs:
                results.append(
                    PageResult(
                        page_num=page_num,
                        page_width=page_w,
                        page_height=page_h,
                        full_text="",
                        opening_excerpt=opening_excerpt or "(Không có đoạn văn đạt chuẩn)",
                        word_count=non_caption_words,
                        is_valid=False,
                        skip_reason=f"Không có đoạn văn hợp lệ (>= {config.min_words} từ)",
                    )
                )
                continue

            results.append(
                PageResult(
                    page_num=page_num,
                    page_width=page_w,
                    page_height=page_h,
                    full_text="\n\n".join(p.text for p in paragraphs),
                    opening_excerpt=paragraphs[0].text[:150],
                    word_count=sum(p.word_count for p in paragraphs),
                    is_valid=True,
                    paragraphs=paragraphs,
                    omitted_short_paragraphs=omitted_short_paragraphs,
                    omitted_short_words=omitted_short_words,
                )
            )
    finally:
        doc.close()

    return results
