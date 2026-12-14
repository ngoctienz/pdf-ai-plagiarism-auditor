"""Tiện ích chuẩn hóa văn bản, che trích dẫn ngoặc kép & lọc nhiễu tài liệu."""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

from .constants import (
    CAPTION_RE,
    COVER_KEYWORDS_RE,
    DOT_LEADER_RE,
    PAGE_NUMBER_ONLY_RE,
    QUOTED_SPAN_RE,
    REFERENCES_HEADING_RE,
    SENTENCE_SPLIT_RE,
    TOC_HEADING_RE,
)


def normalize_whitespace(text: str) -> str:
    """Chuẩn hóa khoảng trắng, loại bỏ ký tự ngắt dòng mềm và nối từ gãy dòng."""
    if not text:
        return ""
    text = text.replace("\u00ad", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"-\n(?=[a-zà-ỹ])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def count_words(text: str) -> int:
    """Đếm số từ tiếng Việt / chữ số hợp lệ."""
    return len(re.findall(r"[A-Za-zÀ-ỹ0-9]+(?:[-'][A-Za-zÀ-ỹ0-9]+)*", text))


def alpha_ratio(text: str) -> float:
    """Tính tỷ lệ ký tự chữ cái trên tổng số ký tự không phải khoảng trắng."""
    compact = re.sub(r"\s+", "", text)
    return sum(1 for ch in compact if ch.isalpha()) / len(compact) if compact else 0.0


def mask_quoted_segments_same_len(text: str) -> Tuple[str, int]:
    """
    Thay thế các đoạn trích dẫn hợp lệ trong ngoặc kép bằng dấu cách cùng độ dài
    để không làm lệch chỉ số ký tự (offset 1:1) khi ánh xạ ngược về PDF/HTML.
    """
    count = 0

    def _repl(m: re.Match) -> str:
        nonlocal count
        count += 1
        return " " * (m.end() - m.start())

    masked = QUOTED_SPAN_RE.sub(_repl, text)
    return masked, count


def analysis_text(text: str, exclude_quotes: bool = True) -> str:
    """Văn bản dùng để chấm điểm: che trích dẫn ngoặc kép nếu được bật.

    Mọi lớp phân tích (AI, ngữ nghĩa, nguyên văn, web) phải dùng hàm này
    để tùy chọn loại trừ trích dẫn có hiệu lực nhất quán. Văn bản gốc vẫn
    được giữ nguyên cho hiển thị/tô màu.
    """
    if not exclude_quotes:
        return text
    return mask_quoted_segments_same_len(text)[0]


def is_caption_block(text: str) -> bool:
    """Kiểm tra khối văn bản có phải là chú thích hình/bảng/sơ đồ hay không."""
    clean = normalize_whitespace(text)
    return not clean or bool(CAPTION_RE.match(clean) and count_words(clean) < 35)


def is_margin_artifact(
    bbox: Tuple[float, float, float, float],
    text: str,
    page_height: float,
) -> bool:
    """Nhận diện header/footer hoặc số trang nằm sát mép trên/dưới trang PDF."""
    clean = normalize_whitespace(text)
    if not clean or PAGE_NUMBER_ONLY_RE.match(clean):
        return True
    _, y0, _, y1 = bbox
    return bool(((y1 <= page_height * 0.065) or (y0 >= page_height * 0.935)) and count_words(clean) <= 14)


def is_references_or_appendix_start(raw_lines: List[str], page_num: int, total_pages: int) -> bool:
    """Nhận diện trang bắt đầu mục Tài liệu tham khảo / Phụ lục ở phần cuối báo cáo."""
    if total_pages >= 6 and page_num < max(3, int(total_pages * 0.55)):
        return False
    non_empty = [ln.strip() for ln in raw_lines if ln.strip()]
    for ln in non_empty[:4]:
        if count_words(ln) <= 9 and REFERENCES_HEADING_RE.match(ln):
            return True
    return False


def detect_noise_page(
    page_num: int,
    raw_lines: List[str],
    non_caption_words: int,
    min_words: int,
) -> Optional[str]:
    """
    Phát hiện trang nhiễu không nên kiểm tra (trang quá ngắn, mục lục, trang bìa, bảng số liệu).
    Trả về lý do bỏ qua nếu là trang nhiễu, ngược lại trả về None.
    """
    non_empty = [ln.strip() for ln in raw_lines if ln.strip()]
    joined = "\n".join(non_empty)
    total_words = count_words(joined)

    if total_words < min_words:
        return f"Trang quá ngắn / chỉ có hình vẽ ({total_words} từ < {min_words} từ)"
    if non_caption_words < min_words:
        return f"Trang chủ yếu là hình vẽ / chú thích ({non_caption_words} từ nội dung < {min_words} từ)"

    top_preview = "\n".join(non_empty[:6])
    dot_lines = sum(1 for ln in non_empty if DOT_LEADER_RE.search(ln))
    end_num_lines = sum(1 for ln in non_empty if re.search(r"\s+\d{1,4}\s*$", ln) and count_words(ln) <= 22)
    dot_ratio = dot_lines / max(1, len(non_empty))
    end_num_ratio = end_num_lines / max(1, len(non_empty))

    if dot_ratio >= 0.28 or (
        bool(TOC_HEADING_RE.search(top_preview)) and (dot_ratio >= 0.12 or end_num_ratio >= 0.35)
    ):
        return "Mục lục / Danh mục hình ảnh - bảng biểu"

    if page_num <= 4:
        cover_hits = len(COVER_KEYWORDS_RE.findall(joined))
        avg_w_line = total_words / max(1, len(non_empty))
        upper_lines = sum(1 for ln in non_empty if len(ln) >= 4 and ln == ln.upper() and any(c.isalpha() for c in ln))
        upper_ratio = upper_lines / max(1, len(non_empty))
        longest_w = max((count_words(ln) for ln in non_empty), default=0)

        if cover_hits >= 2 and avg_w_line < 10.5 and longest_w < 30:
            return "Trang bìa / Trang thông tin báo cáo"
        if upper_ratio >= 0.55 and avg_w_line < 9.0 and total_words < 160:
            return "Trang bìa / Trang tiêu đề phân chương"

    if alpha_ratio(joined) < 0.42:
        return "Trang chủ yếu chứa bảng số liệu / ký hiệu phi văn bản"

    return None


def split_long_paragraph(
    text: str,
    raw_lines: List[str],
    bbox: Tuple[float, float, float, float],
    line_bboxes: List[Tuple[float, float, float, float]],
    max_words: int = 280,
) -> List[Tuple[str, List[str], Tuple[float, float, float, float], List[Tuple[float, float, float, float]]]]:
    """Chia nhỏ đoạn văn quá dài theo ranh giới câu để tránh vượt cửa sổ ngữ cảnh mô hình."""
    if count_words(text) <= max_words:
        return [(text, raw_lines, bbox, line_bboxes)]
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        return [(text, raw_lines, bbox, line_bboxes)]
    chunks, cur, cur_w = [], [], 0
    for s in sentences:
        w = count_words(s)
        if cur and cur_w + w > max_words:
            chunks.append(" ".join(cur))
            cur, cur_w = [s], w
        else:
            cur.append(s)
            cur_w += w
    if cur:
        chunks.append(" ".join(cur))
    return [(c, raw_lines, bbox, line_bboxes) for c in chunks]


def union_bbox(bboxes: Sequence[Tuple[float, float, float, float]]) -> Tuple[float, float, float, float]:
    """Hợp nhất nhiều bounding box (x0, y0, x1, y1) thành một khung bao duy nhất."""
    return (
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    )
