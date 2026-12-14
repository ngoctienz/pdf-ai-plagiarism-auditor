"""Kiểm thử đơn vị cho các tiện ích xử lý văn bản và lọc nhiễu chuẩn Turnitin."""

from pdf_auditor.text_utils import (
    alpha_ratio,
    count_words,
    detect_noise_page,
    is_caption_block,
    is_references_or_appendix_start,
    mask_quoted_segments_same_len,
    normalize_whitespace,
    split_long_paragraph,
    union_bbox,
)


def test_normalize_whitespace_and_word_count():
    raw = "Hệ thống kiểm tra\u00ad   tiếng Việt-\nnam  chuẩn\r\nthương mại."
    norm = normalize_whitespace(raw)
    assert norm == "Hệ thống kiểm tra tiếng Việtnam chuẩn thương mại."
    assert count_words(norm) == 9
    assert alpha_ratio(norm) > 0.85


def test_mask_quoted_segments_preserves_exact_length():
    text = 'Theo tác giả Nguyễn Văn A: "Đây là một trích dẫn hợp lệ đủ dài để loại trừ khỏi đối chiếu đạo văn." Kết luận.'
    masked, count = mask_quoted_segments_same_len(text)
    assert count == 1
    assert len(masked) == len(text)
    assert "Đây là một trích dẫn" not in masked
    assert masked.endswith("Kết luận.")


def test_caption_and_references_detection():
    assert is_caption_block("Hình 2.1: Kiến trúc tổng thể hệ thống 4 lớp.")
    assert not is_caption_block("Đây là một đoạn văn phân tích chuyên sâu về kết quả thực nghiệm của hệ thống.")
    assert is_references_or_appendix_start(["TÀI LIỆU THAM KHẢO", "[1] Author A (2025)..."], page_num=9, total_pages=10)
    assert not is_references_or_appendix_start(["TÀI LIỆU THAM KHẢO"], page_num=2, total_pages=10)


def test_noise_page_detection():
    toc_lines = [
        "MỤC LỤC",
        "Chương 1: Giới thiệu .................................... 1",
        "Chương 2: Phương pháp ................................... 5",
        "Chương 3: Thực nghiệm ................................... 12",
    ]
    assert detect_noise_page(2, toc_lines, non_caption_words=60, min_words=20) is not None

    short_lines = ["Trang này rất ngắn."]
    assert detect_noise_page(5, short_lines, non_caption_words=4, min_words=40) is not None


def test_split_long_paragraph_and_union_bbox():
    sentence = "Hệ thống đánh giá chất lượng tài liệu học thuật tiếng Việt một cách chính xác và minh bạch. "
    long_text = (sentence * 25).strip()
    chunks = split_long_paragraph(long_text, [long_text], (0, 0, 100, 100), [(0, 0, 100, 100)], max_words=100)
    assert len(chunks) >= 3
    assert union_bbox([(10, 20, 100, 50), (5, 40, 120, 90)]) == (5, 20, 120, 90)
