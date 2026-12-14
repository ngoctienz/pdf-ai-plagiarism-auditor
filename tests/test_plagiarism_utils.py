"""Kiểm thử các tiện ích đạo văn 3 tầng (interval, Winnowing, TF-IDF, snippet)."""

import numpy as np

from pdf_auditor.plagiarism import (
    compute_sentence_snippet_similarity,
    extract_spans_from_marked_text,
    merge_intervals,
    tfidf_fallback_embeddings,
    winnowing_fallback_compare,
)


def test_merge_intervals_and_marked_spans():
    assert merge_intervals([(10, 20), (15, 30), (35, 40), (40, 45)]) == [(10, 30), (35, 45)]
    marked = "abc <<S>>hello world<<E>> def <<S>>vietnam<<E>>!"
    assert extract_spans_from_marked_text(marked, "<<S>>", "<<E>>") == [(4, 15), (20, 27)]


def test_winnowing_fallback_detects_verbatim_copy():
    shared = "mô hình học sâu ngôn ngữ lớn giúp phân tích văn bản tiếng việt với độ chính xác rất cao"
    text_a = f"Mở đầu bài viết. {shared}. Phần kết luận riêng của tác giả."
    text_b = f"Tài liệu tham khảo ghi rõ: {shared}. Hết trích dẫn."
    sim, spans_a, spans_b = winnowing_fallback_compare(text_a, text_b, noise_t=20)
    assert sim > 30.0
    assert len(spans_a) >= 1
    assert len(spans_b) >= 1


def test_tfidf_fallback_and_snippet_similarity():
    docs = [
        "Hệ thống phát hiện văn bản AI tiếng Việt kết hợp nhiều mô hình ngôn ngữ lớn.",
        "Hệ thống phát hiện văn bản AI tiếng Việt sử dụng tổ hợp các mô hình ngôn ngữ lớn.",
        "Công thức nấu phở bò truyền thống miền Bắc với nước dùng hầm xương.",
    ]
    embs = tfidf_fallback_embeddings(docs)
    sim_01 = float(np.dot(embs[0], embs[1]))
    sim_02 = float(np.dot(embs[0], embs[2]))
    assert sim_01 > sim_02 + 0.3

    sim_pct, longest = compute_sentence_snippet_similarity(
        "Trí tuệ nhân tạo đang thay đổi mạnh mẽ phương pháp nghiên cứu khoa học hiện đại.",
        "Nghiên cứu cho thấy trí tuệ nhân tạo đang thay đổi mạnh mẽ phương pháp nghiên cứu khoa học hiện đại trong nhiều lĩnh vực.",
    )
    assert sim_pct >= 80.0
    assert longest >= 50
