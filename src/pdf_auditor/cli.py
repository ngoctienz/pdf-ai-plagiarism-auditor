"""Giao diện dòng lệnh (CLI) cho PDF AI & Plagiarism Auditor."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from .models import AuditConfig
from .pipeline import run_pipeline


def parse_args(argv: Optional[Sequence[str]] = None) -> AuditConfig:
    """Phân tích tham số dòng lệnh và trả về đối tượng `AuditConfig`."""
    p = argparse.ArgumentParser(
        prog="pdf-auditor",
        description="Hệ thống Kiểm tra AI & Đạo văn Tiếng Việt v3.0 chuẩn thương mại.",
    )
    p.add_argument("--pdf", required=True, help="Đường dẫn tới file PDF cần kiểm tra.")
    p.add_argument("--ref-dir", default=None, help="Thư mục tài liệu tham khảo (.pdf/.txt) để đối chiếu đạo văn.")
    p.add_argument("--out-dir", default=None, help="Thư mục xuất kết quả (mặc định: cùng thư mục với file PDF).")
    p.add_argument("--min-words", type=int, default=40, help="Số từ tối thiểu của mỗi đoạn văn hợp lệ.")
    p.add_argument("--noise-t", type=int, default=25, help="Ngưỡng k-gram noise_t cho CopyDetect.")
    p.add_argument("--guarantee-t", type=int, default=25, help="Ngưỡng guarantee_t cho CopyDetect.")
    p.add_argument("--semantic-threshold", type=float, default=0.85, help="Ngưỡng Cosine BGE-M3 bắt Paraphrase.")
    p.add_argument("--batch-size", type=int, default=8, help="Kích thước batch khi chạy embedding BGE-M3.")
    p.add_argument("--web-max-queries", type=int, default=25, help="Số câu tối đa quét nguồn Internet (Tầng 4C).")
    p.add_argument("--no-web-check", action="store_true", help="Tắt kiểm tra nguồn Internet (Tầng 4C).")
    p.add_argument("--no-exclude-quotes", action="store_true", help="Không loại trừ trích dẫn trong ngoặc kép.")
    p.add_argument("--no-exclude-references", action="store_true", help="Không loại trừ mục Tài liệu tham khảo / Phụ lục.")
    p.add_argument("--no-sentence-drilldown", action="store_true", help="Tắt soi chi tiết cấp câu cho đoạn nghi AI.")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Thiết bị chạy mô hình.")
    p.add_argument("--skip-ai", action="store_true", help="Bỏ qua bước kiểm tra AI (chỉ chạy đạo văn).")
    p.add_argument("--skip-plagiarism", action="store_true", help="Bỏ qua bước kiểm tra đạo văn (chỉ chạy AI).")
    p.add_argument("--mock-ai", action="store_true", help="Chế độ mô phỏng nhanh không cần GPU / tải model.")

    a = p.parse_args(argv)
    return AuditConfig(
        pdf_path=a.pdf,
        ref_dir=a.ref_dir,
        out_dir=a.out_dir,
        min_words=a.min_words,
        noise_t=a.noise_t,
        guarantee_t=a.guarantee_t,
        semantic_threshold=a.semantic_threshold,
        batch_size=a.batch_size,
        web_max_queries=a.web_max_queries,
        enable_web_check=not a.no_web_check,
        exclude_quotes=not a.no_exclude_quotes,
        exclude_references=not a.no_exclude_references,
        enable_sentence_drilldown=not a.no_sentence_drilldown,
        device=a.device,
        skip_ai=a.skip_ai,
        skip_plagiarism=a.skip_plagiarism,
        mock_ai=a.mock_ai,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Điểm khởi chạy CLI chính (`pdf-auditor` hoặc `python -m pdf_auditor`)."""
    run_pipeline(parse_args(argv))
    return 0
