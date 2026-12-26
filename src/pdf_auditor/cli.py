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
        description="Công cụ hỗ trợ sàng lọc AI & đạo văn tiếng Việt cho PDF (kết quả mang tính tham khảo).",
    )
    p.add_argument("--pdf", required=True, help="Đường dẫn tới file PDF cần kiểm tra.")
    p.add_argument("--ref-dir", default=None, help="Thư mục tài liệu tham khảo (.pdf/.docx/.txt) để đối chiếu đạo văn.")
    p.add_argument("--out-dir", default=None, help="Thư mục xuất kết quả (mặc định: cùng thư mục với file PDF).")
    p.add_argument("--min-words", type=int, default=40, help="Số từ tối thiểu của mỗi đoạn văn hợp lệ.")
    p.add_argument("--noise-t", type=int, default=25, help="Ngưỡng k-gram noise_t cho CopyDetect.")
    p.add_argument("--guarantee-t", type=int, default=25, help="Ngưỡng guarantee_t cho CopyDetect.")
    p.add_argument(
        "--semantic-threshold",
        type=float,
        default=0.85,
        help="Ngưỡng tương đồng bge-m3 để ghi nhận viết lại nguồn (các cặp cosine thấp hơn vẫn được xác minh cấp câu).",
    )
    p.add_argument("--batch-size", type=int, default=8, help="Kích thước batch khi chạy embedding BGE-M3.")
    p.add_argument("--web-max-queries", type=int, default=25, help="Số câu tối đa quét nguồn Internet (Tầng 4C).")
    p.add_argument(
        "--web-fetch-pages",
        type=int,
        default=3,
        help="Số trang nguồn tải đầy đủ để xác minh mỗi truy vấn web (mặc định 3).",
    )
    p.add_argument(
        "--web-check",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Bật quét nguồn Internet (Tầng 4C). Mặc định tắt vì câu trích từ tài liệu "
        "sẽ được gửi tới DuckDuckGo/Wikipedia. Dùng --no-web-check để tắt tường minh.",
    )
    p.add_argument("--no-exclude-quotes", action="store_true", help="Không loại trừ trích dẫn trong ngoặc kép.")
    p.add_argument("--no-exclude-references", action="store_true", help="Không loại trừ mục Tài liệu tham khảo / Phụ lục.")
    p.add_argument("--no-sentence-drilldown", action="store_true", help="Tắt soi chi tiết cấp câu cho đoạn nghi AI.")
    p.add_argument(
        "--ocr",
        action="store_true",
        help="Bật OCR (Tesseract, ngôn ngữ vie+eng) cho trang PDF dạng ảnh scan không có lớp văn bản.",
    )
    p.add_argument(
        "--sensitivity",
        choices=["strict", "balanced", "screening"],
        default="balanced",
        help="Preset độ nhạy: strict (giảm dương tính giả) | balanced (mặc định) | "
        "screening (ưu tiên độ nhạy, hạ ngưỡng cảnh báo vàng, đoạn ngắn chỉ lên vàng).",
    )
    p.add_argument(
        "--ai-high",
        type=float,
        default=None,
        help="Ghi đè ngưỡng đỏ: xác suất AI %% của mô hình tổng hợp (mặc định theo preset: balanced 85).",
    )
    p.add_argument(
        "--ai-medium",
        type=float,
        default=None,
        help="Ghi đè ngưỡng vàng (mặc định theo preset: balanced 60).",
    )
    p.add_argument(
        "--drilldown-min-prob",
        type=float,
        default=None,
        help="Ngưỡng xác suất AI (%%) để bật soi chi tiết cấp câu (mặc định theo preset: balanced 55).",
    )
    p.add_argument(
        "--bino-observer",
        default=None,
        help="Đổi model base của cặp model chấm (mặc định Qwen/Qwen2.5-1.5B). Đổi model -> nên bật --auto-calibrate.",
    )
    p.add_argument(
        "--bino-performer",
        default=None,
        help="Đổi model instruct của cặp model chấm (mặc định Qwen/Qwen2.5-1.5B-Instruct).",
    )
    p.add_argument(
        "--fd-model",
        default=None,
        help="Model chấm phụ Fast-DetectGPT (mặc định SeaLLMs/SeaLLMs-v3-1.5B); 'none' để tắt (tiết kiệm ~3GB VRAM).",
    )
    p.add_argument(
        "--auto-calibrate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Tự hiệu chuẩn thang điểm lúc chạy trên mẫu tin tức tiếng Việt có nhãn (cần mạng, ~2 phút trên T4). "
        "Dùng khi đổi model chấm hoặc chạy trên môi trường khác Colab T4.",
    )
    p.add_argument(
        "--calibration-per-class",
        type=int,
        default=60,
        help="Số mẫu mỗi lớp (người/AI) cho tự hiệu chuẩn (mặc định 60).",
    )
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Thiết bị chạy mô hình.")
    p.add_argument("--skip-ai", action="store_true", help="Bỏ qua bước kiểm tra AI (chỉ chạy đạo văn).")
    p.add_argument("--skip-plagiarism", action="store_true", help="Bỏ qua bước kiểm tra đạo văn (chỉ chạy AI).")
    p.add_argument("--mock-ai", action="store_true", help="Chế độ mô phỏng nhanh không cần GPU / tải model.")

    a = p.parse_args(argv)
    try:
        return _build_config(a)
    except ValueError as exc:
        p.error(str(exc))


def _build_config(a: argparse.Namespace) -> AuditConfig:
    extra = {}
    if a.drilldown_min_prob is not None:
        extra["sentence_drilldown_min_prob"] = a.drilldown_min_prob
    if a.ai_high is not None:
        extra["ai_high_threshold"] = a.ai_high
    if a.ai_medium is not None:
        extra["ai_medium_threshold"] = a.ai_medium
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
        web_fetch_pages=a.web_fetch_pages,
        enable_web_check=a.web_check,
        exclude_quotes=not a.no_exclude_quotes,
        exclude_references=not a.no_exclude_references,
        enable_sentence_drilldown=not a.no_sentence_drilldown,
        enable_ocr=a.ocr,
        sensitivity=a.sensitivity,
        bino_observer_model=a.bino_observer,
        bino_performer_model=a.bino_performer,
        fastdetect_model=a.fd_model,
        auto_calibrate=a.auto_calibrate,
        calibration_per_class=a.calibration_per_class,
        device=a.device,
        skip_ai=a.skip_ai,
        skip_plagiarism=a.skip_plagiarism,
        mock_ai=a.mock_ai,
        **extra,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Điểm khởi chạy CLI chính (`pdf-auditor` hoặc `python -m pdf_auditor`)."""
    try:
        run_pipeline(parse_args(argv))
    except (FileNotFoundError, ValueError) as exc:
        print(f"❌ Lỗi: {exc}")
        return 2
    return 0
