"""Điều phối toàn bộ pipeline 5 module kiểm tra AI & Đạo văn PDF."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

from .ai_detectors import run_ai_detectors
from .annotator import generate_annotated_pdf
from .extractor import extract_pdf
from ._version import __version__
from .models import AuditConfig
from .plagiarism import run_plagiarism_check
from .reporting import build_audit_summary, generate_csv_report, generate_html_report


def run_pipeline(config: AuditConfig) -> Dict[str, Any]:
    """
    Thực thi trọn vẹn quy trình 5 bước:
      1. Trích xuất PDF & lọc nhiễu, loại trừ trích dẫn/TLTK (`extract_pdf`)
      2. Chấm điểm AI 3 lớp tiếng Việt (`run_ai_detectors`)
      3. Kiểm tra Đạo văn 3 tầng (`run_plagiarism_check`)
      4. Tô màu 5 lớp trực tiếp lên PDF (`generate_annotated_pdf`)
      5. Tổng hợp chỉ số & xuất HTML Dashboard + CSV (`build_audit_summary`, `generate_html_report`, `generate_csv_report`)
    """
    t0 = time.time()
    pdf_path = Path(config.pdf_path)
    out_dir = Path(config.out_dir) if config.out_dir else pdf_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = pdf_path.stem
    ann_pdf = str(out_dir / f"{stem}_annotated.pdf")
    rep_html = str(out_dir / f"{stem}_report.html")
    rep_csv = str(out_dir / f"{stem}_report.csv")

    print("=" * 78)
    print(f"🚀 CÔNG CỤ SÀNG LỌC AI & ĐẠO VĂN TIẾNG VIỆT v{__version__} (KẾT QUẢ THAM KHẢO)")
    print("=" * 78)
    print(f"📄 File đầu vào   : {pdf_path.resolve()}")
    print(f"📁 Thư mục nguồn  : {config.ref_dir if config.ref_dir else '(Trống -> Nội bộ)'}")
    print(
        f"🌐 Quét Internet  : "
        f"{'Bật (tối đa ' + str(config.web_max_queries) + ' câu)' if config.enable_web_check else 'Tắt'}"
    )
    print(
        f"🧹 Loại trừ       : Trích dẫn={'Bật' if config.exclude_quotes else 'Tắt'} | "
        f"TLTK/Phụ lục={'Bật' if config.exclude_references else 'Tắt'}"
    )
    print("-" * 78)

    pages = extract_pdf(str(pdf_path), config)
    valid_cnt = sum(1 for p in pages if p.is_valid)
    para_cnt = sum(len(p.paragraphs) for p in pages if p.is_valid)
    print(
        f"✅ Trích xuất hoàn tất: {valid_cnt}/{len(pages)} trang hợp lệ ({para_cnt} đoạn), "
        f"loại trừ {len(pages) - valid_cnt} trang."
    )

    active_models, fd_model_used = run_ai_detectors(pages, config)
    plag_mode, plag_engine, sem_engine, web_engine, ref_cnt = run_plagiarism_check(pages, config.ref_dir, config)
    generate_annotated_pdf(str(pdf_path), pages, ann_pdf, config)

    summary = build_audit_summary(
        pages,
        config,
        plag_mode,
        plag_engine,
        sem_engine,
        web_engine,
        fd_model_used,
        ref_cnt,
        active_models,
        time.time() - t0,
    )
    generate_html_report(pages, summary, rep_html, semantic_threshold=config.semantic_threshold)
    generate_csv_report(pages, rep_csv)

    print("\n" + "=" * 78)
    print(f"🎉 HOÀN TẤT SÀNG LỌC BÁO CÁO v{__version__}!")
    print("=" * 78)
    print(
        f"• Trang hợp lệ / Tổng trang    : {summary.valid_pages_count} / {summary.total_pdf_pages} "
        f"({summary.total_paragraphs} đoạn)"
    )
    print(
        f"• Điểm AI trung bình (trọng số từ): {summary.overall_ai_pct:.1f}% "
        f"(🔴 {summary.high_ai_paragraphs} cao | 🟡 {summary.medium_ai_paragraphs} TB)"
    )
    print(
        f"• Copy nguyên văn (4A)         : {summary.overall_plagiarism_pct:.1f}% "
        f"(🟣 {summary.plagiarized_paragraphs} đoạn)"
    )
    print(
        f"• Từ thuộc đoạn paraphrase (4B): {summary.overall_paraphrase_pct:.1f}% "
        f"(🔵 {summary.paraphrased_paragraphs} đoạn ≥ {config.semantic_threshold:.2f})"
    )
    print(
        f"• Từ thuộc đoạn trùng Web (4C) : {summary.overall_web_pct:.1f}% "
        f"(🌐 {summary.web_plagiarized_paragraphs} đoạn)"
    )
    print(f"• Thời gian thực thi           : {summary.elapsed_seconds}s")
    print("-" * 78)
    print(f"📕 PDF tô màu trực tiếp        : {ann_pdf}")
    print(f"🌐 Dashboard báo cáo HTML      : {rep_html}")
    print(f"📊 Bảng điểm chi tiết CSV      : {rep_csv}")
    print("=" * 78)

    return {
        "summary": summary,
        "annotated_pdf": ann_pdf,
        "html_report": rep_html,
        "csv_report": rep_csv,
    }
