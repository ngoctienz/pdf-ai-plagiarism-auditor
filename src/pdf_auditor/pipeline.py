"""Điều phối toàn bộ pipeline 5 module kiểm tra AI & Đạo văn PDF."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ._version import __version__
from .ai_detectors import run_ai_detectors
from .annotator import generate_annotated_pdf
from .extractor import extract_pdf
from .models import AuditConfig
from .plagiarism import run_plagiarism_check
from .reporting import build_audit_summary, generate_csv_report, generate_html_report, generate_json_report
from .runtime import configure_runtime_env


def run_pipeline(
    config: AuditConfig,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """
    Thực thi trọn vẹn quy trình 5 bước:
      1. Trích xuất PDF & lọc nhiễu, loại trừ trích dẫn/TLTK (`extract_pdf`)
      2. Chấm điểm AI 3 lớp tiếng Việt (`run_ai_detectors`)
      3. Kiểm tra Đạo văn 3 tầng (`run_plagiarism_check`)
      4. Tô màu 5 mã màu cảnh báo trực tiếp lên PDF (`generate_annotated_pdf`)
      5. Tổng hợp chỉ số & xuất HTML Dashboard + CSV + JSON
    """
    def _notify(ratio: float, msg: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(ratio, msg)
            except Exception:
                pass

    t0 = time.time()
    configure_runtime_env()
    pdf_path = Path(config.pdf_path)
    out_dir = Path(config.out_dir) if config.out_dir else pdf_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = pdf_path.stem
    ann_pdf = str(out_dir / f"{stem}_annotated.pdf")
    rep_html = str(out_dir / f"{stem}_report.html")
    rep_csv = str(out_dir / f"{stem}_report.csv")
    rep_json = str(out_dir / f"{stem}_report.json")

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

    _notify(0.05, "Bước 1/5: Đang trích xuất văn bản PDF & lọc trang nhiễu...")
    pages = extract_pdf(str(pdf_path), config)
    valid_cnt = sum(1 for p in pages if p.is_valid)
    para_cnt = sum(len(p.paragraphs) for p in pages if p.is_valid)
    print(
        f"✅ Trích xuất hoàn tất: {valid_cnt}/{len(pages)} trang hợp lệ ({para_cnt} đoạn), "
        f"loại trừ {len(pages) - valid_cnt} trang."
    )
    if valid_cnt == 0 and len(pages) > 0:
        print(
            "⚠️  Không tìm thấy đoạn văn bản hợp lệ nào (file PDF có thể là ảnh scan chưa OCR "
            "hoặc các đoạn quá ngắn so với --min-words)."
        )

    diagnostics: Dict[str, Any] = {}
    _notify(0.20, "Bước 2/5: Đang chấm điểm AI (đoạn + khối ngữ cảnh)...")
    active_models, fd_model_used = run_ai_detectors(pages, config, diagnostics)
    if not config.skip_ai:
        layers = diagnostics.get("neural_layers", {})
        if layers and not layers.get("binoculars"):
            print(
                "⚠️  Lớp neural (Binoculars + Fast-DetectGPT) không chạy được -> không có căn cứ chấm AI. "
                "Xem cảnh báo ở trên để biết nguyên nhân (thiếu PyTorch, lỗi tải model, hết VRAM...)."
            )
        elif layers and not layers.get("extra_scorer"):
            print("ℹ️  Model chấm phụ (SeaLLMs) không nạp được -> chấm bằng bộ hệ số không cần nó.")

    _notify(0.60, "Bước 3/5: Đang kiểm tra đạo văn 3 tầng (nguyên văn, paraphrase, web)...")
    plag_mode, plag_engine, sem_engine, web_engine, ref_cnt = run_plagiarism_check(pages, config.ref_dir, config)

    _notify(0.85, "Bước 4/5: Đang tô màu trực tiếp lên file PDF...")
    generate_annotated_pdf(str(pdf_path), pages, ann_pdf, config)

    _notify(0.93, "Bước 5/5: Đang xuất Dashboard HTML, CSV và JSON...")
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
        ai_calibration=diagnostics.get("calibration", {}),
        neural_layers=diagnostics.get("neural_layers", {}),
    )
    generate_html_report(pages, summary, rep_html, semantic_threshold=config.semantic_threshold)
    generate_csv_report(pages, rep_csv)
    generate_json_report(pages, summary, rep_json)
    _notify(1.0, "Hoàn tất!")

    print("\n" + "=" * 78)
    print(f"🎉 HOÀN TẤT SÀNG LỌC BÁO CÁO v{__version__}!")
    print("=" * 78)
    print(
        f"• Trang hợp lệ / Tổng trang    : {summary.valid_pages_count} / {summary.total_pdf_pages} "
        f"({summary.total_paragraphs} đoạn)"
    )
    if summary.omitted_short_paragraphs > 0:
        print(
            f"• Đoạn ngắn bị loại (<{config.min_words} từ)  : "
            f"{summary.omitted_short_paragraphs} đoạn ({summary.omitted_short_words} từ không chấm)"
        )
    _verdict_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(summary.ai_verdict, "⚪")
    print(
        f"• Đánh giá AI toàn tài liệu     : {_verdict_icon} {summary.ai_verdict.upper()} — {summary.ai_verdict_text}"
    )
    print(
        f"• Điểm AI trung bình (trọng số từ): {summary.overall_ai_pct:.1f}% "
        f"(🔴 {summary.high_ai_paragraphs} đoạn cao | 🟡 {summary.medium_ai_paragraphs} đoạn TB)"
    )
    print(
        f"• Copy nguyên văn (4A)         : {summary.overall_plagiarism_pct:.1f}% "
        f"(🟣 {summary.plagiarized_paragraphs} đoạn)"
    )
    print(
        f"• Từ thuộc đoạn viết lại nguồn (4B): {summary.overall_paraphrase_pct:.1f}% "
        f"(🔵 {summary.paraphrased_paragraphs} đoạn)"
    )
    print(
        f"• Từ thuộc đoạn trùng Web (4C) : {summary.overall_web_pct:.1f}% "
        f"(🌐 {summary.web_plagiarized_paragraphs} đoạn)"
    )
    print(f"• Phạm vi kiểm tra đạo văn    : {summary.plagiarism_scope}")
    print(f"• Thời gian thực thi           : {summary.elapsed_seconds}s")
    print("-" * 78)
    print(f"📕 PDF tô màu trực tiếp        : {ann_pdf}")
    print(f"🌐 Dashboard báo cáo HTML      : {rep_html}")
    print(f"📊 Bảng điểm chi tiết CSV      : {rep_csv}")
    print(f"🧾 Dữ liệu có cấu trúc JSON    : {rep_json}")
    print("=" * 78)

    return {
        "summary": summary,
        "annotated_pdf": ann_pdf,
        "html_report": rep_html,
        "csv_report": rep_csv,
        "json_report": rep_json,
    }
