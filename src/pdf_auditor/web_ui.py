"""Giao diện Web kéo-thả trực quan (Gradio) cho PDF AI & Plagiarism Auditor.

Hỗ trợ chạy 1-click trên Google Colab (`launch_ui(share=True)`) hoặc cục bộ (`pdf-auditor-ui`).
"""

from __future__ import annotations

import argparse
import html as html_lib
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from ._version import __version__
from .models import AuditConfig, AuditSummary
from .pipeline import run_pipeline


def _extract_uploaded_path(item: Any) -> Optional[str]:
    """Chuẩn hóa đối tượng file từ Gradio 4/5 (str, Path hoặc object có `.name`)."""
    if item is None:
        return None
    if isinstance(item, (str, Path)):
        return str(item)
    name = getattr(item, "name", None)
    return str(name) if name else None


def format_summary_markdown(summary: AuditSummary, semantic_threshold: float) -> str:
    """Tạo bảng tóm tắt KPI trực quan dạng Markdown sau khi chạy xong."""
    if summary.valid_pages_count == 0:
        return (
            f"### ⚠️ Không trích xuất được văn bản hợp lệ từ `{summary.pdf_filename}`\n\n"
            f"- Tổng số trang PDF: **{summary.total_pdf_pages}** (bị bỏ qua: **{summary.skipped_pages_count}**)\n"
            "- Nguyên nhân thường gặp: file PDF dạng **ảnh scan chưa OCR** hoặc đoạn văn ngắn hơn ngưỡng `min_words`."
        )

    ai_display = f"{summary.overall_ai_pct:.1f}%" if summary.ai_scored_paragraphs else "Chưa đủ bằng chứng"
    lines = [
        f"### ✅ Hoàn tất sàng lọc: `{summary.pdf_filename}` ({summary.elapsed_seconds}s)",
        "",
        "| Chỉ số | Giá trị | Chi tiết |",
        "| --- | --- | --- |",
        f"| **Phạm vi phân tích** | **{summary.valid_pages_count} / {summary.total_pdf_pages} trang** | {summary.total_paragraphs} đoạn ({summary.total_valid_words:,} từ), lọc {summary.skipped_pages_count} trang phụ trợ |",
        f"| **Điểm AI trung bình** | **{ai_display}** | 🔴 {summary.high_ai_paragraphs} đoạn cao · 🟡 {summary.medium_ai_paragraphs} đoạn TB · ⚪ {summary.insufficient_ai_paragraphs} đoạn chưa đủ căn cứ · ⚠️ {summary.low_confidence_paragraphs} đoạn tin cậy thấp |",
        f"| **Copy nguyên văn (4A)** | **{summary.overall_plagiarism_pct:.1f}%** | 🟣 {summary.plagiarized_paragraphs} đoạn (`{summary.plagiarism_engine}`) |",
        f"| **Paraphrase (4B)** | **{summary.overall_paraphrase_pct:.1f}%** | 🔵 {summary.paraphrased_paragraphs} đoạn ≥ {semantic_threshold:.2f} (`{summary.semantic_engine}`) |",
        f"| **Trùng nguồn Web (4C)** | **{summary.overall_web_pct:.1f}%** | 🟠 {summary.web_plagiarized_paragraphs} đoạn (`{summary.web_engine}`) |",
        "",
        f"> **Lưu ý:** Kết quả mang tính sàng lọc tham khảo (đã loại trừ **{summary.excluded_quotes_total}** trích dẫn ngoặc kép). "
        f"Mô hình AI đã chạy: `{', '.join(summary.active_ai_models) or 'không chạy'}`.",
    ]
    return "\n".join(lines)


def package_report_zip(result: dict, out_dir: Path, stem: str) -> str:
    """Đóng gói toàn bộ báo cáo (PDF tô màu, HTML, CSV, JSON) thành 1 file ZIP."""
    zip_path = out_dir / f"{stem}_full_audit_report.zip"
    keys = ("annotated_pdf", "html_report", "csv_report", "json_report")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for k in keys:
            p = result.get(k)
            if p and os.path.isfile(p):
                zf.write(p, arcname=os.path.basename(p))
    return str(zip_path)


def build_iframe_preview(html_path: str) -> str:
    """Nhúng Dashboard HTML vào thẻ iframe srcdoc để xem trực tiếp ngay trong Web UI."""
    content = Path(html_path).read_text(encoding="utf-8", errors="replace")
    escaped = html_lib.escape(content, quote=True)
    return (
        f'<iframe srcdoc="{escaped}" '
        f'style="width:100%;height:780px;border:1px solid #cbd5e1;border-radius:12px;background:#fff;" '
        f'sandbox="allow-scripts allow-popups"></iframe>'
    )


def run_ui_audit(
    pdf_file: Any,
    ref_files: Optional[List[Any]],
    enable_web_check: bool,
    exclude_quotes: bool,
    exclude_references: bool,
    enable_sentence_drilldown: bool,
    min_words: int,
    semantic_threshold: float,
    web_max_queries: int,
    batch_size: int,
    mock_ai: bool,
    progress: Any = None,
) -> Tuple[str, str, Optional[str], Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Hàm xử lý chính được gọi khi người dùng nhấn nút chạy trên giao diện Gradio."""
    pdf_path_str = _extract_uploaded_path(pdf_file)
    if not pdf_path_str or not os.path.isfile(pdf_path_str):
        return (
            "### ⚠️ Vui lòng tải lên một file PDF (`.pdf`) trước khi bấm chạy.",
            "",
            None,
            None,
            None,
            None,
            None,
        )

    work_dir = Path(tempfile.mkdtemp(prefix="pdf_auditor_ui_"))
    out_dir = work_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_dir_path: Optional[str] = None
    if ref_files:
        ref_dir = work_dir / "refs"
        ref_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for item in ref_files:
            rp = _extract_uploaded_path(item)
            if rp and os.path.isfile(rp) and Path(rp).suffix.lower() in (".pdf", ".txt", ".docx"):
                shutil.copy2(rp, ref_dir / Path(rp).name)
                copied += 1
        if copied > 0:
            ref_dir_path = str(ref_dir)

    if "/content/drive" in os.environ.get("HF_HOME", ""):
        os.environ["HF_HOME"] = "/content/hf_cache_local"
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    config = AuditConfig(
        pdf_path=pdf_path_str,
        ref_dir=ref_dir_path,
        out_dir=str(out_dir),
        min_words=max(10, int(min_words)),
        semantic_threshold=float(semantic_threshold),
        batch_size=max(1, int(batch_size)),
        web_max_queries=max(0, int(web_max_queries)),
        enable_web_check=bool(enable_web_check),
        exclude_quotes=bool(exclude_quotes),
        exclude_references=bool(exclude_references),
        enable_sentence_drilldown=bool(enable_sentence_drilldown),
        mock_ai=bool(mock_ai),
    )

    def _on_progress(ratio: float, desc: str) -> None:
        if progress is not None:
            progress(ratio, desc=desc)

    result = run_pipeline(config, progress_callback=_on_progress)
    summary: AuditSummary = result["summary"]
    stem = Path(pdf_path_str).stem
    zip_path = package_report_zip(result, out_dir, stem)

    summary_md = format_summary_markdown(summary, config.semantic_threshold)
    preview_html = build_iframe_preview(result["html_report"])
    return (
        summary_md,
        preview_html,
        zip_path,
        result["annotated_pdf"],
        result["html_report"],
        result["csv_report"],
        result["json_report"],
    )


def create_app() -> Any:
    """Khởi tạo ứng dụng Gradio Blocks."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "Chưa cài `gradio`. Hãy cài đặt bằng lệnh: pip install -e \".[ui]\""
        ) from exc

    with gr.Blocks(title=f"PDF AI & Plagiarism Auditor v{__version__}") as app:
        gr.Markdown(
            f"# 🔍 PDF AI & Plagiarism Auditor v{__version__}\n"
            "Kéo-thả file **PDF tiếng Việt** để sàng lọc dấu hiệu AI (3 lớp) & Đạo văn (3 tầng). "
            "Kết quả mang tính **tham khảo hỗ trợ rà soát**, không thay thế đánh giá chuyên môn."
        )

        with gr.Row():
            with gr.Column(scale=1):
                pdf_input = gr.File(
                    label="📄 File PDF cần kiểm tra (bắt buộc)",
                    file_types=[".pdf"],
                    file_count="single",
                )
                ref_input = gr.File(
                    label="📚 Tài liệu tham khảo đối chiếu (.pdf, .docx, .txt — tùy chọn)",
                    file_types=[".pdf", ".txt", ".docx"],
                    file_count="multiple",
                )
            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ Tùy chọn nhanh")
                exclude_quotes = gr.Checkbox(value=True, label="Loại trừ trích dẫn trong ngoặc kép (“...”)")
                exclude_references = gr.Checkbox(value=True, label="Loại trừ mục Tài liệu tham khảo / Phụ lục")
                sentence_drilldown = gr.Checkbox(value=True, label="Soi chi tiết câu nghi AI & gợi ý chỉnh sửa")
                enable_web_check = gr.Checkbox(
                    value=False,
                    label="🌐 Bật quét nguồn Internet (gửi câu trích lên DuckDuckGo/Wikipedia VN)",
                )
                with gr.Accordion("Tùy chỉnh nâng cao", open=False):
                    min_words = gr.Slider(20, 120, value=40, step=5, label="Số từ tối thiểu mỗi đoạn văn")
                    semantic_threshold = gr.Slider(0.65, 0.95, value=0.85, step=0.01, label="Ngưỡng Cosine BGE-M3 (Paraphrase)")
                    web_max_queries = gr.Slider(5, 50, value=25, step=5, label="Số câu tối đa quét Internet (Tầng 4C)")
                    batch_size = gr.Slider(2, 32, value=8, step=2, label="Batch size (BGE-M3)")
                    mock_ai = gr.Checkbox(value=False, label="Chế độ giả lập nhanh (--mock-ai, không dùng GPU)")

                run_btn = gr.Button("🚀 Bắt đầu Sàng lọc PDF", variant="primary", size="lg")

        summary_out = gr.Markdown()

        with gr.Tabs():
            with gr.Tab("🌐 Xem trực tiếp Dashboard báo cáo"):
                html_preview = gr.HTML()
            with gr.Tab("📥 Tải về các tệp báo cáo"):
                with gr.Row():
                    zip_out = gr.File(label="📦 Gói đầy đủ (.zip)")
                    pdf_out = gr.File(label="📕 PDF tô màu 5 lớp (_annotated.pdf)")
                with gr.Row():
                    html_out = gr.File(label="🌐 Dashboard HTML (_report.html)")
                    csv_out = gr.File(label="📊 Bảng điểm Excel (_report.csv)")
                    json_out = gr.File(label="🧾 Dữ liệu JSON (_report.json)")

        run_btn.click(
            fn=run_ui_audit,
            inputs=[
                pdf_input,
                ref_input,
                enable_web_check,
                exclude_quotes,
                exclude_references,
                sentence_drilldown,
                min_words,
                semantic_threshold,
                web_max_queries,
                batch_size,
                mock_ai,
            ],
            outputs=[
                summary_out,
                html_preview,
                zip_out,
                pdf_out,
                html_out,
                csv_out,
                json_out,
            ],
        )

    return app


def launch_ui(
    share: bool = False,
    server_name: str = "127.0.0.1",
    server_port: Optional[int] = None,
) -> None:
    """Khởi chạy giao diện Web Gradio."""
    app = create_app()
    app.queue().launch(
        share=share,
        server_name=server_name,
        server_port=server_port,
        show_error=True,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Điểm khởi chạy CLI `pdf-auditor-ui`."""
    parser = argparse.ArgumentParser(
        prog="pdf-auditor-ui",
        description=f"Giao diện Web kéo-thả cho PDF AI & Plagiarism Auditor v{__version__}.",
    )
    parser.add_argument("--share", action="store_true", help="Tạo link chia sẻ công khai Gradio (hữu ích trên Colab).")
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ lắng nghe (mặc định: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=None, help="Cổng chạy web (mặc định: tự chọn).")
    args = parser.parse_args(argv)
    launch_ui(share=args.share, server_name=args.host, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
