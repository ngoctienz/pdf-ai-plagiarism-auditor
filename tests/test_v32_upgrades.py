"""Kiểm thử các nâng cấp độ chính xác & giao diện Web UI ở phiên bản v3.2.0."""

import json
import zipfile
from pathlib import Path

import pymupdf as fitz

from pdf_auditor import AuditConfig, __version__, run_pipeline
from pdf_auditor.annotator import _dedupe_quads, locate_text_quads
from pdf_auditor.extractor import extract_pdf
from pdf_auditor.plagiarism.verbatim import _safe_lower, read_reference_file
from pdf_auditor.web_ui import run_ui_audit


def _create_docx(path: Path, paragraphs: list[str]) -> None:
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml.encode("utf-8"))


def test_two_column_pdf_reading_order(tmp_path: Path):
    pdf_path = tmp_path / "two_col.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    # Banner trên cùng
    page.insert_textbox(fitz.Rect(50, 50, 545, 90), "RESEARCH PAPER TITLE ACROSS TWO COLUMNS", fontsize=13)

    # Cột trái (2 đoạn rõ ràng)
    left_1 = "LEFT_ONE " + " ".join(["alpha"] * 45) + "."
    left_2 = "LEFT_TWO " + " ".join(["beta"] * 45) + "."
    # Cột phải (2 đoạn rõ ràng nằm cùng cao độ Y với cột trái)
    right_1 = "RIGHT_ONE " + " ".join(["gamma"] * 45) + "."
    right_2 = "RIGHT_TWO " + " ".join(["delta"] * 45) + "."

    page.insert_textbox(fitz.Rect(45, 110, 280, 320), left_1, fontsize=10)
    page.insert_textbox(fitz.Rect(45, 350, 280, 560), left_2, fontsize=10)
    page.insert_textbox(fitz.Rect(315, 110, 550, 320), right_1, fontsize=10)
    page.insert_textbox(fitz.Rect(315, 350, 550, 560), right_2, fontsize=10)

    doc.save(str(pdf_path))
    doc.close()

    pages = extract_pdf(str(pdf_path), AuditConfig(pdf_path=str(pdf_path), min_words=30))
    assert len(pages) == 1 and pages[0].is_valid
    joined = pages[0].full_text
    assert joined.index("LEFT_ONE") < joined.index("LEFT_TWO") < joined.index("RIGHT_ONE") < joined.index("RIGHT_TWO")


def test_docx_reference_reading_and_verbatim_matching(tmp_path: Path):
    shared = (
        "Kien truc xu ly du lieu phan tan cho phep he thong mo rong theo chieu ngang tren nhieu nut tinh toan "
        "doc lap ma khong lam giam do tin cay hay gay nghen co chai bo nho trong qua trinh luu tru lau dai."
    )
    ref_dir = tmp_path / "refs"
    ref_dir.mkdir()
    docx_path = ref_dir / "sample_ref.docx"
    _create_docx(docx_path, [f"Tai lieu tham khao goc ghi nhan: {shared} Ket thuc doan trich."])

    text, offsets, chunks = read_reference_file(docx_path, min_words=20)
    assert offsets == []
    assert "Kien truc xu ly du lieu phan tan" in text
    assert len(chunks) >= 1

    # Tạo PDF chứa đoạn copy y nguyên từ file .docx
    pdf_path = tmp_path / "target.pdf"
    doc = fitz.open()
    pg = doc.new_page()
    pg.insert_textbox(
        fitz.Rect(60, 80, 530, 360),
        f"Phan mo dau bai bao cao sinh vien. {shared} "
        "Ngoai ra nhom thuc nghiem cung bo sung them nhieu chi so do luong thuc te tai phong lab.",
        fontsize=11,
    )
    doc.save(str(pdf_path))
    doc.close()

    events: list[tuple[float, str]] = []
    res = run_pipeline(
        AuditConfig(
            pdf_path=str(pdf_path),
            ref_dir=str(ref_dir),
            out_dir=str(tmp_path / "out"),
            min_words=30,
            mock_ai=True,
        ),
        progress_callback=lambda r, m: events.append((r, m)),
    )
    assert res["summary"].ref_files_count == 1
    assert res["summary"].plagiarized_paragraphs >= 1
    assert events and events[0][0] < events[-1][0] == 1.0

    # Kiểm tra báo cáo JSON có cấu trúc
    json_path = Path(res["json_report"])
    assert json_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == __version__
    assert payload["summary"]["plagiarized_paragraphs"] >= 1
    assert len(payload["pages"]) == 1


def test_safe_lower_preserves_exact_length():
    sample = "Hệ thống kiểm tra (v3.2): AI & Đạo văn — tiếng Việt, 100%!"
    assert len(_safe_lower(sample)) == len(sample)


def test_annotator_quads_deduplicated(tmp_path: Path):
    pdf_path = tmp_path / "hl.pdf"
    doc = fitz.open()
    pg = doc.new_page()
    text = "He thong sang loc van ban tieng Viet phat hien dau hieu AI va dao van mot cach chinh xac."
    pg.insert_textbox(fitz.Rect(60, 80, 520, 220), text, fontsize=11)
    doc.save(str(pdf_path))
    doc.close()

    with fitz.open(str(pdf_path)) as d:
        q1 = locate_text_quads(d[0], text, (50, 70, 530, 230))
        assert len(q1) >= 1
        assert len(_dedupe_quads(q1 + q1)) == len(q1)


def test_web_ui_handler_end_to_end(tmp_path: Path):
    pdf_path = tmp_path / "ui_sample.pdf"
    doc = fitz.open()
    pg = doc.new_page()
    pg.insert_textbox(
        fitz.Rect(60, 80, 530, 360),
        "Trong dot khao sat tai ba xuong co khi o Hai Phong thang truoc, chung toi ghi nhan thoi gian cho "
        "may cat CNC trung binh len toi 18 phut moi ca. Nguyen nhan khong nam o phan cung ma do quy trinh "
        "ban giao ban ve giay bi chong cheo giua to thiet ke va kho vat tu. Khi nhom thu nghiem quet ma QR "
        "truc tiep tai ban gia cong, ty le sai lech phoi giam xuong con 1.9 phan tram sau hai tuan.",
        fontsize=11,
    )
    doc.save(str(pdf_path))
    doc.close()

    summary_md, preview_html, zip_p, pdf_p, html_p, csv_p, json_p = run_ui_audit(
        pdf_file=str(pdf_path),
        ref_files=None,
        enable_web_check=False,
        exclude_quotes=True,
        exclude_references=True,
        enable_sentence_drilldown=True,
        min_words=30,
        semantic_threshold=0.85,
        web_max_queries=10,
        batch_size=8,
        mock_ai=True,
    )
    assert "ui_sample.pdf" in summary_md
    assert "<iframe" in preview_html and "srcdoc=" in preview_html
    for fp in (zip_p, pdf_p, html_p, csv_p, json_p):
        assert fp and Path(fp).is_file()
    with zipfile.ZipFile(zip_p, "r") as zf:
        names = set(zf.namelist())
    assert {
        "ui_sample_annotated.pdf",
        "ui_sample_report.html",
        "ui_sample_report.csv",
        "ui_sample_report.json",
    }.issubset(names)
