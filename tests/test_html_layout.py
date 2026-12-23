"""Kiểm thử hồi quy bố cục Dashboard HTML: không để khối KPI đè lên banner cảnh báo."""

import re
from pathlib import Path

import pymupdf as fitz

from pdf_auditor import AuditConfig, run_pipeline
from pdf_auditor.reporting.assets import DASHBOARD_CSS


def test_main_does_not_use_negative_margin_to_overlap_disclaimer():
    # Lỗi cũ: `.main { margin-top:-22px }` kéo khối KPI lên đè chữ banner disclaimer phía trên.
    assert re.search(r"\.main\s*\{[^}]*margin-top\s*:\s*-", DASHBOARD_CSS) is None
    assert re.search(r"\.main\s*\{[^}]*margin-top\s*:\s*14px", DASHBOARD_CSS) is not None


def test_generated_html_keeps_disclaimer_above_kpi_without_overlap(tmp_path: Path):
    pdf_path = tmp_path / "sample.pdf"
    doc = fitz.open()
    pg = doc.new_page()
    pg.insert_textbox(
        fitz.Rect(60, 80, 520, 360),
        "Trong dot khao sat tai ba xuong co khi o Hai Phong thang truoc, chung toi ghi nhan thoi gian cho "
        "may cat CNC trung binh len toi 18 phut moi ca. Nguyen nhan khong nam o phan cung ma do quy trinh "
        "ban giao ban ve giay bi chong cheo giua to thiet ke va kho vat tu. Khi nhom thu nghiem quet ma QR "
        "truc tiep tai ban gia cong, ty le sai lech phoi giam xuong con 1.9 phan tram sau hai tuan.",
        fontsize=11,
    )
    doc.save(str(pdf_path))
    doc.close()

    res = run_pipeline(
        AuditConfig(pdf_path=str(pdf_path), out_dir=str(tmp_path / "out"), min_words=40, mock_ai=True)
    )
    html = Path(res["html_report"]).read_text(encoding="utf-8")

    # Banner cảnh báo phải nằm TRƯỚC khối KPI trong DOM và không bị margin âm kéo chồng.
    assert html.index('class="disclaimer"') < html.index('class="kpi-grid"')
    assert html.index('class="disclaimer"') < html.index('<main class="container main">')
    assert "margin-top:-22px" not in html