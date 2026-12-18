"""Kiểm thử end-to-end toàn bộ pipeline từ PDF thực -> PDF tô màu, HTML Dashboard, CSV & JSON."""

import csv
import os
import subprocess
import sys
from pathlib import Path

import pymupdf as fitz

from pdf_auditor import AuditConfig, run_pipeline


def _create_sample_pdf(pdf_path: Path) -> None:
    doc = fitz.open()

    # Trang 1: Trang bìa (sẽ tự động bị loại trừ)
    p1 = doc.new_page()
    p1.insert_text((72, 120), "UNIVERSITY OF TECHNOLOGY", fontsize=14)
    p1.insert_text((72, 160), "FACULTY OF COMPUTER SCIENCE", fontsize=14)
    p1.insert_text((72, 220), "BACHELOR THESIS REPORT", fontsize=16)
    p1.insert_text((72, 260), "Supervisor: Dr. Nguyen Van A", fontsize=12)
    p1.insert_text((72, 290), "Student: Tran Van B", fontsize=12)

    # Trang 2: Đoạn nghi AI cao (chứa nhiều cụm nối đặc trưng AI) + Đoạn copy nguyên văn từ tài liệu tham khảo
    p2 = doc.new_page()
    ai_para = (
        "Furthermore, modern digital transformation plays a crucial role in optimizing enterprise workflows "
        "in a comprehensive manner across multiple departments and operational units. Moreover, it is worth noting "
        "that automated analytics pipelines deliver consistent scalability, predictable governance, and measurable "
        "productivity improvements throughout the entire organization. Furthermore, integrating intelligent "
        "decision-support tools enables leadership teams to streamline complex reporting cycles while maintaining "
        "high reliability standards across distributed environments. In conclusion, adopting a comprehensive cloud "
        "architecture plays a crucial role in ensuring long-term operational resilience for organizations seeking "
        "sustainable competitive advantages in rapidly evolving global markets."
    )
    copied_para = (
        "Kien truc xu ly du lieu phan tan cho phep he thong mo rong theo chieu ngang tren nhieu nut tinh toan "
        "doc lap ma khong lam giam do tin cay hay gay nghen co chai bo nho trong qua trinh luu tru lau dai. "
        "Moi nut duoc dong bo trang thai dinh ky thong qua giao thuc dong thuan phan tan chiu loi cao "
        "va co kha nang tu dong phuc hoi khi xay ra su co mat ket noi mang cuc bo."
    )
    p2.insert_textbox(fitz.Rect(60, 80, 530, 300), ai_para, fontsize=11)
    p2.insert_textbox(fitz.Rect(60, 320, 530, 540), copied_para, fontsize=11)

    # Trang 3: Nội dung viết tự nhiên
    p3 = doc.new_page()
    human_para = (
        "Trong dot khao sat tai ba xuong co khi o Hai Phong thang truoc, chung toi ghi nhan thoi gian cho "
        "may cat CNC trung binh len toi 18 phut moi ca. Nguyen nhan khong nam o phan cung ma do quy trinh "
        "ban giao ban ve giay bi chong cheo giua to thiet ke va kho vat tu. Khi nhom thu nghiem quet ma QR "
        "truc tiep tai ban gia cong, ty le sai lech phoi giam tu 7.4 phan tram xuong con 1.9 phan tram sau hai tuan."
    )
    p3.insert_textbox(fitz.Rect(60, 80, 530, 320), human_para, fontsize=11)

    # Trang 4: Tài liệu tham khảo (sẽ tự động bị loại trừ)
    p4 = doc.new_page()
    p4.insert_text((72, 100), "REFERENCES", fontsize=14)
    p4.insert_textbox(
        fitz.Rect(60, 140, 530, 400),
        "[1] Nguyen Van A (2024). Distributed Systems in Practice. Technical Press.\n"
        "[2] Tran Thi B (2025). Vietnamese Natural Language Processing. Journal of Computing.\n" * 6,
        fontsize=11,
    )

    doc.save(str(pdf_path))
    doc.close()


def test_full_pipeline_mock_mode_and_cli(tmp_path: Path):
    pdf_path = tmp_path / "sample_thesis.pdf"
    ref_dir = tmp_path / "refs"
    out_dir = tmp_path / "out"
    ref_dir.mkdir()
    _create_sample_pdf(pdf_path)

    # Tạo 1 file tham khảo trùng nguyên văn với đoạn 2 trang 2
    (ref_dir / "source_doc.txt").write_text(
        "Tai lieu goc ghi nhan: Kien truc xu ly du lieu phan tan cho phep he thong mo rong theo chieu ngang "
        "tren nhieu nut tinh toan doc lap ma khong lam giam do tin cay hay gay nghen co chai bo nho trong qua trinh luu tru lau dai. "
        "Moi nut duoc dong bo trang thai dinh ky thong qua giao thuc dong thuan phan tan chiu loi cao.",
        encoding="utf-8",
    )

    cfg = AuditConfig(
        pdf_path=str(pdf_path),
        ref_dir=str(ref_dir),
        out_dir=str(out_dir),
        min_words=30,
        enable_web_check=False,
        mock_ai=True,
    )
    res = run_pipeline(cfg)
    summary = res["summary"]

    assert summary.total_pdf_pages == 4
    assert summary.valid_pages_count == 2
    assert summary.skipped_pages_count == 2
    assert summary.total_paragraphs >= 3
    assert summary.high_ai_paragraphs >= 1
    assert summary.plagiarized_paragraphs >= 1

    ann_pdf = Path(res["annotated_pdf"])
    html_report = Path(res["html_report"])
    csv_report = Path(res["csv_report"])
    json_report = Path(res["json_report"])
    assert ann_pdf.is_file() and ann_pdf.stat().st_size > 1000
    assert html_report.is_file()
    assert csv_report.is_file()
    assert json_report.is_file()

    # Xác minh PDF có highlight annotations (cả AI & Đạo văn)
    with fitz.open(str(ann_pdf)) as out_doc:
        total_annots = sum(len(list(pg.annots() or [])) for pg in out_doc)
    assert total_annots >= 2

    # Xác minh HTML Dashboard hợp lệ
    html_content = html_report.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_content
    assert "sample_thesis.pdf" in html_content
    assert "filterButtons" in html_content

    # Xác minh CSV có đủ header và dòng dữ liệu
    with open(csv_report, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0][0] == "Cap_do"
    assert len(rows) >= 5

    # Xác minh gọi qua CLI `python -m pdf_auditor`
    cli_out = tmp_path / "cli_out"
    env = os.environ.copy()
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pdf_auditor",
            "--pdf",
            str(pdf_path),
            "--out-dir",
            str(cli_out),
            "--min-words",
            "30",
            "--mock-ai",
            "--no-web-check",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert (cli_out / "sample_thesis_report.html").is_file()
