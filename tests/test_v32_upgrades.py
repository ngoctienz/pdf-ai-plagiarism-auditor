"""Kiểm thử các nâng cấp độ chính xác & giao diện Web UI ở phiên bản v3.2.0."""

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pymupdf as fitz
import pytest

from pdf_auditor import AuditConfig, __version__, run_pipeline
from pdf_auditor.ai_detectors.ensemble import run_ai_detectors
from pdf_auditor.ai_detectors.stylometry_layer import _extract_logistic_features, compute_stylometry_vn
from pdf_auditor.annotator import _dedupe_quads, locate_text_quads
from pdf_auditor.extractor import extract_pdf
from pdf_auditor.models import PageResult, ParagraphResult
from pdf_auditor.plagiarism.verbatim import _safe_lower, read_reference_file
from pdf_auditor.web_ui import run_ui_audit


def _load_benchmark_module():
    bench_path = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("pdf_auditor_benchmark", bench_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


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


def test_annotator_does_not_highlight_fallback_lines(tmp_path: Path):
    pdf_path = tmp_path / "no_match.pdf"
    doc = fitz.open()
    pg = doc.new_page()
    pg.insert_textbox(fitz.Rect(60, 80, 520, 140), "Văn bản này không khớp với câu cần tìm.", fontsize=11)
    doc.save(str(pdf_path))
    doc.close()

    with fitz.open(str(pdf_path)) as d:
        quads = locate_text_quads(
            d[0],
            "Một câu không tồn tại trong trang PDF này.",
            (50, 70, 530, 150),
            [(60, 80, 520, 100)],
        )
    assert quads == []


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


def test_benchmark_split_keeps_related_documents_together():
    bench = _load_benchmark_module()
    rows = [
        {"text": "human source A", "label": 0, "split_group": "A"},
        {"text": "AI rewrite A", "label": 1, "split_group": "A"},
        {"text": "human source B", "label": 0, "split_group": "B"},
        {"text": "AI rewrite B", "label": 1, "split_group": "B"},
        {"text": "human source C", "label": 0, "split_group": "C"},
        {"text": "AI rewrite C", "label": 1, "split_group": "C"},
        {"text": "human source D", "label": 0, "split_group": "D"},
        {"text": "AI rewrite D", "label": 1, "split_group": "D"},
    ]
    calib, test = bench.stratified_split(rows, [], seed=42)
    calib_groups = {rows[i]["split_group"] for i in calib}
    test_groups = {rows[i]["split_group"] for i in test}
    assert calib_groups and test_groups
    assert calib_groups.isdisjoint(test_groups)
    assert calib == bench.stratified_split(rows, [], seed=42)[0]


def test_benchmark_neural_scorer_fails_loudly_without_torch(monkeypatch):
    bench = _load_benchmark_module()
    monkeypatch.setitem(sys.modules, "torch", None)
    rows = [
        {"text": "Đoạn văn người viết để kiểm thử lỗi thiếu PyTorch.", "label": 0},
        {"text": "Đoạn văn AI viết để kiểm thử lỗi thiếu PyTorch.", "label": 1},
    ]
    for scorer in ("binoculars", "fastdetect", "ensemble"):
        with pytest.raises(RuntimeError):
            bench.score_rows(rows, scorer)


def test_benchmark_fit_sigmoid_1d_recovers_midpoint():
    bench = _load_benchmark_module()
    # Binoculars: thấp = AI (label=1), cao = Người (label=0), midpoint thực ~0.90
    raw_bino = [0.75, 0.78, 0.80, 0.82, 0.85, 0.96, 0.99, 1.02, 1.05, 1.10]
    labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    fitted = bench._fit_sigmoid_1d(raw_bino, labels, higher_is_ai=False)
    assert fitted and 0.85 <= fitted["midpoint"] <= 0.96
    assert fitted["slope"] > 0

    # Fast-DetectGPT: cao = AI (label=1), thấp = Người (label=0), midpoint thực ~1.50
    raw_fd = [0.2, 0.5, 0.8, 1.0, 1.1, 1.9, 2.2, 2.5, 2.8, 3.1]
    labels_fd = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    fitted_fd = bench._fit_sigmoid_1d(raw_fd, labels_fd, higher_is_ai=True)
    assert fitted_fd and 1.2 <= fitted_fd["midpoint"] <= 1.8
    assert fitted_fd["slope"] > 0


def test_short_paragraph_shrinks_by_own_length_not_merged_window():
    short_ai = (
        "Trong bối cảnh chuyển đổi số, giải pháp tối ưu đóng vai trò quan trọng. "
        "Ngoài ra, hệ thống mang lại nhiều lợi ích một cách toàn diện và hiệu quả."
    )
    neighbor = " ".join(["đoạn văn tiếp theo mô tả chi tiết số liệu xưởng sản xuất"] * 4) + "."
    p1 = ParagraphResult(page_num=1, para_index=1, text=short_ai, word_count=len(short_ai.split()), bbox=(0, 0, 100, 100))
    p2 = ParagraphResult(page_num=1, para_index=2, text=neighbor, word_count=len(neighbor.split()), bbox=(0, 110, 100, 210))
    page = PageResult(
        page_num=1,
        page_width=595,
        page_height=842,
        full_text=short_ai + "\n" + neighbor,
        opening_excerpt=short_ai[:80],
        word_count=p1.word_count + p2.word_count,
        is_valid=True,
        paragraphs=[p1, p2],
    )
    run_ai_detectors([page], AuditConfig(pdf_path="x.pdf", mock_ai=True))
    # Đoạn 1 chỉ ~29 từ -> shrinkage phải kéo xác suất Binoculars/FastDetect về gần 50% (không được > 76%)
    assert p1.effective_word_count < 40
    assert p1.bino_ai_prob is not None and p1.bino_ai_prob < 76.0
    assert p1.fastdetect_ai_prob is not None and p1.fastdetect_ai_prob < 76.0


def test_stylometry_logistic_features_invariant_to_pyvi():
    long_text = (
        "Trong bối cảnh chuyển đổi số mạnh mẽ hiện nay, các doanh nghiệp công nghệ đang đầu tư vào hệ thống "
        "phân tích dữ liệu lớn nhằm nâng cao chất lượng dịch vụ khách hàng. Ngoài ra, việc tự động hóa quy trình "
        "vận hành đóng vai trò quan trọng trong việc giảm thiểu chi phí nhân sự và tối ưu hóa nguồn lực. "
        "Bên cạnh đó, đào tạo nhân lực chất lượng cao giúp tổ chức duy trì lợi thế cạnh tranh bền vững. "
        "Nhìn chung, sự kết hợp giữa hạ tầng đám mây và trí tuệ nhân tạo tạo nền tảng vững chắc cho tăng trưởng."
    )
    feats_a = _extract_logistic_features(long_text, 2.0, len(long_text.split()))
    # Giả lập tokenizer kiểu pyvi (nối từ ghép bằng dấu gạch dưới)
    fake_pyvi = lambda s: s.replace("chuyển đổi số", "chuyển_đổi_số").replace("doanh nghiệp", "doanh_nghiệp").replace("trí tuệ nhân tạo", "trí_tuệ_nhân_tạo")
    p_basic = compute_stylometry_vn(long_text, lambda s: s)[0]
    p_pyvi = compute_stylometry_vn(long_text, fake_pyvi)[0]
    # Cả heuristic lẫn logistic đều dùng tokenizer cố định -> sai lệch = 0.0
    assert feats_a == _extract_logistic_features(long_text, 2.0, len(long_text.split()))
    assert p_basic == p_pyvi


def test_two_column_mid_page_wide_table_preserves_exact_order(tmp_path: Path):
    pdf_path = tmp_path / "two_col_mid_table.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    page.insert_textbox(fitz.Rect(45, 45, 550, 85), "TITLE_TOP " + " ".join(["heading"] * 12), fontsize=12)
    page.insert_textbox(fitz.Rect(45, 100, 275, 290), "LEFT_TOP " + " ".join(["alpha"] * 45) + ".", fontsize=10)
    page.insert_textbox(fitz.Rect(315, 100, 550, 290), "RIGHT_TOP " + " ".join(["beta"] * 45) + ".", fontsize=10)
    # Bảng/khối rộng nằm CHÍNH GIỮA trang 2 cột
    page.insert_textbox(fitz.Rect(45, 320, 550, 440), "MID_WIDE_TABLE " + " ".join(["summary"] * 45) + ".", fontsize=10)
    page.insert_textbox(fitz.Rect(45, 470, 275, 680), "LEFT_BOT " + " ".join(["gamma"] * 45) + ".", fontsize=10)
    page.insert_textbox(fitz.Rect(315, 470, 550, 680), "RIGHT_BOT " + " ".join(["delta"] * 45) + ".", fontsize=10)

    doc.save(str(pdf_path))
    doc.close()

    pages = extract_pdf(str(pdf_path), AuditConfig(pdf_path=str(pdf_path), min_words=30))
    assert len(pages) == 1 and pages[0].is_valid
    txt = pages[0].full_text
    order = [txt.index(tok) for tok in ("LEFT_TOP", "RIGHT_TOP", "MID_WIDE_TABLE", "LEFT_BOT", "RIGHT_BOT")]
    assert order == sorted(order)


def test_bullet_list_merged_instead_of_dropping_tail(tmp_path: Path):
    pdf_path = tmp_path / "bullets.pdf"
    doc = fitz.open()
    pg = doc.new_page()
    y = 90
    for i in range(1, 6):
        pg.insert_textbox(
            fitz.Rect(60, y, 520, y + 26),
            f"- Muc so {i} mo ta yeu cau kiem thu chat luong phan mem cua du an.",
            fontsize=11,
        )
        y += 30
    doc.save(str(pdf_path))
    doc.close()

    pages = extract_pdf(str(pdf_path), AuditConfig(pdf_path=str(pdf_path), min_words=40))
    assert len(pages) == 1 and pages[0].is_valid
    assert "Muc so 5" in pages[0].full_text


def test_docx_tabs_tables_headers_footnotes_and_textboxes(tmp_path: Path):
    docx_path = tmp_path / "rich_thesis.docx"
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    mc_ns = "http://schemas.openxmlformats.org/markup-compatibility/2006"

    doc_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<w:document xmlns:w="{w_ns}" xmlns:mc="{mc_ns}"><w:body>'
        f"<w:p><w:r><w:t>Truoc tab</w:t><w:tab/><w:t>sau tab va</w:t><w:br/><w:t>dong moi.</w:t></w:r></w:p>"
        f"<w:tbl><w:tr>"
        f"<w:tc><w:p><w:r><w:t>O bang mot</w:t></w:r></w:p></w:tc>"
        f"<w:tc><w:p><w:r><w:t>O bang hai</w:t></w:r></w:p></w:tc>"
        f"</w:tr></w:tbl>"
        f"<w:p><mc:AlternateContent>"
        f"<mc:Choice><w:txbxContent><w:p><w:r><w:t>Noi dung trong textbox doc nhat.</w:t></w:r></w:p></w:txbxContent></mc:Choice>"
        f"<mc:Fallback><w:txbxContent><w:p><w:r><w:t>Noi dung trong textbox doc nhat.</w:t></w:r></w:p></w:txbxContent></mc:Fallback>"
        f"</mc:AlternateContent></w:p>"
        f"</w:body></w:document>"
    )
    header_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<w:hdr xmlns:w="{w_ns}"><w:p><w:r><w:t>Tieu de dau trang luan van thac si khoa hoc may tinh</w:t></w:r></w:p></w:hdr>'
    )
    footnote_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<w:footnotes xmlns:w="{w_ns}">'
        f'<w:footnote w:type="separator"><w:p><w:r><w:t>---</w:t></w:r></w:p></w:footnote>'
        f'<w:footnote w:id="1"><w:p><w:r><w:t>Chu thich cuoi trang quan trong so mot.</w:t></w:r></w:p></w:footnote>'
        f"</w:footnotes>"
    )
    endnote_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<w:endnotes xmlns:w="{w_ns}">'
        f'<w:endnote w:id="1"><w:p><w:r><w:t>Chu thich cuoi tai lieu quan trong so hai.</w:t></w:r></w:p></w:endnote>'
        f"</w:endnotes>"
    )

    with zipfile.ZipFile(docx_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", doc_xml.encode("utf-8"))
        zf.writestr("word/header1.xml", header_xml.encode("utf-8"))
        zf.writestr("word/footnotes.xml", footnote_xml.encode("utf-8"))
        zf.writestr("word/endnotes.xml", endnote_xml.encode("utf-8"))

    text, _, _ = read_reference_file(docx_path, min_words=5)
    assert "Truoc tab sau tab va dong moi." in text
    assert "Truoc tabsau tab" not in text
    assert "O bang mot | O bang hai" in text
    assert text.count("Noi dung trong textbox doc nhat.") == 1
    assert "Tieu de dau trang luan van" in text
    assert "Chu thich cuoi trang quan trong so mot." in text
    assert "Chu thich cuoi tai lieu quan trong so hai." in text


def test_hf_model_revisions_all_pinned():
    import re
    from pdf_auditor.constants import (
        MODEL_BINOCULARS_OBSERVER,
        MODEL_BINOCULARS_PERFORMER,
        MODEL_EMBEDDING_SEMANTIC,
        MODEL_FASTDETECT_FALLBACK,
        MODEL_FASTDETECT_PRIMARY,
        MODEL_REVISIONS,
    )

    for m in (
        MODEL_BINOCULARS_OBSERVER,
        MODEL_BINOCULARS_PERFORMER,
        MODEL_FASTDETECT_PRIMARY,
        MODEL_FASTDETECT_FALLBACK,
        MODEL_EMBEDDING_SEMANTIC,
    ):
        sha = MODEL_REVISIONS.get(m, "")
        assert re.fullmatch(r"[0-9a-f]{40}", sha), f"Model {m} thiếu revision SHA 40 ký tự"


def test_short_intro_before_bullets_preserved_and_low_confidence(tmp_path: Path):
    from pdf_auditor.text_utils import text_confidence

    pdf_path = tmp_path / "intro_bullets.pdf"
    doc = fitz.open()
    pg = doc.new_page()
    pg.insert_textbox(fitz.Rect(60, 70, 520, 95), "He thong co cac uu diem chinh sau:", fontsize=11)
    y = 100
    for i in range(1, 6):
        pg.insert_textbox(
            fitz.Rect(60, y, 520, y + 26),
            f"- Muc so {i} mo ta yeu cau kiem thu chat luong phan mem cua du an.",
            fontsize=11,
        )
        y += 30
    doc.save(str(pdf_path))
    doc.close()

    pages = extract_pdf(str(pdf_path), AuditConfig(pdf_path=str(pdf_path), min_words=40))
    assert len(pages) == 1 and pages[0].is_valid
    txt = pages[0].paragraphs[0].text
    assert "uu diem chinh sau:" in txt
    assert "\n- Muc so 1" in txt
    assert "Muc so 5" in txt
    conf, reasons = text_confidence(txt)
    assert conf == "low"
    assert any("bullet" in r for r in reasons)


def test_benchmark_partial_ensemble_guard(monkeypatch):
    import types
    import pdf_auditor.ai_detectors.ensemble as ens_mod

    bench = _load_benchmark_module()
    # Giả lập môi trường có torch nhưng thiếu Binoculars (chỉ Fast-DetectGPT trả điểm)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "binoculars", None)

    def _fake_run_ai(pages, cfg):
        for p in pages:
            pa = p.paragraphs[0]
            pa.bino_raw_score = None
            pa.fastdetect_raw_score = 1.8
            pa.fastdetect_ai_prob = 65.0
            pa.stylometry_ai_prob = 55.0
            pa.ensemble_ai_prob = 62.0
            pa.effective_word_count = 100
        return ["Fast-DetectGPT (Fake)", "Stylometry-VN (calibrated)"], "fake-fd"

    monkeypatch.setattr(ens_mod, "run_ai_detectors", _fake_run_ai)
    rows = [
        {"text": "Mau nguoi viet " * 15, "label": 0},
        {"text": "Mau AI viet " * 15, "label": 1},
    ]
    with pytest.raises(RuntimeError, match="binoculars"):
        bench.score_rows(rows, "ensemble", allow_partial_ensemble=False)

    scores, _, missing = bench.score_rows(rows, "ensemble", allow_partial_ensemble=True)
    assert len(scores) == 2
    assert missing == ["binoculars"]


def test_omitted_short_paragraphs_tracked_transparently(tmp_path: Path):
    pdf_path = tmp_path / "with_short.pdf"
    doc = fitz.open()
    pg = doc.new_page()
    pg.insert_textbox(
        fitz.Rect(60, 80, 520, 120),
        "Doan mo dau ngan doc lap chi co muoi lam tu trong trang nay.",
        fontsize=11,
    )
    pg.insert_textbox(
        fitz.Rect(60, 220, 520, 440),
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
    summary = res["summary"]
    assert summary.valid_pages_count == 1
    assert summary.omitted_short_paragraphs == 1
    assert summary.omitted_short_words >= 10


def test_bge_revision_typeerror_prints_warning(monkeypatch, capsys):
    import types
    import numpy as np
    from pdf_auditor.plagiarism.semantic import run_semantic_bge_layer

    class _FakeST:
        def __init__(self, model_name, device="cpu"):
            self.model_name = model_name

        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 4), dtype=np.float32)

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=_FakeST))
    p1 = ParagraphResult(page_num=1, para_index=1, text="word " * 50, word_count=50, bbox=(0, 0, 100, 100))
    page = PageResult(
        page_num=1, page_width=595, page_height=842, full_text=p1.text, opening_excerpt=p1.text[:50],
        word_count=50, is_valid=True, paragraphs=[p1],
    )
    run_semantic_bge_layer(
        [page], "external", [{"label": "r.txt", "text": "word " * 50}],
        AuditConfig(pdf_path="x.pdf", mock_ai=False, device="cpu"),
    )
    out = capsys.readouterr().out
    assert "revision=" in out and "không tái lập" in out
