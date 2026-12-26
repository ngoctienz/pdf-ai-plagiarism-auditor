"""Kiểm thử hồi quy cho các sửa đổi v3.0.1 (trích dẫn, KPI, riêng tư, bảo mật)."""

import sys

import pytest

from pdf_auditor.ai_detectors import compute_ensemble_metrics, compute_stylometry_vn
from pdf_auditor.ai_detectors.ensemble import run_ai_detectors
from pdf_auditor.cli import parse_args
from pdf_auditor.models import AuditConfig, PageResult, ParagraphResult
from pdf_auditor.plagiarism.semantic import run_semantic_bge_layer
from pdf_auditor.reporting.csv_report import _safe_cell
from pdf_auditor.reporting.html_report import _safe_href, _semantic_label

QUOTED = (
    '"Furthermore, it is worth noting that this comprehensive approach plays a crucial '
    "role in modern systems. Moreover, in conclusion, comprehensive automation plays "
    'a crucial role furthermore moreover comprehensive furthermore moreover."'
)
NORMAL = (
    "The field survey in Hai Phong last month recorded waiting times at three "
    "workshops. Operators said the delay came from paper drawings moving between "
    "design and storage. After QR scanning started at the bench, defects fell "
    "from seven percent to two percent within two weeks of use."
)


def _page(texts):
    paras = [
        ParagraphResult(page_num=1, para_index=i + 1, text=t, word_count=len(t.split()),
                        bbox=(0, 0, 100, 100))
        for i, t in enumerate(texts)
    ]
    return PageResult(page_num=1, page_width=595, page_height=842, full_text="\n".join(texts),
                      opening_excerpt=texts[0][:80], word_count=sum(p.word_count for p in paras),
                      is_valid=True, paragraphs=paras)


def test_quoted_passage_excluded_from_ai_scoring():
    page = _page([QUOTED, NORMAL])
    cfg = AuditConfig(pdf_path="x.pdf", mock_ai=True, exclude_quotes=True)
    run_ai_detectors([page], cfg)
    quoted_para = page.paragraphs[0]
    # Toàn bộ nội dung nằm trong ngoặc kép -> không còn gì để chấm, không gắn cờ đỏ.
    assert quoted_para.ai_level != "high"
    assert quoted_para.cliche_hits == 0
    assert page.bino_raw_score == page.paragraphs[1].bino_raw_score


def test_quoted_passage_scored_when_exclusion_off():
    page = _page([QUOTED, NORMAL])
    cfg = AuditConfig(pdf_path="x.pdf", mock_ai=True, exclude_quotes=False)
    run_ai_detectors([page], cfg)
    # Điểm ensemble được shrink trung thực theo độ dài thật của chính đoạn (32 từ)
    # và độ tin cậy thấp nên chỉ ở mức trung bình, không gắn cờ đỏ.
    assert page.paragraphs[0].ensemble_ai_prob >= 60
    assert page.paragraphs[0].confidence == "low"
    assert page.paragraphs[0].ai_level == "medium"  # tin cậy thấp: tối đa vàng, không đỏ


def test_quoted_passage_excluded_from_semantic_layer():
    ref = [{"label": "ref.txt", "text": QUOTED.strip('"')}]
    page = _page([QUOTED])
    page2 = _page([NORMAL])
    page2.page_num = 2
    for pa in page2.paragraphs:
        pa.page_num = 2
    cfg = AuditConfig(pdf_path="x.pdf", mock_ai=True, exclude_quotes=True)
    run_semantic_bge_layer([page, page2], "external", ref, cfg)
    assert not page.paragraphs[0].is_paraphrased


def test_stylometry_formal_human_vietnamese_below_vote():
    text = (
        "Nhìn chung, kết quả khảo sát cho thấy sinh viên năm cuối dành nhiều thời gian "
        "cho thực tập hơn sinh viên năm ba. Bên cạnh đó, nhóm có người hướng dẫn cố "
        "định thường nộp báo cáo đúng hạn hơn. Điều này cho thấy vai trò của việc theo "
        "dõi tiến độ, không chỉ ở khâu chấm điểm mà còn trong quá trình làm việc. "
        "Ngoài ra, một số trường hợp ngoại lệ xuất hiện khi đề tài thay đổi giữa chừng."
    )
    prob, *_ = compute_stylometry_vn(text, lambda s: s)
    assert prob < 65.0  # dưới ngưỡng vote của lớp stylometry


def test_high_level_requires_neural_vote():
    cfg = AuditConfig(pdf_path="x.pdf")
    # Chỉ stylometry (không neural) dù điểm rất cao cũng không gắn cờ đỏ.
    _, _, ens, votes, active, level = compute_ensemble_metrics(None, None, 99.0, cfg)
    assert active == 1 and level == "insufficient"
    _, _, _, _, no_active, no_active_level = compute_ensemble_metrics(None, None, None, cfg)
    assert no_active == 0 and no_active_level == "insufficient"
    # Một lớp neural và stylometry cũng không được giả làm ensemble đầy đủ.
    _, _, _, _, partial_active, partial_level = compute_ensemble_metrics(0.75, None, 99.0, cfg)
    assert partial_active == 2 and partial_level == "insufficient"
    # Có đủ hai lớp neural đồng thuận thì mới lên mức cao.
    *_, level2 = compute_ensemble_metrics(0.75, 2.8, 82.0, cfg)
    assert level2 == "high"


def test_missing_torch_degrades_to_stylometry(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch -> ImportError
    page = _page([NORMAL])
    cfg = AuditConfig(pdf_path="x.pdf", mock_ai=False)
    active, fd_model = run_ai_detectors([page], cfg)
    assert fd_model == "unavailable"
    assert page.paragraphs[0].stylometry_ai_prob is not None
    assert page.paragraphs[0].ai_level != "high"


def test_empty_reference_directory_warns_and_runs_self_check(tmp_path, capsys):
    from pdf_auditor.plagiarism import run_plagiarism_check

    page = _page([NORMAL])
    empty_refs = tmp_path / "empty_refs"
    empty_refs.mkdir()
    mode, *_ = run_plagiarism_check(
        [page], str(empty_refs), AuditConfig(pdf_path="x.pdf", mock_ai=True)
    )
    assert mode == "self"
    assert "chuyển sang chế độ đối chiếu nội bộ" in capsys.readouterr().out


def test_missing_reference_directory_still_fails(tmp_path):
    from pdf_auditor.plagiarism import run_plagiarism_check

    page = _page([NORMAL])
    with pytest.raises(ValueError, match="không tồn tại"):
        run_plagiarism_check(
            [page], str(tmp_path / "missing"), AuditConfig(pdf_path="x.pdf")
        )


def test_skipped_ai_is_reported_as_insufficient():
    page = _page([NORMAL])
    run_ai_detectors([page], AuditConfig(pdf_path="x.pdf", skip_ai=True))
    assert page.ai_level == "insufficient"
    assert page.paragraphs[0].ai_level == "insufficient"
    assert page.paragraphs[0].confidence_reasons == ["Đã bỏ qua bước kiểm tra AI"]


def test_web_check_is_opt_in():
    assert AuditConfig(pdf_path="x.pdf").enable_web_check is False
    assert parse_args(["--pdf", "x.pdf"]).enable_web_check is False
    assert parse_args(["--pdf", "x.pdf", "--web-check"]).enable_web_check is True
    assert parse_args(["--pdf", "x.pdf", "--no-web-check"]).enable_web_check is False


def test_config_validation():
    with pytest.raises(ValueError):
        AuditConfig(pdf_path="x.pdf", semantic_threshold=1.5)
    with pytest.raises(ValueError):
        AuditConfig(pdf_path="x.pdf", min_words=0)
    with pytest.raises(ValueError):
        AuditConfig(pdf_path="x.pdf", device="tpu")
    with pytest.raises(SystemExit):
        parse_args(["--pdf", "x.pdf", "--semantic-threshold", "2"])


def test_csv_formula_and_href_guards():
    assert _safe_cell("=2+2") == "'=2+2"
    assert _safe_cell("@SUM(A1)") == "'@SUM(A1)"
    assert _safe_cell("bình thường") == "bình thường"
    assert _safe_cell(3.5) == 3.5
    assert _safe_href("javascript:alert(1)") == "#"
    assert _safe_href("https://example.com/a?b=1") == "https://example.com/a?b=1"
    assert _semantic_label("tfidf-fallback") == "TF-IDF dự phòng"
    assert _semantic_label("BAAI/bge-m3") == "BGE-M3"
