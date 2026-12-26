"""Kiểm thử mô hình chấm AI tổng hợp (scorer), dựng khối ngữ cảnh, Fast-DetectGPT và Stylometry."""

import math

import pytest

from pdf_auditor.ai_detectors import (
    AIScorer,
    binoculars_score_to_prob,
    build_blocks,
    build_edit_suggestions,
    compute_stylometry_vn,
    fastdetect_score_to_prob,
    level_from_prob,
)
from pdf_auditor.ai_detectors.fastdetect_layer import fast_detect_from_token_stats
from pdf_auditor.ai_detectors.scorer import page_level_from_probs
from pdf_auditor.models import AuditConfig, PageResult, ParagraphResult


def _model(names, weights, bias=0.0):
    return {
        "features": names,
        "mean": [0.0] * len(names),
        "std": [1.0] * len(names),
        "weight": list(weights),
        "bias": bias,
    }


# Bộ hệ số giả lập: z = 1,9 - (tổng các tín hiệu xppl đã dùng); xppl thấp = AI.
MODELS = {
    "full12": _model(["p_xppl", "b_xppl"], [-1.0, -1.0], 1.9),
    "full10": _model(["p_xppl", "b_xppl"], [-1.0, -1.0], 1.9),
    "own6": _model(["p_xppl"], [-2.0], 1.9),
    "own5": _model(["p_xppl"], [-2.0], 1.9),
    "ctx6": _model(["b_xppl"], [-2.0], 1.9),
    "ctx5": _model(["b_xppl"], [-2.0], 1.9),
}


def test_calibration_monotonicity():
    # Binoculars: điểm càng thấp -> xác suất AI càng cao
    assert binoculars_score_to_prob(0.75) > binoculars_score_to_prob(0.91) > binoculars_score_to_prob(1.10)
    assert 45.0 <= binoculars_score_to_prob(0.91) <= 55.0

    # Fast-DetectGPT: điểm càng cao -> xác suất AI càng cao
    assert fastdetect_score_to_prob(2.8) > fastdetect_score_to_prob(1.45) > fastdetect_score_to_prob(0.2)
    assert 45.0 <= fastdetect_score_to_prob(1.45) <= 55.0


def test_scorer_combines_paragraph_and_block():
    scorer = AIScorer(MODELS)
    own = {"xppl": 0.9, "llr": 1.0, "fd_base": 1.0, "fd_ins": 1.0, "fd_sea": 1.0, "stylo": 80.0}
    ctx = {"xppl": 0.9, "llr": 1.0, "fd_base": 1.0, "fd_ins": 1.0, "fd_sea": 1.0, "stylo": 80.0}
    score = scorer.score(own, ctx)
    assert score is not None and score.pattern == "full12"
    assert score.logit == pytest.approx(0.1) and score.prob == pytest.approx(52.5, abs=0.1)


def test_scorer_falls_back_to_available_scope():
    scorer = AIScorer(MODELS)
    own = {"xppl": 0.9}
    # Không có khối ngữ cảnh -> chỉ dùng tín hiệu riêng đoạn
    only_own = scorer.score(own, None)
    assert only_own is not None and only_own.pattern == "own6"
    assert only_own.logit == pytest.approx(0.1)
    # Đoạn quá ngắn không chấm riêng -> chỉ dùng khối
    only_ctx = scorer.score(None, own)
    assert only_ctx is not None and only_ctx.pattern == "ctx6"


def test_scorer_needs_a_neural_signal():
    scorer = AIScorer(MODELS)
    # Chỉ có văn phong (không PyTorch/model): không đủ căn cứ chấm AI
    assert scorer.score({"stylo": 99.0}, {"stylo": 99.0}) is None
    assert scorer.score(None, None) is None
    assert AIScorer({}).score({"xppl": 0.8}, {"xppl": 0.8}) is None


def test_scorer_skips_pattern_with_missing_or_invalid_feature():
    scorer = AIScorer(MODELS)
    # p_xppl không hợp lệ -> full12 và own6 đều thiếu -> phải dùng khối
    score = scorer.score({"xppl": float("nan")}, {"xppl": 0.7})
    assert score is not None and score.pattern == "ctx6"
    assert scorer.score({"xppl": None}, None) is None


def test_scorer_logit_shift_rescales_probability():
    scorer = AIScorer(MODELS)
    own = {"xppl": 0.9}
    assert scorer.score(own, None, logit_midpoint=0.1).prob == pytest.approx(50.0, abs=0.1)
    steep = scorer.score(own, None, logit_slope=4.0)
    assert steep.prob == pytest.approx(59.9, abs=0.1)


def test_level_from_prob():
    assert level_from_prob(None, 85.0, 60.0) == "insufficient"
    assert level_from_prob(85.0, 85.0, 60.0) == "high"
    assert level_from_prob(59.9, 85.0, 60.0) == "low"
    assert level_from_prob(60.0, 85.0, 60.0) == "medium"


def test_page_level_uses_mean_and_red_share():
    # Trang phần lớn là người (điểm thấp), chỉ 1 đoạn đỏ ~17% số từ -> trung bình, không cao
    probs = [95.0, 5.0, 5.0, 5.0, 5.0]
    weights = [100.0, 100.0, 100.0, 100.0, 100.0]
    assert page_level_from_probs(probs, weights, 85.0, 60.0) == "medium"
    assert page_level_from_probs(probs, [40.0] + [150.0] * 4, 85.0, 60.0) == "low"
    assert page_level_from_probs([90.0] * 4, [100.0] * 4, 85.0, 60.0) == "high"
    assert page_level_from_probs([30.0], [100.0], 85.0, 60.0) == "low"
    assert page_level_from_probs([], [], 85.0, 60.0) == "insufficient"


def _page(paragraphs, page_num=1):
    paras = [
        ParagraphResult(page_num=page_num, para_index=i + 1, text=text, word_count=len(text.split()),
                        bbox=(0, 0, 10, 10), effective_word_count=len(text.split()))
        for i, text in enumerate(paragraphs)
    ]
    return PageResult(page_num=page_num, page_width=595, page_height=842, full_text="\n".join(paragraphs),
                      opening_excerpt=paragraphs[0][:40], word_count=sum(p.word_count for p in paras),
                      is_valid=True, paragraphs=paras)


def _words(n, seed=0):
    return " ".join(f"từ{i + seed}" for i in range(n))


def test_build_blocks_groups_neighbouring_paragraphs():
    page = _page([_words(60, 0), _words(60, 100), _words(60, 200)])
    own = {(1, i + 1): pa.text for i, pa in enumerate(page.paragraphs)}
    blocks, para_blocks = build_blocks([page], own, AuditConfig(pdf_path="x.pdf"))
    # 3 đoạn 60 từ (180 từ) gộp thành đúng 1 khối nằm trong khoảng 110-280 từ
    assert len(blocks) == 1 and blocks[0].words == 180
    assert all(para_blocks[(1, i)] == [0] for i in (1, 2, 3))


def test_build_blocks_closes_at_structural_paragraph_and_length_cap():
    table = "MSSV CHAR(10) PK NOT NULL HoTen NVARCHAR(100) NOT NULL NgaySinh DATE DiemTB REAL"
    page = _page([_words(60, 0), table, _words(60, 100), _words(60, 200), _words(60, 300), _words(60, 400)])
    own = {(1, i + 1): pa.text for i, pa in enumerate(page.paragraphs)}
    blocks, para_blocks = build_blocks([page], own, AuditConfig(pdf_path="x.pdf"))
    # Bảng là ranh giới: đoạn 1 đứng một mình (60 từ); các đoạn sau gộp 2-2 (mỗi khối >= 110 từ)
    assert [b.words for b in blocks] == [60, 120, 120]
    assert para_blocks[(1, 1)] == [0] and para_blocks.get((1, 2), []) == []
    assert para_blocks[(1, 3)] == [1] and para_blocks[(1, 5)] == [2]


def test_build_blocks_splits_long_paragraph_by_sentences():
    long_para = " ".join(f"Câu thứ {i} của một đoạn rất dài cần được chia nhỏ theo ranh giới câu." for i in range(30))
    page = _page([long_para])
    own = {(1, 1): long_para}
    blocks, para_blocks = build_blocks([page], own, AuditConfig(pdf_path="x.pdf"))
    assert len(blocks) >= 2 and all(b.words <= 280 for b in blocks)
    assert all(b.split for b in blocks) and para_blocks[(1, 1)] == list(range(len(blocks)))


def test_build_blocks_merges_short_tail_into_previous_block():
    page = _page([_words(120, 0), _words(60, 500)])
    own = {(1, i + 1): pa.text for i, pa in enumerate(page.paragraphs)}
    blocks, para_blocks = build_blocks([page], own, AuditConfig(pdf_path="x.pdf"))
    # Đoạn 1 đủ dài -> khối riêng; đuôi 60 từ quá ngắn -> gộp vào khối liền trước
    assert len(blocks) == 1 and blocks[0].words == 180
    assert para_blocks[(1, 1)] == [0] and para_blocks[(1, 2)] == [0]


def test_fast_detect_from_token_stats_matches_window_formula():
    n = 60
    ll = [0.5] * n
    mu = [0.0] * n
    var = [1.0] * n
    expected = (0.5 * n) / math.sqrt(n) * math.sqrt(128 / 60)
    assert fast_detect_from_token_stats(ll, mu, var, 128) == pytest.approx(expected, abs=1e-3)
    # Văn dài hơn cửa sổ: trung bình các cửa sổ (cùng độ lệch -> cùng điểm)
    assert fast_detect_from_token_stats([0.5] * 200, [0.0] * 200, [1.0] * 200, 128) == pytest.approx(
        64 / math.sqrt(128), abs=1e-3
    )
    assert fast_detect_from_token_stats([], [], [], 128) == 0.0
    assert fast_detect_from_token_stats([1.0] * 3, [0.0] * 3, [1.0] * 3, 128) == 0.0
    # Điểm AI cao hơn điểm người với cùng số token
    human = fast_detect_from_token_stats([-0.5] * 80, [0.0] * 80, [1.0] * 80, 128)
    ai = fast_detect_from_token_stats([2.0] * 80, [0.0] * 80, [1.0] * 80, 128)
    assert ai > human


def test_stylometry_and_edit_suggestions():
    ai_like_text = (
        "Trong bối cảnh chuyển đổi số, giải pháp tối ưu đóng vai trò quan trọng trong doanh nghiệp. "
        "Ngoài ra, hệ thống mang lại nhiều lợi ích một cách toàn diện và một cách hiệu quả. "
        "Bên cạnh đó, có thể thấy rằng nền tảng vững chắc góp phần nâng cao năng suất lao động."
    )
    prob, std_l, ttr, hits, cliches = compute_stylometry_vn(ai_like_text, lambda s: s)
    assert prob > 55.0
    assert hits >= 5
    assert "trong bối cảnh" in cliches

    para = ParagraphResult(
        page_num=1,
        para_index=1,
        text=ai_like_text,
        word_count=50,
        bbox=(0, 0, 100, 100),
        ai_level="high",
        bino_ai_prob=88.0,
        burstiness_std=std_l,
        ttr_value=ttr,
        matched_cliches=cliches,
    )
    tips = build_edit_suggestions(para)
    assert len(tips) >= 2


def test_shipped_coefficients_detect_ai_and_spare_human_text():
    """Hệ số giao kèm (coefficients.py) phải có đủ 6 bộ và chấm đúng chiều ở mọi phạm vi tín hiệu."""
    from pdf_auditor.ai_detectors.coefficients import AI_MODELS

    assert set(AI_MODELS) == {"full12", "full10", "own6", "own5", "ctx6", "ctx5"}
    # Giá trị gần trung bình đo được của từng lớp (xppl thấp + llr cao + Fast-DetectGPT cao = AI).
    ai = {"xppl": 0.80, "llr": 1.05, "fd_base": 2.5, "fd_ins": 1.5, "fd_sea": 2.8, "stylo": 70.0}
    human = {"xppl": 0.95, "llr": 0.98, "fd_base": 0.8, "fd_ins": -0.6, "fd_sea": 0.9, "stylo": 25.0}

    def without_sea(signals):
        return {name: value for name, value in signals.items() if name != "fd_sea"}

    scorer = AIScorer(AI_MODELS)
    cases = (
        ("full12", ai, ai),
        ("full10", without_sea(ai), without_sea(ai)),
        ("own6", ai, None),
        ("own5", without_sea(ai), None),
        ("ctx6", None, ai),
        ("ctx5", None, without_sea(ai)),
    )
    for pattern, own_ai, ctx_ai in cases:
        own_hu = None if own_ai is None else {k: human[k] for k in own_ai}
        ctx_hu = None if ctx_ai is None else {k: human[k] for k in ctx_ai}
        score_ai, score_hu = scorer.score(own_ai, ctx_ai), scorer.score(own_hu, ctx_hu)
        assert score_ai.pattern == pattern and score_hu.pattern == pattern
        assert score_ai.prob > 90.0, pattern
        assert score_hu.prob < 40.0, pattern


def test_signal_extraction_scores_calibration_texts_and_survives_calibration_errors(monkeypatch):
    """Hồi quy: tự hiệu chuẩn nhận tuple (văn bản, nhãn) — nhãn không được truyền vào tokenizer,
    và lỗi hiệu chuẩn không được làm sập phần chấm điểm chính."""
    torch = pytest.importorskip("torch")
    from pdf_auditor.ai_detectors import neural

    seen = []

    def fake_pair(observer, performer, tokenizer, text, device, *args):
        seen.append(text)
        return {"xppl": 0.9, "llr": 1.0, "fd_base": 1.0, "fd_ins": 1.0}

    monkeypatch.setattr(neural, "load_causal_lm", lambda name, device: (torch.nn.Linear(1, 1), object()))
    monkeypatch.setattr(neural, "pair_signals", fake_pair)
    monkeypatch.setattr(neural, "_release", lambda: None)
    cfg = AuditConfig(pdf_path="x.pdf", fastdetect_model="none")
    run = neural.run_signal_extraction(["đoạn một", "đoạn hai"], cfg, "cpu", calib=[("mẫu người", 0), ("mẫu AI", 1)])
    assert run.pair_ok and set(run.pair) == {"đoạn một", "đoạn hai"}
    assert seen[:2] == ["đoạn một", "đoạn hai"] and seen[2:] == ["mẫu người", "mẫu AI"]
    assert len(run.calib) == 2

    def flaky_pair(observer, performer, tokenizer, text, device, *args):
        if text.startswith("mẫu"):
            raise RuntimeError("mẫu hiệu chuẩn hỏng")
        return {"xppl": 0.9}

    monkeypatch.setattr(neural, "pair_signals", flaky_pair)
    run = neural.run_signal_extraction(["đoạn một"], cfg, "cpu", calib=[("mẫu hỏng", 0)])
    assert run.pair_ok and run.pair == {"đoạn một": {"xppl": 0.9}} and run.calib == []
