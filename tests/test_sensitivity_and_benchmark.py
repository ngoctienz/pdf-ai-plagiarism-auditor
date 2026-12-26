"""Kiểm thử preset độ nhạy, CLI, benchmark và khớp mô hình AI."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from pdf_auditor.ai_detectors.ensemble import _finalize_level, run_ai_detectors
from pdf_auditor.ai_detectors.fastdetect_layer import aggregate_window_scores
from pdf_auditor.cli import parse_args
from pdf_auditor.models import AuditConfig, PageResult, ParagraphResult


def _load_script(name: str, filename: str):
    path = Path(__file__).resolve().parents[1] / "benchmarks" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- presets / CLI


def test_sensitivity_presets_and_custom_override():
    screening = AuditConfig(pdf_path="x.pdf", sensitivity="screening")
    assert screening.ai_medium_threshold == 45.0
    assert screening.ai_high_threshold == 80.0
    assert screening.allow_low_confidence_medium is True
    assert screening.sentence_drilldown_min_prob == 45.0

    strict = AuditConfig(pdf_path="x.pdf", sensitivity="strict")
    assert strict.ai_high_threshold == 92.0
    assert strict.ai_medium_threshold == 70.0
    assert strict.allow_low_confidence_medium is False

    # Tùy chỉnh tường minh không bị preset ghi đè
    custom = AuditConfig(pdf_path="x.pdf", sensitivity="screening", ai_medium_threshold=57.0)
    assert custom.ai_medium_threshold == 57.0

    with pytest.raises(ValueError):
        AuditConfig(pdf_path="x.pdf", sensitivity="turbo")


def test_config_validation_new_fields():
    with pytest.raises(ValueError):
        AuditConfig(pdf_path="x.pdf", ai_logit_slope=0)
    with pytest.raises(ValueError):
        AuditConfig(pdf_path="x.pdf", semantic_candidate_threshold=0.9)  # > semantic_threshold
    with pytest.raises(ValueError):
        AuditConfig(pdf_path="x.pdf", ai_block_min_words=500)  # > ai_block_max_words
    with pytest.raises(ValueError):
        AuditConfig(pdf_path="x.pdf", sentence_drilldown_min_prob=120)
    with pytest.raises(ValueError):
        AuditConfig(pdf_path="x.pdf", ai_medium_threshold=95, ai_high_threshold=85)


def test_cli_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--sensitivity" in out and "--ai-high" in out and "--auto-calibrate" in out


def test_cli_sensitivity_and_model_flags():
    cfg = parse_args(["--pdf", "x.pdf", "--sensitivity", "screening"])
    assert cfg.sensitivity == "screening"
    assert cfg.ai_medium_threshold == 45.0
    assert cfg.allow_low_confidence_medium is True

    cfg2 = parse_args(
        ["--pdf", "x.pdf", "--fd-model", "none", "--bino-observer", "org/base", "--auto-calibrate",
         "--ai-high", "90", "--ai-medium", "65", "--no-sentence-drilldown"]
    )
    assert cfg2.fastdetect_model == "none"
    assert cfg2.bino_observer_model == "org/base"
    assert cfg2.auto_calibrate is True
    assert cfg2.ai_high_threshold == 90.0 and cfg2.ai_medium_threshold == 65.0
    assert cfg2.enable_sentence_drilldown is False
    assert cfg2.sensitivity == "balanced"

    # Truyền tường minh ngưỡng drilldown vẫn có hiệu lực cùng preset
    cfg3 = parse_args(["--pdf", "x.pdf", "--sensitivity", "screening", "--drilldown-min-prob", "50"])
    assert cfg3.sentence_drilldown_min_prob == 50.0


# ---------------------------------------------------------------- guardrails


def test_low_confidence_medium_guardrails():
    strict = AuditConfig(pdf_path="x.pdf", sensitivity="strict")
    screening = AuditConfig(pdf_path="x.pdf", sensitivity="screening")
    assert _finalize_level("medium", "low", strict) == "insufficient"
    assert _finalize_level("high", "low", strict) == "insufficient"
    assert _finalize_level("medium", "low", screening) == "medium"
    # Đoạn tin cậy thấp KHÔNG BAO GIỜ lên đỏ, kể cả ở chế độ sàng lọc
    assert _finalize_level("high", "low", screening) == "medium"
    assert _finalize_level("high", "high", screening) == "high"


def test_aggregate_window_scores_variants():
    vals = [0.2, 0.5, 1.0, 3.0]
    assert aggregate_window_scores(vals, "mean") == pytest.approx(1.175)
    assert aggregate_window_scores(vals, "max") == pytest.approx(3.0)
    assert aggregate_window_scores(vals, "p75") > aggregate_window_scores(vals, "mean")
    assert aggregate_window_scores([], "mean") == 0.0
    with pytest.raises(ValueError):
        aggregate_window_scores(vals, "median")


def test_screening_allows_short_ai_paragraph_only_yellow():
    short_ai = (
        "Trong bối cảnh chuyển đổi số, giải pháp tối ưu đóng vai trò quan trọng. "
        "Ngoài ra, nền tảng vững chắc góp phần nâng cao hiệu suất. "
        "Bên cạnh đó, có thể thấy rằng doanh nghiệp cần đổi mới."
    )
    para = ParagraphResult(page_num=1, para_index=1, text=short_ai, word_count=len(short_ai.split()), bbox=(0, 0, 10, 10))
    page = PageResult(
        page_num=1, page_width=595, page_height=842, full_text=short_ai, opening_excerpt=short_ai[:50],
        word_count=para.word_count, is_valid=True, paragraphs=[para],
    )

    # balanced nay cũng cho đoạn ngắn lên tối đa vàng (không đỏ, không insufficient)
    pages_bal = [PageResult(**{**page.__dict__, "paragraphs": [ParagraphResult(**para.__dict__)]})]
    run_ai_detectors(pages_bal, AuditConfig(pdf_path="x.pdf", mock_ai=True))
    assert pages_bal[0].paragraphs[0].confidence == "low"
    assert pages_bal[0].paragraphs[0].ai_level == "medium"

    pages_strict = [PageResult(**{**page.__dict__, "paragraphs": [ParagraphResult(**para.__dict__)]})]
    run_ai_detectors(pages_strict, AuditConfig(pdf_path="x.pdf", mock_ai=True, sensitivity="strict"))
    assert pages_strict[0].paragraphs[0].ai_level == "insufficient"

    pages_scr = [PageResult(**{**page.__dict__, "paragraphs": [ParagraphResult(**para.__dict__)]})]
    run_ai_detectors(pages_scr, AuditConfig(pdf_path="x.pdf", mock_ai=True, sensitivity="screening"))
    assert pages_scr[0].paragraphs[0].ai_level == "medium"
    assert pages_scr[0].ai_level == "medium"


# ---------------------------------------------------------------- benchmark.py


def test_benchmark_auroc_matches_naive_with_ties():
    bench = _load_script("bench_mod_test1", "benchmark.py")
    labels = [0, 1, 1, 0, 1, 0, 1, 1]
    scores = [10.0, 50.0, 50.0, 20.0, 80.0, 10.0, 50.0, 30.0]

    def naive(labels, scores):
        pos = [s for l, s in zip(labels, scores) if l == 1]
        neg = [s for l, s in zip(labels, scores) if l == 0]
        wins = sum(1 for a in pos for b in neg if a > b) + 0.5 * sum(1 for a in pos for b in neg if a == b)
        return wins / (len(pos) * len(neg))

    assert bench.auroc(labels, scores) == pytest.approx(naive(labels, scores))
    ap = bench.average_precision(labels, scores)
    assert 0.5 < ap <= 1.0
    ci = bench.bootstrap_ci(labels, scores, n_boot=40)
    assert len(ci["auroc_ci95"]) == 2 and ci["auroc_ci95"][0] <= ci["auroc_ci95"][1]
    mci = bench.bootstrap_metric_ci(labels, scores, 40.0, n_boot=40)
    assert len(mci["tpr_ci95"]) == 2


def test_benchmark_slices_by_length_and_domain():
    bench = _load_script("bench_mod_test2", "benchmark.py")
    rows = []
    labels, scores = [], []
    for i in range(12):
        long_text = i % 2 == 0
        wc = 300 if long_text else 60
        rows.append({
            "text": " ".join(["từ"] * wc),
            "label": 1 if i < 6 else 0,
            "domain": "thesis" if i < 6 else "news",
        })
        labels.append(1 if i < 6 else 0)
        scores.append(90.0 if i < 6 else 10.0)
    # đảm bảo miền nào cũng có 2 lớp
    rows[6]["domain"] = "thesis"
    len_s = bench.length_slices(rows, labels, scores, {"threshold=50": 50.0})
    assert "<120 từ" in len_s and "300" not in len_s
    assert len_s["<120 từ"]["auroc"] == pytest.approx(1.0)
    assert len_s["<120 từ"]["at_ops"]["threshold=50"]["tpr_recall"] == pytest.approx(1.0)
    dom_s = bench.domain_slices(rows, labels, scores, {})
    assert "thesis" in dom_s and "news" not in dom_s  # news chỉ có 1 lớp


# ---------------------------------------------------------------- fit_ai_model


def test_fit_ai_model_recovers_signal_direction_with_cross_validation(tmp_path):
    fit_mod = _load_script("fit_ai_mod_test", "fit_ai_model.py")
    import random

    rng = random.Random(11)
    rows = []
    for i in range(240):
        y = i % 2
        rows.append(
            fit_mod.signal_row(
                label=y,
                group=f"doc{i // 2}",
                domain="synthetic",
                p_xppl=round(rng.gauss(0.83 if y else 0.97, 0.03), 4),
                p_llr=round(rng.gauss(1.04 if y else 0.99, 0.01), 4),
                p_fd_base=round(rng.gauss(2.1 if y else 0.9, 0.25), 4),
                p_fd_ins=round(rng.gauss(2.0 if y else 0.85, 0.25), 4),
                p_stylo=round(rng.gauss(75 if y else 45, 12), 1),
                b_xppl=round(rng.gauss(0.84 if y else 0.97, 0.03), 4),
                b_llr=round(rng.gauss(1.035 if y else 0.99, 0.01), 4),
                b_fd_base=round(rng.gauss(2.0 if y else 0.95, 0.25), 4),
                b_fd_ins=round(rng.gauss(1.9 if y else 0.9, 0.25), 4),
                b_stylo=round(rng.gauss(74 if y else 46, 12), 1),
            )
        )
    result = fit_mod.fit_models(rows, folds=4, seed=5)
    own = result["models"]["own5"]
    assert own["features"] == ["p_xppl", "p_llr", "p_fd_base", "p_fd_ins", "p_stylo"]
    assert len(own["weight"]) == len(own["mean"]) == len(own["std"]) == 5
    # Hướng hệ số đúng: xppl thấp = AI; các tín hiệu còn lại cao = AI
    assert own["weight"][0] < 0 and all(w > 0 for w in own["weight"][1:])
    assert result["cv_metrics"]["own5"]["auroc"] >= 0.9
    assert "own5" in result["cv_metrics"] and "full10" in result["cv_metrics"]
    source = fit_mod.render_coefficients_module(result)
    assert "AI_MODELS" in source and '"own5"' in source


def test_train_stylometry_script_runs_and_outputs_constants():
    tr_mod = _load_script("train_stylo_mod_test", "train_stylometry.py")
    ai_text = (
        "Trong bối cảnh chuyển đổi số, giải pháp tối ưu đóng vai trò quan trọng trong doanh nghiệp. "
        "Ngoài ra, hệ thống mang lại nhiều lợi ích một cách toàn diện và hiệu quả. "
        "Bên cạnh đó, nền tảng vững chắc góp phần nâng cao năng suất lao động. "
        "Nhìn chung, doanh nghiệp cần chiến lược phát triển phù hợp với xu hướng mới."
    )
    human_texts = [
        "Sáng nay tôi ra chợ sớm. Bà bán cá bảo giá tăng hai nghìn. Tôi mua một cân rồi về nấu canh chua cho cả nhà.",
        "Máy cắt lại kẹt phoi lần thứ ba trong tháng. Anh thợ tháo nắp vệ sinh gần nửa tiếng mới chạy tiếp được lô hàng đầu tiên.",
        "Đội bóng thắng sát nút nhờ bàn thắng phút bù giờ. Khán giả trên khán đài vỡ oà trong sung sướng sau trận đấu căng thẳng.",
    ]
    rows = []
    for i in range(15):
        rows.append({"text": ai_text + f" Đoạn {i}.", "label": 1})
        rows.append({"text": human_texts[i % 3] + f" Ghi chú {i}.", "label": 0})
    result = tr_mod.train_stylometry(rows, iters=60, seed=3)
    assert result["features"] == 13
    const = result["constants"]
    assert len(const["MU"]) == len(const["SD"]) == len(const["W"]) == 13
    assert "threshold=70" in result["operating_points"]


# ---------------------------------------------------------------- plagiarism benchmark


def test_benchmark_plagiarism_seed_dataset_runs():
    plg_mod = _load_script("bench_plag_mod_test", "benchmark_plagiarism.py")
    seed_path = Path(__file__).resolve().parents[1] / "benchmarks" / "plagiarism_seed_pairs.jsonl"
    pairs = plg_mod.load_pairs(str(seed_path))
    assert len(pairs) >= 20
    result = plg_mod.benchmark_plagiarism(pairs, engine="tfidf", n_boot=30)
    assert result["engine"] == "tfidf-fallback"
    for key in ("lexical", "tfidf", "semantic", "hybrid", "snippet"):
        assert key in result["scores"]
    # TF-IDF mạnh trên cặp trùng từ vựng của seed
    assert result["scores"]["tfidf"]["auroc_test"] > 0.8
    assert "semantic_threshold_fpr5" in result["suggested_thresholds"]
    assert "hybrid_threshold_fpr5" in result["suggested_thresholds"]
