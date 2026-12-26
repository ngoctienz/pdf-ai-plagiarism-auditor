"""Kiểm thử preset độ nhạy, hiệu chuẩn, benchmark nâng cấp và benchmark đạo văn."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from pdf_auditor.ai_detectors.calibration import compute_ensemble_metrics
from pdf_auditor.ai_detectors.ensemble import (
    _apply_sentence_signal,
    _finalize_level,
    run_ai_detectors,
)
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
    assert screening.ai_high_threshold == 75.0  # giữ ngưỡng đỏ để bảo vệ precision
    assert screening.shrinkage_k == 15.0
    assert screening.allow_low_confidence_medium is True
    assert screening.sentence_drilldown_min_prob == 40.0

    strict = AuditConfig(pdf_path="x.pdf", sensitivity="strict")
    assert strict.ai_high_threshold == 80.0
    assert strict.ai_medium_threshold == 62.0
    assert strict.allow_low_confidence_medium is False

    # Tùy chỉnh tường minh không bị preset ghi đè
    custom = AuditConfig(pdf_path="x.pdf", sensitivity="screening", ai_medium_threshold=57.0)
    assert custom.ai_medium_threshold == 57.0

    with pytest.raises(ValueError):
        AuditConfig(pdf_path="x.pdf", sensitivity="turbo")


def test_config_validation_new_fields():
    with pytest.raises(ValueError):
        AuditConfig(pdf_path="x.pdf", shrinkage_k=0)
    with pytest.raises(ValueError):
        AuditConfig(pdf_path="x.pdf", fastdetect_window_agg="median")
    with pytest.raises(ValueError):
        AuditConfig(pdf_path="x.pdf", sentence_drilldown_min_prob=120)


def test_cli_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--sensitivity" in out and "--window-agg" in out


def test_cli_sensitivity_and_window_flags():
    cfg = parse_args(["--pdf", "x.pdf", "--sensitivity", "screening"])
    assert cfg.sensitivity == "screening"
    assert cfg.ai_medium_threshold == 45.0
    assert cfg.allow_low_confidence_medium is True

    cfg2 = parse_args(["--pdf", "x.pdf", "--window-agg", "p75", "--sentence-signal"])
    assert cfg2.fastdetect_window_agg == "p75"
    assert cfg2.use_sentence_signal is True
    assert cfg2.sensitivity == "balanced"

    # Truyền tường minh ngưỡng drilldown vẫn có hiệu lực cùng preset
    cfg3 = parse_args(["--pdf", "x.pdf", "--sensitivity", "screening", "--drilldown-min-prob", "50"])
    assert cfg3.sentence_drilldown_min_prob == 50.0


# ---------------------------------------------------------------- calibration


def test_shrinkage_k_controls_length_penalty():
    base = AuditConfig(pdf_path="x.pdf", shrinkage_k=20.0)
    strong = AuditConfig(pdf_path="x.pdf", shrinkage_k=120.0)
    *_, ens_soft, _, _, level_soft = compute_ensemble_metrics(0.80, 2.6, 70.0, base, effective_words=60)  # type: ignore[misc]
    *_, ens_strong, _, _, _ = compute_ensemble_metrics(0.80, 2.6, 70.0, strong, effective_words=60)  # type: ignore[misc]
    assert ens_strong < ens_soft
    # Không có từ hiệu dụng vẫn về trung tính
    _, _, ens_zero, *_ = compute_ensemble_metrics(0.75, 2.8, 99.0, base, effective_words=0)
    assert ens_zero < 60.0


def test_low_confidence_medium_guardrails():
    strict = AuditConfig(pdf_path="x.pdf", sensitivity="strict")
    screening = AuditConfig(pdf_path="x.pdf", sensitivity="screening")
    assert _finalize_level("medium", "low", strict) == "insufficient"
    assert _finalize_level("high", "low", strict) == "insufficient"
    assert _finalize_level("medium", "low", screening) == "medium"
    # Đoạn tin cậy thấp KHÔNG BAO GIỜ lên đỏ, kể cả ở chế độ sàng lọc
    assert _finalize_level("high", "low", screening) == "medium"
    assert _finalize_level("high", "high", screening) == "high"


def test_sentence_signal_boost_only_yellow():
    cfg_on = AuditConfig(pdf_path="x.pdf", use_sentence_signal=True)
    cfg_off = AuditConfig(pdf_path="x.pdf", use_sentence_signal=False)
    para = ParagraphResult(page_num=1, para_index=1, text="x", word_count=120, bbox=(0, 0, 1, 1))
    para.ensemble_ai_prob = 45.0
    para.ai_level = "low"
    para.sentence_ai_mean = 78.0
    para.sentence_ai_max = 90.0
    para.sentence_ai_ratio_high = 0.7

    para_off = ParagraphResult(page_num=1, para_index=1, text="x", word_count=120, bbox=(0, 0, 1, 1))
    para_off.ensemble_ai_prob = 45.0
    para_off.ai_level = "low"
    para_off.sentence_ai_mean = 78.0
    para_off.sentence_ai_max = 90.0
    para_off.sentence_ai_ratio_high = 0.7
    _apply_sentence_signal(para_off, cfg_off)
    assert para_off.ai_level == "low"

    _apply_sentence_signal(para, cfg_on)
    assert para.ai_level == "medium"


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


# ---------------------------------------------------------------- fit_calibration


def test_fit_calibration_recovers_weights_and_improves_logloss(tmp_path):
    fit_mod = _load_script("fit_cal_mod_test", "fit_calibration.py")
    import random

    rng = random.Random(11)
    rows = []
    for i in range(160):
        y = i % 2
        wc = rng.choice([100, 200, 300])
        rows.append({
            "label": y,
            "domain": "synthetic",
            "word_count": wc,
            "bino_raw": round(rng.gauss(0.83 if y else 0.97, 0.03), 4),
            "fastdetect_raw": round(rng.gauss(2.1 if y else 0.9, 0.25), 4),
            "stylometry_prob": round(rng.gauss(75 if y else 45, 12), 1),
        })
    path = tmp_path / "scores.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    loaded = fit_mod.load_score_rows(str(path))
    result = fit_mod.fit_calibration(loaded, seed=5, k_grid=(10.0, 40.0, 80.0), n_boot=30)
    assert 0.85 <= result["suggested_binoculars_calibration"]["midpoint"] <= 0.95
    weights = result["suggested_ensemble_weights"]
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-3)
    assert weights["binoculars"] > 0 and weights["fastdetect"] > 0
    fitted_ll = result["holdout_metrics"]["fitted_pipeline"]["log_loss"]
    default_ll = result["holdout_metrics"]["default_pipeline"]["log_loss"]
    assert fitted_ll <= default_ll + 0.02
    assert result["holdout_metrics"]["fitted_pipeline"]["auroc"] >= 0.9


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
