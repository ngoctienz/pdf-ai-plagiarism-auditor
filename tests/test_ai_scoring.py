"""Kiểm thử hiệu chuẩn xác suất AI, Stylometry tiếng Việt và biểu quyết Ensemble."""

from pdf_auditor.ai_detectors import (
    binoculars_score_to_prob,
    build_edit_suggestions,
    compute_ensemble_metrics,
    compute_stylometry_vn,
    fastdetect_score_to_prob,
)
from pdf_auditor.models import AuditConfig, ParagraphResult


def test_calibration_monotonicity():
    # Binoculars: điểm càng thấp -> xác suất AI càng cao
    assert binoculars_score_to_prob(0.75) > binoculars_score_to_prob(0.91) > binoculars_score_to_prob(1.10)
    assert 45.0 <= binoculars_score_to_prob(0.91) <= 55.0

    # Fast-DetectGPT: điểm càng cao -> xác suất AI càng cao
    assert fastdetect_score_to_prob(2.8) > fastdetect_score_to_prob(1.45) > fastdetect_score_to_prob(0.2)
    assert 45.0 <= fastdetect_score_to_prob(1.45) <= 55.0


def test_ensemble_high_medium_low_levels():
    cfg = AuditConfig(pdf_path="dummy.pdf")

    _, _, ens_hi, votes_hi, active_hi, lvl_hi = compute_ensemble_metrics(0.75, 2.8, 82.0, cfg)
    assert active_hi == 3
    assert votes_hi >= 2
    assert ens_hi >= 75.0
    assert lvl_hi == "high"

    _, _, ens_med, _, _, lvl_med = compute_ensemble_metrics(0.86, 1.55, 58.0, cfg)
    assert 55.0 <= ens_med < 75.0
    assert lvl_med == "medium"

    _, _, ens_low, votes_low, _, lvl_low = compute_ensemble_metrics(1.12, 0.2, 22.0, cfg)
    assert votes_low == 0
    assert ens_low < 40.0
    assert lvl_low == "low"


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
