"""Hiệu chuẩn xác suất (calibration) và tổng hợp biểu quyết Ensemble 3 lớp AI."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from ..models import AuditConfig


def binoculars_score_to_prob(score: float, midpoint: float = 0.91, slope: float = 18.0) -> float:
    """Chuyển đổi điểm Binoculars (thấp = AI hơn) sang xác suất AI % [0..100]."""
    x = max(-30.0, min(30.0, slope * (score - midpoint)))
    return round(100.0 / (1.0 + math.exp(x)), 1)


def fastdetect_score_to_prob(score: float, midpoint: float = 1.45, slope: float = 1.8) -> float:
    """Chuyển đổi điểm Fast-DetectGPT (cao = AI hơn) sang xác suất AI % [0..100]."""
    x = max(-30.0, min(30.0, -slope * (score - midpoint)))
    return round(100.0 / (1.0 + math.exp(x)), 1)


def _shrink_to_neutral(prob: float, effective_words: Optional[int], k: float = 40.0) -> float:
    """Kéo xác suất neural về 50% khi văn ngắn (phân phối điểm rộng, dễ dương tính giả).

    Nghiên cứu hiệu chuẩn theo độ dài cho thấy ngưỡng đặt trên văn dài gây
    FPR tăng mạnh ở văn ngắn; shrinkage là cách hiệu chuẩn mềm tương đương.
    `k` càng lớn thì kéo về trung tính càng mạnh (mặc định 40, có thể fit bằng
    `benchmarks/fit_calibration.py`). Văn bản có 0 từ hiệu dụng (toàn bộ bị che)
    không mang bằng chứng -> trả 50%.
    """
    if effective_words is None or effective_words >= 300:
        return prob
    if effective_words <= 0:
        return 50.0
    k = max(1e-6, float(k))
    factor = effective_words / (effective_words + k)
    return round(50.0 + (prob - 50.0) * factor, 1)


def compute_ensemble_from_probs(
    bino_prob: Optional[float],
    fd_prob: Optional[float],
    stylo_prob: Optional[float],
    config: AuditConfig,
) -> Tuple[Optional[float], Optional[float], float, int, int, str]:
    """Tổng hợp Ensemble từ 3 xác suất AI ĐÃ hiệu chuẩn (thang 0..100).

    Dùng chung cho cấp đoạn (sau khi chuyển điểm thô + shrinkage) và cấp trang
    (trung bình có trọng số xác suất các đoạn — không hiệu chuẩn lại lần 2).
    """
    weighted_parts: List[Tuple[float, float]] = []
    votes, active, strong_single = 0, 0, False
    neural_votes, neural_active = 0, 0

    if bino_prob is not None:
        weighted_parts.append((bino_prob, 0.45))
        active += 1
        neural_active += 1
        if bino_prob >= config.bino_vote_prob:
            votes += 1
            neural_votes += 1
        if bino_prob >= config.bino_strong_prob:
            strong_single = True

    if fd_prob is not None:
        weighted_parts.append((fd_prob, 0.40))
        active += 1
        neural_active += 1
        if fd_prob >= config.fastdetect_vote_prob:
            votes += 1
            neural_votes += 1
        if fd_prob >= config.fastdetect_strong_prob:
            strong_single = True

    if stylo_prob is not None:
        weighted_parts.append((stylo_prob, 0.15))
        active += 1
        if stylo_prob >= config.stylometry_vote_prob:
            votes += 1
        # Stylometry chỉ đóng góp 15% và hiệu chuẩn trên miền khác: không cho
        # một mình nó đẩy mức "trung bình" khi cả 2 lớp neural đều thấp.

    if not weighted_parts:
        return bino_prob, fd_prob, 0.0, 0, 0, "insufficient"

    ensemble = round(sum(p * w for p, w in weighted_parts) / sum(w for _, w in weighted_parts), 1)
    min_votes_high = 2 if active >= 2 else 1
    # Partial neural coverage is not calibrated; retain its score only as diagnostic evidence.
    if neural_active < 2:
        level = "insufficient"
    # Mức "cao" cần ít nhất một lớp neural đồng thuận: heuristic văn phong
    # đơn độc (khi không có GPU/model) không đủ căn cứ gắn cờ đỏ.
    elif (
        ensemble >= config.ai_high_threshold
        and votes >= min_votes_high
        and neural_votes >= 1
    ):
        level = "high"
    elif ensemble >= config.ai_medium_threshold or strong_single:
        level = "medium"
    else:
        level = "low"

    return bino_prob, fd_prob, ensemble, votes, active, level


def compute_ensemble_metrics(
    bino_raw: Optional[float],
    fastdetect_raw: Optional[float],
    stylo_prob: Optional[float],
    config: AuditConfig,
    effective_words: Optional[int] = None,
    shrink_k: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float], float, int, int, str]:
    """
    Tổng hợp xác suất AI từ 3 lớp độc lập theo trọng số:
      - Lớp 1 Binoculars     : 45%
      - Lớp 2 Fast-DetectGPT : 40%
      - Lớp 3 Stylometry-VN  : 15%

    Phân mức cảnh báo:
      - high   (Đỏ)  : ensemble >= 75% VÀ >= 2/3 lớp đồng thuận báo động
      - medium (Vàng): ensemble >= 55% HOẶC ít nhất 1 lớp neural báo động mạnh
      - low    (An toàn)
    """
    k = config.shrinkage_k if shrink_k is None else shrink_k
    bino_prob = (
        _shrink_to_neutral(
            binoculars_score_to_prob(bino_raw, config.bino_midpoint, config.bino_slope),
            effective_words,
            k,
        )
        if bino_raw is not None
        else None
    )
    fd_prob = (
        _shrink_to_neutral(
            fastdetect_score_to_prob(fastdetect_raw, config.fastdetect_midpoint, config.fastdetect_slope),
            effective_words,
            k,
        )
        if fastdetect_raw is not None
        else None
    )
    return compute_ensemble_from_probs(bino_prob, fd_prob, stylo_prob, config)
