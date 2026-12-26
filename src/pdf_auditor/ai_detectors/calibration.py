"""Chuyển điểm thô từng lớp sang xác suất AI % (để HIỂN THỊ và giải thích trong báo cáo).

Mức cảnh báo (đỏ/vàng) KHÔNG còn suy ra từ các xác suất riêng lẻ này: chúng do mô hình tổng hợp
trong `ai_detectors/scorer.py` quyết định. Các hàm ở đây chỉ phục vụ cột "Binoculars",
"Fast-DetectGPT" của báo cáo và các script hiệu chuẩn trong `benchmarks/`.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

from ..models import AuditConfig


def binoculars_score_to_prob(score: float, midpoint: float = 0.91, slope: float = 18.0) -> float:
    """Chuyển đổi điểm Binoculars (thấp = AI hơn) sang xác suất AI % [0..100]."""
    x = max(-30.0, min(30.0, slope * (score - midpoint)))
    return round(100.0 / (1.0 + math.exp(x)), 1)


def fastdetect_score_to_prob(score: float, midpoint: float = 1.45, slope: float = 1.8) -> float:
    """Chuyển đổi điểm Fast-DetectGPT (cao = AI hơn) sang xác suất AI % [0..100]."""
    x = max(-30.0, min(30.0, -slope * (score - midpoint)))
    return round(100.0 / (1.0 + math.exp(x)), 1)


def logit_to_prob(logit: float, midpoint: float = 0.0, slope: float = 1.0) -> float:
    """Điểm z của mô hình tổng hợp -> xác suất AI % (tự hiệu chuẩn dịch/chỉnh thang qua midpoint/slope)."""
    z = max(-30.0, min(30.0, float(slope) * (float(logit) - float(midpoint))))
    return round(100.0 / (1.0 + math.exp(-z)), 1)


def layer_probs(
    signals: Optional[Dict[str, Optional[float]]], config: AuditConfig
) -> Tuple[Optional[float], Optional[float]]:
    """Xác suất hiển thị của hai lớp neural từ tín hiệu của riêng một văn bản.

    Binoculars lấy theo `xppl`, Fast-DetectGPT lấy theo `fd_base` (model base — cùng thang với
    `fastdetect_midpoint`). Thiếu tín hiệu thì trả `None` ở vị trí tương ứng.
    """
    if not signals:
        return None, None
    xppl, fd = signals.get("xppl"), signals.get("fd_base")
    bino = (
        binoculars_score_to_prob(float(xppl), config.bino_midpoint, config.bino_slope)
        if xppl is not None and math.isfinite(float(xppl))
        else None
    )
    fast = (
        fastdetect_score_to_prob(float(fd), config.fastdetect_midpoint, config.fastdetect_slope)
        if fd is not None and math.isfinite(float(fd))
        else None
    )
    return bino, fast
