"""Chấm điểm AI một đoạn văn bằng hồi quy logistic trên tổ hợp tín hiệu đã đo.

Thay cho ensemble trọng số cố định + biểu quyết 3 lớp, điểm cuối cùng là một mô hình
tuyến tính gồm 12 tín hiệu: 6 tín hiệu của chính đoạn văn và 6 tín hiệu của khối ngữ cảnh
(110–280 từ quanh đoạn). Lý do: từng lớp riêng lẻ chỉ đạt AUROC ~0,87–0,91 ở cấp đoạn
40–150 từ, trong khi tổ hợp này đạt ~0,96 trên dữ liệu kiểm chứng chéo (xem README).

Tín hiệu đầu vào (`xppl`, `llr`, `fd_base`, `fd_ins`, `fd_sea`, `stylo`) được tính ở
`pdf_auditor.ai_detectors.neural` và `stylometry_layer`; hệ số nằm ở `coefficients.py`.
Module này thuần Python (không NumPy/PyTorch) để chạy được ở mọi bản cài đặt và trong CI.
"""

from __future__ import annotations

import math
from typing import Dict, List, NamedTuple, Optional, Sequence

from .coefficients import AI_MODELS


class AIScore(NamedTuple):
    prob: float  # xác suất AI % [0..100]
    logit: float  # điểm z trước sigmoid (dùng để tự hiệu chuẩn)
    pattern: str  # bộ hệ số đã dùng (vd "full12")


# Thứ tự ưu tiên theo phạm vi tín hiệu đang có.
_WITH_CTX: Sequence[str] = ("full12", "full10")
_OWN_ONLY: Sequence[str] = ("own6", "own5")
_CTX_ONLY: Sequence[str] = ("ctx6", "ctx5")

NEURAL_SIGNALS = ("xppl", "llr", "fd_base", "fd_ins")


def _pattern_order(own: bool, ctx: bool) -> Sequence[str]:
    if own and ctx:
        return _WITH_CTX + _OWN_ONLY + _CTX_ONLY
    if own:
        return _OWN_ONLY
    if ctx:
        return _CTX_ONLY
    return ()


def has_neural_signal(signals: Optional[Dict[str, Optional[float]]]) -> bool:
    """Có ít nhất một tín hiệu neural hợp lệ (không tính văn phong)."""
    if not signals:
        return False
    return any(
        signals.get(name) is not None and math.isfinite(float(signals[name]))
        for name in NEURAL_SIGNALS
    )


class AIScorer:
    """Áp dụng bộ hệ số đã khớp; tự chọn mô hình phù hợp với tín hiệu đang có."""

    def __init__(self, models: Optional[Dict[str, Dict[str, List[float]]]] = None) -> None:
        self.models = models if models is not None else AI_MODELS

    @staticmethod
    def logit_of(model: Dict[str, List[float]], values: List[float]) -> float:
        total = float(model["bias"])
        for x, mean, std, weight in zip(values, model["mean"], model["std"], model["weight"]):
            total += float(weight) * (float(x) - float(mean)) / float(std)
        return total

    def patterns(self) -> List[str]:
        return [name for name in _WITH_CTX + _OWN_ONLY + _CTX_ONLY if name in self.models]

    def score(
        self,
        own: Optional[Dict[str, Optional[float]]] = None,
        ctx: Optional[Dict[str, Optional[float]]] = None,
        logit_midpoint: float = 0.0,
        logit_slope: float = 1.0,
    ) -> Optional[AIScore]:
        """Điểm AI của đoạn. Trả `None` khi không đủ tín hiệu để chấm.

        `logit_midpoint` / `logit_slope` dịch/chỉnh thang điểm z (tự hiệu chuẩn, mặc định 0 / 1).
        """
        own = own or {}
        ctx = ctx or {}
        own_ok, ctx_ok = has_neural_signal(own), has_neural_signal(ctx)
        if not self.models or (not own_ok and not ctx_ok):
            return None
        for pattern in _pattern_order(own_ok, ctx_ok):
            model = self.models.get(pattern)
            if not model:
                continue
            values: List[float] = []
            complete = True
            for name in model["features"]:
                source = own if name[:2] == "p_" else ctx if name[:2] == "b_" else None
                if source is None:
                    complete = False
                    break
                raw = source.get(name[2:])
                if raw is None or not math.isfinite(float(raw)):
                    complete = False
                    break
                values.append(float(raw))
            if not complete:
                continue
            logit = self.logit_of(model, values)
            if not math.isfinite(logit):
                continue
            z = max(-30.0, min(30.0, float(logit_slope) * (logit - float(logit_midpoint))))
            prob = round(100.0 / (1.0 + math.exp(-z)), 1)
            return AIScore(prob, logit, pattern)
        return None


def level_from_prob(prob: Optional[float], high_threshold: float, medium_threshold: float) -> str:
    """Mức cảnh báo theo xác suất: high | medium | low | insufficient (chưa có điểm)."""
    if prob is None:
        return "insufficient"
    if prob >= high_threshold:
        return "high"
    if prob >= medium_threshold:
        return "medium"
    return "low"


def page_level_from_probs(
    probs: Sequence[float],
    weights: Sequence[float],
    high_threshold: float,
    medium_threshold: float,
    red_share_threshold: float = 0.15,
) -> str:
    """Mức AI của một trang/tài liệu từ xác suất các đoạn (trọng số = số từ hiệu dụng).

    Trang được tính "cao" khi xác suất trung bình (theo từ) đạt ngưỡng cao; "trung bình" khi
    xác suất trung bình đạt ngưỡng vàng HOẶC có một phần đáng kể (mặc định 15% số từ) nằm
    trong các đoạn đã bị gắn cờ đỏ.
    """
    total = float(sum(max(0.0, w) for w in weights))
    if total <= 0 or not probs:
        return "insufficient"
    mean_prob = sum(p * w for p, w in zip(probs, weights)) / total
    red_words = sum(w for p, w in zip(probs, weights) if p >= high_threshold)
    if mean_prob >= high_threshold:
        return "high"
    if mean_prob >= medium_threshold or red_words / total >= red_share_threshold:
        return "medium"
    return "low"
