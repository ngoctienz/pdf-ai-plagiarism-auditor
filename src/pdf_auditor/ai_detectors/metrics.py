"""Chỉ số nhị phân thuần Python (AUROC, PR-AUC, điểm vận hành) và khớp sigmoid 1D.

Dùng chung cho tự hiệu chuẩn ngưỡng lúc chạy (`autocalibrate.py`) và cho harness
benchmark ngoại trời (`benchmarks/benchmark.py`) để hai phía tính đúng một cách.
"""

from __future__ import annotations

import math
from typing import Dict, List


def fit_sigmoid_1d(
    raw_values: List[float],
    labels: List[int],
    higher_is_ai: bool = True,
) -> Dict[str, float]:
    """Khớp tham số (midpoint, slope) cho hàm sigmoid 1D (Platt scaling) trên tập hiệu chuẩn.

    `higher_is_ai=True` (Fast-DetectGPT): P(AI) = sigmoid(slope * (x - midpoint)).
    `higher_is_ai=False` (Binoculars):     P(AI) = sigmoid(-slope * (x - midpoint)).
    Trả về dict rỗng nếu không đủ mẫu hoặc hai lớp.
    """
    pairs = [(x, y) for x, y in zip(raw_values, labels) if x is not None and math.isfinite(x)]
    if len(pairs) < 6 or len({y for _, y in pairs}) < 2:
        return {}

    xs = [x for x, _ in pairs]
    ys = [float(y) for _, y in pairs]
    mu = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs)) or 1.0
    zs = [(x - mu) / sd for x in xs]

    # Logistic regression với L2 nhẹ: P(y=1) = sigmoid(w * z + b)
    w = 1.0 if higher_is_ai else -1.0
    b = 0.0
    lr = 0.25
    l2 = 1e-2
    n = float(len(zs))
    for _ in range(400):
        gw = 0.0
        gb = 0.0
        for z, y in zip(zs, ys):
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, w * z + b))))
            err = p - y
            gw += err * z
            gb += err
        w -= lr * (gw / n + l2 * w)
        b -= lr * (gb / n)

    # Quy đổi về dạng chuẩn của pdf_auditor:
    # - higher_is_ai=True (Fast-DetectGPT): sigmoid(slope * (x - midpoint))
    # - higher_is_ai=False (Binoculars)   : sigmoid(-slope * (x - midpoint))
    raw_slope = w / sd
    if abs(raw_slope) < 1e-6:
        return {}
    midpoint = mu - (b / w) * sd
    slope = abs(raw_slope)
    return {
        "midpoint": round(midpoint, 4),
        "slope": round(slope, 4),
        "higher_is_ai": higher_is_ai,
    }


def auroc(labels: List[int], scores: List[float]) -> float:
    """AUROC xử lý ties bằng thứ hạng trung bình, O(n log n) (khớp bản đếm cặp O(n²))."""
    n = len(labels)
    if n == 0:
        return float("nan")
    n_pos = sum(1 for l in labels if l == 1)
    n_neg = sum(1 for l in labels if l == 0)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    pairs = sorted(zip(scores, labels), key=lambda t: t[0])
    rank_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def average_precision(labels: List[int], scores: List[float]) -> float:
    """PR-AUC (average precision) xử lý ties theo nhóm ngưỡng."""
    n_pos = sum(1 for l in labels if l == 1)
    if n_pos == 0:
        return float("nan")
    order = sorted(zip(scores, labels), key=lambda t: -t[0])
    tp, fp = 0, 0
    ap = 0.0
    prev_recall = 0.0
    i = 0
    n = len(order)
    while i < n:
        thr = order[i][0]
        while i < n and order[i][0] == thr:
            if order[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        recall = tp / n_pos
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return ap


def metrics_at(labels: List[int], scores: List[float], threshold: float) -> Dict[str, float]:
    tp = sum(1 for l, s in zip(labels, scores) if l == 1 and s >= threshold)
    fp = sum(1 for l, s in zip(labels, scores) if l == 0 and s >= threshold)
    fn = sum(1 for l, s in zip(labels, scores) if l == 1 and s < threshold)
    tn = sum(1 for l, s in zip(labels, scores) if l == 0 and s < threshold)
    return {
        "threshold": threshold,
        "accuracy": (tp + tn) / max(1, len(labels)),
        "tpr_recall": tp / max(1, tp + fn),
        "fpr": fp / max(1, fp + tn),
        "precision": tp / max(1, tp + fp),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def threshold_for_fpr(labels: List[int], scores: List[float], target_fpr: float) -> float:
    """Ngưỡng thấp nhất đạt FPR <= mục tiêu trên tập hiệu chuẩn (thang điểm 0..100)."""
    neg_sorted = sorted((s for l, s in zip(labels, scores) if l == 0), reverse=True)
    if not neg_sorted:
        return 100.0
    allowed_fp = int(math.floor(target_fpr * len(neg_sorted)))
    if allowed_fp >= len(neg_sorted):
        return 0.0
    # Điểm của mẫu người thứ (allowed_fp+1) cao nhất: ngưỡng phải cao hơn nó.
    return round(min(100.0, neg_sorted[allowed_fp] + 0.1), 1)
