"""Fast-DetectGPT giải tích có chuẩn hóa cửa sổ 128 token (Bao et al., ICLR 2024).

Điểm của một cửa sổ: `d = (Σ ll − Σ μ) / sqrt(Σ var)` với `ll` là log-prob của token thật,
`μ`, `var` là kỳ vọng và phương sai của log-prob trên toàn bộ từ điển. Văn AI có xu hướng chọn
token nằm vùng xác suất cao hơn so với kỳ vọng của chính mô hình, nên `d` lớn hơn.

Đoạn dài hơn cửa sổ được chia thành các cửa sổ 128 token (bước 96, có thêm cửa sổ cuối) rồi lấy
trung bình — đo trên dữ liệu tiếng Việt thì `mean` phân biệt AI/người tốt hơn `p75`/`max`.
"""

from __future__ import annotations

import math
from typing import Any, List

import numpy as np


def aggregate_window_scores(scores: List[float], agg: str = "mean") -> float:
    """Gộp điểm các cửa sổ 128 token (pure Python, dễ kiểm thử).

    - mean: trung bình (mặc định, đã hiệu chuẩn).
    - p75 : bách phân vị 75 — giảm pha loãng khi chỉ một phần đoạn là AI.
    - max : cửa sổ AI mạnh nhất.
    """
    vals = [float(s) for s in scores if math.isfinite(float(s))]
    if not vals:
        return 0.0
    if agg == "mean":
        return float(np.mean(vals))
    if agg == "max":
        return float(np.max(vals))
    if agg == "p75":
        return float(np.percentile(vals, 75))
    raise ValueError(f"agg không hỗ trợ: {agg}")


def fast_detect_from_token_stats(
    ll: Any, mu: Any, var: Any, window_tokens: int = 128
) -> float:
    """Điểm Fast-DetectGPT (trung bình các cửa sổ) từ thống kê theo token (mảng độ dài T-1).

    Cùng toán với `compute_fast_detect_gpt_windowed(agg="mean")` nhưng không cần torch và không
    giữ ma trận logits — dùng chung cho mọi model chấm.
    """
    ll_arr = np.asarray(ll, dtype=np.float64)
    mu_arr = np.asarray(mu, dtype=np.float64)
    var_arr = np.maximum(np.asarray(var, dtype=np.float64), 1e-8)
    n = int(ll_arr.shape[0])
    if n < 6:
        return 0.0
    if n <= window_tokens:
        # Chuẩn hóa mềm (sàn 48 token) để văn/câu ngắn không bị khuếch đại nhiễu.
        raw = float((ll_arr.sum() - mu_arr.sum()) / math.sqrt(max(1e-8, float(var_arr.sum()))))
        norm = raw * math.sqrt(window_tokens / max(48.0, float(n)))
        return round(norm, 4) if math.isfinite(norm) else 0.0
    stride = max(32, int(window_tokens * 0.75))
    wins: List[float] = []
    for start in range(0, n - window_tokens + 1, stride):
        wins.append(_window_score(ll_arr, mu_arr, var_arr, start, start + window_tokens))
    if (n - window_tokens) % stride > 32:
        wins.append(_window_score(ll_arr, mu_arr, var_arr, n - window_tokens, n))
    wins = [w for w in wins if math.isfinite(w)]
    return round(float(np.mean(wins)), 4) if wins else 0.0


def _window_score(ll: np.ndarray, mu: np.ndarray, var: np.ndarray, start: int, end: int) -> float:
    return float((ll[start:end].sum() - mu[start:end].sum()) / math.sqrt(max(1e-8, float(var[start:end].sum()))))


def compute_fast_detect_gpt_windowed(
    logits: Any,
    labels: Any,
    window_tokens: int = 128,
    agg: str = "mean",
) -> float:
    """
    Fast-DetectGPT giải tích có chuẩn hóa cửa sổ độ dài (mặc định 128 token):
    Loại bỏ sai lệch tăng theo sqrt(L) giữa đoạn ngắn và đoạn dài.
    `agg` chọn cách gộp điểm các cửa sổ: mean | p75 | max.
    """
    import torch

    logits_f32 = logits.float()
    labels_idx = labels.unsqueeze(-1) if labels.ndim == logits_f32.ndim - 1 else labels

    lprobs = torch.log_softmax(logits_f32, dim=-1)
    probs = torch.softmax(logits_f32, dim=-1)

    ll = lprobs.gather(dim=-1, index=labels_idx).squeeze(-1).squeeze(0)  # (seq_len,)
    mu = (probs * lprobs).sum(dim=-1).squeeze(0)
    var = torch.clamp((probs * torch.square(lprobs)).sum(dim=-1).squeeze(0) - torch.square(mu), min=1e-8)

    ll_np = ll.cpu().numpy()
    mu_np = mu.cpu().numpy()
    var_np = var.cpu().numpy()
    seq_len = int(ll.shape[0])
    if seq_len < 6:
        return 0.0
    if agg == "mean":
        return fast_detect_from_token_stats(ll_np, mu_np, var_np, window_tokens)

    stride = max(32, int(window_tokens * 0.75))
    win_scores: List[float] = []
    for start in range(0, seq_len - window_tokens + 1, stride):
        end = start + window_tokens
        d_w = _window_score(ll_np, mu_np, var_np, start, end)
        if math.isfinite(d_w):
            win_scores.append(d_w)

    if (seq_len - window_tokens) % stride > 32:
        d_tail = _window_score(ll_np, mu_np, var_np, seq_len - window_tokens, seq_len)
        if math.isfinite(d_tail):
            win_scores.append(d_tail)

    return round(aggregate_window_scores(win_scores, agg), 4) if win_scores else 0.0
