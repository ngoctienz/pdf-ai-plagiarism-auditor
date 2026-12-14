"""Lớp 3: Phân tích văn phong tiếng Việt (Stylometry - pyvi) & tạo gợi ý chỉnh sửa."""

from __future__ import annotations

import math
import re
from typing import Any, Callable, List, Tuple

import numpy as np

from ..constants import VN_AI_CLICHES
from ..models import ParagraphResult
from ..text_utils import count_words


def get_vietnamese_tokenizer() -> Tuple[Callable[[str], str], str]:
    """Lấy hàm tách từ ghép tiếng Việt (`pyvi.ViTokenizer`), tự fallback nếu chưa cài."""
    try:
        from pyvi import ViTokenizer  # type: ignore

        return ViTokenizer.tokenize, "Stylometry-VN (pyvi)"
    except ImportError:
        print("⚠️  Chưa cài `pyvi` -> dùng tách từ dự phòng.")
        return (lambda s: s), "Stylometry-VN (basic-fallback)"


# Cụm nối rất phổ biến trong văn học thuật tiếng Việt: chỉ tính trọng số thấp
# để tránh báo động giả với bài viết trang trọng của con người.
_WEAK_CLICHES = {
    "ngoài ra,", "bên cạnh đó,", "nhìn chung,", "không chỉ", "mà còn",
    "qua đó,", "nhờ đó,", "tóm lại,", "thêm vào đó,", "hơn thế nữa,",
}
_MEDIUM_CLICHES = {
    "trong bối cảnh", "có thể thấy rằng", "điều này cho thấy",
    "cần lưu ý rằng", "tổng kết lại", "nhằm mục đích", "đảm bảo tính",
}


def _cliche_weight(phrase: str) -> float:
    if phrase in _WEAK_CLICHES:
        return 0.3
    if phrase in _MEDIUM_CLICHES:
        return 0.6
    return 1.0


def compute_stylometry_vn(text: str, vi_tokenize_fn: Any) -> Tuple[float, float, float, int, List[str]]:
    """
    Tính điểm Stylometry tiếng Việt dựa trên 3 đặc trưng:
      - Burstiness (độ biến thiên độ dài câu, trọng số 35%)
      - MATTR / TTR tách từ ghép (độ đa dạng từ vựng, trọng số 25%)
      - Mật độ cụm từ nối rập khuôn AI (trọng số 40%)
    """
    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?…])\s+|\n+", text) if s.strip()]
    sent_lengths: List[int] = []
    for sent in raw_sents:
        toks = re.findall(r"[A-Za-zÀ-ỹ0-9_]+", vi_tokenize_fn(sent))
        if len(toks) >= 3:
            sent_lengths.append(len(toks))

    if len(sent_lengths) >= 2:
        mean_l = float(np.mean(sent_lengths))
        std_l = float(np.std(sent_lengths))
        cv = std_l / max(1.0, mean_l)
        burst_ai = max(0.0, min(100.0, (0.58 - cv) / 0.43 * 100.0))
    else:
        std_l = 0.0
        burst_ai = 45.0

    words_vi = [w.lower() for w in re.findall(r"[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9_]*", vi_tokenize_fn(text))]
    n_w = len(words_vi)
    if n_w == 0:
        ttr_val, ttr_ai = 0.0, 50.0
    else:
        win = min(50, n_w)
        if n_w <= win:
            ttr_val = len(set(words_vi)) / n_w
        else:
            step = max(1, (n_w - win) // 25)
            ttr_val = float(
                np.mean([len(set(words_vi[i : i + win])) / win for i in range(0, n_w - win + 1, step)])
            )
        ttr_ai = max(0.0, min(100.0, (0.80 - ttr_val) / 0.28 * 100.0))

    low_text = text.lower()
    weighted_hits = 0.0
    matched_cliches: List[str] = []
    for phrase in VN_AI_CLICHES:
        cnt = low_text.count(phrase)
        if cnt > 0:
            weighted_hits += cnt * _cliche_weight(phrase)
            matched_cliches.append(phrase)
    cliche_hits = int(round(weighted_hits))

    cliche_per_100w = (weighted_hits / max(1, count_words(text))) * 100.0
    cliche_ai = max(5.0, min(100.0, 5.0 + cliche_per_100w * 18.0))

    heuristic = 0.35 * burst_ai + 0.25 * ttr_ai + 0.40 * cliche_ai
    # Đoạn quá ít câu: burstiness/TTR thiếu tin cậy, kéo điểm về vùng trung tính.
    if len(sent_lengths) < 3:
        heuristic = 0.5 * heuristic + 0.5 * 45.0

    # Trộn với mô hình logistic hiệu chuẩn trên dữ liệu thật (văn dài).
    # QUAN TRỌNG: Hệ số logistic (_LOGI_MU, _LOGI_SD, _LOGI_W) được huấn luyện với
    # tokenizer tách khoảng trắng chuẩn (KHÔNG nối từ ghép pyvi), vì vậy phải luôn
    # trích đặc trưng logistic bằng đúng tokenizer đó để tránh lệch phân phối khi
    # máy có cài `pyvi` (Colab) so với khi không cài `pyvi` (local).
    words_total = count_words(text)
    if words_total < 90:
        stylo_prob = heuristic
    else:
        feats = _extract_logistic_features(text, cliche_per_100w, words_total)
        logistic = _logistic_stylo_prob(feats)
        w_log = min(0.75, (words_total - 90) / 130.0 * 0.75)
        stylo_prob = (1.0 - w_log) * heuristic + w_log * logistic
    return round(stylo_prob, 1), round(std_l, 2), round(ttr_val, 3), cliche_hits, matched_cliches


def _extract_logistic_features(text: str, cliche_per_100w: float, words_total: int) -> List[float]:
    """Trích đúng 6 đặc trưng logistic với tokenizer cố định (khớp 100% lúc huấn luyện)."""
    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?…])\s+|\n+", text) if s.strip()]
    sent_lengths: List[int] = []
    for sent in raw_sents:
        toks = re.findall(r"[A-Za-zÀ-ỹ0-9_]+", sent)
        if len(toks) >= 3:
            sent_lengths.append(len(toks))
    if len(sent_lengths) >= 2:
        cv_val = float(np.std(sent_lengths)) / max(1.0, float(np.mean(sent_lengths)))
    else:
        cv_val = 0.35

    words_basic = [w.lower() for w in re.findall(r"[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9_]*", text)]
    n_w = len(words_basic)
    if n_w == 0:
        mattr = 0.0
    else:
        win = min(50, n_w)
        if n_w <= win:
            mattr = len(set(words_basic)) / n_w
        else:
            step = max(1, (n_w - win) // 25)
            mattr = float(
                np.mean([len(set(words_basic[i : i + win])) / win for i in range(0, n_w - win + 1, step)])
            )

    bigrams = list(zip(words_basic, words_basic[1:]))
    rep_bigram = 1.0 - len(set(bigrams)) / max(1, len(bigrams))
    return [
        cv_val,
        cliche_per_100w,
        mattr,
        len(re.findall(r"\d+", text)) / max(1, words_total) * 100.0,
        rep_bigram,
        len(re.findall(r"[,;:]", text)) / max(1, words_total) * 100.0,
    ]


# Hệ số logistic huấn luyện trên mẫu phân tầng ICCIES-2025-DetectAI/
# vietnamese_news_human_ai (CC BY 4.0), đặc trưng:
# [cv độ dài câu, cụm AI/100 từ, MATTR, số/100 từ, lặp bigram, dấu câu/100 từ].
# Không dùng độ dài văn bản làm đặc trưng (tránh học vẹt tương quan độ dài).
_LOGI_MU = (0.404587, 0.168112, 0.882468, 2.054786, 0.125098, 5.818984)
_LOGI_SD = (0.167711, 0.216792, 0.043465, 2.389164, 0.059919, 2.11217)
_LOGI_W = (0.07767, -1.025339, 1.402121, 0.648117, -0.376722, 0.195538, 0.042336)


def _logistic_stylo_prob(feats: List[float]) -> float:
    z = _LOGI_W[0]
    for i, x in enumerate(feats):
        clipped = min(max(x, _LOGI_MU[i] - 3 * _LOGI_SD[i]), _LOGI_MU[i] + 3 * _LOGI_SD[i])
        z += _LOGI_W[i + 1] * (clipped - _LOGI_MU[i]) / _LOGI_SD[i]
    return 100.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def build_edit_suggestions(para: ParagraphResult) -> List[str]:
    """Tạo gợi ý biên tập cụ thể cho các đoạn bị đánh dấu AI Đỏ/Vàng (0 tốn API)."""
    if para.ai_level == "low":
        return []
    tips: List[str] = []
    if para.matched_cliches:
        sample = ", ".join(f"“{c}”" for c in para.matched_cliches[:5])
        tips.append(f"Thay/lược bỏ các cụm nối rập khuôn AI: {sample}.")
    if para.burstiness_std > 0 and para.burstiness_std < 5.0:
        tips.append(
            f"Độ dài câu quá đều nhau (Burstiness={para.burstiness_std:.1f}) "
            f"→ xen kẽ 1–2 câu ngắn gọn với câu phân tích dài."
        )
    if 0 < para.ttr_value < 0.66:
        tips.append(
            f"Độ đa dạng từ vựng hơi thấp (TTR={para.ttr_value:.2f}) "
            f"→ thay từ chung chung bằng thuật ngữ/số liệu cụ thể của đề tài."
        )
    if (para.bino_ai_prob or 0) >= 65.0 or (para.fastdetect_ai_prob or 0) >= 65.0:
        tips.append(
            "Mạch diễn đạt dễ đoán kiểu LLM → đảo cấu trúc câu chủ động và thêm dẫn chứng/nhận định cá nhân."
        )
    return tips
