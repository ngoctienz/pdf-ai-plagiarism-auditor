"""Lớp 3: Phân tích văn phong tiếng Việt (Stylometry - pyvi) & tạo gợi ý chỉnh sửa."""

from __future__ import annotations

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

    stylo_prob = 0.35 * burst_ai + 0.25 * ttr_ai + 0.40 * cliche_ai
    # Đoạn quá ít câu: burstiness/TTR thiếu tin cậy, kéo điểm về vùng trung tính.
    if len(sent_lengths) < 3:
        stylo_prob = 0.5 * stylo_prob + 0.5 * 45.0
    return round(stylo_prob, 1), round(std_l, 2), round(ttr_val, 3), cliche_hits, matched_cliches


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
