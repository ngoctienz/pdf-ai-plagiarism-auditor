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
    """
    Trả về tokenizer chuẩn nhất quán (tách âm tiết/từ theo khoảng trắng) cho Lớp 3.
    Dùng chung một tokenizer cố định cho cả nhánh heuristic lẫn logistic giúp điểm
    Stylometry nhất quán 100% giữa môi trường có và không có `pyvi` (0 sai lệch).
    """
    return (lambda s: s), "Stylometry-VN (calibrated)"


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

# Từ chức năng tiếng Việt phổ biến (đặc trưng phân bố văn phong, không phụ thuộc chủ đề).
_FUNC_WORDS = frozenset((
    "và", "của", "là", "có", "được", "trong", "cho", "với", "đã", "này",
    "không", "những", "các", "một", "để", "khi", "từ", "theo", "về", "đến",
    "cũng", "như", "tại", "do", "bởi", "nên", "nhưng", "hoặc", "nếu", "thì",
    "mà", "rằng", "vì", "đang", "sẽ", "làm", "ra", "vào", "lại", "còn",
))
# Cụm mở đầu câu mang tính chuyển ý / kết nối học thuật.
_SENTENCE_CONNECTORS = (
    "ngoài ra", "bên cạnh đó", "tuy nhiên", "nhìn chung", "tóm lại", "hơn nữa",
    "thêm vào đó", "do đó", "vì vậy", "mặt khác", "trong khi đó", "cuối cùng",
    "đầu tiên", "thứ hai", "bên cạnh", "hơn thế nữa", "qua đó", "nhờ đó",
)


def _cliche_weight(phrase: str) -> float:
    if phrase in _WEAK_CLICHES:
        return 0.3
    if phrase in _MEDIUM_CLICHES:
        return 0.6
    return 1.0


def cliche_density_per_100w(text: str) -> Tuple[float, int, List[str]]:
    """Trả về (mật độ cụm AI có trọng số / 100 từ, số hit làm tròn, danh sách cụm khớp)."""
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
    return cliche_per_100w, cliche_hits, matched_cliches


def compute_stylometry_vn(text: str, vi_tokenize_fn: Any = None) -> Tuple[float, float, float, int, List[str]]:
    """
    Tính điểm Stylometry tiếng Việt dựa trên 3 đặc trưng heuristic + mô hình logistic hiệu chuẩn:
      - Burstiness (độ biến thiên độ dài câu, trọng số 35%)
      - MATTR / TTR (độ đa dạng từ vựng, trọng số 25%)
      - Mật độ cụm từ nối rập khuôn AI (trọng số 40%)

    Cả 2 nhánh đều chuẩn hóa về tokenizer tách khoảng trắng cố định (bỏ `_` ghép từ nếu có)
    để kết quả không bị trôi phân phối giữa máy có cài `pyvi` và máy không cài `pyvi`.
    """
    del vi_tokenize_fn  # Giữ tham số tương thích ngược; luôn dùng tokenizer nhất quán đã hiệu chuẩn
    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?…])\s+|\n+", text) if s.strip()]
    sent_lengths: List[int] = []
    for sent in raw_sents:
        toks = re.findall(r"[A-Za-zÀ-ỹ0-9]+", sent)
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

    words_vi = [w.lower() for w in re.findall(r"[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9]*", text)]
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

    cliche_per_100w, cliche_hits, matched_cliches = cliche_density_per_100w(text)
    cliche_ai = max(5.0, min(100.0, 5.0 + cliche_per_100w * 18.0))

    heuristic = 0.35 * burst_ai + 0.25 * ttr_ai + 0.40 * cliche_ai
    # Đoạn quá ít câu: burstiness/TTR thiếu tin cậy, kéo điểm về vùng trung tính.
    if len(sent_lengths) < 3:
        heuristic = 0.5 * heuristic + 0.5 * 45.0

    words_total = count_words(text)
    if words_total < 90:
        stylo_prob = heuristic
    else:
        feats = _extract_logistic_features(text, cliche_per_100w, words_total)
        logistic = _logistic_stylo_prob(feats)
        # Văn càng dài, trọng số mô hình logistic càng tăng; từ ~220 từ trở lên
        # dùng hoàn toàn logistic (hiệu chuẩn tốt hơn heuristic, xem benchmarks/).
        w_log = min(1.0, (words_total - 90) / 130.0)
        stylo_prob = (1.0 - w_log) * heuristic + w_log * logistic
    return round(stylo_prob, 1), round(std_l, 2), round(ttr_val, 3), cliche_hits, matched_cliches


def _extract_logistic_features(text: str, cliche_per_100w: float, words_total: int) -> List[float]:
    """Trích đúng 13 đặc trưng logistic với tokenizer cố định (khớp 100% lúc huấn luyện).

    Thứ tự: [cv độ dài câu, cụm AI/100 từ, MATTR, số/100 từ, lặp bigram,
    dấu câu/100 từ, từ chức năng/100 từ, đa dạng từ mở đầu câu, tỷ lệ câu mở
    đầu bằng từ nối, dấu phẩy/câu, tỷ lệ câu dài (>30 tiếng), tỷ lệ câu ngắn
    (<12 tiếng), độ dài từ trung bình]. Không dùng độ dài văn bản làm đặc trưng.
    """
    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?…])\s+|\n+", text) if s.strip()]
    sent_lengths: List[int] = []
    first_toks: List[str] = []
    for sent in raw_sents:
        toks = re.findall(r"[A-Za-zÀ-ỹ0-9]+", sent)
        if len(toks) >= 3:
            sent_lengths.append(len(toks))
            first_toks.append(toks[0].lower())
    if len(sent_lengths) >= 2:
        cv_val = float(np.std(sent_lengths)) / max(1.0, float(np.mean(sent_lengths)))
    else:
        cv_val = 0.35

    words_basic = [w.lower() for w in re.findall(r"[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9]*", text)]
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
    n_sents = max(1, len(raw_sents))
    func_rate = sum(1 for w in words_basic if w in _FUNC_WORDS) / max(1, n_w) * 100.0
    start_div = len(set(first_toks)) / max(1, len(first_toks))
    conn_starts = sum(
        1 for s in raw_sents if any(s.lower().startswith(c) for c in _SENTENCE_CONNECTORS)
    ) / n_sents
    commas_per_sent = len(re.findall(r"[,;:]", text)) / n_sents
    long_sent = sum(1 for l in sent_lengths if l > 30) / max(1, len(sent_lengths))
    short_sent = sum(1 for l in sent_lengths if l < 12) / max(1, len(sent_lengths))
    avg_word_len = float(np.mean([len(w) for w in words_basic])) if words_basic else 0.0
    return [
        cv_val,
        cliche_per_100w,
        mattr,
        len(re.findall(r"\d+", text)) / max(1, words_total) * 100.0,
        rep_bigram,
        len(re.findall(r"[,;:]", text)) / max(1, words_total) * 100.0,
        func_rate,
        start_div,
        conn_starts,
        commas_per_sent,
        long_sent,
        short_sent,
        avg_word_len,
    ]


# Hệ số logistic huấn luyện lại trên mẫu lớn ICCIES-2025-DetectAI/vietnamese_news_human_ai
# (CC BY 4.0; ~3.000 bài/lớp, chia sẻ đặc trưng với mẫu kiểm tra riêng), 13 đặc trưng:
# [cv, cụm AI/100 từ, MATTR, số/100 từ, lặp bigram, dấu câu/100 từ, từ chức năng/100 từ,
#  đa dạng từ mở đầu, tỷ lệ câu mở đầu bằng từ nối, dấu phẩy/câu, câu dài, câu ngắn,
#  độ dài từ trung bình]. Không dùng độ dài văn bản làm đặc trưng.
_LOGI_MU = (
    0.397258, 0.166424, 0.88397, 2.078639, 0.12778, 5.771507, 18.864546,
    0.889283, 0.054625, 1.916054, 0.51296, 0.06371, 3.46678,
)
_LOGI_SD = (
    0.163669, 0.226813, 0.044621, 2.58094, 0.067053, 2.167125, 4.382781,
    0.113522, 0.078087, 1.160482, 0.24548, 0.112584, 0.147998,
)
_LOGI_W = (
    -0.809015, 1.495655, 1.122451, -0.433248, 0.693711, 1.112584, 0.951618,
    -0.491097, 0.196415, -1.113859, 0.662407, -0.722503, -0.496194,
)
_LOGI_B = 0.014687


def _logistic_stylo_prob(feats: List[float]) -> float:
    z = _LOGI_B
    for i, x in enumerate(feats):
        clipped = min(max(x, _LOGI_MU[i] - 3 * _LOGI_SD[i]), _LOGI_MU[i] + 3 * _LOGI_SD[i])
        z += _LOGI_W[i] * (clipped - _LOGI_MU[i]) / _LOGI_SD[i]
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
