"""Xác minh một cặp (đoạn kiểm tra, nguồn) có phải đạo văn không — dùng chung cho Tầng 4B và 4C.

Embedding cho biết hai đoạn "trùng ý", nhưng hai đoạn cùng chủ đề cũng có cosine cao (đo trên tập
luận văn tiếng Việt: cặp không liên quan đạt cosine bge-m3 trung bình 0,62, bách phân vị 90 ~0,73).
Chỉ dùng `cosine >= 0.85` thì bỏ sót 3-14% bản AI viết lại; hạ ngưỡng thì báo nhầm văn cùng đề tài.
Để phân biệt bản viết lại thật với văn cùng đề tài, kiểm tra thêm:

    - khớp cấp câu: % câu của đoạn có câu tương đồng trong nguồn và độ tương đồng trung bình;
  - bằng chứng bề mặt: % bigram nội dung trùng, chuỗi từ trùng liên tiếp dài nhất (bỏ dấu),
    % từ của đoạn nằm trong các khối trùng >= 4 từ.

và kết hợp (ngưỡng trong `AuditConfig`, đo trên 7.888 cặp đoạn luận văn có bge-m3):

    sao chép nguyên văn : >= 50% bigram nội dung trùng, hoặc chuỗi trùng >= 8 từ chiếm >= 40% đoạn
    viết lại nguồn      : cosine >= 0.85
                       hoặc cosine >= 0.65 và >= 50% câu khớp nguồn và tương đồng câu TB >= 0.74

Nhánh thứ hai bắt được bản dịch/diễn giải nặng (gần như không trùng từ nhưng từng câu vẫn khớp).
Kết quả phân hai loại: `verbatim` (sao chép nguyên văn) và `rewrite` (viết lại/dịch lại nguồn).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from ..constants import SENTENCE_SPLIT_RE
from ..models import AuditConfig
from ..text_utils import normalize_whitespace
from .evidence import bigram_containment_pct, common_run_stats, content_tokens

KIND_VERBATIM = "verbatim"
KIND_REWRITE = "rewrite"
_MIN_BLOCK = 4
# Chữ cái chỉ tiếng Việt mới dùng nhiều (dấu thanh + ă â đ ê ô ơư); tiếng Anh gần như không có.
_VI_LETTERS = set(
    "ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíị"
    "òỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ"
)


def vietnamese_diacritic_ratio(text: str) -> float:
    """Tỉ lệ chữ cái mang dấu tiếng Việt trong các chữ cái Latin của văn bản (0 nếu không có chữ)."""
    letters = [c for c in (text or "").lower() if "a" <= c <= "z" or c in _VI_LETTERS]
    if not letters:
        return 0.0
    return sum(1 for c in letters if c in _VI_LETTERS) / len(letters)


def is_cross_lingual(query_text: str, source_text: str) -> bool:
    """True khi một bên là tiếng Việt (nhiều dấu) còn bên kia gần như không có dấu — tức một bản dịch.

    bge-m3 vẫn khớp được câu giữa các ngôn ngữ nhưng cosine câu-câu thấp hơn hẳn văn cùng
    ngôn ngữ (bản dịch tiếng Anh của đoạn tiếng Việt đo được 0,72–0,83) nên cần ngưỡng riêng.
    """
    ratio_q = vietnamese_diacritic_ratio(query_text)
    ratio_s = vietnamese_diacritic_ratio(source_text)
    return abs(ratio_q - ratio_s) >= 0.04 and min(ratio_q, ratio_s) <= 0.02


@dataclass
class PairEvidence:
    cosine: float
    sentence_coverage: float = 0.0  # % câu của đoạn có câu nguồn đạt ngưỡng tương đồng
    sentence_mean: float = 0.0  # trung bình độ tương đồng của câu khớp tốt nhất
    bigram_pct: float = 0.0  # % bigram nội dung của đoạn xuất hiện trong nguồn
    longest_run: int = 0  # chuỗi từ trùng liên tiếp dài nhất (bỏ dấu)
    matched_tokens: int = 0  # số từ của đoạn nằm trong các khối trùng >= 4 từ
    matched_pct: float = 0.0
    kind: str = ""  # verbatim | rewrite | "" (không ghi nhận)
    label: str = ""  # diễn giải bằng chứng để in ra báo cáo
    source_excerpt: str = ""  # câu trên nguồn khớp nhất với đoạn kiểm tra
    cross_lingual: bool = False  # đoạn và nguồn khác ngôn ngữ (bản dịch)


def split_content_sentences(text: str) -> List[str]:
    """Các câu có nội dung (>= 5 token nội dung) của một văn bản."""
    out: List[str] = []
    for sent in SENTENCE_SPLIT_RE.split(text or ""):
        clean = normalize_whitespace(sent)
        if len(content_tokens(clean)) >= 5:
            out.append(clean)
    return out


def sliding_windows(text: str, size: int = 110, step: int = 75, min_words: int = 30) -> List[str]:
    """Văn dài chia thành cửa sổ ~`size` từ chồng lấp để phần bị viết lại cục bộ không bị pha loãng."""
    words = (text or "").split()
    if len(words) <= 140:
        return [text[:2500]] if text.strip() else []
    out: List[str] = []
    for start in range(0, len(words), step):
        window = " ".join(words[start : start + size])
        if len(window.split()) >= min_words:
            out.append(window)
        if start + size >= len(words):
            break
    return out


def page_cosine(query_text: str, page_text: str, embedder=None) -> float:
    """Cosine cao nhất giữa một đoạn và các cửa sổ của trang nguồn (0 nếu không nhúng được)."""
    if embedder is None or not getattr(embedder, "is_neural", False) or not query_text.strip():
        return 0.0
    windows = sliding_windows(page_text)
    if not windows:
        return 0.0
    query = embedder.encode_cached([query_text[:2500]])[0]
    return float((embedder.encode_cached(windows) @ query).max())


def sentence_alignment(
    query_sents: List[str], source_sents: List[str], embedder=None, threshold: float = 0.80
) -> Tuple[float, float, str]:
    """`(% câu của đoạn khớp nguồn, độ tương đồng trung bình, trích đoạn nguồn khớp nhất)`.

    Cần bộ nhúng neural; nếu không có thì trả `(0, 0, "")` để quy tắc chỉ dựa vào bằng chứng còn lại.
    """
    if embedder is None or not getattr(embedder, "is_neural", False) or not query_sents or not source_sents:
        return 0.0, 0.0, ""
    import numpy as np

    q = embedder.encode_cached(query_sents)
    s = embedder.encode_cached(source_sents)
    sim = q @ s.T
    best_idx = sim.argmax(axis=1)
    best = sim[np.arange(len(query_sents)), best_idx]
    order = np.argsort(-best)[:2]
    excerpt = " ".join(source_sents[int(best_idx[i])] for i in sorted(order))[:300]
    return round(100.0 * float((best >= threshold).mean()), 1), round(float(best.mean()), 4), excerpt


def lexical_evidence(query_text: str, source_text: str) -> Tuple[float, int, int, float]:
    """`(% bigram trùng, chuỗi trùng dài nhất, số từ trong khối trùng, % từ trùng)`."""
    bigram = bigram_containment_pct(query_text, source_text)
    longest, matched, pct = common_run_stats(query_text, source_text, fold=True, min_block=_MIN_BLOCK)
    return bigram, longest, matched, pct


def build_evidence(
    query_text: str,
    source_text: str,
    cosine: float,
    config: AuditConfig,
    embedder=None,
    query_sents: Optional[List[str]] = None,
    source_sents: Optional[List[str]] = None,
) -> PairEvidence:
    """Đo mọi bằng chứng của một cặp (chưa quyết định)."""
    bigram, longest, matched, pct = lexical_evidence(query_text, source_text)
    coverage, mean_best, excerpt = sentence_alignment(
        query_sents if query_sents is not None else split_content_sentences(query_text),
        source_sents if source_sents is not None else split_content_sentences(source_text),
        embedder,
        config.semantic_sentence_threshold,
    )
    return PairEvidence(
        cosine=round(float(cosine), 4),
        sentence_coverage=coverage,
        sentence_mean=mean_best,
        bigram_pct=bigram,
        longest_run=longest,
        matched_tokens=matched,
        matched_pct=pct,
        source_excerpt=excerpt,
        cross_lingual=is_cross_lingual(query_text, source_text),
    )


def classify(
    evidence: PairEvidence,
    config: AuditConfig,
    cos_threshold: Optional[float] = None,
    page: bool = False,
) -> Tuple[str, str]:
    """Quyết định ghi nhận đạo văn của một cặp. Trả `(loại, nhãn bằng chứng)`; `("", "")` nếu không.

    `cos_threshold` ghi đè ngưỡng tương đồng đoạn (TF-IDF dùng thang khác bge-m3). `page=True` khi
    nguồn là cả một trang web: nhánh "cosine rất cao" cần thêm bằng chứng khớp câu và độ tương đồng
    câu trung bình cao hơn một chút, vì trang dài có nhiều câu dễ khớp ngẫu nhiên hơn.
    """
    cos_thr = config.semantic_threshold if cos_threshold is None else cos_threshold
    mean_thr = config.semantic_web_sentence_mean if page else config.semantic_min_sentence_mean
    e = evidence
    if e.cross_lingual:
        mean_thr = config.semantic_cross_lingual_sentence_mean
    what = "bản dịch của nguồn" if e.cross_lingual else "viết lại nguồn"
    if e.bigram_pct >= config.semantic_verbatim_bigram_pct or (
        e.longest_run >= 8 and e.matched_pct >= 40.0
    ):
        return KIND_VERBATIM, (
            f"sao chép nguyên văn: {e.matched_pct:.0f}% từ nằm trong cụm trùng, chuỗi dài nhất {e.longest_run} từ"
        )
    aligned = e.sentence_coverage >= config.semantic_min_sentence_coverage
    # Cosine rất cao: ghi nhận ngay (đo lường: thêm điều kiện khớp câu chỉ làm bỏ sót đoạn 2-3 câu).
    if e.cosine >= cos_thr and (aligned or not page):
        detail = f", {e.sentence_coverage:.0f}% câu khớp nguồn" if aligned else ""
        return KIND_REWRITE, f"{what}: trùng ý {e.cosine * 100:.0f}%{detail}"
    # Cosine trung bình: phải có ít nhất nửa số câu khớp nguồn với độ tương đồng cao
    # (bắt cả bản viết lại nặng và bản dịch sang ngôn ngữ khác — vốn gần như không trùng từ).
    if e.cosine >= config.semantic_candidate_threshold and aligned and e.sentence_mean >= mean_thr:
        return KIND_REWRITE, (
            f"{what}: {e.sentence_coverage:.0f}% câu khớp nguồn (tương đồng câu TB {e.sentence_mean:.2f})"
        )
    return "", ""
