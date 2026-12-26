"""Bằng chứng từ vựng thuần Python cho tầng đạo văn (dùng chung cho Tầng 4B và 4C).

Embedding cho biết hai đoạn "trùng ý", nhưng hai đoạn cùng chủ đề cũng có cosine cao.
Để phân biệt paraphrase thật với văn cùng đề tài, cần thêm bằng chứng bề mặt:

  - `bigram_containment_pct`: % cặp từ nội dung liền nhau của đoạn A xuất hiện trong B
    (paraphrase đổi từ vẫn giữ nhiều cụm; văn cùng đề tài chỉ trùng từ đơn lẻ).
  - `common_run_stats`: chuỗi từ trùng liên tiếp dài nhất và số từ nằm trong các khối
    trùng (theo `difflib`, bỏ qua khác biệt dấu câu/xuống dòng).

`fold=True` bỏ dấu tiếng Việt trước khi so để khớp giữa bản có dấu và bản không dấu
(trang web, bản gõ telex, OCR lỗi).
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from typing import List, Sequence, Tuple

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

# Từ dừng tiếng Việt (dạng không dấu, vì token được gập dấu trước khi so) và tiếng Anh.
# LƯU Ý: không đưa vào các từ tiếng Anh trùng âm tiết tiếng Việt sau khi gập dấu — nếu không
# "máy/hệ/thể/cân/than/số" (may/he/the/can/than/so) sẽ bị bỏ như từ dừng, mất từ khóa kỹ thuật.
_STOPWORDS = frozenset(
    """
    va cua la co duoc trong cho voi da nay khong nhung cac mot de khi tu theo ve den cung
    nhu tai boi nen hoac neu thi ma rang vi dang se lam ra vao lai con day do nguoi chung
    toi ban anh chi em no ho nhieu it tren duoi sau truoc giua nham muc dong thoi ngoai
    hon rat deu chua tung moi lan phan loai hinh the hien cay nhay suu dang
    a and or of to in on for with is are was were be been being by as at from that
    this these those not but if then such will would might must have has
    had does did which who whom whose what when where why how also into over under
    between among through during after before it its their there we you they she them
    our your his her
    """.split()
)


def strip_diacritics(text: str) -> str:
    """Bỏ dấu tiếng Việt (đ/Đ -> d/D), giữ nguyên độ đọc."""
    decomposed = unicodedata.normalize("NFD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return unicodedata.normalize("NFC", stripped).replace("đ", "d").replace("Đ", "D")


def tokens(text: str, fold: bool = False) -> List[str]:
    """Tách token (âm tiết/chữ số), chữ thường. `fold=True` bỏ dấu tiếng Việt."""
    low = strip_diacritics(text) if fold else text
    return _TOKEN_RE.findall(low.lower())


def content_tokens(text: str) -> List[str]:
    """Token nội dung: chữ thường, không dấu, đã bỏ từ dừng và token một ký tự."""
    return [t for t in tokens(text, fold=True) if len(t) > 1 and t not in _STOPWORDS]


def bigram_containment_pct(a_text: str, b_text: str) -> float:
    """% bigram của A (cặp token nội dung liền nhau) xuất hiện trong B."""
    a = content_tokens(a_text)
    if len(a) < 2:
        return 0.0
    b_grams = set(zip(content_tokens(b_text), content_tokens(b_text)[1:]))
    if not b_grams:
        return 0.0
    hit = sum(1 for g in zip(a, a[1:]) if g in b_grams)
    return round(100.0 * hit / (len(a) - 1), 1)


def common_run_stats(
    a_text: str, b_text: str, fold: bool = False, min_block: int = 4
) -> Tuple[int, int, float]:
    """`(chuỗi trùng dài nhất, số từ trong khối trùng >= min_block, % từ của A trùng)`."""
    a = tokens(a_text, fold=fold)
    b = tokens(b_text, fold=fold)
    if not a or not b:
        return 0, 0, 0.0
    blocks = difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    longest = max((bl.size for bl in blocks), default=0)
    matched = sum(bl.size for bl in blocks if bl.size >= min_block)
    return longest, matched, round(100.0 * matched / len(a), 1)


def matched_blocks(
    a: Sequence[str], b: Sequence[str], min_block: int = 4
) -> List[Tuple[int, int, int]]:
    """Các khối trùng `(i_a, i_b, độ dài)` giữa hai chuỗi token (độ dài >= min_block)."""
    if not a or not b:
        return []
    sm = difflib.SequenceMatcher(None, list(a), list(b), autojunk=False)
    return [(bl.a, bl.b, bl.size) for bl in sm.get_matching_blocks() if bl.size >= min_block]
