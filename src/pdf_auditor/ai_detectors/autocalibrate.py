"""Tự hiệu chuẩn thang điểm của mô hình tổng hợp lúc chạy, trên mẫu tiếng Việt có nhãn.

Hệ số trong `ai_detectors/coefficients.py` được khớp trên cặp model mặc định (xem
`benchmarks/fit_ai_model.py`). Khi đổi model chấm hay chạy trên môi trường khác (kiểu nén,
phiên bản thư viện), thang điểm z có thể dịch: thay vì đoán, tự hiệu chuẩn chấm một mẫu nhỏ có
nhãn bằng đúng các model đã nạp, khớp sigmoid một chiều trên điểm z rồi ghi
`ai_logit_midpoint` / `ai_logit_slope` vào config. Kết quả (AUROC, TPR tại FPR 5%) được ghi vào
`report` để in ra console và đưa vào báo cáo.

Nguồn mẫu: `ICCIES-2025-DetectAI/vietnamese_news_human_ai` (Hugging Face, CC BY 4.0) —
100.000 bài tin tức tiếng Việt do người viết và 100.000 bài do AI viết lại.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .calibration import logit_to_prob
from .metrics import auroc, fit_sigmoid_1d, metrics_at, threshold_for_fpr

CALIBRATION_DATASET = "ICCIES-2025-DetectAI/vietnamese_news_human_ai"
CALIBRATION_SOURCE = "ICCIES-2025-DetectAI (tin tức tiếng Việt: 100k người viết / 100k AI viết lại; CC BY 4.0)"
_ROWS_URL = "https://datasets-server.huggingface.co/rows"
_CACHE_VERSION = 1
_MIN_PER_CLASS = 20   # dưới mức này không tự hiệu chuẩn (ước lượng ngưỡng quá nhiễu)
_MIN_AUROC = 0.70    # dưới mức này giữ thang mặc định: mẫu/model không phân biệt được hai lớp
_FPR_TARGET = 0.05
# Dataset xếp 100k bài AI trước, 100k bài người sau; lấy các offset lệch khỏi mẫu benchmark
# (bội số 4000) và cách nhau 30k để mẫu đa dạng.
_AI_BASE, _HUMAN_BASE, _START, _STRIDE, _PER_REQUEST = 0, 100_000, 777, 30_000, 20

_MEMORY_CACHE: Dict[int, List[Tuple[str, int]]] = {}


def cut_to_paragraph(text: str, min_words: int = 150, max_words: int = 240) -> str:
    """Cắt bài dài về độ dài tương tự một đoạn văn hợp lệ, dừng ở ranh giới câu.

    Bài AI trong bộ dữ liệu dài hơn bài người một cách hệ thống; cắt về cùng một độ dài
    để hiệu chuẩn không học nhầm tín hiệu độ dài.
    """
    text = (text or "").strip()
    if len(text.split()) <= max_words:
        return text
    sents = [s for s in re.split(r"(?<=[.!?…])\s+", text) if s.strip()]
    out: List[str] = []
    n = 0
    for s in sents:
        w = len(s.split())
        if out and n + w > max_words:
            break
        out.append(s)
        n += w
        if n >= min_words:
            break
    cut = " ".join(out).strip()
    return cut if len(cut.split()) >= 60 else " ".join(text.split()[:max_words])


def _fetch_rows(offset: int, length: int, timeout: float) -> List[Dict[str, Any]]:
    from .._version import __version__

    q = urllib.parse.urlencode(
        {"dataset": CALIBRATION_DATASET, "config": "default", "split": "train", "offset": offset, "length": length}
    )
    req = urllib.request.Request(_ROWS_URL + "?" + q, headers={"User-Agent": f"pdf-ai-plagiarism-auditor/{__version__}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    return [item.get("row") or {} for item in data.get("rows", [])]


def fetch_calibration_texts(per_class: int = 60, timeout: float = 60.0) -> List[Tuple[str, int]]:
    """Tải mẫu `(văn bản, nhãn)` (0 = người, 1 = AI). Ném exception nếu mạng/dataset lỗi."""
    samples: List[Tuple[str, int]] = []
    for base, label in ((_AI_BASE, 1), (_HUMAN_BASE, 0)):
        got, chunk_idx = 0, 0
        while got < per_class:
            rows = _fetch_rows(base + _START + chunk_idx * _STRIDE, min(_PER_REQUEST, per_class - got), timeout)
            if not rows:
                break
            for row in rows:
                txt = cut_to_paragraph(str(row.get("Text") or ""))
                if len(txt.split()) >= 60 and int(row.get("Label", -1)) == label:
                    samples.append((txt, label))
                    got += 1
            chunk_idx += 1
            time.sleep(0.6)
    n_human = sum(1 for _, y in samples if y == 0)
    n_ai = sum(1 for _, y in samples if y == 1)
    if min(n_human, n_ai) < _MIN_PER_CLASS:
        raise RuntimeError(f"Tập hiệu chuẩn thiếu mẫu (người={n_human}, AI={n_ai})")
    return samples


def _cache_path(per_class: int) -> Path:
    hf_home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return Path(hf_home) / "pdf_auditor" / f"calibration_vi_{per_class}_v{_CACHE_VERSION}.json"


def load_calibration_texts(
    per_class: int = 60, timeout: float = 60.0, allow_network: bool = True
) -> List[Tuple[str, int]]:
    """Mẫu hiệu chuẩn: bộ nhớ -> file cache trong HF_HOME -> tải mạng. Trả `[]` nếu không lấy được."""
    if per_class in _MEMORY_CACHE:
        return _MEMORY_CACHE[per_class]
    path = _cache_path(per_class)
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            cached = [(str(d["text"]), int(d["label"])) for d in data]
            if sum(1 for _, y in cached if y == 0) >= _MIN_PER_CLASS and sum(1 for _, y in cached if y == 1) >= _MIN_PER_CLASS:
                _MEMORY_CACHE[per_class] = cached
                return cached
        except Exception:
            pass
    if not allow_network:
        return []
    try:
        samples = fetch_calibration_texts(per_class, timeout)
    except Exception as exc:
        print(f"⚠️  Không tải được tập tự hiệu chuẩn ({type(exc).__name__}: {str(exc)[:120]}) -> dùng thang điểm mặc định.")
        return []
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([{"text": t, "label": y} for t, y in samples], ensure_ascii=False), encoding="utf-8"
        )
    except Exception:
        pass
    _MEMORY_CACHE[per_class] = samples
    return samples


def fit_logit_calibration(logits: Sequence[Optional[float]], labels: Sequence[int]) -> Dict[str, Any]:
    """Khớp sigmoid cho điểm z của mô hình tổng hợp; trả kèm AUROC và độ nhạy tại FPR mục tiêu.

    `accepted=True` khi mẫu đủ và điểm z còn phân biệt được hai lớp (AUROC >= _MIN_AUROC).
    """
    pairs = [(float(z), int(y)) for z, y in zip(logits, labels) if z is not None and math.isfinite(float(z))]
    n_human = sum(1 for _, y in pairs if y == 0)
    n_ai = sum(1 for _, y in pairs if y == 1)
    if min(n_human, n_ai) < 8:
        return {"accepted": False, "n": len(pairs), "n_human": n_human, "n_ai": n_ai}
    zs = [z for z, _ in pairs]
    ys = [y for _, y in pairs]
    auc = auroc(ys, zs)
    fitted = fit_sigmoid_1d(zs, ys, higher_is_ai=True)
    out: Dict[str, Any] = {"accepted": False, "n": len(pairs), "n_human": n_human, "n_ai": n_ai, "auroc": round(auc, 4)}
    if not fitted or not (auc >= _MIN_AUROC) or not (1e-3 <= fitted["slope"] <= 1e4):
        return out
    probs = [logit_to_prob(z, fitted["midpoint"], fitted["slope"]) for z in zs]
    thr = threshold_for_fpr(ys, probs, _FPR_TARGET)
    m = metrics_at(ys, probs, thr)
    out.update(
        accepted=True,
        midpoint=fitted["midpoint"],
        slope=fitted["slope"],
        threshold_fpr5=thr,
        tpr_at_fpr5=round(m["tpr_recall"], 3),
    )
    return out


def auto_calibrate_scorer(
    config: Any,
    logits: Sequence[Optional[float]],
    labels: Sequence[int],
    report: Optional[Dict[str, Any]] = None,
) -> bool:
    """Hiệu chuẩn thang điểm z của mô hình tổng hợp và ghi midpoint/slope vào `config`.

    Trả True nếu đã cập nhật; False thì giữ nguyên thang điểm trong config.
    """
    res = fit_logit_calibration(logits, labels)
    if report is not None:
        report["scorer"] = res
    if not res.get("accepted"):
        print(
            f"   ⚠️ Tự hiệu chuẩn: giữ thang điểm mặc định "
            f"(n={res.get('n')}, AUROC={res.get('auroc', float('nan')):.3f} < {_MIN_AUROC})."
        )
        return False
    config.ai_logit_midpoint = float(res["midpoint"])
    config.ai_logit_slope = float(res["slope"])
    print(
        f"   🎯 Tự hiệu chuẩn mô hình tổng hợp: AUROC {res['auroc']:.3f} | dịch z {res['midpoint']:+.2f} "
        f"(scale {res['slope']:.2f}) | bắt {res['tpr_at_fpr5'] * 100:.1f}% văn AI tại FPR ≤ {_FPR_TARGET * 100:.0f}% (n={res['n']})."
    )
    return True


def format_calibration_report(report: Dict[str, Any]) -> str:
    """Một dòng tóm tắt tự hiệu chuẩn cho console/báo cáo; rỗng nếu không hiệu chuẩn được."""
    res = report.get("scorer") or {}
    if res.get("accepted"):
        return f"mô hình tổng hợp AUROC {res['auroc']:.3f} (TPR {res['tpr_at_fpr5'] * 100:.0f}% @ FPR 5%, n={res['n']})"
    return ""
