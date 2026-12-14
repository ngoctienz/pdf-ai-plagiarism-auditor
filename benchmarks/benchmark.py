#!/usr/bin/env python3
"""Benchmark độ chính xác phát hiện văn bản AI tiếng Việt.

Đo AUROC, FPR/TPR theo ngưỡng, ECE/Brier và chọn ngưỡng theo FPR mục tiêu
trên tập hiệu chuẩn riêng rồi đánh giá trên tập kiểm tra (không chọn ngưỡng
trên chính tập báo cáo).

Ví dụ:
  # Mẫu phân tầng ICCIES-2025 (tin tức VN, CC BY 4.0), chấm bằng stylometry
  python benchmarks/benchmark.py --source iccies --scorer stylometry

  # Dữ liệu riêng dạng JSONL/CSV có cột text + label (0=người, 1=AI)
  python benchmarks/benchmark.py --data my_data.jsonl --scorer stylometry

  # Điểm đã chấm sẵn (vd chạy neural trên Colab rồi xuất JSONL có cột score 0-100)
  python benchmarks/benchmark.py --data scores.jsonl --scorer column:score
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

Row = Dict[str, object]


def load_rows(path: str) -> List[Row]:
    rows: List[Row] = []
    if path.endswith(".csv"):
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rows.append(_normalize_row(r))
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(_normalize_row(json.loads(line)))
    return [r for r in rows if r["text"] and r["label"] in (0, 1)]


def _normalize_row(r: Dict[str, object]) -> Row:
    text = r.get("text") or r.get("Text") or r.get("content") or ""
    raw_label = r.get("label", r.get("Label", r.get("is_ai")))
    label = None
    if isinstance(raw_label, str):
        low = raw_label.strip().lower()
        label = 1 if low in ("1", "ai", "machine", "generated") else 0 if low in ("0", "human", "người") else None
    elif raw_label is not None:
        label = int(raw_label)  # type: ignore[arg-type]
    out: Row = {"text": str(text), "label": label, "domain": r.get("domain", "unknown")}
    if r.get("score") is not None:
        out["score"] = float(r["score"])  # type: ignore[arg-type]
    return out


def fetch_iccsies_sample(per_offset: int = 10, offset_shift: int = 2000) -> List[Row]:
    """Lấy mẫu phân tầng từ ICCIES-2025-DetectAI/vietnamese_news_human_ai.

    Dataset sắp xếp 100k bài AI trước, 100k bài người sau; lấy đều theo offset
    để cân bằng hai lớp. offset_shift=2000 cho mẫu khác mẫu đã dùng hiệu chuẩn
    stylometry (offset bội số 4000).
    """
    rows: List[Row] = []
    for offset in range(offset_shift, 200_000, 4000):
        q = urllib.parse.urlencode(
            {
                "dataset": "ICCIES-2025-DetectAI/vietnamese_news_human_ai",
                "config": "default",
                "split": "train",
                "offset": offset,
                "length": per_offset,
            }
        )
        url = "https://datasets-server.huggingface.co/rows?" + q
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = json.load(resp)
        for item in data.get("rows", []):
            row = _normalize_row(item["row"])
            row["domain"] = "news-iccsies2025"
            rows.append(row)
        print(f"offset {offset}: {len(rows)} mẫu", file=sys.stderr)
    return rows


def score_rows(rows: List[Row], scorer: str) -> List[float]:
    if scorer.startswith("column:"):
        col = scorer.split(":", 1)[1]
        return [float(r[col]) for r in rows]  # type: ignore[arg-type]
    if scorer == "stylometry":
        from pdf_auditor.ai_detectors.stylometry_layer import (
            compute_stylometry_vn,
            get_vietnamese_tokenizer,
        )

        tokenize_fn, _ = get_vietnamese_tokenizer()
        return [compute_stylometry_vn(str(r["text"]), tokenize_fn)[0] for r in rows]
    if scorer in ("binoculars", "fastdetect", "ensemble"):
        from pdf_auditor.ai_detectors.ensemble import run_ai_detectors
        from pdf_auditor.models import AuditConfig, PageResult, ParagraphResult

        pages: List[PageResult] = []
        for idx, r in enumerate(rows, start=1):
            txt = str(r["text"])
            pa = ParagraphResult(
                page_num=idx,
                para_index=1,
                text=txt,
                word_count=len(txt.split()),
                bbox=(0.0, 0.0, 100.0, 100.0),
            )
            pages.append(
                PageResult(
                    page_num=idx,
                    page_width=595.0,
                    page_height=842.0,
                    full_text=txt,
                    opening_excerpt=txt[:120],
                    word_count=pa.word_count,
                    is_valid=True,
                    paragraphs=[pa],
                )
            )
        cfg = AuditConfig(
            pdf_path="benchmark.pdf",
            enable_sentence_drilldown=False,
            enable_web_check=False,
            exclude_quotes=False,
            exclude_references=False,
        )
        run_ai_detectors(pages, cfg)
        out: List[float] = []
        for p in pages:
            pa = p.paragraphs[0]
            if scorer == "binoculars":
                out.append(float(pa.bino_ai_prob if pa.bino_ai_prob is not None else 50.0))
            elif scorer == "fastdetect":
                out.append(float(pa.fastdetect_ai_prob if pa.fastdetect_ai_prob is not None else 50.0))
            else:
                out.append(float(pa.ensemble_ai_prob))
        return out
    raise ValueError(f"Scorer không hỗ trợ: {scorer} (hỗ trợ: stylometry, binoculars, fastdetect, ensemble, column:<tên>)")


def auroc(labels: List[int], scores: List[float]) -> float:
    pos = [s for l, s in zip(labels, scores) if l == 1]
    neg = [s for l, s in zip(labels, scores) if l == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum(1 for a in pos for b in neg if a > b) + 0.5 * sum(
        1 for a in pos for b in neg if a == b
    )
    return wins / (len(pos) * len(neg))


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


def calibration_metrics(labels: List[int], scores: List[float], bins: int = 10) -> Dict[str, float]:
    probs = [min(1.0, max(0.0, s / 100.0)) for s in scores]
    brier = sum((p - l) ** 2 for p, l in zip(probs, labels)) / max(1, len(labels))
    ece = 0.0
    for b in range(bins):
        idx = [i for i, p in enumerate(probs) if b / bins <= p < (b + 1) / bins or (b == bins - 1 and p == 1.0)]
        if idx:
            ece += len(idx) / len(labels) * abs(
                sum(probs[i] for i in idx) / len(idx) - sum(labels[i] for i in idx) / len(idx)
            )
    return {"brier": brier, "ece": ece}


def threshold_for_fpr(labels: List[int], scores: List[float], target_fpr: float) -> float:
    """Ngưỡng thấp nhất đạt FPR <= mục tiêu trên tập hiệu chuẩn."""
    neg_sorted = sorted((s for l, s in zip(labels, scores) if l == 0), reverse=True)
    if not neg_sorted:
        return 100.0
    allowed_fp = int(math.floor(target_fpr * len(neg_sorted)))
    if allowed_fp >= len(neg_sorted):
        return 0.0
    # Điểm của mẫu người thứ (allowed_fp+1) cao nhất: ngưỡng phải cao hơn nó.
    return round(min(100.0, neg_sorted[allowed_fp] + 0.1), 1)


def stratified_split(rows: List[Row], scores: List[float], seed: int = 42) -> Tuple[List[int], List[int]]:
    rng = random.Random(seed)
    calib: List[int] = []
    test: List[int] = []
    for label in (0, 1):
        idx = [i for i, r in enumerate(rows) if r["label"] == label]
        rng.shuffle(idx)
        half = len(idx) // 2
        calib.extend(idx[:half])
        test.extend(idx[half:])
    return calib, test


def length_slices(rows: List[Row], labels: List[int], scores: List[float]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for name, lo, hi in [("<80 từ", 0, 80), ("80-160 từ", 80, 160), (">160 từ", 160, 10**9)]:
        idx = [i for i, r in enumerate(rows) if lo <= len(str(r["text"]).split()) < hi]
        if idx and len({labels[i] for i in idx}) == 2:
            out[name] = {
                "n": len(idx),
                "auroc": auroc([labels[i] for i in idx], [scores[i] for i in idx]),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["iccsies"], default=None)
    ap.add_argument("--data", default=None, help="File JSONL/CSV có text + label")
    ap.add_argument("--scorer", default="stylometry", help="stylometry hoặc column:<tên cột điểm>")
    ap.add_argument("--per-offset", type=int, default=10)
    ap.add_argument("--out", default=None, help="Ghi kết quả JSON vào file này")
    args = ap.parse_args()

    if args.source == "iccsies":
        rows = fetch_iccsies_sample(per_offset=args.per_offset)
    elif args.data:
        rows = load_rows(args.data)
    else:
        ap.error("Cần --source iccsies hoặc --data <file>")

    labels = [int(r["label"]) for r in rows]  # type: ignore[arg-type]
    scores = score_rows(rows, args.scorer)
    calib_idx, test_idx = stratified_split(rows, scores)
    calib_labels = [labels[i] for i in calib_idx]
    calib_scores = [scores[i] for i in calib_idx]
    test_labels = [labels[i] for i in test_idx]
    test_scores = [scores[i] for i in test_idx]

    result: Dict[str, object] = {
        "scorer": args.scorer,
        "n": len(rows),
        "n_human": labels.count(0),
        "n_ai": labels.count(1),
        "auroc_all": round(auroc(labels, scores), 4),
        "auroc_test": round(auroc(test_labels, test_scores), 4),
        "calibration_test": {k: round(v, 4) for k, v in calibration_metrics(test_labels, test_scores).items()},
        "length_slices": length_slices(rows, labels, scores),
        "operating_points": {},
    }
    for target in (0.01, 0.05, 0.10):
        thr = threshold_for_fpr(calib_labels, calib_scores, target)
        m = metrics_at(test_labels, test_scores, thr)
        result["operating_points"][f"fpr<={target:.0%}"] = {  # type: ignore[index]
            k: round(v, 4) for k, v in m.items()
        }
    for thr in (50.0, 65.0, 75.0):
        m = metrics_at(test_labels, test_scores, thr)
        result["operating_points"][f"threshold={thr:.0f}"] = {  # type: ignore[index]
            k: round(v, 4) for k, v in m.items()
        }

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Đã ghi {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
