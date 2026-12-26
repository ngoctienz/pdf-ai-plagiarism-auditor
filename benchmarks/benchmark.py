#!/usr/bin/env python3
"""Benchmark độ chính xác phát hiện văn bản AI tiếng Việt.

Đo AUROC, PR-AUC, khoảng tin cậy 95% bootstrap, FPR/TPR theo ngưỡng,
ECE/Brier, lát cắt theo độ dài/miền, và chọn ngưỡng theo FPR mục tiêu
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
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Chỉ số và khớp sigmoid dùng chung với runtime (tự hiệu chuẩn) để benchmark và pipeline tính một cách.
from pdf_auditor.ai_detectors.metrics import (  # noqa: E402
    auroc,
    average_precision,
    fit_sigmoid_1d as _fit_sigmoid_1d,
    metrics_at,
    threshold_for_fpr,
)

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
    for key in ("split_group", "group_id", "source_id", "document_id", "article_id", "original_id"):
        value = r.get(key)
        if value is not None and str(value).strip():
            out["split_group"] = str(value).strip()
            break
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
        data = _fetch_json_with_retry(url)
        for item in data.get("rows", []):
            row = _normalize_row(item["row"])
            row["domain"] = "news-iccsies2025"
            rows.append(row)
        print(f"offset {offset}: {len(rows)} mẫu", file=sys.stderr)
        time.sleep(1.0)  # tránh bị giới hạn tần suất của datasets-server
    return rows


def _fetch_json_with_retry(url: str, timeout: int = 120, retries: int = 8) -> Dict[str, object]:
    """Gọi datasets-server có backoff khi gặp 429/5xx để benchmark không đứt giữa chừng."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code not in (429, 500, 502, 503, 504):
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            try:
                delay = float(retry_after) if retry_after else 0.0
            except ValueError:
                delay = 0.0
            time.sleep(max(delay, min(60.0, 2.0 ** attempt)))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            time.sleep(min(60.0, 2.0 ** attempt))
    assert last_err is not None
    raise last_err


def score_rows(
    rows: List[Row],
    scorer: str,
    allow_partial_ensemble: bool = False,
) -> Tuple[List[float], List[Dict[str, object]], List[str]]:
    """Chấm điểm từng mẫu và trả về (điểm 0..100, chi tiết điểm thô từng lớp, danh sách lớp neural bị thiếu)."""
    missing_layers: List[str] = []
    if scorer.startswith("column:"):
        col = scorer.split(":", 1)[1]
        scores = []
        records: List[Dict[str, object]] = []
        for r in rows:
            if col not in r or r[col] is None:
                raise ValueError(f"Thiếu cột '{col}' trong dữ liệu đầu vào.")
            val = float(r[col])  # type: ignore[arg-type]
            scores.append(val)
            records.append(
                {
                    "label": r["label"],
                    "domain": r.get("domain", "unknown"),
                    "word_count": len(str(r["text"]).split()),
                    "score": val,
                    col: val,
                }
            )
        return scores, records, missing_layers

    if scorer == "stylometry":
        from pdf_auditor.ai_detectors.stylometry_layer import (
            compute_stylometry_vn,
            get_vietnamese_tokenizer,
        )

        tokenize_fn, stylo_engine = get_vietnamese_tokenizer()
        scores = []
        records = []
        for r in rows:
            txt = str(r["text"])
            sp, burst, ttr, cliche_hits, _ = compute_stylometry_vn(txt, tokenize_fn)
            scores.append(sp)
            records.append(
                {
                    "label": r["label"],
                    "domain": r.get("domain", "unknown"),
                    "word_count": len(txt.split()),
                    "score": sp,
                    "stylometry_prob": sp,
                    "burstiness_std": burst,
                    "ttr_value": ttr,
                    "cliche_hits": cliche_hits,
                    "stylometry_engine": stylo_engine,
                }
            )
        return scores, records, missing_layers

    if scorer in ("binoculars", "fastdetect", "ensemble"):
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                f"Không thể chạy --scorer {scorer} vì chưa cài PyTorch. "
                "Hãy chạy trên môi trường có GPU/PyTorch (vd Google Colab) hoặc cài: pip install -e \".[full]\""
            ) from exc

        from pdf_auditor.ai_detectors.calibration import binoculars_score_to_prob, fastdetect_score_to_prob
        from pdf_auditor.ai_detectors.neural import run_signal_extraction
        from pdf_auditor.ai_detectors.scorer import AIScorer
        from pdf_auditor.ai_detectors.stylometry_layer import compute_stylometry_vn, get_vietnamese_tokenizer
        from pdf_auditor.models import AuditConfig
        from pdf_auditor.runtime import resolve_device

        cfg = AuditConfig(pdf_path="benchmark.pdf", enable_sentence_drilldown=False)
        tokenize_fn, stylo_engine = get_vietnamese_tokenizer()
        texts = [str(r["text"]) for r in rows]
        run = run_signal_extraction(list(dict.fromkeys(texts)), cfg, resolve_device(cfg.device))

        # Kiểm tra chặt: tuyệt đối không âm thầm trả điểm 50.0 giả khi mô hình lỗi/thiếu!
        has_bino = run.pair_ok and any("xppl" in v for v in run.pair.values())
        has_fd = run.pair_ok and any("fd_base" in v for v in run.pair.values())
        if scorer == "binoculars" and not has_bino:
            raise RuntimeError(
                "Lớp Binoculars không trả về điểm thô nào (kiểm tra cài đặt `transformers`, VRAM hoặc lỗi tải model)."
            )
        if scorer == "fastdetect" and not has_fd:
            raise RuntimeError("Lớp Fast-DetectGPT không trả về điểm thô nào (cặp model chấm không chạy được).")
        if scorer == "ensemble":
            if not has_bino and not has_fd:
                raise RuntimeError(
                    f"Scorer `ensemble` không chạy được lớp neural nào (cặp model={'OK' if run.pair_ok else 'LỖI'}, "
                    f"model phụ={run.extra_model}). Hãy chạy trên môi trường có GPU/PyTorch + Transformers."
                )
            if not run.extra_ok:
                # Model chấm phụ (SeaLLMs) chỉ là tín hiệu thứ 12: thiếu nó vẫn chấm được bằng bộ hệ số 10 tín hiệu.
                missing_layers.append("fastdetect-extra")
                msg = f"Scorer `ensemble` chạy không có model chấm phụ ({run.extra_model})."
                if not allow_partial_ensemble:
                    raise RuntimeError(msg + " Truyền --allow-partial-ensemble nếu bạn cố ý đo như vậy.")
                print(f"⚠️  CẢNH BÁO: {msg}", file=sys.stderr)

        scorer_model = AIScorer()
        scores = []
        records = []
        for r, text in zip(rows, texts):
            sig = {**(run.pair.get(text) or {}), **(run.extra.get(text) or {})}
            sp, burst, ttr, cliche_hits, _ = compute_stylometry_vn(text, tokenize_fn)
            bino_raw = sig.get("xppl")
            fd_raw = sig.get("fd_base")
            bino_unshrunk = (
                binoculars_score_to_prob(bino_raw, cfg.bino_midpoint, cfg.bino_slope) if bino_raw is not None else None
            )
            fd_unshrunk = (
                fastdetect_score_to_prob(fd_raw, cfg.fastdetect_midpoint, cfg.fastdetect_slope)
                if fd_raw is not None else None
            )
            if scorer == "binoculars":
                if bino_unshrunk is None:
                    raise RuntimeError(f"Mẫu '{text[:40]}…' thiếu điểm Binoculars.")
                sc = bino_unshrunk
            elif scorer == "fastdetect":
                if fd_unshrunk is None:
                    raise RuntimeError(f"Mẫu '{text[:40]}…' thiếu điểm Fast-DetectGPT.")
                sc = fd_unshrunk
            else:
                # Mỗi mẫu là một đoạn đứng một mình -> mô hình tổng hợp dùng bộ hệ số chỉ theo tín hiệu riêng đoạn.
                result = scorer_model.score({**sig, "stylo": sp}, None, cfg.ai_logit_midpoint, cfg.ai_logit_slope)
                if result is None:
                    raise RuntimeError(
                        "Mô hình tổng hợp chưa khớp hệ số (ai_detectors/coefficients.py trống): chạy benchmarks/fit_ai_model.py."
                    )
                sc = float(result.prob)

            scores.append(sc)
            records.append(
                {
                    "label": r["label"],
                    "domain": r.get("domain", "unknown"),
                    "split_group": r.get("split_group"),
                    "word_count": len(text.split()),
                    "score": sc,
                    "bino_raw": bino_raw,
                    "bino_prob_unshrunk": bino_unshrunk,
                    "fastdetect_raw": fd_raw,
                    "fastdetect_prob_unshrunk": fd_unshrunk,
                    "stylometry_prob": sp,
                    "burstiness_std": burst,
                    "ttr_value": ttr,
                    "cliche_hits": cliche_hits,
                    # Tín hiệu thô để khớp lại mô hình tổng hợp ngoại tuyến (benchmarks/fit_ai_model.py)
                    "signals": sig,
                    "ensemble_prob": sc if scorer == "ensemble" else None,
                    "stylo_engine": stylo_engine,
                }
            )
        return scores, records, missing_layers

    raise ValueError(
        f"Scorer không hỗ trợ: {scorer} (hỗ trợ: stylometry, binoculars, fastdetect, ensemble, column:<tên>)"
    )


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * pct / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def bootstrap_ci(
    labels: List[int],
    scores: List[float],
    n_boot: int = 300,
    seed: int = 42,
) -> Dict[str, object]:
    """Khoảng tin cậy 95% percentile bootstrap cho AUROC và PR-AUC."""
    if n_boot <= 0 or len(labels) < 6:
        return {}
    rng = random.Random(seed)
    n = len(labels)
    aucs: List[float] = []
    aps: List[float] = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ls = [labels[i] for i in idx]
        if len(set(ls)) < 2:
            continue
        ss = [scores[i] for i in idx]
        aucs.append(auroc(ls, ss))
        aps.append(average_precision(ls, ss))
    if not aucs:
        return {}
    return {
        "n_boot": len(aucs),
        "auroc_ci95": [round(_percentile(aucs, 2.5), 4), round(_percentile(aucs, 97.5), 4)],
        "pr_auc_ci95": [round(_percentile(aps, 2.5), 4), round(_percentile(aps, 97.5), 4)],
    }


def bootstrap_metric_ci(
    labels: List[int],
    scores: List[float],
    threshold: float,
    n_boot: int = 300,
    seed: int = 42,
) -> Dict[str, object]:
    """Khoảng tin cậy 95% cho TPR/FPR tại một ngưỡng cố định."""
    if n_boot <= 0 or len(labels) < 6:
        return {}
    rng = random.Random(seed)
    n = len(labels)
    tprs: List[float] = []
    fprs: List[float] = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ls = [labels[i] for i in idx]
        if len(set(ls)) < 2:
            continue
        ss = [scores[i] for i in idx]
        m = metrics_at(ls, ss, threshold)
        tprs.append(m["tpr_recall"])
        fprs.append(m["fpr"])
    if not tprs:
        return {}
    return {
        "tpr_ci95": [round(_percentile(tprs, 2.5), 4), round(_percentile(tprs, 97.5), 4)],
        "fpr_ci95": [round(_percentile(fprs, 2.5), 4), round(_percentile(fprs, 97.5), 4)],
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


def stratified_split(rows: List[Row], scores: List[float], seed: int = 42) -> Tuple[List[int], List[int]]:
    """Split dữ liệu theo nhãn; giữ các mẫu cùng tài liệu/nguồn ở cùng một tập nếu có group ID."""
    del scores
    rng = random.Random(seed)
    if not any(r.get("split_group") for r in rows):
        calib: List[int] = []
        test: List[int] = []
        for label in (0, 1):
            idx = [i for i, r in enumerate(rows) if r["label"] == label]
            rng.shuffle(idx)
            half = len(idx) // 2
            calib.extend(idx[:half])
            test.extend(idx[half:])
        return calib, test

    groups: Dict[str, List[int]] = {}
    for i, row in enumerate(rows):
        group = str(row.get("split_group") or f"__row_{i}")
        groups.setdefault(group, []).append(i)

    totals = {label: sum(1 for r in rows if r["label"] == label) for label in (0, 1)}
    target = {label: totals[label] / 2.0 for label in (0, 1)}
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda item: len(item[1]), reverse=True)
    calib, test = [], []
    calib_counts = {0: 0, 1: 0}
    test_counts = {0: 0, 1: 0}

    for _, indices in group_items:
        group_counts = {label: sum(1 for i in indices if rows[i]["label"] == label) for label in (0, 1)}
        test_cost = sum(
            (test_counts[label] + group_counts[label] - target[label]) ** 2
            - (test_counts[label] - target[label]) ** 2
            for label in (0, 1)
        )
        calib_cost = sum(
            (calib_counts[label] + group_counts[label] - target[label]) ** 2
            - (calib_counts[label] - target[label]) ** 2
            for label in (0, 1)
        )
        destination, counts = (test, test_counts) if test_cost <= calib_cost else (calib, calib_counts)
        destination.extend(indices)
        for label in (0, 1):
            counts[label] += group_counts[label]

    return calib, test


def _split_strategy(rows: List[Row]) -> str:
    grouped = sum(1 for r in rows if r.get("split_group"))
    if not grouped:
        return "random_stratified_no_group_metadata"
    if grouped < len(rows):
        return "grouped_with_unidentified_rows"
    return "grouped_by_split_group"


LENGTH_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("<120 từ", 0, 120),
    ("120-250 từ", 120, 250),
    (">250 từ", 250, 10**9),
)


def _slice_report(
    labels: List[int],
    scores: List[float],
    thresholds: Dict[str, float],
) -> Dict[str, object]:
    n_human = labels.count(0)
    n_ai = labels.count(1)
    block: Dict[str, object] = {
        "n": len(labels),
        "n_human": n_human,
        "n_ai": n_ai,
        # Lát cắt quá ít mẫu ở một lớp thì AUROC/PR-AUC rất nhiễu — chỉ đọc tham khảo.
        "reliable": bool(n_human >= 5 and n_ai >= 5),
        "auroc": round(auroc(labels, scores), 4),
        "pr_auc": round(average_precision(labels, scores), 4),
    }
    at_ops: Dict[str, Dict[str, float]] = {}
    for name, thr in thresholds.items():
        m = metrics_at(labels, scores, thr)
        at_ops[name] = {
            "threshold": thr,
            "tpr_recall": round(m["tpr_recall"], 4),
            "fpr": round(m["fpr"], 4),
        }
    block["at_ops"] = at_ops
    return block


def length_slices(
    rows: List[Row],
    labels: List[int],
    scores: List[float],
    thresholds: Dict[str, float] | None = None,
) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    for name, lo, hi in LENGTH_BUCKETS:
        idx = [i for i, r in enumerate(rows) if lo <= len(str(r["text"]).split()) < hi]
        if idx and len({labels[i] for i in idx}) == 2:
            out[name] = _slice_report(
                [labels[i] for i in idx],
                [scores[i] for i in idx],
                thresholds or {},
            )
    return out


def domain_slices(
    rows: List[Row],
    labels: List[int],
    scores: List[float],
    thresholds: Dict[str, float] | None = None,
) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    domains = sorted({str(r.get("domain", "unknown")) for r in rows})
    for dom in domains:
        idx = [i for i, r in enumerate(rows) if str(r.get("domain", "unknown")) == dom]
        if len(idx) >= 4 and len({labels[i] for i in idx}) == 2:
            out[dom] = _slice_report(
                [labels[i] for i in idx],
                [scores[i] for i in idx],
                thresholds or {},
            )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["iccsies"], default=None)
    ap.add_argument("--data", default=None, help="File JSONL/CSV có text + label")
    ap.add_argument(
        "--scorer",
        default="stylometry",
        help="stylometry | binoculars | fastdetect | ensemble | column:<tên cột>",
    )
    ap.add_argument("--per-offset", type=int, default=10)
    ap.add_argument("--offset-shift", type=int, default=2000, help="Offset bắt đầu lấy mẫu ICCIES (mặc định 2000 để tách khỏi mẫu hiệu chuẩn stylometry)")
    ap.add_argument("--out", default=None, help="Ghi kết quả tổng hợp JSON vào file này")
    ap.add_argument(
        "--dump-scores",
        default=None,
        help="Xuất điểm thô & xác suất từng mẫu ra JSONL để hiệu chuẩn midpoint/slope ngoại tuyến",
    )
    ap.add_argument(
        "--allow-partial-ensemble",
        action="store_true",
        help="Cho phép chạy --scorer ensemble khi thiếu 1 trong 2 lớp neural (sẽ in cảnh báo)",
    )
    ap.add_argument(
        "--bootstrap",
        type=int,
        default=300,
        help="Số lần bootstrap cho khoảng tin cậy 95%% (0 = tắt)",
    )
    ap.add_argument("--seed", type=int, default=42, help="Seed cố định cho split & bootstrap")
    args = ap.parse_args()

    if args.source == "iccsies":
        rows = fetch_iccsies_sample(per_offset=args.per_offset, offset_shift=args.offset_shift)
    elif args.data:
        rows = load_rows(args.data)
    else:
        ap.error("Cần --source iccsies hoặc --data <file>")

    labels = [int(r["label"]) for r in rows]  # type: ignore[arg-type]
    scores, records, missing_layers = score_rows(
        rows, args.scorer, allow_partial_ensemble=args.allow_partial_ensemble
    )
    calib_idx, test_idx = stratified_split(rows, scores, seed=args.seed)
    split_strategy = _split_strategy(rows)
    if split_strategy != "grouped_by_split_group":
        print(
            "⚠️ Chia tập chưa thể bảo đảm tách theo tài liệu/nguồn; "
            "kết quả có thể bị ảnh hưởng bởi rò rỉ giữa mẫu liên quan.",
            file=sys.stderr,
        )
    calib_labels = [labels[i] for i in calib_idx]
    calib_scores = [scores[i] for i in calib_idx]
    test_labels = [labels[i] for i in test_idx]
    test_scores = [scores[i] for i in test_idx]

    result: Dict[str, object] = {
        "scorer": args.scorer,
        "partial_ensemble": bool(missing_layers),
        "missing_neural_layers": missing_layers,
        "n": len(rows),
        "n_human": labels.count(0),
        "n_ai": labels.count(1),
        "n_calib": len(calib_idx),
        "n_test": len(test_idx),
        "split_strategy": split_strategy,
        "auroc_all": round(auroc(labels, scores), 4),
        "auroc_test": round(auroc(test_labels, test_scores), 4),
        "pr_auc_all": round(average_precision(labels, scores), 4),
        "pr_auc_test": round(average_precision(test_labels, test_scores), 4),
        "calibration_test": {k: round(v, 4) for k, v in calibration_metrics(test_labels, test_scores).items()},
        "bootstrap_test": bootstrap_ci(test_labels, test_scores, n_boot=args.bootstrap, seed=args.seed),
        "operating_points": {},
    }

    # Nếu có điểm thô (Binoculars / Fast-DetectGPT), tự động gợi ý midpoint/slope trên tập hiệu chuẩn
    if args.scorer in ("binoculars", "ensemble") and any(r.get("bino_raw") is not None for r in records):
        raw_c = [float(records[i]["bino_raw"]) for i in calib_idx if records[i].get("bino_raw") is not None]
        lbl_c = [labels[i] for i in calib_idx if records[i].get("bino_raw") is not None]
        fitted = _fit_sigmoid_1d(raw_c, lbl_c, higher_is_ai=False)
        if fitted:
            result["suggested_binoculars_calibration"] = fitted
    if args.scorer in ("fastdetect", "ensemble") and any(r.get("fastdetect_raw") is not None for r in records):
        raw_c = [float(records[i]["fastdetect_raw"]) for i in calib_idx if records[i].get("fastdetect_raw") is not None]
        lbl_c = [labels[i] for i in calib_idx if records[i].get("fastdetect_raw") is not None]
        fitted = _fit_sigmoid_1d(raw_c, lbl_c, higher_is_ai=True)
        if fitted:
            result["suggested_fastdetect_calibration"] = fitted

    op_thresholds: Dict[str, float] = {}
    for target in (0.01, 0.05, 0.10):
        thr = threshold_for_fpr(calib_labels, calib_scores, target)
        op_name = f"calibration_fpr_target={target:.0%}"
        op_thresholds[op_name] = thr
        m = metrics_at(test_labels, test_scores, thr)
        entry: Dict[str, object] = {k: round(v, 4) for k, v in m.items()}
        entry.update(bootstrap_metric_ci(test_labels, test_scores, thr, n_boot=args.bootstrap, seed=args.seed))
        result["operating_points"][op_name] = entry  # type: ignore[index]
    for thr in (50.0, 65.0, 75.0):
        m = metrics_at(test_labels, test_scores, thr)
        result["operating_points"][f"threshold={thr:.0f}"] = {  # type: ignore[index]
            k: round(v, 4) for k, v in m.items()
        }

    # Lát cắt độ dài & miền: AUROC/PR-AUC riêng + TPR/FPR tại các ngưỡng vận hành toàn cục.
    result["length_slices"] = length_slices(rows, labels, scores, op_thresholds)
    result["domain_slices"] = domain_slices(rows, labels, scores, op_thresholds)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Đã ghi {args.out}", file=sys.stderr)
    if args.dump_scores:
        with open(args.dump_scores, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Đã xuất {len(records)} dòng điểm thô ra {args.dump_scores}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
