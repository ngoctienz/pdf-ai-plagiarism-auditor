#!/usr/bin/env python3
"""Fit hiệu chuẩn & trọng số Ensemble từ file điểm thô (--dump-scores của benchmark.py).

Quy trình (không dùng tập test để chọn tham số):
  1. Chia dữ liệu 50% holdout (test) / 50% phát triển (dev), phân tầng theo nhãn.
  2. Trên dev: chia 70% fit / 30% tune.
  3. Fit midpoint/slope cho Binoculars & Fast-DetectGPT bằng Platt scaling trên fit.
  4. Với mỗi giá trị shrink k trong lưới: tính xác suất đã hiệu chuẩn + shrinkage,
     fit trọng số Ensemble (simplex, logistic loss) trên fit, đo log-loss trên tune.
     Chọn k tốt nhất trên tune.
  5. Fit lại trọng số trên toàn bộ dev với k đã chọn, rồi đánh giá MỘT LẦN trên holdout:
     so sánh pipeline mặc định (midpoint/slope/trọng số hiện hành) với pipeline đã fit.

Cách dùng:
  python benchmarks/fit_calibration.py \
      --scores benchmarks/scores_iccsies_neural.jsonl \
      --out benchmarks/calibration_fit.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load_benchmark_module():
    bench_path = Path(__file__).resolve().parent / "benchmark.py"
    spec = importlib.util.spec_from_file_location("pdf_auditor_benchmark", bench_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench = _load_benchmark_module()

from pdf_auditor.ai_detectors.calibration import (  # noqa: E402
    _shrink_to_neutral,
    binoculars_score_to_prob,
    fastdetect_score_to_prob,
)
from pdf_auditor.models import AuditConfig  # noqa: E402

DEFAULT_WEIGHTS = (0.45, 0.40, 0.15)


def _logit(prob_pct: float) -> float:
    p = min(0.999, max(0.001, prob_pct / 100.0))
    return math.log(p / (1.0 - p))


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def log_loss(labels: Sequence[int], probs_pct: Sequence[float]) -> float:
    eps = 1e-6
    total = 0.0
    for y, p in zip(labels, probs_pct):
        q = min(1.0 - eps, max(eps, p / 100.0))
        total += -(y * math.log(q) + (1 - y) * math.log(1.0 - q))
    return total / max(1, len(labels))


def _softmax(u: Sequence[float]) -> List[float]:
    m = max(u)
    ex = [math.exp(v - m) for v in u]
    s = sum(ex) or 1.0
    return [v / s for v in ex]


def fit_simplex_weights(
    prob_rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    init: Sequence[float] = DEFAULT_WEIGHTS,
    iters: int = 800,
    lr: float = 0.8,
    l2: float = 1e-4,
) -> List[float]:
    """Fit trọng số simplex cho Ensemble tuyến tính sum(w_j * p_j) bằng logistic loss.

    Tối ưu trực tiếp trong không gian xác suất để khớp đúng cách `calibration.py`
    tổng hợp (weighted average), không phải trọng số logit.
    """
    dim = len(prob_rows[0])
    u = [math.log(max(1e-3, w)) for w in init[:dim]]
    n = max(1, len(labels))
    for _ in range(iters):
        w = _softmax(u)
        grad = [0.0] * dim
        for probs, y in zip(prob_rows, labels):
            p = sum(w[j] * probs[j] for j in range(dim))  # thang 0..100
            err = p / 100.0 - y
            for j in range(dim):
                # dL/du_j = (q - y) * w_j * (probs_j - p) / 100
                grad[j] += err * w[j] * (probs[j] - p) / 100.0
        for j in range(dim):
            u[j] -= lr * (grad[j] / n + l2 * u[j])
    return [round(x, 4) for x in _softmax(u)]


def load_score_rows(path: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            label = rec.get("label")
            if label is None:
                continue
            # Fit fusion 3 lớp cần đủ cả hai lớp neural + stylometry cho mỗi dòng.
            if rec.get("bino_raw") is None or rec.get("fastdetect_raw") is None:
                continue
            rec["label"] = int(label)
            rec["word_count"] = int(rec.get("word_count") or 0)
            rows.append(rec)
    if not rows:
        raise ValueError(
            "File điểm không có dòng hợp lệ nào (cần label + bino_raw + fastdetect_raw từ --dump-scores)."
        )
    return rows


def _stratified_halves(rows: List[Dict[str, object]], seed: int) -> Tuple[List[int], List[int]]:
    rng = random.Random(seed)
    a, b = [], []
    for label in (0, 1):
        idx = [i for i, r in enumerate(rows) if r["label"] == label]
        rng.shuffle(idx)
        half = len(idx) // 2
        a.extend(idx[:half])
        b.extend(idx[half:])
    return a, b


def _split_dev(rows: List[Dict[str, object]], seed: int) -> Tuple[List[int], List[int]]:
    rng = random.Random(seed)
    fit, tune = [], []
    for label in (0, 1):
        idx = [i for i, r in enumerate(rows) if r["label"] == label]
        rng.shuffle(idx)
        cut = int(len(idx) * 0.7)
        fit.extend(idx[:cut])
        tune.extend(idx[cut:])
    return fit, tune


def _calibrate_rows(
    rows: List[Dict[str, object]],
    idx: List[int],
    bino_cal: Dict[str, float],
    fd_cal: Dict[str, float],
    shrink_k: float,
) -> Tuple[List[List[float]], List[int]]:
    """Trả về (xác suất 3 lớp đã hiệu chuẩn + shrinkage, nhãn)."""
    probs: List[List[float]] = []
    labels: List[int] = []
    for i in idx:
        r = rows[i]
        wc = int(r["word_count"]) if r.get("word_count") else 300
        bino_raw = r.get("bino_raw")
        fd_raw = r.get("fastdetect_raw")
        stylo = r.get("stylometry_prob")
        p_b = (
            _shrink_to_neutral(
                binoculars_score_to_prob(float(bino_raw), bino_cal["midpoint"], bino_cal["slope"]),
                wc,
                shrink_k,
            )
            if bino_raw is not None
            else 50.0
        )
        p_f = (
            _shrink_to_neutral(
                fastdetect_score_to_prob(float(fd_raw), fd_cal["midpoint"], fd_cal["slope"]),
                wc,
                shrink_k,
            )
            if fd_raw is not None
            else 50.0
        )
        p_s = float(stylo) if stylo is not None else 50.0
        probs.append([p_b, p_f, p_s])
        labels.append(int(r["label"]))
    return probs, labels


def _fuse(prob_rows: Sequence[Sequence[float]], weights: Sequence[float]) -> List[float]:
    return [sum(w * p for w, p in zip(weights, row)) for row in prob_rows]


def _evaluate(labels: Sequence[int], scores: Sequence[float], n_boot: int) -> Dict[str, object]:
    lab = list(labels)
    sc = list(scores)
    out: Dict[str, object] = {
        "n": len(lab),
        "auroc": round(bench.auroc(lab, sc), 4),
        "pr_auc": round(bench.average_precision(lab, sc), 4),
        "log_loss": round(log_loss(lab, sc), 4),
        "calibration": {k: round(v, 4) for k, v in bench.calibration_metrics(lab, sc).items()},
        "bootstrap": bench.bootstrap_ci(lab, sc, n_boot=n_boot),
        "operating_points": {},
    }
    # Ngưỡng chọn trên chính holdout chỉ mang tính tham khảo (so sánh tương đối
    # giữa pipeline mặc định và pipeline đã fit), không phải quy trình chọn ngưỡng chuẩn.
    for target in (0.01, 0.05, 0.10):
        thr = bench.threshold_for_fpr(lab, sc, target)
        m = bench.metrics_at(lab, sc, thr)
        out["operating_points"][f"fpr_target={target:.0%}"] = {
            k: round(v, 4) for k, v in m.items()
        }
    return out


def fit_calibration(
    rows: List[Dict[str, object]],
    seed: int = 42,
    k_grid: Sequence[float] = (5.0, 10.0, 20.0, 25.0, 40.0, 60.0, 80.0, 120.0, 200.0),
    n_boot: int = 200,
) -> Dict[str, object]:
    if len(rows) < 20:
        raise ValueError("Cần tối thiểu 20 dòng điểm hợp lệ để fit hiệu chuẩn ổn định.")

    dev_idx, holdout_idx = _stratified_halves(rows, seed)
    fit_idx, tune_idx = _split_dev(rows, seed + 1)

    # --- 1. Platt scaling từng lớp neural trên tập fit ---
    bino_pairs = [
        (float(rows[i]["bino_raw"]), int(rows[i]["label"]))
        for i in fit_idx
        if rows[i].get("bino_raw") is not None
    ]
    fd_pairs = [
        (float(rows[i]["fastdetect_raw"]), int(rows[i]["label"]))
        for i in fit_idx
        if rows[i].get("fastdetect_raw") is not None
    ]
    cfg = AuditConfig(pdf_path="calibration.pdf")

    bino_fit = bench._fit_sigmoid_1d([x for x, _ in bino_pairs], [y for _, y in bino_pairs], higher_is_ai=False)
    fd_fit = bench._fit_sigmoid_1d([x for x, _ in fd_pairs], [y for _, y in fd_pairs], higher_is_ai=True)
    bino_cal = bino_fit or {"midpoint": cfg.bino_midpoint, "slope": cfg.bino_slope}
    fd_cal = fd_fit or {"midpoint": cfg.fastdetect_midpoint, "slope": cfg.fastdetect_slope}

    # --- 2. Chọn shrink k trên tập tune ---
    best_k = 40.0
    best_tune_loss = float("inf")
    tune_scan: Dict[str, float] = {}
    for k in k_grid:
        fit_probs, fit_labels = _calibrate_rows(rows, fit_idx, bino_cal, fd_cal, k)
        tune_probs, tune_labels = _calibrate_rows(rows, tune_idx, bino_cal, fd_cal, k)
        if len({y for y in fit_labels}) < 2 or len({y for y in tune_labels}) < 2:
            continue
        weights = fit_simplex_weights(fit_probs, fit_labels)
        tune_scores = _fuse(tune_probs, weights)
        loss = log_loss(tune_labels, tune_scores)
        tune_scan[f"k={k:g}"] = round(loss, 4)
        if loss < best_tune_loss:
            best_tune_loss = loss
            best_k = float(k)

    # --- 3. Fit lại trọng số trên toàn bộ dev với k đã chọn ---
    dev_probs, dev_labels = _calibrate_rows(rows, dev_idx, bino_cal, fd_cal, best_k)
    fitted_weights = fit_simplex_weights(dev_probs, dev_labels)

    # --- 4. Đánh giá một lần trên holdout: mặc định vs đã fit ---
    test_probs_fit, test_labels = _calibrate_rows(rows, holdout_idx, bino_cal, fd_cal, best_k)
    test_probs_default, _ = _calibrate_rows(
        rows,
        holdout_idx,
        {"midpoint": cfg.bino_midpoint, "slope": cfg.bino_slope},
        {"midpoint": cfg.fastdetect_midpoint, "slope": cfg.fastdetect_slope},
        cfg.shrinkage_k,
    )
    fitted_scores = _fuse(test_probs_fit, fitted_weights)
    default_scores = _fuse(test_probs_default, list(DEFAULT_WEIGHTS))

    result: Dict[str, object] = {
        "n_total": len(rows),
        "n_dev": len(dev_idx),
        "n_holdout": len(holdout_idx),
        "suggested_binoculars_calibration": {
            "midpoint": round(float(bino_cal["midpoint"]), 4),
            "slope": round(float(bino_cal["slope"]), 4),
            "higher_is_ai": False,
        },
        "suggested_fastdetect_calibration": {
            "midpoint": round(float(fd_cal["midpoint"]), 4),
            "slope": round(float(fd_cal["slope"]), 4),
            "higher_is_ai": True,
        },
        "suggested_shrinkage_k": best_k,
        "suggested_ensemble_weights": {
            "binoculars": fitted_weights[0],
            "fastdetect": fitted_weights[1],
            "stylometry": fitted_weights[2],
        },
        "tune_log_loss_by_k": tune_scan,
        "holdout_metrics": {
            "default_pipeline": _evaluate(test_labels, default_scores, n_boot),
            "fitted_pipeline": _evaluate(test_labels, fitted_scores, n_boot),
        },
        "note": (
            "Chỉ dùng được khi có điểm neural thật (Binoculars + Fast-DetectGPT). "
            "Số đo trên miền tin tức ICCIES không suy ra cho luận văn — hãy fit lại trên dữ liệu miền đích."
        ),
    }
    result["drop_in_snippet"] = (
        "bino_midpoint={m_b}, bino_slope={s_b}, fastdetect_midpoint={m_f}, "
        "fastdetect_slope={s_f}, shrinkage_k={k}, ensemble_weights={w}"
    ).format(
        m_b=result["suggested_binoculars_calibration"]["midpoint"],  # type: ignore[index]
        s_b=result["suggested_binoculars_calibration"]["slope"],  # type: ignore[index]
        m_f=result["suggested_fastdetect_calibration"]["midpoint"],  # type: ignore[index]
        s_f=result["suggested_fastdetect_calibration"]["slope"],  # type: ignore[index]
        k=best_k,
        w=result["suggested_ensemble_weights"],  # type: ignore[index]
    )
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, help="JSONL xuất từ `benchmark.py --dump-scores`")
    ap.add_argument("--out", default=None, help="Ghi kết quả JSON ra file này")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument(
        "--k-grid",
        default="5,10,20,25,40,60,80,120,200",
        help="Danh sách shrink k (phân tách bằng dấu phẩy)",
    )
    args = ap.parse_args(argv)

    rows = load_score_rows(args.scores)
    k_grid = tuple(float(x) for x in args.k_grid.split(",") if x.strip())
    result = fit_calibration(rows, seed=args.seed, k_grid=k_grid, n_boot=args.bootstrap)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Đã ghi {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
