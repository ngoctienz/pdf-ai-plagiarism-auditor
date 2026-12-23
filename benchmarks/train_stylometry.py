#!/usr/bin/env python3
"""Huấn luyện lại bộ hệ số logistic của Lớp 3 Stylometry tiếng Việt.

Trích đúng đặc trưng của `pdf_auditor.ai_detectors.stylometry_layer` để bảo đảm
không lệch phân phối giữa huấn luyện và suy luận, fit logistic regression có
chuẩn hoá z-score + L2 trên tập huấn luyện, đánh giá trên tập kiểm tra riêng
(và chia nhóm nếu dữ liệu có `split_group`).

Ví dụ:
  # Mẫu huấn luyện ICCIES (offsets bội số 4000, tách khỏi mẫu benchmark offset 2000)
  python benchmarks/train_stylometry.py --source iccsies --per-offset 20 \
      --out benchmarks/stylometry_fit_iccsies.json

  # Dữ liệu miền đích (khuyến nghị: luận văn/báo cáo có nhãn)
  python benchmarks/train_stylometry.py --data my_data.jsonl

Script in ra các tuple `_LOGI_MU`, `_LOGI_SD`, `_LOGI_W`, `_LOGI_B` để cập nhật
`src/pdf_auditor/ai_detectors/stylometry_layer.py`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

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

from pdf_auditor.ai_detectors.stylometry_layer import (  # noqa: E402
    _extract_logistic_features,
    cliche_density_per_100w,
)
from pdf_auditor.text_utils import count_words  # noqa: E402


def extract_features_rows(rows: Sequence[Dict[str, object]]) -> Tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for r in rows:
        text = str(r.get("text") or r.get("Text") or r.get("content") or "")
        label = int(r["label"])
        cp, _, _ = cliche_density_per_100w(text)
        X.append(_extract_logistic_features(text, cp, count_words(text)))
        y.append(label)
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def fit_logistic(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 2.0,
    iters: int = 700,
    lr: float = 0.5,
) -> Tuple[List[float], List[float], List[float], float]:
    """Logistic regression chuẩn hoá z-score + L2 bằng gradient descent (numpy)."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-9
    Z = np.clip((X - mu) / sd, -4.0, 4.0)
    w = np.zeros(Z.shape[1])
    b = 0.0
    n = max(1, len(y))
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w + b, -30.0, 30.0)))
        err = p - y
        w -= lr * (Z.T @ err / n + l2 * w / n)
        b -= lr * float(err.mean())
    return mu.tolist(), sd.tolist(), w.tolist(), float(b)


def predict_probs(
    X: np.ndarray,
    mu: Sequence[float],
    sd: Sequence[float],
    w: Sequence[float],
    b: float,
) -> np.ndarray:
    mu_a = np.asarray(mu, dtype=float)
    sd_a = np.asarray(sd, dtype=float)
    w_a = np.asarray(w, dtype=float)
    Z = np.clip((X - mu_a) / sd_a, -4.0, 4.0)
    return 100.0 / (1.0 + np.exp(-np.clip(Z @ w_a + b, -30.0, 30.0)))


def train_stylometry(
    rows: Sequence[Dict[str, object]],
    l2: float = 2.0,
    iters: int = 700,
    lr: float = 0.5,
    seed: int = 42,
) -> Dict[str, object]:
    X, y = extract_features_rows(rows)
    calib_idx, test_idx = bench.stratified_split(list(rows), y.tolist(), seed=seed)
    if not calib_idx or not test_idx:
        raise ValueError("Dữ liệu quá nhỏ để chia tập huấn luyện/kiểm tra.")
    mu, sd, w, b = fit_logistic(X[calib_idx], y[calib_idx], l2=l2, iters=iters, lr=lr)
    test_scores = predict_probs(X[test_idx], mu, sd, w, b).tolist()
    test_labels = y[test_idx].tolist()
    calib_scores = predict_probs(X[calib_idx], mu, sd, w, b).tolist()
    calib_labels = y[calib_idx].tolist()

    ops: Dict[str, object] = {}
    for thr in (55.0, 60.0, 65.0, 70.0, 75.0, 80.0):
        m = bench.metrics_at(test_labels, test_scores, thr)
        ops[f"threshold={thr:.0f}"] = {k: round(v, 4) for k, v in m.items()}
    for target in (0.01, 0.05, 0.10):
        thr = bench.threshold_for_fpr(calib_labels, calib_scores, target)
        m = bench.metrics_at(test_labels, test_scores, thr)
        ops[f"calibration_fpr_target={target:.0%}"] = {k: round(v, 4) for k, v in m.items()}

    return {
        "n": len(rows),
        "n_calib": len(calib_idx),
        "n_test": len(test_idx),
        "l2": l2,
        "auroc_test": round(bench.auroc(test_labels, test_scores), 4),
        "pr_auc_test": round(bench.average_precision(test_labels, test_scores), 4),
        "calibration_test": {
            k: round(v, 4) for k, v in bench.calibration_metrics(test_labels, test_scores).items()
        },
        "operating_points": ops,
        "features": 13,
        "constants": {
            "MU": [round(v, 6) for v in mu],
            "SD": [round(v, 6) for v in sd],
            "W": [round(v, 6) for v in w],
            "B": round(b, 6),
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["iccsies"], default=None)
    ap.add_argument("--data", default=None, help="JSONL/CSV có text + label")
    ap.add_argument("--per-offset", type=int, default=20)
    ap.add_argument("--offset-shift", type=int, default=0)
    ap.add_argument("--l2", type=float, default=2.0)
    ap.add_argument("--iters", type=int, default=700)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.source == "iccsies":
        rows = bench.fetch_iccsies_sample(per_offset=args.per_offset, offset_shift=args.offset_shift)
    elif args.data:
        rows = bench.load_rows(args.data)
    else:
        ap.error("Cần --source iccsies hoặc --data <file>")

    result = train_stylometry(rows, l2=args.l2, iters=args.iters, seed=args.seed)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    const = result["constants"]
    print("\n# Dán vào src/pdf_auditor/ai_detectors/stylometry_layer.py:", file=sys.stderr)
    print(f"_LOGI_MU = {tuple(const['MU'])}", file=sys.stderr)
    print(f"_LOGI_SD = {tuple(const['SD'])}", file=sys.stderr)
    print(f"_LOGI_W = {tuple(const['W'])}", file=sys.stderr)
    print(f"_LOGI_B = {const['B']}", file=sys.stderr)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Đã ghi {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
