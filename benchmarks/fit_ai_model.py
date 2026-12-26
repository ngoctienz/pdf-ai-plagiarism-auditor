#!/usr/bin/env python3
"""Khớp hệ số mô hình chấm AI tổng hợp (src/pdf_auditor/ai_detectors/coefficients.py) từ tín hiệu đã đo.

Đầu vào: một hoặc nhiều file JSONL, mỗi dòng một đoạn văn đã chấm tín hiệu::

    {"label": 0, "group": "doc-17", "domain": "academic", "gen": "para_q3b", "words": 150,
     "p": {"xppl": 0.88, "llr": 1.03, "fd_base": 1.4, "fd_ins": 1.2, "fd_sea": 1.3, "stylo": 71.0},
     "b": {"xppl": 0.87, "llr": 1.03, "fd_base": 1.5, "fd_ins": 1.3, "fd_sea": 1.4, "stylo": 70.0}}

`p` = tín hiệu của chính đoạn, `b` = của khối ngữ cảnh (có thể thiếu). `group` là id tài liệu
nguồn để chia fold — mọi biến thể của cùng một đoạn gốc phải cùng fold, nếu không kết quả kiểm
chéo sẽ bị rò rỉ và lạc quan hơn thực tế.

Mô hình: hồi quy logistic trên tín hiệu chuẩn hóa, 6 bộ theo phạm vi tín hiệu có sẵn
(full12 / full10 / own6 / own5 / ctx6 / ctx5 — xem `ai_detectors/scorer.py`). Trọng số mẫu cân
bằng hai lớp trong mỗi miền và cân bằng giữa các model sinh.

Ví dụ (chạy trên Colab sau khi có file tín hiệu)::

    python benchmarks/fit_ai_model.py --data signals_news.jsonl signals_academic.jsonl \
        --out fit_report.json --write-coefficients src/pdf_auditor/ai_detectors/coefficients.py
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pdf_auditor.ai_detectors.metrics import auroc, metrics_at, threshold_for_fpr  # noqa: E402

SIGNALS = ("xppl", "llr", "fd_base", "fd_ins", "fd_sea", "stylo")
PATTERNS: Dict[str, List[str]] = {
    "full12": [f"{s}_{n}" for s in "pb" for n in SIGNALS],
    "full10": [f"{s}_{n}" for s in "pb" for n in SIGNALS if n != "fd_sea"],
    "own6": [f"p_{n}" for n in SIGNALS],
    "own5": [f"p_{n}" for n in SIGNALS if n != "fd_sea"],
    "ctx6": [f"b_{n}" for n in SIGNALS],
    "ctx5": [f"b_{n}" for n in SIGNALS if n != "fd_sea"],
}
PATTERN_ORDER = ("full12", "full10", "own6", "own5", "ctx6", "ctx5")


def signal_row(label: int, group: str, domain: str, gen: str = "", words: int = 0, **feats) -> Dict[str, object]:
    """Dựng một dòng dữ liệu từ tín hiệu dạng `p_xppl=...`, `b_stylo=...` (giá trị None bị bỏ qua)."""
    own: Dict[str, float] = {}
    block: Dict[str, float] = {}
    for name, value in feats.items():
        if value is None:
            continue
        target = own if name[:2] == "p_" else block
        target[name[2:]] = float(value)
    return {"label": int(label), "group": str(group), "domain": domain, "gen": gen, "words": words, "p": own, "b": block}


def feature_value(row: Dict[str, object], name: str) -> Optional[float]:
    value = (row.get(name[0]) or {}).get(name[2:])
    try:
        return float(value) if value is not None else None  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def load_signal_rows(path: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        row = dict(raw)
        row.setdefault("p", {})
        row.setdefault("b", {})
        row["group"] = str(raw.get("group") or raw.get("doc") or raw.get("article") or f"row-{len(rows)}")
        row["domain"] = str(raw.get("domain") or "unknown")
        row["gen"] = str(raw.get("gen") or "")
        if int(row["label"]) not in (0, 1):
            continue
        rows.append(row)
    return rows


def sample_weights(y: np.ndarray, domains: np.ndarray, gens: np.ndarray) -> np.ndarray:
    """Cân bằng: trong mỗi miền tổng trọng số AI = người; mỗi model sinh (nhóm AI) nặng bằng nhau."""
    w = np.zeros(len(y), dtype=float)
    for domain in sorted(set(domains.tolist())):
        in_dom = domains == domain
        human = in_dom & (y == 0)
        ai_groups = sorted(set(gens[in_dom & (y == 1)].tolist()))
        if not human.any() or not ai_groups:
            continue
        w[human] = 1.0 / human.sum()
        for gen in ai_groups:
            mask = in_dom & (y == 1) & (gens == gen)
            w[mask] = 1.0 / len(ai_groups) / mask.sum()
    return w


def fit_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 1e-2, iters: int = 2000, lr: float = 0.5) -> Dict[str, List[float]]:
    """Hồi quy logistic (gd) trên đặc trưng chuẩn hóa; trả mean/std/weight/bias."""
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-9
    Z = (X - mean) / std
    coef, bias, n = np.zeros(Z.shape[1]), 0.0, len(y)
    w = w / w.sum() * n
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Z @ coef + bias)))
        g = (p - y) * w
        coef -= lr * (Z.T @ g / n + l2 * coef)
        bias -= lr * g.mean()
    return {
        "features": [],
        "mean": [round(float(v), 6) for v in mean],
        "std": [round(float(v), 6) for v in std],
        "weight": [round(float(v), 6) for v in coef],
        "bias": round(float(bias), 6),
    }


def _prob(model: Dict[str, List[float]], X: np.ndarray) -> np.ndarray:
    z = ((X - np.array(model["mean"])) / np.array(model["std"])) @ np.array(model["weight"]) + model["bias"]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _rates(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    """AUROC, TPR tại FPR 1% / 5%, FPR tại TPR 80%."""
    pct = (p * 100.0).tolist()
    labels = y.astype(int).tolist()
    out = {"auroc": round(auroc(labels, pct), 4)}
    for target in (0.01, 0.05):
        out[f"tpr_fpr{int(target * 100)}"] = round(metrics_at(labels, pct, threshold_for_fpr(labels, pct, target))["tpr_recall"], 3)
    pos = np.sort(p[y == 1])
    thr = pos[min(len(pos) - 1, int(0.8 * len(pos)))]
    out["fpr_tpr80"] = round(float((p[y == 0] >= thr).mean()), 4)
    return out


def fit_models(rows: Sequence[Dict[str, object]], folds: int = 5, seed: int = 42) -> Dict[str, object]:
    """Khớp 6 bộ hệ số + đo kiểm chứng chéo theo tài liệu. Trả dict có `models`, `cv_metrics`, `thresholds`."""
    labels = np.array([int(r["label"]) for r in rows])  # type: ignore[arg-type]
    groups = np.array([str(r["group"]) for r in rows])
    domains = np.array([str(r["domain"]) for r in rows])
    gens = np.array([str(r["gen"]) for r in rows])
    uniq = sorted(set(groups.tolist()))
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % folds for i, g in enumerate(uniq)}
    fold = np.array([fold_of[g] for g in groups])

    result: Dict[str, object] = {"n": len(rows), "folds": folds, "models": {}, "cv_metrics": {}, "thresholds": {}}
    cv_prob: Dict[str, Optional[np.ndarray]] = {name: [None] * len(rows) for name in PATTERNS}
    for pattern in PATTERN_ORDER:
        names = PATTERNS[pattern]
        X = np.array([[feature_value(r, n) if feature_value(r, n) is not None else np.nan for n in names] for r in rows], dtype=float)
        ok = np.isfinite(X).all(axis=1)
        if ok.sum() < 40 or len(set(labels[ok].tolist())) < 2:
            continue
        idx = np.where(ok)[0]
        Xk, yk = X[idx], labels[idx].astype(float)
        w = sample_weights(labels[idx], domains[idx], gens[idx])
        pred = np.zeros(len(idx))
        for f in range(folds):
            te = fold[idx] == f
            tr = ~te
            if not te.any():
                continue
            model = fit_logistic(Xk[tr], yk[tr], w[tr])
            pred[te] = _prob(model, Xk[te])
        for i, p in zip(idx, pred):
            cv_prob[pattern][i] = float(p)
        result["cv_metrics"][pattern] = {"n": int(ok.sum()), **_rates(yk, pred)}  # type: ignore[index]
        model = fit_logistic(Xk, yk, w)
        model["features"] = names
        result["models"][pattern] = model  # type: ignore[index]

    # Điểm vận hành trên xác suất kiểm chứng chéo, mỗi dòng dùng bộ tốt nhất có sẵn (như runtime).
    chosen = np.zeros(len(rows))
    have = np.zeros(len(rows), dtype=bool)
    for pattern in reversed(PATTERN_ORDER):
        for i, p in enumerate(cv_prob[pattern]):
            if p is not None:
                chosen[i], have[i] = p, True
    if have.any():
        pct, lab = (chosen[have] * 100.0).tolist(), labels[have].astype(int).tolist()
        for target in (0.01, 0.02, 0.05):
            thr = threshold_for_fpr(lab, pct, target)
            m = metrics_at(lab, pct, thr)
            result["thresholds"][f"red_fpr{int(target * 100)}"] = {  # type: ignore[index]
                "threshold": round(thr, 1), "tpr": round(m["tpr_recall"], 3), "fpr": round(m["fpr"], 3),
            }
        for thr in (45.0, 50.0, 55.0, 60.0, 65.0, 70.0):
            m = metrics_at(lab, pct, thr)
            result["thresholds"][f"at_{int(thr)}"] = {"tpr": round(m["tpr_recall"], 3), "fpr": round(m["fpr"], 3)}  # type: ignore[index]
    return result


def render_coefficients_module(result: Dict[str, object], trained_on: str = "dữ liệu tiếng Việt có nhãn (xem benchmarks/README.md)") -> str:
    """Sinh mã Python của `coefficients.py` từ kết quả khớp."""
    models = result.get("models", {})
    cv = result.get("cv_metrics", {})
    lines = [
        '"""Hệ số mô hình chấm AI: hồi quy logistic trên tín hiệu đã chuẩn hóa.',
        "",
        "TỰ SINH BỞI benchmarks/fit_ai_model.py — đừng sửa tay. Khớp lại bằng::",
        "",
        "    python benchmarks/fit_ai_model.py --data <tín hiệu>.jsonl --write-coefficients \\",
        "        src/pdf_auditor/ai_detectors/coefficients.py",
        "",
        f"Ngày khớp: {_dt.date.today().isoformat()} | số đoạn huấn luyện: {result.get('n')}",
        "",
        "Mỗi mô hình là một bộ `(features, mean, std, weight, bias)`; điểm logit",
        "",
        "    z = b + Σ_i w_i · (x_i − mean_i) / std_i ,      P(AI) = 1 / (1 + e^(−z))",
        "",
        "Tên tín hiệu có tiền tố phạm vi: `p_` = chính đoạn văn, `b_` = khối ngữ cảnh (110–280 từ",
        "gồm đoạn đó và các đoạn kề). Tên mô hình nói lên tín hiệu nó cần:",
        "",
        "  - `full12` : 6 tín hiệu của đoạn + 6 của khối (dùng khi có cả hai)",
        "  - `full10` : như trên nhưng bỏ điểm Fast-DetectGPT của model chấm phụ",
        "  - `own6` / `own5` : chỉ tín hiệu của riêng đoạn (đoạn đứng một mình giữa các tiêu đề)",
        "  - `ctx6` / `ctx5` : chỉ tín hiệu của khối (đoạn quá ngắn để chấm riêng)",
        "",
        "Hệ số gắn với đúng cặp model trong `constants.MODEL_BINOCULARS_*`; đổi model chấm thì phải khớp lại.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "from typing import Dict, List",
        "",
        'SIGNAL_NAMES = ("xppl", "llr", "fd_base", "fd_ins", "fd_sea", "stylo")',
        "",
        "AI_MODELS: Dict[str, Dict[str, List[float]]] = {",
    ]
    for pattern in PATTERN_ORDER:
        model = models.get(pattern)  # type: ignore[union-attr]
        if not model:
            continue
        lines.append(f"    {json.dumps(pattern)}: {{")
        lines.append(f"        \"features\": {json.dumps(model['features'])},")
        for key in ("mean", "std", "weight"):
            lines.append(f"        {json.dumps(key)}: [")
            for start in range(0, len(model[key]), 4):
                lines.append("            " + " ".join(f"{v:.6f}," for v in model[key][start : start + 4]))
            lines.append("        ],")
        lines.append(f"        \"bias\": {model['bias']:.6f},")
        lines.append("    },")
    lines.append("}")
    lines.append("")
    lines.append("AI_MODEL_INFO: Dict[str, object] = {")
    lines.append(f"    \"trained_on\": {json.dumps(trained_on, ensure_ascii=False)},")
    lines.append(f"    \"n_rows\": {result.get('n')},")
    lines.append("    \"cv_metrics\": {")
    for pattern, m in cv.items():  # type: ignore[union-attr]
        lines.append(
            f"        {json.dumps(pattern)}: {{\"n\": {m['n']}, \"auroc\": {m['auroc']}, "
            f"\"tpr_fpr1\": {m['tpr_fpr1']}, \"tpr_fpr5\": {m['tpr_fpr5']}, \"fpr_tpr80\": {m['fpr_tpr80']}}},"
        )
    lines.extend(["    },", "}", ""])
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="Các file JSONL tín hiệu")
    ap.add_argument("--out", default=None, help="Ghi báo cáo khớp (JSON) vào file này")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write-coefficients", default=None, help="Ghi đè module coefficients.py bằng hệ số mới")
    ap.add_argument("--trained-on", default="dữ liệu tiếng Việt có nhãn (xem benchmarks/README.md)",
                    help="Mô tả dữ liệu huấn luyện, ghi vào coefficients.py")
    args = ap.parse_args()

    rows: List[Dict[str, object]] = []
    for path in args.data:
        loaded = load_signal_rows(path)
        print(f"{path}: {len(loaded)} dòng", file=sys.stderr)
        rows.extend(loaded)
    result = fit_models(rows, folds=args.folds, seed=args.seed)
    print(json.dumps({"cv_metrics": result["cv_metrics"], "thresholds": result["thresholds"]}, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Đã ghi {args.out}", file=sys.stderr)
    if args.write_coefficients:
        Path(args.write_coefficients).write_text(
            render_coefficients_module(result, args.trained_on), encoding="utf-8"
        )
        print(f"Đã ghi hệ số vào {args.write_coefficients}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
