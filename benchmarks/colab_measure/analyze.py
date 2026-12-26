# Chạy trên VM Colab: phân tích signals_*.jsonl -> AUROC, TPR@FPR5%, FPR@TPR80%, median từng lớp.
import glob
import json
import math

import numpy as np


def auroc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order), dtype=float)
    vals = np.concatenate([pos, neg])[order]
    i = 0
    r = np.arange(1, len(vals) + 1, dtype=float)
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        if j > i:
            r[i:j + 1] = (i + j + 2) / 2.0
        i = j + 1
    rp = r[order < len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def tpr_at_fpr(y, s, fpr=0.05):
    """s: điểm cao = AI."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    neg = np.sort(s[y == 0])[::-1]
    k = int(math.floor(fpr * len(neg)))
    thr = neg[k] if k < len(neg) else neg[-1]
    return float((s[y == 1] > thr).mean()), float(thr)


def fpr_at_tpr(y, s, tpr=0.8):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    pos = np.sort(s[y == 1])[::-1]
    k = min(len(pos) - 1, int(math.floor(tpr * len(pos))))
    thr = pos[k]
    return float((s[y == 0] >= thr).mean())


def fit_logreg(X, y, l2=1e-2, iters=600, lr=0.3):
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-9
    Z = (X - mu) / sd
    w = np.zeros(Z.shape[1])
    b = 0.0
    n = len(y)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = (p - y)
        w -= lr * (Z.T @ g / n + l2 * w)
        b -= lr * g.mean()
    return 1.0 / (1.0 + np.exp(-(Z @ w + b)))


def analyze(records, title, top=22, combos=True):
    recs = [r for r in records if "error" not in r and r.get("n_tok", 0) >= 8]
    if len(recs) < 20:
        print(f"\n## {title}: quá ít mẫu ({len(recs)})")
        return
    y = np.array([r["label"] for r in recs])
    keys = sorted(k for k, v in recs[0].items()
                  if isinstance(v, (int, float)) and k not in ("label", "words", "n_tok", "article"))
    rows = []
    for k in keys:
        v = np.array([float(r.get(k, float("nan"))) for r in recs])
        ok = np.isfinite(v)
        if ok.sum() < len(v) * 0.9:
            continue
        a = auroc(y[ok], v[ok])
        sgn = 1.0 if a >= 0.5 else -1.0
        s_ai = sgn * v[ok]
        t5, thr5 = tpr_at_fpr(y[ok], s_ai, 0.05)
        f80 = fpr_at_tpr(y[ok], s_ai, 0.8)
        rows.append((max(a, 1 - a), k, sgn, t5, thr5 * sgn, f80,
                     float(np.median(v[ok][y[ok] == 0])), float(np.median(v[ok][y[ok] == 1]))))
    rows.sort(reverse=True)
    print(f"\n## {title}: n={len(recs)} (người={int((y==0).sum())}, AI={int((y==1).sum())})")
    print(f"{'AUROC':>6} {'TPR@FPR5':>8} {'FPR@TPR80':>9}  {'ngưỡng@5%':>10}  {'med người':>10} {'med AI':>9}  tín hiệu")
    for a, k, sgn, t5, thr5, f80, m0, m1 in rows[:top]:
        print(f"{a:6.4f} {t5:8.3f} {f80:9.3f}  {thr5:10.4f}  {m0:10.4f} {m1:9.4f}  {k}")
    if combos:
        best_keys = [k for _, k, *_ in rows[:10]]
        print("  -- tổ hợp 2 tín hiệu (logistic, trong mẫu) --")
        combo_rows = []
        for i in range(len(best_keys)):
            for j in range(i + 1, len(best_keys)):
                X = np.array([[float(r.get(best_keys[i], 0.0)), float(r.get(best_keys[j], 0.0))] for r in recs])
                p = fit_logreg(X, y.astype(float))
                combo_rows.append((auroc(y, p), tpr_at_fpr(y, p, 0.05)[0], fpr_at_tpr(y, p, 0.8), best_keys[i], best_keys[j]))
        combo_rows.sort(reverse=True)
        for a, t5, f80, k1, k2 in combo_rows[:8]:
            print(f"  {a:6.4f} {t5:8.3f} {f80:9.3f}  {k1} + {k2}")
        X = np.array([[float(r.get(k, 0.0)) for k in best_keys[:6]] for r in recs])
        p = fit_logreg(X, y.astype(float))
        print(f"  tổ hợp 6 tín hiệu: AUROC {auroc(y, p):.4f} TPR@FPR5 {tpr_at_fpr(y, p, 0.05)[0]:.3f} FPR@TPR80 {fpr_at_tpr(y, p, 0.8):.3f}")


def main():
    files = sorted(glob.glob("/content/signals_*.jsonl"))
    print("files:", files)
    by = {}
    for f in files:
        for line in open(f, encoding="utf-8"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            by.setdefault((d["set"], d["level"]), []).append(d)
    for (s, lvl), recs in sorted(by.items()):
        analyze(recs, f"set={s} level={lvl}")
    # Lát cắt độ dài cấp đoạn cho các tín hiệu chính của set đầu tiên
    for (s, lvl), recs in sorted(by.items()):
        if lvl != "chunk":
            continue
        for lo, hi in ((60, 140), (140, 220), (220, 400)):
            sub = [r for r in recs if lo <= r["words"] < hi]
            analyze(sub, f"set={s} level={lvl} words {lo}-{hi}", top=8, combos=False)


if __name__ == "__main__":
    main()
