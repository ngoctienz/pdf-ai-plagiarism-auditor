# Chạy trên VM Colab (CPU): so các cặp model chấm (Binoculars + FD) trên tín hiệu RIÊNG ĐOẠN của tập học thuật.
import json
from collections import defaultdict

import numpy as np

SETS = {
    "qwen15": ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"),
    "qwen25_3b": ("Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct"),
    "qwen3_17": ("Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B"),
}
SEA = "SeaLLMs/SeaLLMs-v3-1.5B"
by = defaultdict(dict)
for line in open("/content/score_acad.jsonl", encoding="utf-8"):
    try:
        d = json.loads(line)
    except Exception:
        continue
    if "error" in d:
        continue
    key = ("human", "", int(d["src"])) if d["uid"] == "human" else (d["kind"], d["gen"], int(d["uid"].split(":")[1]))
    by[d["set"]][key] = d


def auroc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    return float(gt)


class LR:
    def fit(self, X, y, w, l2=1e-2, iters=2000, lr=0.5):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        w = np.asarray(w, dtype=float)
        w = w / w.sum() * len(w)
        c, b = np.zeros(Z.shape[1]), 0.0
        for _ in range(iters):
            p = 1 / (1 + np.exp(-(Z @ c + b)))
            g = (p - y) * w
            c -= lr * (Z.T @ g / len(w) + l2 * c)
            b -= lr * g.mean()
        self.c, self.b = c, b
        return self

    def prob(self, X):
        return 1 / (1 + np.exp(-((X - self.mu) / self.sd @ self.c + self.b)))


sea = by["sea15"]
for set_name, (base, ins) in SETS.items():
    recs = by[set_name]
    keys = [k for k, d in recs.items() if all(x in d for x in ("bino_xppl", f"fd_{base}_mean", f"fd_{ins}_mean")) and k in sea]
    if len(keys) < 1200:
        print(f"{set_name}: chưa đủ ({len(keys)} đơn vị)")
        continue
    X = np.array([[recs[k]["bino_xppl"], recs[k]["bino_llratio"], recs[k][f"fd_{base}_mean"], recs[k][f"fd_{ins}_mean"],
                   sea[k][f"fd_{SEA}_mean"]] for k in keys], dtype=float)
    y = np.array([recs[k]["label"] for k in keys], dtype=float)
    grp = np.array([f"{k[0]}_{k[1]}" if k[0] != "human" else "human" for k in keys])
    doc = np.array([f"A{k[2]}" for k in keys])
    w = np.zeros(len(keys))
    w[grp == "human"] = 1.0 / (grp == "human").sum()
    gens = sorted(set(k[1] for k in keys if k[0] != "human"))
    for g in gens:
        m = (y == 1) & np.array([k[1] == g for k in keys])
        w[m] = 1.0 / len(gens) / m.sum()
    uniq = sorted(set(doc.tolist()))
    np.random.RandomState(42).shuffle(uniq)
    fold_of = {d: i % 5 for i, d in enumerate(uniq)}
    fold = np.array([fold_of[d] for d in doc])
    p = np.zeros(len(keys))
    for f in range(5):
        te, tr = fold == f, fold != f
        p[te] = LR().fit(X[tr], y[tr], w[tr]).prob(X[te])
    p *= 100
    hu = grp == "human"
    line = f"{set_name:10s} n={len(keys)} | người: đỏ {100 * (p[hu] >= 85).mean():4.1f} cờ {100 * (p[hu] >= 60).mean():4.1f} || "
    for g in sorted(set(grp[y == 1].tolist())):
        m = grp == g
        line += f"{g}: AUC {auroc(y[hu | m], p[hu | m]):.3f} đỏ {100 * (p[m] >= 85).mean():4.1f} cờ {100 * (p[m] >= 60).mean():4.1f} ;; "
    print(line)
    # tín hiệu đơn lẻ: AUROC của từng cột với lớp para_q3b + người
    m = (grp == "para_q3b") | hu
    print("           AUROC từng tín hiệu (người vs para_q3b): " + ", ".join(f"{nm} {auroc(y[m], (X[m, j] if nm != 'xppl' else -X[m, j])):.3f}" for j, nm in enumerate(("xppl", "llr", "fd_base", "fd_ins", "fd_sea"))))
