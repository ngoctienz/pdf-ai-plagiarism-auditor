# Chạy trên VM Colab (CPU): AUROC theo từng lớp AI + mô phỏng cấp TÀI LIỆU (cộng dồn logit các đoạn cùng file).
import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "/content/pdf-ai-plagiarism-auditor")
sys.path.insert(0, "/content/pdf-ai-plagiarism-auditor/src")
from benchmarks.fit_ai_model import PATTERNS, _prob, feature_value, fit_logistic, load_signal_rows, sample_weights  # noqa: E402
from pdf_auditor.ai_detectors.metrics import auroc  # noqa: E402

PATH = sys.argv[1] if len(sys.argv) > 1 else "/content/ai_rows.jsonl"
rows = load_signal_rows(PATH)
meta = json.load(open("/content/human_github.json", encoding="utf-8"))
lab = np.array([int(r["label"]) for r in rows])
grp = np.array([str(r["group"]) for r in rows])
dom = np.array([str(r["domain"]) for r in rows])
gen = np.array([str(r["gen"]) for r in rows])
doc = np.array([str(r["doc"]) for r in rows])
words = np.array([float(r["words"]) for r in rows])
uniq = sorted(set(doc.tolist()))
np.random.RandomState(42).shuffle(uniq)
fold = np.array([{g: i % 5 for i, g in enumerate(uniq)}[g] for g in doc])


def file_of(d):
    return (meta[int(d[1:])]["repo"] + "|" + meta[int(d[1:])]["file"]) if d.startswith("A") else d


def cv(pattern):
    names = PATTERNS[pattern]
    X = np.array(
        [[feature_value(r, n) if feature_value(r, n) is not None else np.nan for n in names] for r in rows], dtype=float
    )
    idx = np.where(np.isfinite(X).all(1))[0]
    y = lab.astype(float)
    pred = np.full(len(rows), np.nan)
    for f in range(5):
        te = fold[idx] == f
        tr = ~te
        m = fit_logistic(X[idx[tr]], y[idx[tr]], sample_weights(y[idx[tr]], dom[idx[tr]], gen[idx[tr]]))
        pred[idx[te]] = _prob(m, X[idx[te]])
    return pred * 100.0


def rates(p, R=85, M=60):
    p = np.asarray(p, dtype=float)
    return f"đỏ {100 * (p >= R).mean():5.1f} cờ {100 * (p >= M).mean():5.1f}"


CLASSES = sorted(set(grp[lab == 1].tolist()))
for pattern in ("own6", "full12"):
    p = cv(pattern)
    print(f"\n## {pattern} (xác suất kiểm chứng chéo 5-fold)")
    for R, M in ((85, 60), (90, 70)):
        line = f"  ngưỡng {R}/{M}: "
        for dname in ("news", "academic"):
            hu = (dom == dname) & (lab == 0) & np.isfinite(p)
            line += f"[{dname} người: {rates(p[hu], R, M)}] "
        print(line)
    for g in CLASSES:
        for dname in ("news", "academic"):
            if not ((grp == g) & (dom == dname)).any():
                continue
            m = (dom == dname) & np.isfinite(p) & ((grp == g) | (lab == 0))
            y = lab[m] if dname == "news" else (grp[m] == g).astype(int)
            print(
                f"  {g:10s} ({dname:8s}) n={int(((grp == g) & (dom == dname) & np.isfinite(p)).sum()):4d} "
                f"AUROC vs người {auroc(y.tolist(), p[m].tolist()):.3f} | {rates(p[m][y == 1])}"
            )

p = cv("full12")
z = np.log(np.clip(p, 0.02, 99.98) / (100 - np.clip(p, 0.02, 99.98)))
files = defaultdict(list)
for i in range(len(rows)):
    if np.isfinite(z[i]):
        files[(dom[i], grp[i], file_of(doc[i]))].append((int(lab[i]), grp[i], z[i], words[i]))
print("\n## Cấp TÀI LIỆU (file có >= 3 đoạn có khối): p_tài liệu = sigmoid(logit TB theo từ)")
for dname in ("academic", "news"):
    pure = defaultdict(list)
    for (d, g, f), v in files.items():
        if d == dname and len(v) >= 3 and len({x[0] for x in v}) == 1:
            pure[(v[0][0], g)].append(v)
    for (label, g), items in sorted(pure.items()):
        if len(items) < 5:
            continue
        za = np.array([np.average([x[2] for x in v], weights=[x[3] for x in v]) for v in items])
        pa = 100 / (1 + np.exp(-za))
        share = np.array([sum(w for _, _, a, w in v if 100 / (1 + np.exp(-a)) >= 60) / sum(w for *_, w in v) for v in items])
        red = np.array([sum(w for _, _, a, w in v if 100 / (1 + np.exp(-a)) >= 85) / sum(w for *_, w in v) for v in items])
        name = "người" if label == 0 else g
        print(
            f"  {name:10s} ({dname:8s}) {len(items):3d} file | p_tài liệu: {rates(pa)} | từ cờ >= 40%: {100 * (share >= 0.40).mean():5.1f}%"
            f" | từ đỏ >= 50%: {100 * (red >= 0.50).mean():5.1f}% | >= 20%: {100 * (red >= 0.20).mean():5.1f}%"
        )
