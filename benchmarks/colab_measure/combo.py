# Chạy trên VM Colab (chỉ CPU): tổ hợp tín hiệu + gộp ngữ cảnh trên dữ liệu tin tức có nhãn (ICCIES).
# Cấp đoạn = signals_D (para*), cấp khối 110-280 từ = signals_A (chunk*); ánh xạ đoạn <-> khối qua chỉ số câu.
# Hồi quy logistic đánh giá bằng 5-fold CV nhóm theo bài (tránh rò rỉ giữa các đoạn cùng bài).
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, "/content")
sys.path.insert(0, "/content/pdf-ai-plagiarism-auditor")
sys.path.insert(0, "/content/pdf-ai-plagiarism-auditor/src")
import analyze as A  # noqa: E402
import signals as S  # noqa: E402
from pdf_auditor.ai_detectors.stylometry_layer import compute_stylometry_vn  # noqa: E402

Q15, Q15I, SEA = "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", "SeaLLMs/SeaLLMs-v3-1.5B"
SIGS = [("xppl", "bino_xppl", -1.0), ("inv", "bino_llratio", 1.0), ("fdb", f"fd_{Q15}_mean", 1.0),
        ("fdi", f"fd_{Q15I}_mean", 1.0), ("fds", f"fd_{SEA}_mean", 1.0), ("fdsp", f"fd_{SEA}_p75", 1.0),
        ("ll", f"ll_{Q15}", 1.0), ("lrr", f"lrr_{Q15}", 1.0), ("stylo", None, 1.0)]
SENT_RE = re.compile(r"(?<=[.!?…])\s+")


class LR:
    def fit(self, X, y, l2=1e-2, iters=1500, lr=0.5):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        w, b, n = np.zeros(Z.shape[1]), 0.0, len(y)
        for _ in range(iters):
            p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
            g = p - y
            w -= lr * (Z.T @ g / n + l2 * w)
            b -= lr * g.mean()
        self.w, self.b = w, b
        return self

    def prob(self, X):
        z = ((X - self.mu) / self.sd) @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def records(prefix):
    rows = {}
    for f in ("/content/signals_A.jsonl", "/content/signals_D.jsonl"):
        if not os.path.exists(f):
            continue
        for line in open(f, encoding="utf-8"):
            d = json.loads(line)
            if d["level"].startswith(prefix) and "error" not in d:
                rows.setdefault((d["article"], d["level"]), {}).update(d)
    return rows


def ranges(parts):
    out, pos = [], 0
    for text, _ in parts:
        n = len([s for s in SENT_RE.split(text) if s.strip()])
        out.append((pos, pos + n))
        pos += n
    return out


def feat(d, text, tag):
    """Vector tín hiệu (dấu đã quay về 'cao = AI') cho 1 bản ghi."""
    v = {}
    for name, key, sgn in SIGS:
        v[f"{tag}{name}"] = compute_stylometry_vn(text, lambda s: s)[0] if key is None else sgn * float(d[key])
    return v


def main():
    texts = json.load(open("/content/iccsies_texts.json", encoding="utf-8"))
    paras, chunks = records("para"), records("chunk")
    items = []
    for art in sorted({a for a, _ in paras}):
        text = texts[art]["text"]
        pr, cr = S.split_paragraphs(text), S.split_chunks(text)
        pidx = {f"para{i}": i for i in range(len(pr))}
        cidx = {f"chunk{i}": i for i in range(len(cr))}
        cranges, pranges = ranges(cr), ranges(pr)
        for (a, level), d in paras.items():
            if a != art or level not in pidx:
                continue
            s, e = pranges[pidx[level]]
            row = {"art": art, "label": d["label"], "words": d["words"]}
            row.update(feat(d, pr[pidx[level]][0], "d_"))
            ov = []
            for (a2, lv2), d2 in chunks.items():
                if a2 != art or lv2 not in cidx:
                    continue
                cs, ce = cranges[cidx[lv2]]
                inter = max(0, min(e, ce) - max(s, cs))
                if inter > 0:
                    ov.append((inter, d2, cr[cidx[lv2]][0]))
            tot = sum(o[0] for o in ov)
            if tot:
                agg = {}
                for inter, d2, ctext in ov:
                    for k, val in feat(d2, ctext, "c_").items():
                        agg[k] = agg.get(k, 0.0) + val * inter / tot
                row.update(agg)
                row["ctx_words"] = sum(d2["words"] * inter / tot for inter, d2, _ in ov)
            items.append(row)
    keys = [k for k in items[0] if k not in ("art", "label", "words")]
    has_ctx = [it for it in items if "c_xppl" in it]
    print(f"đoạn: {len(items)} (có khối ngữ cảnh: {len(has_ctx)}) | AI {sum(it['label'] for it in items)}", flush=True)
    X = np.array([[it.get(k, np.nan) for k in keys] for it in has_ctx], dtype=float)
    y = np.array([it["label"] for it in has_ctx], dtype=float)
    groups = np.array([it["art"] for it in has_ctx])
    col = {k: i for i, k in enumerate(keys)}

    print("\n-- AUROC cấp ĐOẠN (n=%d): tín hiệu riêng của đoạn vs. tín hiệu khối ngữ cảnh --" % len(y))
    for name, _, _ in SIGS:
        a_d = A.auroc(y, X[:, col[f"d_{name}"]])
        a_c = A.auroc(y, X[:, col[f"c_{name}"]]) if f"c_{name}" in col else float("nan")
        print(f"  {name:6s} riêng {max(a_d, 1-a_d):.4f}   khối ngữ cảnh {max(a_c, 1-a_c):.4f}")

    uniq = np.array(sorted(set(groups)))
    rng = np.random.RandomState(5)
    rng.shuffle(uniq)
    fold_of = {g: i % 5 for i, g in enumerate(uniq)}
    folds = np.array([fold_of[g] for g in groups])

    def cv(feat_names):
        cols = [col[f] for f in feat_names]
        out = np.zeros(len(y))
        for f in range(5):
            tr, te = folds != f, folds == f
            out[te] = LR().fit(X[tr][:, cols], y[tr]).prob(X[te][:, cols])
        return out

    def line(name, p):
        t1, _ = A.tpr_at_fpr(y, p, 0.01)
        t5, _ = A.tpr_at_fpr(y, p, 0.05)
        print(f"  {A.auroc(y, p):.4f}  TPR@FPR1 {t1:.3f}  TPR@FPR5 {t5:.3f}  FPR@TPR80 {A.fpr_at_tpr(y, p, 0.8):.3f}   {name}")

    print("\n-- Tổ hợp logistic (CV 5-fold theo bài), AUROC / TPR@FPR --")
    line("1. chỉ Binoculars xppl của đoạn", cv(["d_xppl"]))
    line("2. 5 tín hiệu neural của đoạn", cv(["d_xppl", "d_inv", "d_fdb", "d_fdi", "d_fds"]))
    line("3. (2) + stylometry đoạn", cv(["d_xppl", "d_inv", "d_fdb", "d_fdi", "d_fds", "d_stylo"]))
    line("4. 5 tín hiệu neural của khối ngữ cảnh", cv(["c_xppl", "c_inv", "c_fdb", "c_fdi", "c_fds"]))
    line("5. (2) + (4)", cv(["d_xppl", "d_inv", "d_fdb", "d_fdi", "d_fds", "c_xppl", "c_inv", "c_fdb", "c_fdi", "c_fds"]))
    line("6. (3) + (4) + stylometry khối", cv([f"{t}_{n}" for t in "dc" for n in ("xppl", "inv", "fdb", "fdi", "fds", "stylo")]))

    p_own = cv(["d_xppl", "d_inv", "d_fdb", "d_fdi", "d_fds"])
    p_full = cv([f"{t}_{n}" for t in "dc" for n in ("xppl", "inv", "fdb", "fdi", "fds", "stylo")])
    print("\n-- Mô phỏng ngưỡng trên xác suất CV (đoạn): đỏ = p >= R, cờ = p >= M --")
    ai, hu = y == 1, y == 0
    for name, p in (("5 tín hiệu riêng đoạn", p_own), ("gộp ngữ cảnh (12 tín hiệu)", p_full)):
        for R, M in ((90, 70), (90, 60), (85, 60), (85, 50), (80, 50), (80, 40)):
            print(f"  {name:26s} đỏ>={R} cờ>={M}: AI đỏ {100*(p[ai] >= R/100).mean():5.1f}% cờ {100*(p[ai] >= M/100).mean():5.1f}% | Người đỏ {100*(p[hu] >= R/100).mean():4.1f}% cờ {100*(p[hu] >= M/100).mean():4.1f}%")
    np.save("/content/p_full.npy", p_full)
    json.dump({"keys": keys}, open("/content/combo_keys.json", "w"))
    print("COMBO_DONE", flush=True)


if __name__ == "__main__":
    main()
