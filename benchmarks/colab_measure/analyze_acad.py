# Chạy trên VM Colab (CPU): phân tích tập học thuật đồng chủ đề + khớp mô hình chấm AI cuối cùng.
# Mục tiêu: (1) tín hiệu nào còn phân biệt được trong miền luận văn, theo từng model sinh;
# (2) mô hình huấn luyện trên TIN TỨC có chuyển sang học thuật không; (3) mô hình khớp trên dữ liệu gộp.
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/content")
sys.path.insert(0, "/content/pdf-ai-plagiarism-auditor")
sys.path.insert(0, "/content/pdf-ai-plagiarism-auditor/src")
import analyze as A  # noqa: E402
from combo import LR  # noqa: E402
from pdf_auditor.ai_detectors.stylometry_layer import compute_stylometry_vn  # noqa: E402

OWN = ["xppl", "inv", "fdb", "fdi", "fds", "stylo"]
Q15, Q15I, SEA = "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", "SeaLLMs/SeaLLMs-v3-1.5B"


def jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def feat(d, text, tag):
    v = {f"{tag}xppl": -float(d["bino_xppl"]), f"{tag}inv": float(d["bino_llratio"]),
         f"{tag}fdb": float(d[f"fd_{Q15}_mean"]), f"{tag}fdi": float(d[f"fd_{Q15I}_mean"]),
         f"{tag}fds": float(d[f"fd_{SEA}_mean"]), f"{tag}stylo": float(compute_stylometry_vn(text, lambda s: s)[0])}
    return v


def news_items():
    import re
    import signals as S
    texts = json.load(open("/content/iccsies_texts.json", encoding="utf-8"))
    rows = {}
    for f in ("/content/signals_A.jsonl", "/content/signals_D.jsonl"):
        for d in jsonl(f):
            if "error" not in d:
                rows.setdefault((d["set"], d["level"], d["article"]), {}).update(d)
    paras, chunks = {}, {}
    for (s, level, art), d in rows.items():
        if not level.startswith(("para", "chunk")):  # bỏ bản ghi cấp bài (level "article")
            continue
        (paras if level.startswith("para") else chunks).setdefault((art, level), {}).update(d)
    sent_re = re.compile(r"(?<=[.!?…])\s+")

    def ranges(parts):
        out, pos = [], 0
        for text, _ in parts:
            n = len([s for s in sent_re.split(text) if s.strip()])
            out.append((pos, pos + n))
            pos += n
        return out

    items = []
    for art in sorted({a for a, _ in paras}):
        text = texts[art]["text"]
        pr, cr = S.split_paragraphs(text), S.split_chunks(text)
        cranges, pranges = ranges(cr), ranges(pr)
        for (a, level), d in paras.items():
            if a != art:
                continue
            i = int(level[4:])
            s, e = pranges[i]
            row = {"group": "news", "doc": f"N{art}", "label": d["label"], "words": d["words"]}
            row.update(feat(d, pr[i][0], "d_"))
            best, best_inter = None, 0
            for (a2, lv2), d2 in chunks.items():
                if a2 != art:
                    continue
                j = int(lv2[5:])
                cs, ce = cranges[j]
                inter = max(0, min(e, ce) - max(s, cs))
                if inter > best_inter:
                    best, best_inter = (d2, cr[j][0]), inter
            if best:
                row.update(feat(best[0], best[1], "c_"))
                row["ctx_words"] = best[0]["words"]
            items.append(row)
    return items


def acad_items():
    human = json.load(open("/content/human_github.json", encoding="utf-8"))
    gtext = {(d["gen"], d["kind"], d["idx"]): d["text"] for d in jsonl("/content/gen_pairs.jsonl") if d["ok"]}
    merged = {}
    for d in jsonl("/content/score_acad.jsonl"):
        if "error" not in d:
            merged.setdefault(d["uid"], {}).update(d)
    sect = {}
    for d in jsonl("/content/score_sect.jsonl"):
        if "error" not in d:
            sect.setdefault(d["uid"], {}).update(d)
    items = []
    for uid, d in merged.items():
        if any(k not in d for k in ("bino_xppl", f"fd_{SEA}_mean", f"fd_{Q15I}_mean")):
            continue
        if uid.startswith("human:"):
            i, kind, g = int(uid.split(":")[1]), "human", ""
            text, prefix = human[i]["text"], "hsect"
            s1, s2 = (" ", human[i + 1]["text"]) if i + 1 < len(human) and f"hsect:{i}" in sect else (human[i - 1]["text"] + " ", "") if i and f"hsect:{i-1}" in sect else None
        else:
            k, rest = uid.split(":")
            i = int(rest)
            g = k.rsplit("_", 1)[1]
            kind = k[: -len(g) - 1]
            text, prefix = gtext[(g, kind, i)], f"{kind}_{g}"
            has1 = f"{prefix}:{i}" in sect
            has0 = f"{prefix}:{i-1}" in sect
            if has1:
                s1, s2 = " ", gtext[(g, kind, i + 1)]
            elif has0:
                s1, s2 = gtext[(g, kind, i - 1)] + " ", ""
            else:
                s1, s2 = None
        row = {"group": kind if kind == "human" else f"{kind}_{g}", "doc": f"A{i}", "label": d["label"],
               "words": d["words"], "uid": uid}
        row.update(feat(d, text, "d_"))
        if s1 is not None:
            sid = f"{prefix}:{i}" if s2 else f"{prefix}:{i-1}"
            row.update(feat(sect[sid], s1 + text + s2, "c_"))
            row["ctx_words"] = sect[sid]["words"]
        items.append(row)
    return items


class LRW(LR):
    def fit(self, X, y, w=None, l2=1e-2, iters=2000, lr=0.5):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
        w = w / w.sum() * len(w)
        coef, b = np.zeros(Z.shape[1]), 0.0
        for _ in range(iters):
            p = 1.0 / (1.0 + np.exp(-(Z @ coef + b)))
            g = (p - y) * w
            coef -= lr * (Z.T @ g / len(w) + l2 * coef)
            b -= lr * g.mean()
        self.w, self.b = coef, b
        return self


def matrix(items, names):
    X = np.array([[float(it[n]) for n in names] for it in items], dtype=float)
    y = np.array([it["label"] for it in items], dtype=float)
    g = np.array([it["group"] for it in items])
    doc = np.array([it["doc"] for it in items])
    ok = np.isfinite(X).all(1)
    return X[ok], y[ok], g[ok], doc[ok]


def bal(g, y):
    """Trọng số cân bằng: mỗi nhóm AI nặng bằng nhau, tổng AI = tổng người trong mỗi miền."""
    w = np.zeros(len(y))
    for dom in ("news", "acad"):
        m = np.array([(x == "news") == (dom == "news") for x in g])
        if not m.any():
            continue
        hum = m & (y == 0)
        ai_groups = sorted(set(g[m & (y == 1)]))
        if not ai_groups or not hum.any():
            continue
        w[hum] = 1.0 / hum.sum()
        for ag in ai_groups:
            k = m & (y == 1) & (g == ag)
            w[k] = 1.0 / len(ai_groups) / k.sum()
    return w


def report(title, y, p, g, groups=None):
    print(f"\n== {title} ==")
    groups = groups or sorted(set(g))
    for gr in groups:
        m = g == gr
        if m.sum() < 10:
            continue
        yy, pp = y[m], p[m]
        if len(set(yy)) < 2:
            print(f"  {gr:14s} n={m.sum():4d} chỉ một lớp")
            continue
        t1, _ = A.tpr_at_fpr(yy, pp, 0.01)
        t5, _ = A.tpr_at_fpr(yy, pp, 0.05)
        print(f"  {gr:14s} n={m.sum():4d} AUROC {A.auroc(yy, pp):.4f}  TPR@FPR1 {t1:.3f}  TPR@FPR5 {t5:.3f}  "
              f"FPR@TPR80 {A.fpr_at_tpr(yy, pp, 0.8):.3f}")


def cv_pred(X, y, doc, w, cols, folds=5):
    p = np.zeros(len(y))
    ids = sorted(set(doc))
    rng = np.random.RandomState(5)
    rng.shuffle(ids)
    fold_of = {d: i % folds for i, d in enumerate(ids)}
    f = np.array([fold_of[d] for d in doc])
    for k in range(folds):
        tr, te = f != k, f == k
        p[te] = LRW().fit(X[tr][:, cols], y[tr], w[tr]).prob(X[te][:, cols])
    return p


def main():
    news = [it for it in news_items() if "c_xppl" in it]
    acad = acad_items()
    n_ctx = sum(1 for it in acad if "c_xppl" in it)
    print(f"tin tức: {len(news)} đoạn (có khối: all) | học thuật: {len(acad)} đoạn (có khối ngữ cảnh: {n_ctx})", flush=True)
    if not acad:
        print("CHƯA CÓ DỮ LIỆU HỌC THUẬT")
        return
    groups = sorted(set(it["group"] for it in acad))
    print("nhóm học thuật:", {gr: sum(1 for it in acad if it["group"] == gr) for gr in groups})

    own = [f"d_{n}" for n in OWN]
    full = own + [f"c_{n}" for n in OWN]
    Xa_own, ya, ga, da = matrix(acad, own)
    acad_ctx = [it for it in acad if "c_xppl" in it]
    Xa_full, yf, gf, df = matrix(acad_ctx, full)
    Xn_full, yn, gn, dn = matrix(news, full)
    Xn_own = Xn_full[:, : len(own)]
    cols_own = list(range(len(own)))
    cols_full = list(range(len(full)))

    print("\n-- (1) AUROC từng tín hiệu riêng ở cấp đoạn, học thuật (theo model sinh) vs tin tức --")
    for j, name in enumerate(OWN):
        parts = []
        for gr in groups:
            m = ga == gr
            if m.sum() >= 10 and len(set(ya[m])) == 2:
                parts.append(f"{gr} {A.auroc(ya[m], Xa_own[m, j]):.3f}")
        a_n = A.auroc(yn, Xn_own[:, j])
        w = bal(np.array(["acad"] * len(ya)), ya)
        print(f"  {name:6s} tin tức {a_n:.4f} | " + "  ".join(parts))

    wa_full, wn = bal(gf, yf), bal(gn, yn)
    wa_own = bal(np.array(["acad"] * len(ya)), ya)

    print("\n-- (2) Mô hình huấn luyện trên TIN TỨC, thử trên học thuật (đo lường dịch chuyển miền) --")
    m_news_own = LRW().fit(Xn_own, yn, wn).prob
    m_news_full = LRW().fit(Xn_full, yn, wn).prob
    report("6 tín hiệu riêng đoạn: tin tức (in-sample)", yn, m_news_own(Xn_own), gn, ["news"])
    report("6 tín hiệu riêng đoạn: học thuật", ya, m_news_own(Xa_own), ga)
    report("12 tín hiệu (đoạn+khối): tin tức (in-sample)", yn, m_news_full(Xn_full), gn, ["news"])
    report("12 tín hiệu (đoạn+khối): học thuật (chỉ đoạn có khối)", yf, m_news_full(Xa_full), gf)

    print("\n-- (3) Mô hình khớp trên HỌC THUẬT (CV 5-fold theo đoạn gốc) --")
    report("6 tín hiệu riêng đoạn", ya, cv_pred(Xa_own, ya, da, wa_own, cols_own), ga)
    report("12 tín hiệu (đoạn+khối)", yf, cv_pred(Xa_full, yf, df, wa_full, cols_full), gf)

    print("\n-- (4) Mô hình khớp trên dữ liệu GỘP (CV 5-fold theo tài liệu) --")
    Xp = np.vstack([Xn_full, Xa_full])
    yp, gp_, dp = np.concatenate([yn, yf]), np.concatenate([gn, gf]), np.concatenate([dn, df])
    wp = bal(gp_, yp)
    p_pool = cv_pred(Xp, yp, dp, wp, cols_full)
    n = len(yn)
    report("12 tín hiệu gộp", yp, p_pool, gp_)
    no_sea = [i for i, nm in enumerate(full) if not nm.endswith("fds")]
    report("10 tín hiệu gộp (bỏ SeaLLMs)", yp, cv_pred(Xp, yp, dp, wp, no_sea), gp_)
    p_own_pool = cv_pred(np.vstack([Xn_own, Xa_own]), np.concatenate([yn, ya]),
                         np.concatenate([dn, da]), bal(np.concatenate([gn, np.array(["acad"] * len(ya))]), np.concatenate([yn, ya])), cols_own)
    report("6 tín hiệu riêng đoạn, gộp", np.concatenate([yn, ya]), p_own_pool, np.concatenate([gn, ga]))

    print("\n-- (5) Điểm hoạt động trên XÁC SUẤT CV gộp: đỏ = p >= R, cờ = p >= M (học thuật theo model sinh) --")
    m_acad = gp_ != "news"
    for R, M in ((90, 70), (90, 60), (85, 60), (85, 50), (80, 50), (95, 70)):
        line = f"  đỏ>={R} cờ>={M}: "
        for gr in groups + ["news"]:
            m = gp_ == gr
            if m.sum() < 10:
                continue
            ai = m & (yp == 1)
            hu = m & (yp == 0)
            line += f"{gr}: AI đỏ {100 * (p_pool[ai] >= R / 100).mean():4.1f} cờ {100 * (p_pool[ai] >= M / 100).mean():4.1f}"
            line += f" | người đỏ {100 * (p_pool[hu] >= R / 100).mean():4.1f} cờ {100 * (p_pool[hu] >= M / 100).mean():4.1f} ;; "
        print(line)

    print("\n-- (6) Khớp cuối: hệ số mô hình gộp (trọng số cân bằng nhóm/miền) --")
    out = {"features": {"own": own, "full": full}, "models": {}}
    for name, X, y, w, cols in (("full12", Xp, yp, wp, cols_full), ("full10", Xp, yp, wp, no_sea),
                                ("own6", np.vstack([Xn_own, Xa_own]), np.concatenate([yn, ya]),
                                 bal(np.concatenate([gn, np.array(["acad"] * len(ya))]), np.concatenate([yn, ya])), cols_own),
                                ("own5", np.vstack([Xn_own, Xa_own]), np.concatenate([yn, ya]),
                                 bal(np.concatenate([gn, np.array(["acad"] * len(ya))]), np.concatenate([yn, ya])),
                                 [i for i in cols_own if not own[i].endswith("fds")])):
        mdl = LRW().fit(X[:, cols], y, w)
        names = [ (full if name.startswith("full") else own)[c] for c in cols]
        out["models"][name] = {"features": names, "mean": [round(float(v), 6) for v in mdl.mu],
                               "std": [round(float(v), 6) for v in mdl.sd],
                               "weight": [round(float(v), 6) for v in mdl.w], "bias": round(float(mdl.b), 6)}
        print(f"  {name}: " + ", ".join(f"{nm}={mdl.w[i]:+.3f}" for i, nm in enumerate(names)) + f" | b={mdl.b:.3f}")
    json.dump(out, open("/content/ai_model_fit.json", "w"), indent=1)
    print("ANALYZE_ACAD_DONE", flush=True)


if __name__ == "__main__":
    main()
