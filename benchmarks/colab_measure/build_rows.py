# Chạy trên VM Colab (CPU): gom tín hiệu AI đã đo (tin tức + học thuật) thành /content/ai_rows.jsonl
# theo đúng dạng dòng của benchmarks/fit_ai_model.py. Tên tín hiệu = tên runtime (xppl thô: thấp = AI).
import json
import sys
from collections import Counter

sys.path.insert(0, "/content")
sys.path.insert(0, "/content/pdf-ai-plagiarism-auditor")
sys.path.insert(0, "/content/pdf-ai-plagiarism-auditor/src")
import analyze_acad as AA  # noqa: E402
from pdf_auditor.ai_detectors.stylometry_layer import compute_stylometry_vn  # noqa: E402

Q15, Q15I, SEA = AA.Q15, AA.Q15I, AA.SEA
OUT = "/content/ai_rows.jsonl"


def sig(d, text):
    return {
        "xppl": float(d["bino_xppl"]),
        "llr": float(d["bino_llratio"]),
        "fd_base": float(d[f"fd_{Q15}_mean"]),
        "fd_ins": float(d[f"fd_{Q15I}_mean"]),
        "fd_sea": float(d[f"fd_{SEA}_mean"]),
        "stylo": float(compute_stylometry_vn(text, lambda s: s)[0]),
    }


def news_units():
    out = []
    for it in AA.news_items():
        p = {"xppl": -it["d_xppl"], "llr": it["d_inv"], "fd_base": it["d_fdb"], "fd_ins": it["d_fdi"],
             "fd_sea": it["d_fds"], "stylo": it["d_stylo"]}
        b = None
        if "c_xppl" in it:
            b = {"xppl": -it["c_xppl"], "llr": it["c_inv"], "fd_base": it["c_fdb"], "fd_ins": it["c_fdi"],
                 "fd_sea": it["c_fds"], "stylo": it["c_stylo"]}
        out.append({"label": int(it["label"]), "group": "news", "gen": "news" if it["label"] else "human",
                    "doc": it["doc"], "words": it["words"], "text": "", "p": p, "b": b, "b_words": it.get("ctx_words", 0)})
    return out


def acad_units(include_phi=True):
    human = json.load(open("/content/human_github.json", encoding="utf-8"))
    gtext = {(d["gen"], d["kind"], d["idx"]): d["text"] for d in AA.jsonl("/content/gen_pairs.jsonl") if d.get("ok")}

    def unit(kind, g, i):
        return human[i]["text"] if kind == "human" else gtext.get((g, kind, i))

    def load(path, sect=False):
        out = {}
        for d in AA.jsonl(path):
            if "error" in d or "set" not in d:
                continue
            if d.get("uid") == "human":
                key = ("human", "", int(d["src"]))
            elif sect:
                key = (d["kind"], d["gen"], int(d["src"]))
            else:
                key = (d["kind"], d["gen"], int(str(d["uid"]).split(":")[1]))
            out.setdefault(key, {}).update(d)
        return out

    acad = load("/content/score_acad.jsonl")
    sect = load("/content/score_sect.jsonl", sect=True)
    out = []
    for (kind, g, i), d in sorted(acad.items()):
        if any(k not in d for k in ("bino_xppl", f"fd_{SEA}_mean", f"fd_{Q15I}_mean")):
            continue
        text = unit(kind, g, i)
        if not text:
            continue
        row = {"label": int(d["label"]), "group": kind if kind == "human" else f"{kind}_{g}",
               "gen": "human" if kind == "human" else g, "doc": f"A{i}", "words": int(d["words"]),
               "text": text, "p": sig(d, text), "b": None, "b_words": 0}
        sec = sect.get((kind, g, i))
        if sec is not None and "bino_xppl" in sec and f"fd_{SEA}_mean" in sec:
            parts = [unit(kind, g, i), unit(kind, g, i + 1)]
            if all(parts):
                btext = parts[0] + " " + parts[1]
                row["b"] = sig(sec, btext)
                row["b_words"] = int(sec["words"])
        out.append(row)
    if not include_phi:
        out = [r for r in out if r["gen"] != "phi"]
    return out


def to_row(u):
    r = {k: u[k] for k in ("label", "group", "gen", "doc", "words", "p")}
    r["domain"] = "news" if u["group"] == "news" else "academic"
    if u["b"]:
        r["b"] = u["b"]
    return r


def main():
    units = news_units() + acad_units()
    with open(OUT, "w", encoding="utf-8") as fh:
        for u in units:
            fh.write(json.dumps(to_row(u), ensure_ascii=False) + "\n")
    c = Counter((u["group"], u["label"], "khối" if u["b"] else "-") for u in units)
    print(f"ghi {OUT}: {len(units)} dòng")
    for k in sorted(c):
        print(f"   {k[0]:12s} nhãn {k[1]} {k[2]:5s} n={c[k]}")
    # Soi nhiễu nhãn: 10 đoạn 'người' giống AI nhất theo xppl (thấp nhất) ở miền học thuật.
    hum = sorted((u for u in units if u["label"] == 0 and u["group"] != "news"), key=lambda u: u["p"]["xppl"])
    print("\n10 đoạn NGƯỜI (học thuật) có xppl thấp nhất:")
    for u in hum[:10]:
        p = u["p"]
        print(f"  xppl {p['xppl']:.3f} llr {p['llr']:.3f} fdb {p['fd_base']:.2f} fdi {p['fd_ins']:.2f} fds {p['fd_sea']:.2f} | {u['text'][:150]!r}")
    hum = sorted((u for u in units if u["label"] == 0 and u["group"] == "news"), key=lambda u: u["p"]["xppl"])
    print("\n5 đoạn NGƯỜI (tin tức) có xppl thấp nhất:")
    for u in hum[:5]:
        p = u["p"]
        print(f"  xppl {p['xppl']:.3f} llr {p['llr']:.3f} fdb {p['fd_base']:.2f} fdi {p['fd_ins']:.2f} fds {p['fd_sea']:.2f} | {u['doc']}")


if __name__ == "__main__":
    main()
