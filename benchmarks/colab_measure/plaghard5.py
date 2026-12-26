# Chạy trên VM Colab: kiểm tra nhánh "cosine rất cao" có cần điều kiện khớp câu không + quy tắc cấp TRANG (web).
import json
from collections import defaultdict

rows = [json.loads(l) for l in open("/content/plag_acad.jsonl", encoding="utf-8")]
human = json.load(open("/content/human_github.json", encoding="utf-8"))
repo = [h["repo"] + "|" + h["file"] for h in human]


def grp(r):
    if r["kind"] == "para" and r["same"]:
        return "PARA " + r["gen"]
    if r["kind"] == "para":
        return "PARA-vs-khác"
    if r["kind"] == "new" and r["same"]:
        return "NEW " + r["gen"]
    if r["kind"] == "new":
        return "NEW-vs-khác"
    return "người/người"


G = defaultdict(list)
for r in rows:
    G[grp(r)].append(r)
c = lambda r: r.get("cos_bge") if r.get("cos_bge") is not None else -1.0
v = lambda r, k: r.get(k) if r.get(k) is not None else -1.0
R = {
    "A: cos>=.85 (không điều kiện)": lambda r: c(r) >= 0.85,
    "A50: cos>=.85 & cov70>=.5": lambda r: c(r) >= 0.85 and v(r, "bge_cov70") >= 0.5,
    "U74 (đoạn)": lambda r: (c(r) >= 0.85 and v(r, "bge_cov70") >= 0.5) or (c(r) >= 0.65 and v(r, "bge_cov70") >= 0.5 and v(r, "bge_mean") >= 0.74),
    "TRANG U78: (cos>=.85|cos>=.65) & pgcov70>=.5 & pgmean>=.78": lambda r: c(r) >= 0.65 and v(r, "bge_pgcov70") >= 0.5 and v(r, "bge_pgmean") >= 0.78,
    "TRANG U74: (cos>=.85|cos>=.65) & pgcov70>=.5 & pgmean>=.74": lambda r: c(r) >= 0.65 and v(r, "bge_pgcov70") >= 0.5 and v(r, "bge_pgmean") >= 0.74,
    "TRANG: cos>=.85&pgcov70>=.5 | cos>=.65&pgcov70>=.5&pgmean>=.76": lambda r: (c(r) >= 0.85 and v(r, "bge_pgcov70") >= 0.5) or (c(r) >= 0.65 and v(r, "bge_pgcov70") >= 0.5 and v(r, "bge_pgmean") >= 0.76),
}
order = ["PARA q3b", "PARA q15bi", "PARA phi", "NEW q3b", "NEW q15bi", "NEW phi", "PARA-vs-khác", "NEW-vs-khác", "người/người"]
for name, fn in R.items():
    print(f"\n## {name}")
    for gname in order:
        n = len({r["q"] for r in G[gname]})
        if not n:
            continue
        qs = {}
        for r in G[gname]:
            if fn(r):
                qs.setdefault(r["q"], r)
        same = sum(1 for r in qs.values() if repo[r["src"]] == repo[r["r"]])
        print(f"   {gname:16s} cờ {len(qs):4d}/{n:4d} ({100 * len(qs) / n:5.1f}%) | cùng file: {same:3d} | khác file: {len(qs) - same}")
print("\n## cặp cos>=0.85 nhưng cov70<0.5 (bị A bắt, A50 bỏ):")
for gname in order:
    seen = set()
    for r in G[gname]:
        if c(r) >= 0.85 and v(r, "bge_cov70") < 0.5 and r["q"] not in seen:
            seen.add(r["q"])
            if len(seen) <= 2:
                print(f"   [{gname}] cos {c(r):.3f} cov70 {v(r, 'bge_cov70')} cov80 {v(r, 'bge_cov80')} mean {v(r, 'bge_mean')} cw {r['cw']} bg {r['bg']} wq {r.get('wq')} wr {r.get('wr')}")
                print("      R:", human[r["r"]]["text"][:150].replace("\n", " "))
