# Chạy trên VM Colab: đánh giá các quy tắc đạo văn ngữ nghĩa ứng viên trên /content/plag_acad.jsonl (có Phi-4-mini).
import json
from collections import defaultdict

rows = [json.loads(l) for l in open("/content/plag_acad.jsonl", encoding="utf-8")]
human = json.load(open("/content/human_github.json", encoding="utf-8"))
repo = [h["repo"] + "|" + h["file"] for h in human]


def grp(r):
    if r["kind"] == "para" and r["same"]:
        return "PARA " + r["gen"]
    if r["kind"] == "para":
        return "PARA-vs-nguồn khác"
    if r["kind"] == "new" and r["same"]:
        return "NEW " + r["gen"]
    if r["kind"] == "new":
        return "NEW-vs-nguồn khác"
    return "người/người"


G = defaultdict(list)
for r in rows:
    G[grp(r)].append(r)
c = lambda r: r.get("cos_bge") if r.get("cos_bge") is not None else -1.0
v = lambda r, k: r.get(k) if r.get(k) is not None else -1.0
A = lambda r: c(r) >= 0.85
B = lambda m: (lambda r: c(r) >= 0.65 and v(r, "bge_cov70") >= 0.5 and v(r, "bge_mean") >= m)
L = lambda r: r["bg"] >= 50 or (r.get("longest") or 0 >= 8 and r.get("pct") or 0 >= 40)
LEX = lambda r: r["bg"] >= 50 or ((r.get("longest") or 0) >= 8 and (r.get("pct") or 0) >= 40)
T0 = lambda r: r["cw"] < 15 and c(r) >= 0.75 and v(r, "bge_cov70") >= 0.5
T1 = lambda r: r["cw"] < 15 and c(r) >= 0.75 and v(r, "bge_cov70") >= 0.75 and v(r, "bge_mean") >= 0.70
R = {
    "cos>=0.85": A,
    "cos>=.7&cov70>=.5&mean>=.78": lambda r: c(r) >= 0.7 and v(r, "bge_cov70") >= 0.5 and v(r, "bge_mean") >= 0.78,
    "U78": lambda r: A(r) or B(0.78)(r),
    "U74": lambda r: A(r) or B(0.74)(r),
    "U74 + LEX": lambda r: A(r) or B(0.74)(r) or LEX(r),
    "U74 + T0": lambda r: A(r) or B(0.74)(r) or T0(r),
    "U74 + T1": lambda r: A(r) or B(0.74)(r) or T1(r),
    "chỉ T0": T0,
    "chỉ T1": T1,
    "chỉ LEX": LEX,
}
order = ["PARA q3b", "PARA q15bi", "PARA phi", "NEW q3b", "NEW q15bi", "NEW phi", "PARA-vs-nguồn khác",
         "NEW-vs-nguồn khác", "người/người"]
for name in ["PARA phi", "NEW phi"]:
    if name not in G:
        G[name] = []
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
        print(f"   {gname:22s} cờ {len(qs):4d}/{n:4d} ({100 * len(qs) / n:5.1f}%) | cùng file nguồn: {same:3d} | khác file: {len(qs) - same}")
print("\n## chỉ LEX / T1 / T0 trên các cặp KHÁC file (để soi báo nhầm)")
for name, fn in (("T0", T0), ("T1", T1)):
    for gname in ("người/người", "PARA-vs-nguồn khác", "NEW-vs-nguồn khác", "PARA " + "q3b"):
        seen = set()
        for r in G[gname]:
            if fn(r) and repo[r["src"]] != repo[r["r"]] and r["q"] not in seen:
                seen.add(r["q"])
                if len(seen) <= 4:
                    print(f"   [{name}|{gname}] cos {c(r):.3f} cov70 {v(r, 'bge_cov70')} mean {v(r, 'bge_mean')} cw {r['cw']} bg {r['bg']} long {r.get('longest')} pct {r.get('pct')}")
                    print("      R:", human[r["r"]]["text"][:120].replace("\n", " "))
