# Chạy trên VM Colab: chấm tín hiệu cấp KHỐI NGỮ CẢNH (2 đoạn kề nhau, ~120-300 từ) trên miền học thuật.
# Người = 2 đoạn liên tiếp cùng một file luận văn; AI = ghép bản viết lại ("para") / bản mới ("new") của đúng
# 2 đoạn đó. Khối AI tự nhiên là 1 mục do LLM viết liền mạch; ở đây ghép 2 bản sinh độc lập (gần đúng).
import gc
import json
import os
import sys
import time

import torch

sys.path.insert(0, "/content")
import signals as S  # noqa: E402

OUT = "/content/score_sect.jsonl"
human = json.load(open("/content/human_github.json", encoding="utf-8"))
gen = [json.loads(l) for l in open("/content/gen_pairs.jsonl", encoding="utf-8")]
by = {(d["gen"], d["kind"], d["idx"]): d["text"] for d in gen if d["ok"]}
pairs = []
for i in range(len(human) - 1):
    a, b = human[i], human[i + 1]
    if a["repo"] == b["repo"] and a["file"] == b["file"]:
        pairs.append((i, i + 1))
units = [("human", "human", "", i, i + 1, human[i]["text"] + " " + human[i + 1]["text"], 0) for i, j in pairs]
for (g, kind, i), t in list(by.items()):
    t2 = by.get((g, kind, i + 1))
    if t2 and any(i == a for a, _ in pairs):
        units.append((f"{kind}_{g}", kind, g, i, i + 1, t + " " + t2, 1))
SETS = [("qwen15", ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"]),
        ("sea15", ["SeaLLMs/SeaLLMs-v3-1.5B"])]
print(f"cặp đoạn kề: {len(pairs)} | units: {len(units)} (người {sum(1 for u in units if u[6] == 0)}, AI {sum(1 for u in units if u[6] == 1)})", flush=True)
done = set()
if os.path.exists(OUT):
    for line in open(OUT, encoding="utf-8"):
        try:
            d = json.loads(line)
            done.add((d["set"], d["uid"]))
        except Exception:
            pass
for set_name, names in SETS:
    models, toks, tm = [], [], []
    try:
        for m in names:
            mdl, tk = S.load_model(m)
            models.append(mdl)
            toks.append(tk)
        tm = list(zip(names, models))
        t0, n = time.time(), 0
        with open(OUT, "a", encoding="utf-8") as fh:
            for uid, kind, g, src, src2, text, label in units:
                if (set_name, uid) in done:
                    continue
                n += 1
                rec = {"set": set_name, "uid": uid, "kind": kind, "gen": g, "src": src, "src2": src2,
                       "label": label, "words": len(text.split())}
                try:
                    rec.update(S.score_text(tm, toks[0], text))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rec["error"] = "oom"
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if n % 200 == 0:
                    print(f"  {set_name}: {n}/{len(units)} ({time.time() - t0:.0f}s)", flush=True)
            fh.flush()
        print(f"set {set_name} DONE in {time.time() - t0:.0f}s", flush=True)
    except Exception as exc:
        print(f"set {set_name} FAILED: {type(exc).__name__}: {str(exc)[:400]}", flush=True)
    finally:
        del models, toks, tm
        gc.collect()
        torch.cuda.empty_cache()
print("SCORE_SECT_DONE", flush=True)
