# Chạy trên VM Colab: chấm tín hiệu phát hiện văn bản AI trên tập học thuật ĐỒNG CHỦ ĐỀ (gen_pairs.jsonl).
# Người = 345 đoạn luận văn; AI = bản viết lại ("para") và bản mới cùng chủ đề ("new") của cùng đoạn đó.
import gc
import json
import os
import sys
import time

import torch

sys.path.insert(0, "/content")
import signals as S  # noqa: E402

OUT = "/content/score_acad.jsonl"
human = json.load(open("/content/human_github.json", encoding="utf-8"))
gen = [json.loads(l) for l in open("/content/gen_pairs.jsonl", encoding="utf-8")]
units = [("human", "human", "", i, h["text"], 0) for i, h in enumerate(human)]
for d in gen:
    if d["ok"]:
        units.append((f'{d["kind"]}_{d["gen"]}:{d["idx"]}', d["kind"], d["gen"], d["idx"], d["text"], 1))
SETS = [("qwen15", ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"]),
        ("sea15", ["SeaLLMs/SeaLLMs-v3-1.5B"]),
        ("qwen25_3b", ["Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct"]),
        ("qwen3_17", ["Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B"])]
print(f"units: {len(units)} (người {sum(1 for u in units if u[5] == 0)}, AI {sum(1 for u in units if u[5] == 1)})", flush=True)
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
        t0 = time.time()
        n = 0
        with open(OUT, "a", encoding="utf-8") as fh:
            for uid, kind, g, src, text, label in units:
                if (set_name, uid) in done:
                    continue
                n += 1
                rec = {"set": set_name, "uid": uid, "kind": kind, "gen": g, "src": src, "label": label,
                       "words": len(text.split())}
                try:
                    rec.update(S.score_text(tm, toks[0], text))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rec["error"] = "oom"
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if n % 200 == 0:
                    el = time.time() - t0
                    print(f"  {set_name}: {n}/{len(units)} ({el:.0f}s, {el / n:.2f}s/unit)", flush=True)
            fh.flush()
        print(f"set {set_name} DONE in {time.time() - t0:.0f}s", flush=True)
    except Exception as exc:
        print(f"set {set_name} FAILED: {type(exc).__name__}: {str(exc)[:400]}", flush=True)
    finally:
        del models, toks, tm
        gc.collect()
        torch.cuda.empty_cache()
print("SCORE_ACAD_DONE", flush=True)
