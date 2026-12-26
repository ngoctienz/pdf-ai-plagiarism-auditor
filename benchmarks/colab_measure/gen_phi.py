# Chạy trên VM Colab (T4): sinh văn bản AI miền học thuật ĐỒNG CHỦ ĐỀ từ các đoạn luận văn người viết
# (/content/human_github.json). Mỗi đoạn gốc -> "para" (AI viết lại, giữ ý: là văn AI và cũng là đạo văn
# viết lại) và "new" (AI viết đoạn mới cùng chủ đề, nội dung khác: là văn AI, KHÔNG phải đạo văn).
import gc
import json
import os
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", "/content/hf_cache_local")
OUT = "/content/gen_pairs.jsonl"
HUMAN = json.load(open("/content/human_github.json", encoding="utf-8"))

PROMPTS = {
    "para": (
        "Hãy viết lại đoạn văn dưới đây bằng lời văn của bạn: giữ nguyên toàn bộ ý chính, số liệu và thuật ngữ "
        "chuyên ngành, nhưng thay đổi cách diễn đạt, từ ngữ và trật tự câu sao cho không giống bản gốc. "
        "Độ dài tương đương. Chỉ xuất đoạn văn viết lại, không giải thích, không tiêu đề.\n\nĐoạn văn:\n{text}"
    ),
    "new": (
        "Dựa vào đoạn văn dưới đây để biết chủ đề, hãy viết một đoạn văn MỚI hoàn toàn về cùng chủ đề đó nhưng "
        "trình bày những nội dung khác (không lặp lại các ý trong đoạn gốc), theo văn phong báo cáo/luận văn. "
        "Độ dài tương đương. Chỉ xuất đoạn văn mới, không giải thích, không tiêu đề.\n\nĐoạn văn tham khảo:\n{text}"
    ),
}
# (model, khoá, nén int8, số đoạn): 2 dòng đầu là họ Qwen (mạnh / yếu), dòng 3 là họ khác (Mistral-tiếng Việt)
JOBS = [
    ("microsoft/phi-4-mini-instruct", "phi", False, 120),
]
_OLD_JOBS = [
    ("Qwen/Qwen2.5-3B-Instruct", "q3b", False, len(HUMAN)),
    ("Qwen/Qwen2.5-1.5B-Instruct", "q15bi", False, min(180, len(HUMAN))),
    ("Viet-Mistral/Vistral-7B-Chat", "vistral", True, min(150, len(HUMAN))),
]
BAD_START = ("dưới đây", "đây là", "here", "sure", "đoạn văn viết lại", "đoạn văn mới", "bản viết lại", "như bạn")


def clean(text, src):
    t = (text or "").strip()
    t = re.sub(r"^```.*?\n|```$", "", t, flags=re.S).strip()
    t = re.sub(r"[*_#>`]+", "", t)
    lines = [l.strip() for l in t.split("\n") if l.strip()]
    while len(lines) > 1 and (len(lines[0].split()) <= 14 or lines[0].rstrip().endswith(":")):
        lines = lines[1:]
    t = re.sub(r"\s+", " ", " ".join(lines)).strip().strip('"“”').strip()
    w = len(t.split())
    if w < 40 or w > 2.5 * len(src.split()) + 40 or t.lower().startswith(BAD_START):
        return None
    return t


def chat(tok, text):
    try:
        return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    except Exception:
        return f"### User:\n{text}\n\n### Assistant:\n"


def run(model_name, key, int8, n):
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT, encoding="utf-8"):
            try:
                d = json.loads(line)
                done.add((d["gen"], d["kind"], d["idx"]))
            except Exception:
                pass
    todo = [(kind, i) for kind in PROMPTS for i in range(n) if (key, kind, i) not in done]
    if not todo:
        print(f"[{key}] đã đủ", flush=True)
        return
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    if int8:
        model = AutoModelForCausalLM.from_pretrained(model_name, load_in_8bit=True, device_map={"": 0},
                                                     low_cpu_mem_usage=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16, device_map={"": 0},
                                                     low_cpu_mem_usage=True)
    model.eval()
    print(f"[{key}] nạp {model_name} trong {time.time()-t0:.0f}s | cần sinh {len(todo)} đoạn", flush=True)
    bs = 6 if int8 else 8
    t0, ntok = time.time(), 0
    with open(OUT, "a", encoding="utf-8") as fh:
        for s in range(0, len(todo), bs):
            batch = todo[s:s + bs]
            prompts = [chat(tok, PROMPTS[kind].format(text=HUMAN[i]["text"])) for kind, i in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1280).to(model.device)
            cap = min(640, max(int(len(HUMAN[i]["text"].split()) * 2.2) + 60 for _, i in batch))
            torch.manual_seed(7919 * (s // bs + 1) + len(key))
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=cap, do_sample=True, temperature=0.7, top_p=0.9,
                                     pad_token_id=tok.pad_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            for (kind, i), ids in zip(batch, gen):
                txt = clean(tok.decode(ids, skip_special_tokens=True), HUMAN[i]["text"])
                ntok += int((ids != tok.pad_token_id).sum())
                fh.write(json.dumps({"gen": key, "kind": kind, "idx": i, "ok": txt is not None, "text": txt},
                                    ensure_ascii=False) + "\n")
            fh.flush()
            if (s // bs) % 5 == 0:
                el = time.time() - t0
                print(f"[{key}] {s + len(batch)}/{len(todo)} | {el:.0f}s | {ntok / max(el, 1):.0f} tok/s tổng", flush=True)
    print(f"[{key}] XONG {len(todo)} đoạn trong {time.time()-t0:.0f}s", flush=True)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()


for model_name, key, int8, n in JOBS:
    try:
        run(model_name, key, int8, n)
    except Exception as exc:
        print(f"[{key}] LỖI {type(exc).__name__}: {str(exc)[:500]}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
print("GEN_DONE", len(rows), "bản | ok:", sum(r["ok"] for r in rows), flush=True)
