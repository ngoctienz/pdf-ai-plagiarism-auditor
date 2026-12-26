# Chạy trên VM Colab (T4). Đo phân phối tín hiệu phát hiện văn bản AI trên mẫu ICCIES có nhãn.
# Mỗi (model, văn bản) -> thống kê theo token -> tín hiệu: Binoculars (PPL/X-PPL), Fast-DetectGPT,
# log-likelihood, log-rank. Xuất /content/signals_<tag>.jsonl (ghi dần để không mất kết quả khi đứt).
import gc
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", "/content/hf_cache_local")
os.chdir("/content/pdf-ai-plagiarism-auditor")
sys.path.insert(0, "/content/pdf-ai-plagiarism-auditor")
from benchmarks.benchmark import fetch_iccsies_sample  # noqa: E402

MAX_LEN = 512
CHUNK = 64
TAG = open("/content/phase.txt").read().strip() if os.path.exists("/content/phase.txt") else "A"
PHASES = {
    "A": [("qwen15", ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"]),
          ("sea15", ["SeaLLMs/SeaLLMs-v3-1.5B"])],
    "B": [("qwen3_17", ["Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B"]),
          ("qwen25_3b", ["Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct"])],
    "C": [("qwen25_7b_int8", ["Qwen/Qwen2.5-7B"])],
    # D: cùng model của A nhưng chấm theo ĐOẠN VĂN ngắn (40-150 từ) như pipeline thật
    "D": [("qwen15", ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"]),
          ("sea15", ["SeaLLMs/SeaLLMs-v3-1.5B"])],
}
REVS = {
    "Qwen/Qwen2.5-1.5B": "8faed761d45a263340a0528343f099c05c9a4323",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "SeaLLMs/SeaLLMs-v3-1.5B": "c703175b0e87fddcbc0a7f94df4075b9b2e3f709",
}
DEV = "cuda"


def load_model(name, int8=False):
    kw = {"low_cpu_mem_usage": True}
    if name in REVS:
        kw["revision"] = REVS[name]
    t0 = time.time()
    if int8:
        model = AutoModelForCausalLM.from_pretrained(
            name, load_in_8bit=True, device_map={"": 0}, **kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float16, device_map={"": 0}, **kw)
    model.eval()
    tok = AutoTokenizer.from_pretrained(name, **({"revision": REVS[name]} if name in REVS else {}))
    print(f"   loaded {name} in {time.time()-t0:.0f}s", flush=True)
    return model, tok


def fd_windowed(ll, mu, var, window=128, agg="p75"):
    """Nhân bản toán của pdf_auditor compute_fast_detect_gpt_windowed trên mảng numpy."""
    L = len(ll)
    if L < 6:
        return 0.0
    cll, cmu, cvar = np.cumsum(ll), np.cumsum(mu), np.cumsum(var)
    z = np.concatenate([[0.0], cvar])
    zm = np.concatenate([[0.0], cmu])
    zl = np.concatenate([[0.0], cll])

    def d(a, b):
        return float((zl[b] - zl[a] - (zm[b] - zm[a])) / max(1e-8, z[b] - z[a]) ** 0.5)

    if L <= window:
        return round(d(0, L) * math.sqrt(window / max(48.0, float(L))), 4)
    stride = max(32, int(window * 0.75))
    wins = [d(s, s + window) for s in range(0, L - window + 1, stride)]
    if (L - window) % stride > 32:
        wins.append(d(L - window, L))
    wins = [w for w in wins if math.isfinite(w)]
    if not wins:
        return 0.0
    if agg == "mean":
        return round(float(np.mean(wins)), 4)
    if agg == "max":
        return round(float(np.max(wins)), 4)
    return round(float(np.percentile(wins, 75)), 4)


@torch.inference_mode()
def token_arrays(model, ids):
    """Log-likelihood, E_q[log q], Var_q[log q], rank của từng token (mảng numpy dài T-1)."""
    body = model.model
    lm_head = model.lm_head
    T = int(ids.shape[1])
    h = body(input_ids=ids, use_cache=False).last_hidden_state
    ll = torch.zeros(T - 1, device=DEV)
    mu = torch.zeros(T - 1, device=DEV)
    var = torch.zeros(T - 1, device=DEV)
    rank = torch.zeros(T - 1, device=DEV)
    for s in range(0, T - 1, CHUNK):
        e = min(T - 1, s + CHUNK)
        lp = torch.log_softmax(lm_head(h[0, s:e]).float(), dim=-1)  # [c, V]: hàng s..e-1 dự đoán token s+1..e
        tgt = ids[0, s + 1: e + 1]
        l_t = lp.gather(1, tgt[:, None]).squeeze(1)
        p = lp.exp()
        m_t = (p * lp).sum(-1)
        v_t = ((p * lp * lp).sum(-1) - m_t * m_t).clamp_min(1e-8)
        r_t = (p > l_t[:, None]).sum(-1)
        ll[s:e], mu[s:e], var[s:e], rank[s:e] = l_t, m_t, v_t, r_t
        del lp, p
    return h, ll.cpu().numpy(), mu.cpu().numpy(), var.cpu().numpy(), rank.cpu().numpy()


@torch.inference_mode()
def cross_entropies(model_p, model_q, h_p, h_q, T):
    """xent_pq[t] = -sum_v p(v) log q(v) (tất cả vị trí 0..T-1); trả về tổng và trung bình."""
    lp_sum = 0.0
    x_sum = 0.0
    for s in range(0, T, CHUNK):
        e = min(T, s + CHUNK)
        lp = torch.log_softmax(model_p.lm_head(h_p[0, s:e]).float(), dim=-1)
        lq = torch.log_softmax(model_q.lm_head(h_q[0, s:e]).float(), dim=-1)
        x_sum += float((lp.exp() * lq).sum().item()) * -1.0
        lp_sum += float((lp.exp() * lp).sum().item()) * -1.0   # entropy của p (tham khảo)
        del lp, lq
    return x_sum / T, lp_sum / T


def score_text(texts_models, tok, text):
    """texts_models: list (name, model). Trả về dict tín hiệu cho 1 văn bản."""
    enc = tok(text, return_tensors="pt", truncation=True, max_length=MAX_LEN, return_token_type_ids=False)
    ids = enc["input_ids"].to(DEV)
    T = int(ids.shape[1])
    out = {"n_tok": T}
    if T < 8:
        return out
    arrays, hiddens = [], []
    for name, model in texts_models:
        h, ll, mu, var, rank = token_arrays(model, ids)
        hiddens.append(h)
        arrays.append((name, ll, mu, var, rank))
    for name, ll, mu, var, rank in arrays:
        out[f"ll_{name}"] = round(float(ll.mean()), 4)
        out[f"lrr_{name}"] = round(float((ll - np.log(rank + 1.0)).mean()), 4)
        for agg in ("mean", "p75", "max"):
            out[f"fd_{name}_{agg}"] = fd_windowed(ll, mu, var, 128, agg)
        out[f"ent_{name}"] = round(float(mu.mean()), 4)
    if len(texts_models) == 2:
        (n0, ll0, mu0, _, _), (n1, ll1, mu1, _, _) = arrays
        x01, _ = cross_entropies(texts_models[0][1], texts_models[1][1], hiddens[0], hiddens[1], T)
        x10, _ = cross_entropies(texts_models[1][1], texts_models[0][1], hiddens[1], hiddens[0], T)
        # Binoculars gốc (metrics.py @c8ae2f90): PPL(performer=m1) / X-PPL(observer=m0 || performer=m1)
        out["bino_xppl"] = round(float((-ll1.sum() / (T - 1)) / x01), 4)
        out["bino_xppl_rev"] = round(float((-ll0.sum() / (T - 1)) / x10), 4)
        out["bino_llratio"] = round(float(ll0.sum() / ll1.sum()), 4)
        out["x01"] = round(x01, 4)
        out["x10"] = round(x10, 4)
    return out


def split_chunks(text, min_w=110, max_w=280):
    """Chia bài thành 'đoạn văn' 110-280 từ theo ranh giới câu (giả lập cấp đoạn của pipeline)."""
    sents = [s for s in re.split(r"(?<=[.!?…])\s+", text) if s.strip()]
    chunks, cur, cur_w = [], [], 0
    for s in sents:
        w = len(s.split())
        if cur and cur_w + w > max_w:
            chunks.append((cur, cur_w))
            cur, cur_w = [], 0
        cur.append(s)
        cur_w += w
    if cur:
        chunks.append((cur, cur_w))
    merged = []
    for c, w in chunks:
        if merged and w < min_w:
            prev, pw = merged[-1]
            merged[-1] = (prev + c, pw + w)
        else:
            merged.append((c, w))
    return [(" ".join(c), w) for c, w in merged if w >= 60]


def split_paragraphs(text, min_w=60, max_w=150):
    """Chia bài thành đoạn văn ngắn 40-150 từ theo câu (giả lập đoạn của luận văn/báo cáo)."""
    sents = [s for s in re.split(r"(?<=[.!?…])\s+", text) if s.strip()]
    paras, cur, cur_w = [], [], 0
    for s in sents:
        w = len(s.split())
        if cur and cur_w + w > max_w:
            paras.append((cur, cur_w))
            cur, cur_w = [], 0
        cur.append(s)
        cur_w += w
    if cur:
        paras.append((cur, cur_w))
    merged = []
    for c, w in paras:
        if merged and w < min_w:
            prev, pw = merged[-1]
            merged[-1] = (prev + c, pw + w)
        else:
            merged.append((c, w))
    return [(" ".join(c), w) for c, w in merged if w >= 40]


def main():
    cache = "/content/iccsies_texts.json"
    if os.path.exists(cache):
        rows = json.load(open(cache, encoding="utf-8"))
    else:
        rows = fetch_iccsies_sample(per_offset=10, offset_shift=2000)
        rows = [{"text": r["text"], "label": int(r["label"])} for r in rows]
        json.dump(rows, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"texts: {len(rows)} (AI={sum(r['label'] for r in rows)})", flush=True)
    splitter, prefix = (split_paragraphs, "para") if TAG == "D" else (split_chunks, "chunk")
    units = []
    for i, r in enumerate(rows):
        for j, (c, w) in enumerate(splitter(r["text"])):
            units.append((f"{prefix}{j}", i, c, r["label"], w))
    print(f"units: {len(units)}", flush=True)
    out_path = f"/content/signals_{TAG}.jsonl"
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            try:
                d = json.loads(line)
                done.add((d["set"], d["level"], d["article"]))
            except Exception:
                pass
    for set_name, model_names in PHASES[TAG]:
        int8 = set_name.endswith("_int8")
        models, toks = [], []
        try:
            for m in model_names:
                mdl, tk = load_model(m, int8=int8)
                models.append(mdl)
                toks.append(tk)
            free, total = torch.cuda.mem_get_info()
            print(f"set {set_name}: VRAM free {free/1e9:.1f}/{total/1e9:.1f} GB", flush=True)
            texts_models = list(zip(model_names, models))
            tok = toks[0]
            t0 = time.time()
            with open(out_path, "a", encoding="utf-8") as fh:
                for n, (level, art, text, label, words) in enumerate(units):
                    if (set_name, level, art) in done:
                        continue
                    rec = {"set": set_name, "level": level, "article": art, "label": label, "words": words}
                    try:
                        rec.update(score_text(texts_models, tok, text))
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        rec["error"] = "oom"
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    if (n + 1) % 100 == 0:
                        el = time.time() - t0
                        print(f"  {set_name}: {n+1}/{len(units)} ({el:.0f}s, {el/(n+1):.2f}s/unit)", flush=True)
            print(f"set {set_name} DONE in {time.time()-t0:.0f}s", flush=True)
        except Exception as exc:
            print(f"set {set_name} FAILED: {type(exc).__name__}: {str(exc)[:400]}", flush=True)
        finally:
            del models, toks, texts_models
            gc.collect()
            torch.cuda.empty_cache()
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
