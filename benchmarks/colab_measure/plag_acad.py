# Chạy trên VM Colab: đo tín hiệu ĐẠO VĂN NGỮ NGHĨA trên tập học thuật đồng chủ đề (gen_pairs.jsonl),
# dùng đúng các hàm của pipeline (evidence.py, tokens, bigram, common_run_stats).
# Nguồn đối chiếu R = các đoạn người viết. Truy vấn: bản AI "para" (phải bắt, nguồn đúng = đoạn gốc),
# "new" (cùng chủ đề, KHÔNG được bắt) và chính đoạn người (so với các đoạn người khác: không được bắt).
import gc
import json
import os
import random
import sys

import numpy as np
import torch

os.environ.setdefault("HF_HOME", "/content/hf_cache_local")
sys.path.insert(0, "/content/pdf-ai-plagiarism-auditor/src")
from sentence_transformers import SentenceTransformer  # noqa: E402
from pdf_auditor.constants import MODEL_EMBEDDING_SEMANTIC, MODEL_REVISIONS, SENTENCE_SPLIT_RE  # noqa: E402
from pdf_auditor.plagiarism.evidence import bigram_containment_pct, common_run_stats, content_tokens  # noqa: E402
from pdf_auditor.text_utils import normalize_whitespace  # noqa: E402

OUT = "/content/plag_acad.jsonl"
human = json.load(open("/content/human_github.json", encoding="utf-8"))
gen = [json.loads(l) for l in open("/content/gen_pairs.jsonl", encoding="utf-8")]
H = len(human)
units = [(f"human:{i}", "human", "", i, h["text"]) for i, h in enumerate(human)]
for d in gen:
    if d["ok"]:
        units.append((f'{d["kind"]}_{d["gen"]}:{d["idx"]}', d["kind"], d["gen"], d["idx"], d["text"]))
N = len(units)
print(f"nguồn: {H} đoạn người | truy vấn: {N} (AI {N - H})", flush=True)


def sentences(text):
    out = []
    for s in SENTENCE_SPLIT_RE.split(text):
        s = normalize_whitespace(s)
        if len(content_tokens(s)) >= 5:
            out.append(s)
    return out


unit_sents = [sentences(u[4]) for u in units]
sent_texts, sent_idx = [], []
for ss in unit_sents:
    idx = []
    for s in ss:
        idx.append(len(sent_texts))
        sent_texts.append(s)
    sent_idx.append(np.array(idx, dtype=int))
print(f"câu cần mã hoá: {len(sent_texts)}", flush=True)

# Trang giả lập: 12 đoạn người nối lại (như một trang web/chương luận văn), chứa đúng nguồn hoặc không.
rng = random.Random(11)
page_members = {}
for i in range(H):
    others = [j for j in range(H) if j != i]
    pick = rng.sample(others, min(11, len(others)))
    pick.insert(rng.randrange(len(pick) + 1), i)
    page_members[i] = pick
page_text = {i: " ".join(human[j]["text"] for j in m) for i, m in page_members.items()}
page_sents = {i: np.concatenate([sent_idx[j] for j in m]) for i, m in page_members.items()}
# Trang cho truy vấn NGƯỜI: 12 đoạn người KHÁC (không chứa chính đoạn đó).
page_members_h = {i: rng.sample([j for j in range(H) if j != i], min(12, H - 1)) for i in range(H)}
page_text_h = {i: " ".join(human[j]["text"] for j in m) for i, m in page_members_h.items()}
page_sents_h = {i: np.concatenate([sent_idx[j] for j in m]) for i, m in page_members_h.items()}

MODELS = [("bge", MODEL_EMBEDDING_SEMANTIC, "", False),
          ("e5l", "intfloat/multilingual-e5-large-instruct", "query: ", False)]


def load(repo, trust):
    kw = {"device": "cuda", "trust_remote_code": True} if trust else {"device": "cuda"}
    if repo in MODEL_REVISIONS:
        kw["revision"] = MODEL_REVISIONS[repo]
    try:
        st = SentenceTransformer(repo, **kw)
    except TypeError:
        st = SentenceTransformer(repo, device="cuda")
    st.half()
    return st


def enc(st, texts, prefix):
    return st.encode([prefix + t for t in texts], batch_size=64, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


feats = {}   # (uid, r) -> dict
retr = {}    # uid -> {"rank_<m>": ..., "top_<m>": [...]}


def get(uid, r):
    return feats.setdefault((uid, r), {})


for m, repo, prefix, trust in MODELS:
    try:
        st = load(repo, trust)
        emb = enc(st, [u[4] for u in units], prefix)
        se = enc(st, sent_texts, prefix)
    except Exception as exc:
        print(f"[{m}] LỖI {type(exc).__name__}: {str(exc)[:300]}", flush=True)
        continue
    ref = emb[:H]
    sim = emb[H:] @ ref.T                                   # truy vấn AI x nguồn
    hh = ref @ ref.T
    # ứng viên cho mỗi truy vấn
    for qi in range(N):
        uid = units[qi][0]
        if qi >= H:
            row = sim[qi - H]
        else:
            row = hh[qi].copy()
            row[qi] = -1.0
        idxs = np.argsort(-row)[:5]
        if qi >= H:
            src = units[qi][3]
            order = np.argsort(-row)
            rank = int(np.where(order == src)[0][0]) + 1 if src < H else -1
            retr.setdefault(uid, {})[f"rank_{m}"] = rank
            retr[uid][f"top_{m}"] = [int(idx) for idx in idxs]
            cands = set(int(x) for x in idxs) | {src}
        else:
            cands = set(int(x) for x in idxs)
        qs = sent_idx[qi]
        for r in cands:
            f = get(uid, r)
            f[f"cos_{m}"] = round(float(row[r] if qi >= H else hh[qi, r]), 4)
            rs = sent_idx[r]
            best = (se[qs] @ se[rs].T).max(axis=1) if len(rs) and len(qs) else np.zeros(0)
            w = np.array([len(content_tokens(s)) for s in unit_sents[qi]], dtype=float) if len(qs) else np.zeros(0)
            for t in (70, 80, 90):
                f[f"{m}_cov{t}"] = round(float((best >= t / 100.0).mean()), 4) if len(best) else 0.0
            f[f"{m}_mean"] = round(float(best.mean()), 4) if len(best) else 0.0
            f[f"{m}_wcut80"] = round(float(w[best >= 0.80].sum() / w.sum()), 4) if len(best) and w.sum() else 0.0
            # cấp trang: đối chiếu câu truy vấn với cả trang chứa nguồn (trang của truy vấn người không chứa chính nó)
            if qi >= H:
                pg, ps = page_members[units[qi][3]], page_sents[units[qi][3]]
            else:
                pg, ps = page_members_h[qi], page_sents_h[qi]
            pb = (se[qs] @ se[ps].T).max(axis=1) if len(ps) and len(qs) else np.zeros(0)
            for t in (70, 80, 90):
                f[f"{m}_pgcov{t}"] = round(float((pb >= t / 100.0).mean()), 4) if len(pb) else 0.0
            f[f"{m}_pgmean"] = round(float(pb.mean()), 4) if len(pb) else 0.0
            f[f"{m}_pgwcut80"] = round(float(w[pb >= 0.80].sum() / w.sum()), 4) if len(pb) and w.sum() else 0.0
    del st, emb, se, sim, hh
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{m}] xong", flush=True)

# bằng chứng từ vựng
index_of = {u[0]: i for i, u in enumerate(units)}
n = 0
for (uid, r), f in feats.items():
    qi = index_of[uid]
    q_text, kind, g, src = units[qi][4], units[qi][1], units[qi][2], units[qi][3]
    r_text = human[r]["text"]
    ct_q, ct_r = set(content_tokens(q_text)), set(content_tokens(r_text))
    f["cw"] = round(100.0 * len(ct_q & ct_r) / max(1, len(ct_q)), 1)
    c4q, c4r = {t for t in ct_q if len(t) >= 4}, {t for t in ct_r if len(t) >= 4}
    f["cw4"] = round(100.0 * len(c4q & c4r) / max(1, len(c4q)), 1)
    f["bg"] = bigram_containment_pct(q_text, r_text)
    longest, matched, pct = common_run_stats(q_text, r_text, fold=True)
    f["longest"], f["matched"], f["pct"] = longest, matched, pct
    ptxt = page_text[src] if qi >= H else page_text_h[qi]
    f["pg_bg"] = bigram_containment_pct(q_text, ptxt)
    pl, pm, pp = common_run_stats(q_text, ptxt, fold=True)
    f["pg_longest"], f["pg_matched"], f["pg_pct"] = pl, pm, pp
    f.update(lvl="pair", q=uid, kind=kind, gen=g, src=src, r=r, same=bool(qi >= H and r == src),
             forced=bool(qi >= H and r == src and r not in retr.get(uid, {}).get(f"top_{MODELS[0][0]}", [])),
             wq=len(q_text.split()), wr=len(r_text.split()))
    f.update(retr.get(uid, {}))
    n += 1
with open(OUT, "w", encoding="utf-8") as fh:
    for f in feats.values():
        fh.write(json.dumps(f, ensure_ascii=False) + "\n")
print(f"PLAG_ACAD_DONE cặp={n}", flush=True)
