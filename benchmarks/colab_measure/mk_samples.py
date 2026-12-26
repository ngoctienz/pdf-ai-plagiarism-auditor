# Chạy trên VM Colab (CPU): dựng PDF mẫu để kiểm chứng e2e với model thật.
# Mỗi PDF kèm nhãn kỳ vọng trong /content/e2e/manifest.json.
import json
import os
import urllib.parse
import urllib.request
from collections import defaultdict

import fitz

OUT = "/content/e2e"
os.makedirs(f"{OUT}/ref", exist_ok=True)
FONT = None
for cand in (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/local/lib/python3.11/dist-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf",
    "/usr/local/lib/python3.12/dist-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf",
):
    if os.path.exists(cand):
        FONT = cand
        break
if FONT is None:
    import matplotlib

    FONT = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")

human = json.load(open("/content/human_github.json", encoding="utf-8"))
gt = {
    (d["gen"], d["kind"], d["idx"]): d["text"]
    for d in map(json.loads, open("/content/gen_pairs.jsonl", encoding="utf-8"))
    if d.get("ok")
}
byfile = defaultdict(list)
for i, h in enumerate(human):
    byfile[h["repo"] + "|" + h["file"]].append(i)


def have(i):
    return all((g, k, i) in gt for g in ("q3b", "q15bi") for k in ("para", "new"))


best = None
for f, idxs in byfile.items():
    ok = sorted(i for i in idxs if have(i))
    if best is None or len(ok) > len(best[1]):
        best = (f, ok)
F1, S = best
assert len(S) >= 10, f"không tìm được file có >= 10 đoạn đủ 4 biến thể (lớn nhất {len(S)})"
F2 = next(f for f in sorted(byfile, key=lambda f: -len(byfile[f])) if f.split("|")[0] != F1.split("|")[0] and len(byfile[f]) >= 6)
T = sorted(byfile[F2])[:6]
print(f"F1 = {F1} ({len(S)} đoạn đủ biến thể) | F2 = {F2}")


def ascii_ratio(t):
    letters = [c for c in t if c.isalpha()]
    return sum(1 for c in letters if ord(c) < 128) / max(1, len(letters))


eng = [
    i
    for i in range(len(human))
    if ("q15bi", "para", i) in gt and ascii_ratio(gt[("q15bi", "para", i)]) > 0.97 and len(gt[("q15bi", "para", i)].split()) >= 40
][:5]
print("bản dịch tiếng Anh của Qwen-1.5B: nguồn", eng)

H = lambda i: human[i]["text"]  # noqa: E731
A = lambda g, k, i: gt[(g, k, i)]  # noqa: E731
font = fitz.Font(fontfile=FONT)


def wrap(text, size, maxw):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if font.text_length(t, size) <= maxw:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def make_pdf(path, paras, heading):
    doc = fitz.open()
    W, H, LM, RM, TM, BM = 595, 842, 72, 72, 72, 72
    tw = fitz.TextWriter(fitz.Rect(0, 0, W, H))
    y = TM
    tw.append((LM, y + 16), heading, font=font, fontsize=16)
    y += 36
    for p in paras:
        lines = wrap(p, 11, W - LM - RM)
        h = len(lines) * 16 + 14
        if y + h > H - BM:
            tw.write_text(doc.new_page(width=W, height=H))
            tw = fitz.TextWriter(fitz.Rect(0, 0, W, H))
            y = TM
        for ln in lines:
            y += 16
            tw.append((LM, y), ln, font=font, fontsize=11)
        y += 14
    tw.write_text(doc.new_page(width=W, height=H))
    doc.save(path)
    doc.close()


def wiki(title):
    url = (
        "https://vi.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&format=json&redirects=1&titles="
        + urllib.parse.quote(title)
    )
    req = urllib.request.Request(url, headers={"User-Agent": "pdf-auditor-e2e/1.0"})
    data = json.load(urllib.request.urlopen(req, timeout=30))
    return next(iter(data["query"]["pages"].values())).get("extract", "")


manifest = {}
samples = {
    "human": [(H(i), "người") for i in S[:12]],
    "ai_new": [(A("q3b", "new", i), "AI mới (Qwen-3B)") for i in S[:10]],
    "ai_para": [(A("q3b", "para", i), "AI viết lại nguồn (Qwen-3B)") for i in S[:10]],
    "ai_para_phi": [(A("phi", "para", i), "AI viết lại nguồn (Phi-4)") for i in S[:10] if ("phi", "para", i) in gt],
    "ai_mixed": [(H(i), "người") for i in S[:6]] + [(A("q15bi", "new", i), "AI mới (Qwen-1.5B)") for i in S[6:10]],
    "copy": [(H(i), "sao chép nguyên văn nguồn F1") for i in S[:6]] + [(H(i), "người (luận văn khác F2)") for i in T[:4]],
    "paraphrase": [(A("q15bi", "para", i), "AI viết lại nguồn F1 (Qwen-1.5B)") for i in S[:6]]
    + [(H(i), "người (luận văn khác F2)") for i in T[:4]],
    "translate": [(A("q15bi", "para", i), "bản dịch tiếng Anh nguồn F1") for i in eng]
    + [(H(i), "người (luận văn khác F2)") for i in T[:3]],
}
if len(samples["ai_para_phi"]) < 8:
    del samples["ai_para_phi"]
try:
    paras = [p.strip() for p in wiki("Trí tuệ nhân tạo").split("\n") if 60 <= len(p.split()) <= 170]
    picked = [paras[0], paras[len(paras) // 2], paras[-1]] if len(paras) >= 3 else paras
    samples["web"] = [(p, "nguồn Wikipedia VN") for p in picked] + [(H(i), "người (luận văn khác F2)") for i in T[:2]]
    print(f"Wikipedia: {len(paras)} đoạn hợp lệ, lấy {len(picked)}")
except Exception as exc:
    print("không lấy được Wikipedia:", exc)
for name, items in samples.items():
    make_pdf(f"{OUT}/{name}.pdf", [t for t, _ in items], name.replace("_", " ").upper())
    manifest[name] = [{"kind": k, "words": len(t.split()), "head": t[:60]} for t, k in items]
ref = sorted(set(S) | set(eng))
with open(f"{OUT}/ref/luan_van_F1.txt", "w", encoding="utf-8") as fh:
    fh.write("\n\n".join(H(i) for i in ref))
json.dump(manifest, open(f"{OUT}/manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("đã dựng:", ", ".join(f"{n} ({len(v)} đoạn)" for n, v in samples.items()), f"| nguồn đối chiếu F1: {len(ref)} đoạn")

# Soi nhanh việc trích xuất (CPU, mock) để chắc các đoạn được tách đúng.
import sys  # noqa: E402

sys.path.insert(0, "/content/pdf-ai-plagiarism-auditor/src")
from pdf_auditor.extractor import extract_pdf  # noqa: E402
from pdf_auditor.models import AuditConfig  # noqa: E402

for name in ("human", "ai_mixed", "copy"):
    pages = extract_pdf(f"{OUT}/{name}.pdf", AuditConfig(pdf_path=f"{OUT}/{name}.pdf", mock_ai=True))
    print(f"[{name}] trang hợp lệ {sum(p.is_valid for p in pages)}/{len(pages)} | bỏ qua: {[p.skip_reason for p in pages if not p.is_valid]}")
    for p in pages:
        if p.is_valid:
            for pa in p.paragraphs:
                print(f"    tr{p.page_num} đoạn {pa.para_index}: {pa.word_count} từ | {pa.text[:50]!r}")
