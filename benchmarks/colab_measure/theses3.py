# Chạy trên VM Colab: lấy văn NGƯỜI viết miền học thuật tiếng Việt từ repo luận văn/đồ án/báo cáo trên
# GitHub được tạo trước 2023-01-01 (trước ChatGPT). Đọc .tex/.md/.txt/.docx/.pdf công khai, chỉ giữ văn xuôi.
import io
import json
import re
import time
import urllib.parse
import urllib.request
import zipfile

import fitz

OUT = "/content/human_github.json"
UA = {"User-Agent": "pdf-auditor-research", "Accept": "application/vnd.github+json"}
MAX_ZIP = 90 * 1024 * 1024
ENV_SKIP = ("table", "tabular", "tabularx", "longtable", "figure", "lstlisting", "verbatim", "algorithm",
            "algorithmic", "equation", "align", "alignat", "eqnarray", "gather", "displaymath", "thebibliography",
            "minted", "tikzpicture", "center", "abstract", "titlepage", "frontmatter", "resume", "cv", "slide")
QUERIES = [
    "luận văn created:<2023-01-01",
    '"khóa luận" created:<2023-01-01',
    "luanvan in:name created:<2023-01-01",
    "khoaluan in:name created:<2023-01-01",
    "doan in:name thesis created:<2023-01-01",
    "luận văn tốt nghiệp created:<2023-01-01",
    "đồ án tốt nghiệp created:<2023-01-01",
    "báo cáo thực tập created:<2023-01-01",
    "thesis vietnamese created:<2023-01-01",
    "vietnamese thesis latex created:<2023-01-01",
    "graduation thesis vietnamese created:<2023-01-01",
    '"báo cáo" đồ án created:<2022-06-01',
    "thực tập report created:<2023-01-01",
    "luan van created:<2022-06-01",
]


def get(url, timeout=40, as_json=False, max_bytes=None):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read(max_bytes) if max_bytes else r.read()
    return json.loads(data.decode("utf-8", "ignore")) if as_json else data


def tex_to_paragraphs(src):
    src = re.sub(r"(?m)(?<!\\)%.*$", "", src)
    for env in ENV_SKIP:
        src = re.sub(r"\\begin\{%s\*?\}.*?\\end\{%s\*?\}" % (re.escape(env), re.escape(env)), " ", src, flags=re.S)
    src = re.sub(r"\\\[.*?\\\]", " ", src, flags=re.S)
    src = re.sub(r"\$\$.*?\$\$", " ", src, flags=re.S)
    src = re.sub(r"\$[^$]*\$", " ", src)
    src = re.sub(r"\\(cite|citep|citet|ref|eqref|label|includegraphics|input|include|usepackage|documentclass|setlength|vspace|hspace|bibliography|bibliographystyle|url|href|lstinputlisting)(\[[^\]]*\])?(\[[^\]]*\])?", " ", src)
    src = re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?", " ", src)
    src = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", src)
    src = src.replace("~", " ")
    for a, b in (("\\%", "%"), ("\\&", "&"), ("\\_", "_"), ("\\$", "$"), ("\\#", "#"), ("--", "–")):
        src = src.replace(a, b)
    src = re.sub(r"[{}]", "", src)
    return [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n|\\par\b", src)]


def md_to_paragraphs(src):
    src = re.sub(r"```.*?```", " ", src, flags=re.S)
    src = re.sub(r"`[^`]*`", " ", src)
    src = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", src)
    src = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", src)
    return [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", src) if p.strip()]


def docx_to_paragraphs(data):
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = [n for n in zf.namelist() if n.startswith("word/document") and n.endswith(".xml")]
            xml = "".join(zf.read(n).decode("utf-8", "ignore") for n in names[:1])
    except Exception:
        return []
    xml = re.sub(r"<w:del\b.*?</w:del>", " ", xml, flags=re.S)
    xml = re.sub(r"<w:tab/>|<w:br/>|<w:cr/>", " ", xml)
    out = []
    for p in re.split(r"</w:p>", xml):
        txt = "".join(re.findall(r"<w:t(?:\s[^>]*)?>([^<]*)</w:t>", p))
        txt = (txt.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
                  .replace("&quot;", '"').replace("&apos;", "'"))
        txt = re.sub(r"\s+", " ", txt).strip()
        if txt:
            out.append(txt)
    return out


def pdf_to_paragraphs(data):
    out = []
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            if len(doc) > 120:
                return []
            for page in doc:
                for b in page.get_text("blocks"):
                    if b[6] == 0:
                        out.append(re.sub(r"\s+", " ", b[4]).strip())
    except Exception:
        pass
    return out


def is_prose(p):
    w = p.split()
    if not (60 <= len(w) <= 280):
        return False
    if sum(c.isalpha() for c in p) / len(p) < 0.72:
        return False
    letters = re.findall(r"[A-Za-zÀ-ỹà-ỹ]", p)
    if len(re.findall(r"[À-ỹà-ỹ]", p)) / max(1, len(letters)) < 0.30:
        return False
    if re.match(r"^(hình|bảng|sơ đồ|biểu đồ|định lý|bài toán|mệnh đề|chương|phụ lục|lời cảm ơn|lời cam đoan|mục lục|tài liệu tham khảo|danh mục)", p.lower()):
        return False
    if sum(bool(re.search(r"\d", x)) for x in w) / len(w) > 0.30:
        return False
    if p.count("|") >= 2 or p.count(";") > 8 or p.count("\t") >= 2:
        return False
    return True


repos = {}
for q in QUERIES:
    for sort in ("stars", ""):
        try:
            params = {"q": q, "per_page": 30}
            if sort:
                params.update({"sort": sort, "order": "desc"})
            d = get("https://api.github.com/search/repositories?" + urllib.parse.urlencode(params), as_json=True)
            for it in d.get("items", []):
                year = it.get("created_at", "")[:4]
                if year.isdigit() and int(year) < 2023 and it.get("size", 10**9) < 400_000:
                    repos[it["full_name"]] = (it["default_branch"], it["created_at"][:10], it["stargazers_count"], it.get("language"))
            print(f"q={q!r} sort={sort or 'match'}: {len(d.get('items', []))} kết quả | ứng viên: {len(repos)}", flush=True)
        except Exception as exc:
            print(f"q={q!r}: fail {type(exc).__name__} {str(exc)[:80]}", flush=True)
        time.sleep(6.5)

paras, seen, per_repo = [], set(), {}
order = sorted(repos.items(), key=lambda kv: -kv[1][2])
for full, (branch, created, stars, lang) in order:
    if len(paras) >= 600 or len(per_repo) >= 70:
        break
    try:
        data = get(f"https://codeload.github.com/{full}/zip/refs/heads/{branch}", timeout=90, max_bytes=MAX_ZIP)
    except Exception:
        continue
    got = 0
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except Exception:
        continue
    for info in zf.infolist():
        if got >= 15 or info.file_size > 15 * 1024 * 1024:
            continue
        name = info.filename
        low = name.lower()
        if any(k in low for k in ("readme", "license", "changelog", "contribut", "node_modules", "/venv/", "site-packages", "test")):
            continue
        kind = None
        if low.endswith(".tex"):
            kind = "tex"
        elif low.endswith(".md") or low.endswith(".txt"):
            kind = "md"
        elif low.endswith(".docx"):
            kind = "docx"
        elif low.endswith(".pdf"):
            kind = "pdf"
        if not kind:
            continue
        try:
            raw = zf.read(info)
            if kind == "pdf":
                cand = pdf_to_paragraphs(raw)
            elif kind == "docx":
                cand = docx_to_paragraphs(raw)
            else:
                src = raw.decode("utf-8", "ignore")
                cand = tex_to_paragraphs(src) if kind == "tex" else md_to_paragraphs(src)
        except Exception:
            continue
        for p in cand:
            key = re.sub(r"\W+", "", p.lower())[:90]
            if is_prose(p) and key not in seen:
                seen.add(key)
                paras.append({"text": p, "repo": full, "created": created, "file": name.rsplit("/", 1)[-1], "kind": kind})
                got += 1
                if got >= 15:
                    break
    if got:
        per_repo[full] = got
        print(f"  {full} ({created}, {stars}★, {lang}): {got} đoạn", flush=True)

json.dump(paras, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
kinds = {}
for p in paras:
    kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
print(f"HUMAN_GITHUB_DONE: {len(paras)} đoạn từ {len(per_repo)} repo | theo loại: {kinds}")
