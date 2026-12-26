"""Tầng 4C: Quét đạo văn nguồn Internet (DuckDuckGo `ddgs` / Serper / Brave + Wikipedia VN).

Sau khi tìm kiếm, tool tải nội dung đầy đủ của các trang đứng đầu và đối chiếu chuỗi từ
liên tiếp giữa đoạn văn của tài liệu và trang nguồn. Đoạn snippet của máy tìm kiếm chỉ dài
1–2 câu nên hiếm khi khớp đủ; so với trang đầy đủ thì bắt được cả trường hợp copy rải rác
nhiều câu. So khớp bỏ dấu tiếng Việt để văn bản có dấu vẫn khớp trang không dấu (và ngược lại).

Máy tìm kiếm (theo thứ tự ưu tiên, tuỳ cấu hình):
  - Serper (kết quả Google) khi có `PDF_AUDITOR_SERPER_API_KEY` / `SERPER_API_KEY`
  - Brave Search API khi có `PDF_AUDITOR_BRAVE_API_KEY` / `BRAVE_SEARCH_API_KEY`
  - DuckDuckGo qua `ddgs` (miễn phí, hay bị chặn ở IP datacenter như Colab)
  - Wikipedia tiếng Việt (API công khai, luôn dùng được) khi các nguồn trên không có kết quả
"""

from __future__ import annotations

import difflib
import html as html_lib
import json
import os
import random
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tqdm import tqdm

from .._version import __version__
from ..constants import SENTENCE_SPLIT_RE
from ..models import AuditConfig, PageResult, ParagraphResult, WebPlagiarismMatch
from ..text_utils import alpha_ratio, analysis_text, count_words, mask_quoted_segments_same_len, normalize_whitespace
from .evidence import strip_diacritics, tokens

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    f"Chrome/126.0 Safari/537.36 PDF-Audit-Tool/{__version__}"
)
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_MIN_MATCH_BLOCK = 4  # khối trùng dưới 4 từ là trùng ngẫu nhiên (cụm phổ thông)


def compute_sentence_snippet_similarity(sentence: str, snippet: str) -> Tuple[float, int]:
    """Đánh giá mức độ khớp giữa câu gốc và đoạn trích Internet (chống khớp giả)."""
    s_norm = re.sub(r"[^\w\sà-ỹ]", " ", sentence.lower())
    n_norm = re.sub(r"[^\w\sà-ỹ]", " ", snippet.lower())
    s_norm = re.sub(r"\s+", " ", s_norm).strip()
    n_norm = re.sub(r"\s+", " ", n_norm).strip()
    if not s_norm or not n_norm:
        return 0.0, 0

    s_toks = [w for w in s_norm.split() if len(w) >= 2]
    n_toks = set(w for w in n_norm.split() if len(w) >= 2)
    if not s_toks:
        return 0.0, 0

    token_cov = sum(1 for w in s_toks if w in n_toks) / len(s_toks) * 100.0
    matcher = difflib.SequenceMatcher(None, s_norm, n_norm)
    longest_chars = matcher.find_longest_match(0, len(s_norm), 0, len(n_norm)).size
    char_cov = (longest_chars / max(1, len(s_norm))) * 100.0
    # Khớp chuỗi từ liên tiếp quan trọng hơn trùng túi từ (cùng chủ đề).
    n_tok_list = [w for w in n_norm.split() if len(w) >= 2]
    tok_matcher = difflib.SequenceMatcher(None, s_toks, n_tok_list)
    longest_toks = tok_matcher.find_longest_match(0, len(s_toks), 0, len(n_tok_list)).size
    seq_cov = longest_toks / max(1, len(s_toks)) * 100.0
    sim = round(0.5 * seq_cov + 0.3 * char_cov + 0.2 * token_cov, 1)
    return min(100.0, sim), longest_chars


def tokens_with_spans(text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
    """Tách token (chữ thường, BỎ DẤU tiếng Việt) kèm vị trí ký tự gốc `(bắt đầu, kết thúc)`.

    Gập dấu giữ nguyên độ dài chuỗi với văn bản Unicode NFC thông thường, nên offset 1:1.
    Với văn bản NFD/ký tự tổ hợp (hiếm) độ dài đổi, khi đó mỗi ký tự gập được ghi lại vị trí gốc.
    """
    folded = strip_diacritics(text)
    if len(folded) == len(text):
        origin: Sequence[int] = range(len(text))
    else:
        origin_chars: List[int] = []
        for i, ch in enumerate(text):
            if ch in "đĐ":
                ch2 = "d"
            else:
                ch2 = "".join(c for c in unicodedata.normalize("NFD", ch) if not unicodedata.combining(c))
            origin_chars.extend([i] * len(ch2))
        if len(origin_chars) != len(folded):
            # Ký tự hiếm tách thành 2 ký tự gốc (vd ligature): đánh offset theo nhịp gần đúng.
            origin_chars = list(range(len(folded)))
        origin = origin_chars
    toks: List[str] = []
    spans: List[Tuple[int, int]] = []
    for m in _TOKEN_RE.finditer(folded):
        if not m.group(0):
            continue
        toks.append(m.group(0).lower())
        spans.append((origin[m.start()], origin[m.end() - 1] + 1))
    return toks, spans


class _HTMLTextExtractor(HTMLParser):
    """Trích văn bản thuần từ HTML, bỏ script/style/head, chèn xuống dòng ở thẻ khối."""

    _SKIP = {"script", "style", "noscript", "svg", "template", "head"}
    _BLOCK = {
        "p", "div", "br", "li", "tr", "td", "th", "ul", "ol", "table", "section", "article",
        "blockquote", "pre", "header", "footer", "main", "aside", "h1", "h2", "h3", "h4", "h5", "h6",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._out: List[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BLOCK:
            self._out.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self._BLOCK:
            self._out.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._out.append(data)

    def text(self) -> str:
        raw = "".join(self._out)
        raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
        return re.sub(r"\n\s*\n+", "\n", raw).strip()


def html_to_text(html: str) -> str:
    """Chuyển HTML trang web thành văn bản thuần (không phụ thuộc thư viện ngoài)."""
    extractor = _HTMLTextExtractor()
    extractor.feed(html)
    extractor.close()
    return extractor.text()


def pdf_bytes_to_text(data: bytes, max_pages: int = 40) -> str:
    """Trích văn bản từ PDF tải về (luận văn/bài báo thường là PDF) bằng PyMuPDF."""
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24
    except ImportError:
        try:
            import fitz  # type: ignore
        except ImportError:
            return ""
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            return "\n".join((doc[i].get_text("text") or "") for i in range(min(len(doc), max_pages)))
    except Exception:
        return ""


def fetch_page_text(url: str, timeout: float = 12.0, max_bytes: int = 3_000_000) -> str:
    """Tải và trích văn bản của một trang công khai (HTML hoặc PDF). Ném exception nếu lỗi."""
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept-Language": "vi,en;q=0.8"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = str(resp.headers.get("Content-Type") or "")
        data = resp.read(max_bytes)
    if "pdf" in ctype.lower() or data[:5] == b"%PDF-":
        return pdf_bytes_to_text(data)
    charset = resp.headers.get_content_charset() or "utf-8"
    return html_to_text(data.decode(charset, errors="ignore"))


def page_match_stats(
    probe: List[str], page: List[str], min_block: int = _MIN_MATCH_BLOCK
) -> Tuple[int, int, List[Tuple[int, int, int]]]:
    """Đối chiếu chuỗi token `probe` (câu/đoạn cần kiểm tra) với trang nguồn.

    Trả `(chuỗi trùng liên tiếp dài nhất, số từ probe nằm trong khối trùng >= min_block, các khối trùng)`.
    """
    if not probe or not page:
        return 0, 0, []
    blocks = difflib.SequenceMatcher(None, probe, page, autojunk=False).get_matching_blocks()
    longest = max((b.size for b in blocks), default=0)
    matched = sum(b.size for b in blocks if b.size >= min_block)
    return longest, matched, [(b.a, b.b, b.size) for b in blocks if b.size >= min_block]


def accept_page_match(
    sentence_coverage_pct: float,
    paragraph_coverage_pct: float,
    paragraph_matched_tokens: int,
    config: AuditConfig,
) -> Tuple[bool, str]:
    """Quyết định ghi nhận đạo văn từ trang nguồn: câu khớp đủ lớn, hoặc đoạn bị copy rải rác."""
    if sentence_coverage_pct >= config.web_min_similarity:
        return True, f"khớp {sentence_coverage_pct:.0f}% câu truy vấn (chuỗi liên tiếp)"
    if paragraph_coverage_pct >= config.web_paragraph_min_coverage and paragraph_matched_tokens >= 12:
        return True, f"trùng {paragraph_matched_tokens} từ (~{paragraph_coverage_pct:.0f}% đoạn văn) trên trang nguồn"
    return False, ""


def _snippet_is_plausible(sentence: str, snippet: str) -> bool:
    """Lọc nhanh kết quả tìm kiếm rõ ràng lạc đề trước khi tốn thời gian tải trang."""
    if not snippet:
        return True
    s_toks = {t for t in tokens(sentence, fold=True) if len(t) > 2}
    if not s_toks:
        return True
    n_toks = set(tokens(snippet, fold=True))
    return len(s_toks & n_toks) / len(s_toks) >= 0.30


def query_wikipedia_vn(query_text: str) -> List[Dict[str, str]]:
    """Tra cứu dự phòng từ API Wikipedia tiếng Việt chính thức (miễn phí, ổn định)."""
    try:
        q = urllib.parse.quote(query_text[:140])
        url = f"https://vi.wikipedia.org/w/api.php?action=query&list=search&srsearch={q}&srlimit=3&format=json&utf8=1"
        req = urllib.request.Request(url, headers={"User-Agent": f"PDF-Audit-Tool/{__version__}"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        out = []
        for item in data.get("query", {}).get("search", []):
            title = item.get("title", "")
            raw_snip = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
            raw_snip = html_lib.unescape(raw_snip)
            page_url = f"https://vi.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
            out.append({"title": f"Wikipedia: {title}", "href": page_url, "body": raw_snip})
        return out
    except Exception:
        return []


def search_serper(query: str, api_key: str, timeout: float = 15.0) -> List[Dict[str, str]]:
    """Kết quả Google qua Serper.dev (cần API key)."""
    body = json.dumps({"q": query, "num": 5, "hl": "vi", "gl": "vn"}).encode("utf-8")
    req = urllib.request.Request(
        "https://google.serper.dev/search",
        data=body,
        method="POST",
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    out = []
    for item in data.get("organic", []) or []:
        link = str(item.get("link") or "")
        if link:
            out.append(
                {"title": str(item.get("title") or link), "href": link, "body": str(item.get("snippet") or "")}
            )
    return out


def search_brave(query: str, api_key: str, timeout: float = 15.0) -> List[Dict[str, str]]:
    """Brave Search API (cần API key; gói free ~1.000 truy vấn/tháng)."""
    url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode(
        {"q": query, "count": 5, "country": "vn", "search_lang": "vi"}
    )
    req = urllib.request.Request(url, headers={"Accept": "application/json", "X-Subscription-Token": api_key})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    out = []
    for item in (data.get("web") or {}).get("results", []) or []:
        link = str(item.get("url") or "")
        if link:
            out.append(
                {
                    "title": str(item.get("title") or link),
                    "href": link,
                    "body": str(item.get("description") or ""),
                }
            )
    return out


def _env_key(*names: str) -> str:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def _sentence_query_score(sentence: str) -> float:
    """Ưu tiên câu đặc trưng (từ dài, số liệu, danh từ riêng) để ít trùng ngẫu nhiên."""
    words = sentence.split()
    wc = len(words)
    avg_len = sum(len(w) for w in words) / max(1, wc)
    specifics = sum(1 for w in words if any(c.isdigit() for c in w))
    proper = sum(1 for w in words[1:] if w[:1].isupper())
    return 100 - abs(wc - 20) + avg_len * 4 + specifics * 6 + proper * 4


def select_web_query_candidates(
    valid_pages: List[PageResult],
    max_queries: int,
    exclude_quotes: bool = True,
    per_page: int = 3,
) -> List[Tuple[ParagraphResult, str]]:
    """Chọn tối đa `max_queries` câu đặc trưng, trải đều theo trang (tối đa `per_page` câu/trang).

    Trước đây mỗi trang chỉ lấy 1 câu tốt nhất nên đoạn sao chép nhiều câu rất dễ lọt
    nếu câu được chọn không có trên chỉ mục tìm kiếm. Lấy nhiều câu/trang rồi xoay vòng
    giữa các trang giúp tăng recall mà không vượt quá số truy vấn tối đa.
    """
    per_page_lists: List[List[Tuple[ParagraphResult, str]]] = []
    for p in valid_pages:
        scored: List[Tuple[float, ParagraphResult, str]] = []
        seen_page = set()
        for para in p.paragraphs:
            if para.is_plagiarized:
                continue
            scan_txt = mask_quoted_segments_same_len(para.text)[0] if exclude_quotes else para.text
            for s in SENTENCE_SPLIT_RE.split(scan_txt):
                s_clean = normalize_whitespace(s)
                wc = count_words(s_clean)
                if not (13 <= wc <= 34 and alpha_ratio(s_clean) >= 0.65):
                    continue
                key = s_clean.lower()
                if key in seen_page:
                    continue
                seen_page.add(key)
                scored.append((_sentence_query_score(s_clean), para, s_clean))
        scored.sort(key=lambda x: x[0], reverse=True)
        page_sel = [(para, s_clean) for _, para, s_clean in scored[: max(1, per_page)]]
        if page_sel:
            per_page_lists.append(page_sel)

    max_q = max(1, int(max_queries))
    candidates: List[Tuple[ParagraphResult, str]] = []
    depth = 0
    while len(candidates) < max_q and any(depth < len(lst) for lst in per_page_lists):
        for lst in per_page_lists:
            if depth < len(lst) and len(candidates) < max_q:
                candidates.append(lst[depth])
        depth += 1
    return candidates


def _excerpt(page_text: str, page_spans: List[Tuple[int, int]], blocks: List[Tuple[int, int, int]]) -> str:
    """Đoạn trích trên trang nguồn bao vùng khớp đầu đến vùng khớp cuối (tối đa ~400 ký tự).

    `blocks` là các khối trùng do `page_match_stats` trả về, dạng `(a, b, size)` với `b` là vị trí
    token đầu của khối trên trang nguồn.
    """
    if not blocks or not page_spans:
        return ""
    valid = [(b, size) for _a, b, size in blocks if b < len(page_spans)]
    if not valid:
        return ""
    starts = [page_spans[b][0] for b, _size in valid]
    ends = [page_spans[min(len(page_spans) - 1, b + size - 1)][1] for b, size in valid]
    start, end = min(starts), max(ends)
    return normalize_whitespace(page_text[start:end])[:400]


def _semantic_page_match(
    query_text: str, page_text: str, config: AuditConfig, embedder: Any
) -> Any:
    """Đối chiếu NGỮ NGHĨA một đoạn với trang nguồn: bắt bản viết lại/dịch lại từ web.

    Trả `PairEvidence` nếu có bằng chứng sao chép hay viết lại (xác minh cấp câu + cụm từ như
    Tầng 4B), `None` nếu không. Quy tắc như Tầng 4B nhưng chặt hơn một chút ở bằng chứng khớp câu
    (`classify(..., page=True)`): trang dài có nhiều câu dễ khớp ngẫu nhiên.
    """
    import numpy as np

    from .verification import build_evidence, classify, sliding_windows

    windows = sliding_windows(page_text)
    if not windows or not query_text.strip():
        return None
    query = embedder.encode_cached([query_text[:2500]])[0]
    cosine = float((embedder.encode_cached(windows) @ query).max())
    if cosine < config.semantic_candidate_threshold:
        return None
    evidence = build_evidence(query_text, page_text[:30000], cosine, config, embedder)
    kind, _label = classify(evidence, config, config.semantic_threshold, page=True)
    return evidence if kind else None


def run_web_plagiarism_layer(
    valid_pages: List[PageResult], config: AuditConfig, embedder: Any = None
) -> str:
    """
    Quét nguồn Internet cho các câu đại diện trải khắp tài liệu:
      - Tìm kiếm (Serper/Brave nếu có API key, DuckDuckGo, Wikipedia VN).
      - Tải nội dung đầy đủ trang đứng đầu rồi đối chiếu chuỗi từ liên tiếp với câu truy vấn
        và với cả đoạn văn chứa câu đó (bắt cả copy rải rác nhiều câu).
      - Nếu không trùng mặt chữ: đối chiếu ngữ nghĩa với cả trang (bắt bản viết lại nguồn web)
        khi có bộ nhúng và `config.web_semantic_verify`.
      - Gắn cờ khi câu khớp >= `config.web_min_similarity` (% từ liên tiếp) hoặc đoạn văn có
        >= `config.web_paragraph_min_coverage` (% từ) nằm trong các khối trùng >= 4 từ.
    """
    if not config.enable_web_check:
        return "disabled"
    if config.mock_ai:
        return "skipped (mock-mode)"

    api_providers: List[Tuple[str, Any, str]] = []
    serper_key = _env_key("PDF_AUDITOR_SERPER_API_KEY", "SERPER_API_KEY")
    brave_key = _env_key("PDF_AUDITOR_BRAVE_API_KEY", "BRAVE_SEARCH_API_KEY", "BRAVE_API_KEY")
    if serper_key:
        api_providers.append(("serper", search_serper, serper_key))
    if brave_key:
        api_providers.append(("brave", search_brave, brave_key))

    ddgs_cls = None
    try:
        from ddgs import DDGS  # type: ignore

        ddgs_cls = DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS  # type: ignore

            ddgs_cls = DDGS
        except ImportError:
            ddgs_cls = None

    candidates = select_web_query_candidates(
        valid_pages, config.web_max_queries, exclude_quotes=config.exclude_quotes
    )
    if not candidates:
        return "skipped"

    names = [n for n, *_ in api_providers] + (["DuckDuckGo"] if ddgs_cls is not None else []) + ["Wikipedia VN"]
    print(f"\n🌐 Đang quét Tầng 4C [Nguồn Internet — {' + '.join(names)} + tải trang đầy đủ] trên {len(candidates)} câu đại diện...")
    stats = {"ddg_queries": 0, "ddg_blocked": False, "api_errors": {}, "fetched": 0, "fetch_failed": 0, "wiki": 0}
    page_cache: Dict[str, str] = {}
    t_start = time.time()

    for para, sent in tqdm(candidates, desc="Tầng 4C [Quét nguồn Internet]", unit="câu"):
        if time.time() - t_start > config.web_time_budget:
            print(f"\n⚠️  Dừng quét web sớm: vượt ngân sách {config.web_time_budget:.0f}s.")
            break
        query_phrase = " ".join(sent.split()[:14])
        hits: List[Dict[str, str]] = []
        for name, fn, key in api_providers:
            try:
                hits = fn(query_phrase, key)
                time.sleep(1.0)
                break
            except Exception as exc:
                stats["api_errors"][name] = type(exc).__name__

        if not hits and ddgs_cls is not None and not stats["ddg_blocked"]:
            try:
                with ddgs_cls() as ddgs:
                    res = list(ddgs.text(f'"{query_phrase}"', region="vn-vi", max_results=5))
                    if not res:
                        res = list(ddgs.text(query_phrase, region="vn-vi", max_results=5))
                hits = res
                stats["ddg_queries"] += 1
                time.sleep(random.uniform(0.55, 1.0))
            except Exception:
                stats["ddg_blocked"] = True

        if not hits:
            hits = query_wikipedia_vn(query_phrase)
            stats["wiki"] += 1
            time.sleep(0.2)

        hits = [h for h in hits if h.get("href") and _snippet_is_plausible(sent, str(h.get("body") or ""))]
        if not hits:
            continue

        sent_toks, _ = tokens_with_spans(sent)
        para_toks, _ = tokens_with_spans(analysis_text(para.text, config.exclude_quotes))

        best: Optional[WebPlagiarismMatch] = None
        for item in hits[: config.web_fetch_pages]:
            href = str(item.get("href") or "")
            title = str(item.get("title") or href)
            snippet = str(item.get("body") or item.get("snippet") or "")

            page_text = page_cache.get(href)
            if page_text is None:
                try:
                    page_text = fetch_page_text(href, timeout=config.web_fetch_timeout)
                    stats["fetched"] += 1
                except Exception:
                    page_text = ""
                    stats["fetch_failed"] += 1
                page_cache[href] = page_text

            if page_text:
                page_toks, page_spans = tokens_with_spans(page_text)
                longest_s, _, _ = page_match_stats(sent_toks, page_toks)
                longest_p, matched_p, blocks_p = page_match_stats(para_toks, page_toks)
                sent_cov = 100.0 * longest_s / max(1, len(sent_toks))
                para_cov = 100.0 * matched_p / max(1, len(para_toks))
                accepted, evidence = accept_page_match(sent_cov, para_cov, matched_p, config)
                run_tokens, coverage_pct = longest_p, round(para_cov, 1)
                match_snippet = _excerpt(page_text, page_spans, blocks_p)
                if not accepted and config.web_semantic_verify and getattr(embedder, "is_neural", False):
                    sem = _semantic_page_match(
                        analysis_text(para.text, config.exclude_quotes), page_text, config, embedder
                    )
                    if sem is not None:
                        accepted, evidence = True, "ngữ nghĩa: " + sem.label
                        sent_cov = max(sent_cov, sem.sentence_coverage)
                        run_tokens, coverage_pct = sem.longest_run, sem.sentence_coverage
                        match_snippet = sem.source_excerpt
                if accepted:
                    cand = WebPlagiarismMatch(
                        url=href,
                        title=title[:120],
                        matched_sentence=sent,
                        similarity_pct=round(max(sent_cov, para_cov), 1),
                        snippet=(match_snippet or snippet)[:400],
                        matched_run_tokens=run_tokens,
                        paragraph_coverage_pct=coverage_pct,
                        evidence=evidence,
                    )
                    if best is None or (cand.paragraph_coverage_pct, cand.matched_run_tokens) > (
                        best.paragraph_coverage_pct,
                        best.matched_run_tokens,
                    ):
                        best = cand
                # Trang đã được đối chiếu đầy đủ: không áp thêm quy tắc snippet yếu hơn.
                continue

            # Không tải được trang: dùng quy tắc cũ dựa trên snippet (chỉ bắt trùng gần nguyên văn câu).
            sim, longest_c = compute_sentence_snippet_similarity(sent, snippet)
            if sim >= config.web_min_similarity or (longest_c >= 60 and sim >= 45.0):
                cand = WebPlagiarismMatch(
                    url=href, title=title[:120], matched_sentence=sent, similarity_pct=sim, snippet=snippet[:200]
                )
                if best is None or cand.similarity_pct > best.similarity_pct:
                    best = cand

        if best is not None:
            para.web_matches.append(best)
            para.web_max_pct = max(para.web_max_pct, best.similarity_pct)
            para.is_web_plagiarized = True

    for p in valid_pages:
        p.web_max_pct = max((pa.web_max_pct for pa in p.paragraphs), default=0.0)
        p.web_match_count = sum(1 for pa in p.paragraphs if pa.is_web_plagiarized)
        urls: List[str] = []
        for pa in p.paragraphs:
            for wm in pa.web_matches:
                if wm.url not in urls:
                    urls.append(wm.url)
        p.web_sources = urls[:5]

    return web_engine_label(stats, [n for n, *_ in api_providers], ddgs_cls is not None)


def web_engine_label(stats: Dict[str, Any], api_names: List[str], has_ddgs: bool) -> str:
    """Nhãn máy tìm kiếm thực tế đã dùng kèm trạng thái (để báo cáo nói rõ vì sao có/không kết quả)."""
    parts: List[str] = []
    for name in api_names:
        err = stats.get("api_errors", {}).get(name)
        label = "Serper (Google)" if name == "serper" else "Brave Search"
        parts.append(f"{label}: lỗi {err}" if err else label)
    if has_ddgs:
        if stats.get("ddg_blocked"):
            parts.append(f"DuckDuckGo: bị chặn sau {stats.get('ddg_queries', 0)} truy vấn")
        elif stats.get("ddg_queries"):
            parts.append(f"DuckDuckGo ({stats['ddg_queries']} truy vấn)")
    if stats.get("wiki"):
        parts.append(f"Wikipedia VN ({stats['wiki']} truy vấn)")
    if not parts:
        parts.append("không có máy tìm kiếm khả dụng")
    fetched, failed = stats.get("fetched", 0), stats.get("fetch_failed", 0)
    parts.append(f"tải {fetched} trang nguồn" + (f", lỗi {failed}" if failed else ""))
    return " + ".join(parts)
