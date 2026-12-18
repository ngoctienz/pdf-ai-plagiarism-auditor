"""Tầng 4C: Quét đạo văn nguồn Internet miễn phí (DuckDuckGo `ddgs` + Wikipedia VN API)."""

from __future__ import annotations

import difflib
import html as html_lib
import json
import random
import re
import time
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from .._version import __version__
from ..constants import SENTENCE_SPLIT_RE
from ..models import AuditConfig, PageResult, ParagraphResult, WebPlagiarismMatch
from ..text_utils import alpha_ratio, count_words, mask_quoted_segments_same_len, normalize_whitespace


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


def run_web_plagiarism_layer(valid_pages: List[PageResult], config: AuditConfig) -> str:
    """
    Quét nguồn Internet miễn phí (DuckDuckGo `ddgs` + Wikipedia VN API):
      - Tự động lấy mẫu đều các câu đặc trưng trải khắp báo cáo (tối đa 3 câu/trang, bỏ qua trích dẫn ngoặc kép).
      - Chỉ gắn cờ khi độ khớp chuỗi >= `config.web_min_similarity`, hoặc trùng liên tiếp >= 60 ký tự kèm khớp >= 45%.
    """
    if not config.enable_web_check:
        return "disabled"
    if config.mock_ai:
        return "skipped (mock-mode)"

    ddgs_cls = None
    try:
        from ddgs import DDGS  # type: ignore

        ddgs_cls = DDGS
        engine_label = "DuckDuckGo (ddgs) + Wikipedia VN"
    except ImportError:
        try:
            from duckduckgo_search import DDGS  # type: ignore

            ddgs_cls = DDGS
            engine_label = "DuckDuckGo + Wikipedia VN"
        except ImportError:
            engine_label = "Wikipedia VN API (chưa cài ddgs)"

    candidates = select_web_query_candidates(
        valid_pages, config.web_max_queries, exclude_quotes=config.exclude_quotes
    )
    if not candidates:
        return "skipped"

    print(f"\n🌐 Đang quét Tầng 4C [Nguồn Internet — {engine_label}] trên {len(candidates)} câu đại diện...")
    ddg_blocked = False

    for para, sent in tqdm(candidates, desc="Tầng 4C [Quét nguồn Internet]", unit="câu"):
        words = sent.split()
        query_phrase = " ".join(words[:14])
        hits: List[Dict[str, str]] = []

        if ddgs_cls is not None and not ddg_blocked:
            try:
                with ddgs_cls() as ddgs:
                    res = list(ddgs.text(f'"{query_phrase}"', region="vn-vi", max_results=3))
                    if not res:
                        res = list(ddgs.text(query_phrase, region="vn-vi", max_results=3))
                    hits.extend(res)
                time.sleep(random.uniform(0.55, 1.0))
            except Exception:
                ddg_blocked = True

        if not hits:
            hits = query_wikipedia_vn(query_phrase)
            time.sleep(0.2)

        best_match: Optional[WebPlagiarismMatch] = None
        for item in hits:
            body = str(item.get("body") or item.get("snippet") or "")
            href = str(item.get("href") or item.get("url") or "")
            title = str(item.get("title") or href)
            if not body or not href:
                continue
            sim, longest_c = compute_sentence_snippet_similarity(sent, body)
            if sim >= config.web_min_similarity or (longest_c >= 60 and sim >= 45.0):
                if best_match is None or sim > best_match.similarity_pct:
                    best_match = WebPlagiarismMatch(
                        url=href,
                        title=title[:120],
                        matched_sentence=sent,
                        similarity_pct=sim,
                        snippet=body[:200],
                    )

        if best_match is not None:
            para.web_matches.append(best_match)
            para.web_max_pct = max(para.web_max_pct, best_match.similarity_pct)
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

    return engine_label
