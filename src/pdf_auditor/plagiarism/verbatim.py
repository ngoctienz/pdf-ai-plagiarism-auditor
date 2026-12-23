"""Tầng 4A: Kiểm tra đạo văn nguyên văn (CopyDetect filter=False + Winnowing dự phòng)."""

from __future__ import annotations

import bisect
import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:
    import fitz  # type: ignore

from ..models import AuditConfig, PageResult, ParagraphResult, PlagiarismMatch
from ..text_utils import count_words, is_boilerplate_or_structural, normalize_whitespace


def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Hợp nhất danh sách các khoảng ký tự chồng lấp hoặc kề nhau."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))
    merged: List[Tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def extract_spans_from_marked_text(marked_text: str, start_marker: str, end_marker: str) -> List[Tuple[int, int]]:
    """Chuyển đổi chuỗi văn bản được chèn thẻ đánh dấu thành danh sách khoảng (start, end) trên văn bản gốc."""
    spans: List[Tuple[int, int]] = []
    pos, clean_len, n = 0, 0, len(marked_text)
    s_len, e_len = len(start_marker), len(end_marker)
    while pos < n:
        idx_s = marked_text.find(start_marker, pos)
        if idx_s == -1:
            break
        clean_len += idx_s - pos
        span_start = clean_len
        pos = idx_s + s_len
        idx_e = marked_text.find(end_marker, pos)
        if idx_e == -1:
            if clean_len + (n - pos) > span_start:
                spans.append((span_start, clean_len + (n - pos)))
            break
        clean_len += idx_e - pos
        if clean_len > span_start:
            spans.append((span_start, clean_len))
        pos = idx_e + e_len
    return merge_intervals(spans)


_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"


def _extract_docx_xml_paragraphs(xml_bytes: bytes) -> List[str]:
    """
    Trích xuất toàn bộ đoạn văn từ một file XML trong gói .docx:
      - Xử lý đúng `<w:tab/>`, `<w:br/>`, `<w:cr/>` thành khoảng trắng (không dính chữ).
      - Bỏ qua nhánh `<mc:Fallback>` (tránh lặp 2 lần nội dung textbox) và `<w:del>` (văn bản đã xóa).
      - Tách riêng các đoạn nằm trong textbox (`<w:txbxContent>`) và các ô bảng (`<w:tc>`).
    """
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []

    paragraphs: List[str] = []

    def _collect_para_text(p_el: ET.Element, nested_boxes: List[ET.Element]) -> str:
        parts: List[str] = []

        def _walk_inline(node: ET.Element) -> None:
            tag = node.tag
            if tag == _MC_FALLBACK or tag == f"{_W_NS}del":
                return
            if tag == f"{_W_NS}txbxContent":
                nested_boxes.append(node)
                return
            if tag == f"{_W_NS}t" and node.text:
                parts.append(node.text)
                return
            if tag in (f"{_W_NS}tab", f"{_W_NS}br", f"{_W_NS}cr"):
                parts.append(" ")
                return
            for child in node:
                _walk_inline(child)

        for child in p_el:
            _walk_inline(child)
        return normalize_whitespace("".join(parts))

    def _walk_container(container: ET.Element) -> None:
        for child in container:
            tag = child.tag
            if tag == _MC_FALLBACK or tag == f"{_W_NS}del":
                continue
            # Bỏ qua footnote/endnote separator hệ thống của Word
            if tag in (f"{_W_NS}footnote", f"{_W_NS}endnote"):
                note_type = child.attrib.get(f"{_W_NS}type", "")
                if note_type in ("separator", "continuationSeparator", "continuationNotice"):
                    continue
                _walk_container(child)
                continue
            if tag == f"{_W_NS}p":
                nested_boxes: List[ET.Element] = []
                line = _collect_para_text(child, nested_boxes)
                if line:
                    paragraphs.append(line)
                for box in nested_boxes:
                    _walk_container(box)
                continue
            if tag == f"{_W_NS}tbl":
                # Mỗi hàng bảng nối các ô bằng khoảng trắng/dấu ngăn để không dính chữ giữa các ô
                for tr in child.findall(f"./{_W_NS}tr"):
                    row_cells: List[str] = []
                    for tc in tr.findall(f"./{_W_NS}tc"):
                        cell_paras: List[str] = []
                        cell_boxes: List[ET.Element] = []
                        for cp in tc.findall(f"./{_W_NS}p"):
                            txt = _collect_para_text(cp, cell_boxes)
                            if txt:
                                cell_paras.append(txt)
                        if cell_paras:
                            row_cells.append(" ".join(cell_paras))
                        for box in cell_boxes:
                            _walk_container(box)
                    if row_cells:
                        paragraphs.append(" | ".join(row_cells))
                continue
            _walk_container(child)

    _walk_container(root)
    return paragraphs


def _read_docx_text(docx_path: Path) -> str:
    """
    Đọc đầy đủ nội dung văn bản từ Microsoft Word (.docx) chỉ dùng thư viện chuẩn:
      - Thân tài liệu (`word/document.xml`, gồm bảng & textbox)
      - Chú thích cuối trang & cuối bài (`word/footnotes.xml`, `word/endnotes.xml`)
      - Tiêu đề đầu trang (`word/header*.xml`, loại bỏ dòng quá ngắn/chỉ số trang)
    """
    try:
        with zipfile.ZipFile(str(docx_path), "r") as zf:
            names = set(zf.namelist())
            parts: List[str] = []

            # 1. Header (chỉ giữ đoạn mang nội dung thực, tránh số trang/tiêu đề lặp ngắn)
            header_files = sorted(n for n in names if re.match(r"^word/header\d*\.xml$", n))
            seen_headers = set()
            for hf in header_files:
                for hp in _extract_docx_xml_paragraphs(zf.read(hf)):
                    if count_words(hp) >= 5 and hp not in seen_headers:
                        seen_headers.add(hp)
                        parts.append(hp)

            # 2. Thân bài chính (đoạn văn, bảng, textbox)
            if "word/document.xml" in names:
                parts.extend(_extract_docx_xml_paragraphs(zf.read("word/document.xml")))

            # 3. Footnotes & Endnotes
            for extra in ("word/footnotes.xml", "word/endnotes.xml"):
                if extra in names:
                    parts.extend(_extract_docx_xml_paragraphs(zf.read(extra)))

            return "\n\n".join(parts)
    except Exception:
        return ""


def read_reference_file(ref_path: Path, min_words: int = 30) -> Tuple[str, List[Tuple[int, int]], List[Dict[str, Any]]]:
    """Đọc file tài liệu tham khảo (.pdf, .docx hoặc .txt) cho cả Tầng 4A và 4B."""
    ext = ref_path.suffix.lower()
    ref_chunks: List[Dict[str, Any]] = []

    def _split_chunks(raw_txt: str, label: str) -> None:
        # Cửa sổ ~100 từ chồng lấp 35 từ: khớp kích thước đoạn đích, tránh
        # pha loãng cosine khi đoạn tham chiếu quá dài.
        buf, buf_w = [], 0

        def _emit(text: str) -> None:
            words = text.split()
            if len(words) <= 140:
                ref_chunks.append({"label": label, "text": text[:1800]})
                return
            for start in range(0, len(words), 65):
                window = " ".join(words[start : start + 100])
                if count_words(window) >= 30:
                    ref_chunks.append({"label": label, "text": window})
                if start + 100 >= len(words):
                    break

        for rp in [p.strip() for p in re.split(r"\n\s*\n", raw_txt) if p.strip()]:
            norm = normalize_whitespace(rp)
            w = count_words(norm)
            if w == 0:
                continue
            if w >= min_words and not buf:
                _emit(norm)
            else:
                buf.append(norm)
                buf_w += w
                if buf_w >= min_words:
                    _emit(" ".join(buf))
                    buf, buf_w = [], 0
        if buf and buf_w >= max(15, min_words // 2):
            _emit(" ".join(buf))

    if ext == ".txt":
        raw = ref_path.read_text(encoding="utf-8", errors="ignore")
        _split_chunks(raw, ref_path.name)
        return normalize_whitespace(raw), [], ref_chunks

    if ext == ".docx":
        raw = _read_docx_text(ref_path)
        if not raw:
            return "", [], []
        _split_chunks(raw, ref_path.name)
        return normalize_whitespace(raw), [], ref_chunks

    if ext == ".pdf":
        doc = fitz.open(str(ref_path))
        parts, offsets, cursor = [], [], 0
        try:
            for idx, page in enumerate(doc):
                raw_p = page.get_text("text") or ""
                norm_p = normalize_whitespace(raw_p)
                if norm_p:
                    p_num = idx + 1
                    offsets.append((cursor, p_num))
                    parts.append(norm_p)
                    cursor += len(norm_p) + 2
                    _split_chunks(raw_p, f"{ref_path.name} (Trang {p_num})")
        finally:
            doc.close()
        return "\n\n".join(parts), offsets, ref_chunks

    return "", [], []


def lookup_ref_page(offsets: List[Tuple[int, int]], char_pos: int) -> Optional[int]:
    """Tra ngược số trang PDF tham khảo từ vị trí ký tự khớp."""
    if not offsets:
        return None
    idx = bisect.bisect_right([o[0] for o in offsets], char_pos) - 1
    return offsets[idx][1] if 0 <= idx < len(offsets) else offsets[0][1]


def winnowing_fallback_compare(
    text_a: str,
    text_b: str,
    noise_t: int = 25,
) -> Tuple[float, List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Thuật toán đối chiếu chuỗi k-gram dự phòng khi môi trường chưa cài `copydetect`."""

    def norm_with_map(s: str) -> Tuple[str, List[int]]:
        # Chuẩn hóa Unicode + coi dấu câu như khoảng trắng: sao chép rồi sửa
        # dấu câu/xuống dòng vẫn khớp, offset vẫn ánh xạ về văn bản gốc.
        from ..text_utils import normalize_unicode

        s = normalize_unicode(s)
        nc, imap, prev_sp = [], [], False
        for i, ch in enumerate(s):
            if ch.isspace() or not (ch.isalnum() or ch == "_"):
                if not prev_sp and nc:
                    nc.append(" ")
                    imap.append(i)
                    prev_sp = True
            else:
                nc.append(ch.lower())
                imap.append(i)
                prev_sp = False
        return "".join(nc), imap

    na, map_a = norm_with_map(text_a)
    nb, map_b = norm_with_map(text_b)
    k = max(15, noise_t)
    if len(na) < k or len(nb) < k:
        return 0.0, [], []

    ref_index: Dict[str, List[int]] = {}
    for j in range(0, len(nb) - k + 1):
        ref_index.setdefault(nb[j : j + k], []).append(j)

    spans_a, spans_b = [], []
    i, limit_a = 0, len(na) - k + 1
    while i < limit_a:
        hits = ref_index.get(na[i : i + k])
        if hits:
            best_len, best_ia, best_jb = 0, i, hits[0]
            for j in hits[:8]:
                ia, jb = i, j
                while ia > 0 and jb > 0 and na[ia - 1] == nb[jb - 1]:
                    ia -= 1
                    jb -= 1
                ext = (i - ia) + k
                while ia + ext < len(na) and jb + ext < len(nb) and na[ia + ext] == nb[jb + ext]:
                    ext += 1
                if ext > best_len:
                    best_len, best_ia, best_jb = ext, ia, jb
            if best_len >= k:
                spans_a.append((map_a[best_ia], map_a[min(len(map_a) - 1, best_ia + best_len - 1)] + 1))
                spans_b.append((map_b[best_jb], map_b[min(len(map_b) - 1, best_jb + best_len - 1)] + 1))
                i = max(i + 1, best_ia + best_len)
                continue
        i += 4

    spans_a = merge_intervals(spans_a)
    spans_b = merge_intervals(spans_b)
    return (sum(e - s for s, e in spans_a) / max(1, len(text_a))) * 100.0, spans_a, spans_b


def _safe_lower(s: str) -> str:
    """Chuyển chữ thường và thay dấu câu bằng khoảng trắng, bảo toàn chính xác độ dài 1:1."""
    return "".join(
        (c.lower() if len(c.lower()) == 1 else c) if (c.isalnum() or c in " _") else " "
        for c in s
    )


def run_verbatim_plagiarism_layer(
    valid_pages: List[PageResult],
    page_texts_masked: Dict[int, str],
    page_para_spans: Dict[int, List[Tuple[ParagraphResult, int, int]]],
    mode: str,
    ref_docs: List[Dict[str, Any]],
    config: AuditConfig,
) -> str:
    """Chạy Tầng 4A (Copy nguyên văn) bằng `copydetect` (`filter=False`) hoặc Winnowing dự phòng."""
    try:
        import copydetect  # type: ignore
        from copydetect import CodeFingerprint, compare_files  # type: ignore

        verbatim_engine = "copydetect"
    except ImportError:
        copydetect = None  # type: ignore
        verbatim_engine = "winnowing-fallback"
        print("⚠️  Chưa cài `copydetect` -> dùng Winnowing dự phòng.")

    page_by_num = {p.page_num: p for p in valid_pages}
    page_raw_matches: Dict[int, List[Tuple[int, int, str, float]]] = {p.page_num: [] for p in valid_pages}

    if verbatim_engine == "copydetect":
        mark_s, mark_e = "\x01<<<CD_MATCH_START>>>\x01", "\x01<<<CD_MATCH_END>>>\x01"
        win_size = max(1, config.guarantee_t - config.noise_t + 1)

        with tempfile.TemporaryDirectory(prefix="pdf_audit_plag_") as tmpdir:
            target_dir = Path(tmpdir) / "target"
            ref_tmp_dir = Path(tmpdir) / "ref"
            target_dir.mkdir(parents=True, exist_ok=True)
            ref_tmp_dir.mkdir(parents=True, exist_ok=True)

            target_files, target_fps = {}, {}
            for p in valid_pages:
                tf = target_dir / f"page_{p.page_num:04d}.txt"
                with open(tf, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(_safe_lower(page_texts_masked[p.page_num]))
                tf_str = str(tf)
                target_files[tf_str] = p.page_num
                target_fps[tf_str] = CodeFingerprint(tf_str, config.noise_t, win_size, filter=False)

            ref_file_meta, ref_fps = {}, {}
            if mode == "external":
                for rd in ref_docs:
                    rf = ref_tmp_dir / f"ref_{rd['id']:04d}.txt"
                    with open(rf, "w", encoding="utf-8", newline="\n") as fh:
                        fh.write(_safe_lower(rd["text"]))
                    rf_str = str(rf)
                    ref_file_meta[rf_str] = rd
                    ref_fps[rf_str] = CodeFingerprint(rf_str, config.noise_t, win_size, filter=False)

            test_list = list(target_files.keys())
            compare_pool = list(ref_file_meta.keys()) if mode == "external" else test_list
            for tf_str in tqdm(test_list, desc="Tầng 4A [CopyDetect nguyên văn]", unit="trang"):
                p_num = target_files[tf_str]
                fp_test = target_fps[tf_str]
                for rf_str in compare_pool:
                    if mode == "self" and rf_str == tf_str:
                        continue
                    fp_ref = ref_fps[rf_str] if mode == "external" else target_fps[rf_str]
                    token_overlap, similarities, slices = compare_files(fp_test, fp_ref)
                    if not token_overlap or token_overlap <= 0:
                        continue
                    if slices is None or len(slices) < 2 or np.asarray(slices[0]).size == 0:
                        continue
                    sim_test = float(similarities[0]) * 100.0
                    if sim_test < 1.5 and token_overlap < config.noise_t:
                        continue

                    hl_test, _ = copydetect.utils.highlight_overlap(fp_test.raw_code, slices[0], mark_s, mark_e)
                    spans_test = extract_spans_from_marked_text(hl_test, mark_s, mark_e)
                    if not spans_test:
                        continue

                    if mode == "external":
                        rmeta = ref_file_meta[rf_str]
                        ref_page_hint = None
                        if rmeta["offsets"]:
                            hl_ref, _ = copydetect.utils.highlight_overlap(fp_ref.raw_code, slices[1], mark_s, mark_e)
                            spans_ref = extract_spans_from_marked_text(hl_ref, mark_s, mark_e)
                            if spans_ref:
                                ref_page_hint = lookup_ref_page(rmeta["offsets"], spans_ref[0][0])
                        src_lbl = f"{rmeta['name']} (Trang {ref_page_hint})" if ref_page_hint is not None else rmeta["name"]
                    else:
                        src_lbl = f"Trang PDF {target_files[rf_str]} (Trùng lặp nội bộ)"

                    for sp_s, sp_e in spans_test:
                        if sp_e - sp_s >= config.plagiarism_min_span_chars:
                            page_raw_matches[p_num].append((sp_s, sp_e, src_lbl, round(sim_test, 1)))
    else:
        p_nums = [p.page_num for p in valid_pages]
        for p_num in tqdm(p_nums, desc="Tầng 4A [Winnowing dự phòng]", unit="trang"):
            txt_a = page_texts_masked[p_num]
            if mode == "external":
                for rd in ref_docs:
                    sim, spans_a, spans_b = winnowing_fallback_compare(txt_a, rd["text"], config.noise_t)
                    if not spans_a:
                        continue
                    ref_pg = lookup_ref_page(rd["offsets"], spans_b[0][0]) if rd["offsets"] and spans_b else None
                    src_lbl = f"{rd['name']} (Trang {ref_pg})" if ref_pg is not None else rd["name"]
                    for sp_s, sp_e in spans_a:
                        if sp_e - sp_s >= config.plagiarism_min_span_chars:
                            page_raw_matches[p_num].append((sp_s, sp_e, src_lbl, round(sim, 1)))
            else:
                for other_num in p_nums:
                    if other_num == p_num:
                        continue
                    sim, spans_a, _ = winnowing_fallback_compare(txt_a, page_texts_masked[other_num], config.noise_t)
                    if not spans_a:
                        continue
                    src_lbl = f"Trang PDF {other_num} (Trùng lặp nội bộ)"
                    for sp_s, sp_e in spans_a:
                        if sp_e - sp_s >= config.plagiarism_min_span_chars:
                            page_raw_matches[p_num].append((sp_s, sp_e, src_lbl, round(sim, 1)))

    for p_num, raw_matches in page_raw_matches.items():
        page_obj = page_by_num[p_num]
        if not raw_matches:
            continue
        page_sources: List[str] = []
        total_chars = sum(len(para.text) for para in page_obj.paragraphs)
        matched_chars = 0

        for para, p_start, p_end in page_para_spans[p_num]:
            para_intervals, seen_keys = [], set()
            for m_start, m_end, src_lbl, pair_sim in raw_matches:
                ov_s, ov_e = max(m_start, p_start), min(m_end, p_end)
                if ov_e - ov_s < config.plagiarism_min_span_chars:
                    continue
                rel_s, rel_e = ov_s - p_start, ov_e - p_start
                snippet = para.text[rel_s:rel_e].strip()
                if len(snippet) < config.plagiarism_min_span_chars:
                    continue
                # Chế độ NỘI BỘ: bỏ qua mảnh khớp ngắn hoặc boilerplate/cấu trúc (tên trường,
                # học phần, tiêu đề bảng Use Case, danh sách chức năng...) — lặp lại tự nhiên,
                # không phải đạo văn. Chỉ giữ khối văn xuôi thực chất đủ dài.
                if mode == "self":
                    if (ov_e - ov_s) < config.self_plagiarism_min_span_chars:
                        continue
                    if is_boilerplate_or_structural(snippet):
                        continue
                dk = (src_lbl, rel_s // 10, rel_e // 10)
                if dk in seen_keys:
                    continue
                seen_keys.add(dk)
                para_intervals.append((rel_s, rel_e))
                para.plagiarism_matches.append(PlagiarismMatch(src_lbl, snippet, rel_s, rel_e, pair_sim))
                if src_lbl not in page_sources:
                    page_sources.append(src_lbl)

            if para_intervals:
                merged = merge_intervals(para_intervals)
                m_len = sum(e - s for s, e in merged)
                matched_chars += m_len
                para.plagiarism_pct = round(min(100.0, m_len / max(1, len(para.text)) * 100.0), 1)
                max_span = max(e - s for s, e in merged)
                if mode == "self":
                    # Nội bộ: chỉ gắn cờ khi vừa đủ tỷ lệ vừa có khối văn xuôi dài thực chất.
                    para.is_plagiarized = (
                        para.plagiarism_pct >= config.self_plagiarism_para_pct_threshold
                        and max_span >= config.self_plagiarism_min_span_chars
                    )
                else:
                    para.is_plagiarized = (
                        para.plagiarism_pct >= config.plagiarism_para_pct_threshold
                        or max_span >= max(90, config.noise_t * 3)
                    )

        page_obj.plagiarism_pct = round(min(100.0, matched_chars / max(1, total_chars) * 100.0), 1)
        page_obj.plagiarism_sources = page_sources[:8]

    return verbatim_engine
