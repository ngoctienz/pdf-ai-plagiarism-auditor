"""Xuất Dashboard báo cáo tương tác HTML (tự chứa 100%, không cần CDN ngoài)."""

from __future__ import annotations

import html as html_lib
import math
import os
import re
from typing import List, Optional, Tuple

from .._version import __version__
from ..models import AuditSummary, PageResult, ParagraphResult
from .assets import DASHBOARD_CSS, DASHBOARD_JS


def _fmt(val: Optional[float], suffix: str = "%", digits: int = 1) -> str:
    return "—" if val is None else f"{val:.{digits}f}{suffix}"


def _safe_href(url: str) -> str:
    """Chỉ cho phép liên kết http/https trong báo cáo (chặn javascript: v.v.)."""
    u = (url or "").strip()
    return html_lib.escape(u) if u.lower().startswith(("http://", "https://")) else "#"


def _semantic_label(engine: str) -> str:
    e = (engine or "").lower()
    if "tfidf" in e:
        return "TF-IDF dự phòng"
    if e in ("skipped", "failed", ""):
        return "Ngữ nghĩa"
    return "BGE-M3"


def _svg_donut(pct: float, color: str) -> str:
    p = max(0.0, min(100.0, pct))
    r, c = 28, 2 * math.pi * 28
    return (
        f'<svg class="donut" viewBox="0 0 72 72" width="70" height="70" aria-hidden="true">'
        f'<circle cx="36" cy="36" r="{r}" fill="none" stroke="#e2e8f0" stroke-width="7"/>'
        f'<circle cx="36" cy="36" r="{r}" fill="none" stroke="{color}" stroke-width="7" '
        f'stroke-linecap="round" stroke-dasharray="{c * p / 100.0:.2f} {c:.2f}" transform="rotate(-90 36 36)"/>'
        f'<text x="36" y="40" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">{p:.1f}%</text></svg>'
    )


def render_rich_paragraph_body(para: ParagraphResult) -> str:
    """
    Hiển thị nội dung đoạn văn với các lớp đánh dấu trực quan:
      - Copy nguyên văn -> <mark class="plag-mark"> (tím)
      - Câu nghi AI nhất (Sentence-level drilldown) -> <span class="sent-ai-hot"> (gạch chân đỏ đứt)
      - Cụm từ nối rập khuôn AI -> <span class="ai-cliche"> (tô đậm nền vàng nhẹ)
    """
    text = para.text
    if para.is_plagiarized and para.plagiarism_matches:
        sorted_m = sorted(para.plagiarism_matches, key=lambda m: (m.rel_start, -(m.rel_end - m.rel_start)))
        spans: List[Tuple[int, int, str]] = []
        for m in sorted_m:
            s, e = max(0, min(len(text), m.rel_start)), max(0, min(len(text), m.rel_end))
            if e <= s:
                continue
            if spans and s < spans[-1][1]:
                ps, pe, psrc = spans[-1]
                spans[-1] = (ps, max(pe, e), psrc if m.source_label in psrc else f"{psrc}; {m.source_label}")
            else:
                spans.append((s, e, m.source_label))
        out, cur = [], 0
        for s, e, src in spans:
            if s > cur:
                out.append(html_lib.escape(text[cur:s]))
            out.append(
                f'<mark class="plag-mark" title="{html_lib.escape("Copy nguyên văn từ: " + src)}">'
                f'{html_lib.escape(text[s:e])}</mark>'
            )
            cur = e
        if cur < len(text):
            out.append(html_lib.escape(text[cur:]))
        return "".join(out)

    rendered = html_lib.escape(text)
    if para.ai_level in ("high", "medium"):
        for ss in para.flagged_sentences:
            esc_s = html_lib.escape(ss.text)
            if esc_s in rendered:
                tip = html_lib.escape(f"Câu có độ cong AI cao nhất trong đoạn ({ss.ai_prob:.1f}%) — ưu tiên viết lại")
                rendered = rendered.replace(esc_s, f'<span class="sent-ai-hot" title="{tip}">{esc_s}</span>', 1)
        for cliche in sorted(set(para.matched_cliches), key=len, reverse=True):
            esc_c = html_lib.escape(cliche)
            pat = re.compile(re.escape(esc_c), re.IGNORECASE)
            rendered = pat.sub(
                lambda m: f'<span class="ai-cliche" title="Cụm từ nối đặc trưng AI">{m.group(0)}</span>',
                rendered,
            )
    return rendered


def _rank_page_risk(p: PageResult) -> Tuple[int, float, float, float]:
    prio = (
        (5 if p.ai_level == "high" or any(pa.ai_level == "high" for pa in p.paragraphs) else 0)
        + (4 if p.plagiarism_pct >= 12.0 or any(pa.is_plagiarized for pa in p.paragraphs) else 0)
        + (3 if p.web_match_count > 0 else 0)
        + (2 if p.paraphrase_count > 0 else 0)
        + (1 if p.ai_level == "medium" else 0)
    )
    return (
        prio,
        p.ensemble_ai_prob if p.ai_level != "insufficient" else 0.0,
        max(p.plagiarism_pct, p.web_max_pct),
        p.semantic_max_pct,
    )


def _render_chart_bars(valid_pages: List[PageResult]) -> str:
    chart_bars = []
    for p in valid_pages:
        ai_h = (
            max(4, min(100, int(round(p.ensemble_ai_prob))))
            if p.ai_level != "insufficient"
            else 0
        )
        plag_h = min(100, int(round(p.plagiarism_pct)))
        sem_h = min(100, int(round(p.semantic_max_pct))) if p.paraphrase_count > 0 else 0
        web_h = min(100, int(round(p.web_max_pct))) if p.web_match_count > 0 else 0
        col = "#ef4444" if p.ai_level == "high" else ("#f59e0b" if p.ai_level == "medium" else "#94a3b8")
        tip = html_lib.escape(
            f"Trang {p.page_num} | AI {p.ensemble_ai_prob:.1f}% | Copy {p.plagiarism_pct:.1f}% | "
            f"BGE-M3 {p.semantic_max_pct:.1f}% | Web {p.web_max_pct:.1f}%"
        )
        plag_b = f'<div class="bar-plag" style="height:{plag_h}%;"></div>' if plag_h > 0 else ""
        sem_b = f'<div class="bar-sem" style="height:{sem_h}%;"></div>' if sem_h > 0 else ""
        web_b = f'<div class="bar-web" style="height:{web_h}%;"></div>' if web_h > 0 else ""
        chart_bars.append(
            f'<a href="#page-{p.page_num}" class="bar-col" title="{tip}"><div class="bar-track">'
            f'<div class="bar-ai" style="height:{ai_h}%;background:{col};"></div>'
            f'{plag_b}{sem_b}{web_b}'
            f'</div><span class="bar-lbl">{p.page_num}</span></a>'
        )
    return "".join(chart_bars)


def _render_priority_rows(valid_pages: List[PageResult]) -> str:
    prio_pages = sorted(valid_pages, key=_rank_page_risk, reverse=True)
    risky_pages = [p for p in prio_pages if _rank_page_risk(p)[0] > 0][:20] or prio_pages[:10]
    rows = []
    for p in risky_pages:
        tags = []
        hc = sum(1 for pa in p.paragraphs if pa.ai_level == "high")
        mc = sum(1 for pa in p.paragraphs if pa.ai_level == "medium")
        if hc > 0 or p.ai_level == "high":
            tags.append(f'<span class="pill pill-red">AI Cao ({hc})</span>')
        elif mc > 0 or p.ai_level == "medium":
            tags.append(f'<span class="pill pill-amber">AI TB ({mc})</span>')
        if p.plagiarism_pct >= 12.0 or any(pa.is_plagiarized for pa in p.paragraphs):
            tags.append(f'<span class="pill pill-purple">Copy {p.plagiarism_pct:.1f}%</span>')
        if p.paraphrase_count > 0:
            tags.append(f'<span class="pill pill-blue">Paraphrase ({p.paraphrase_count})</span>')
        if p.web_match_count > 0:
            tags.append(f'<span class="pill pill-orange">Web ({p.web_match_count})</span>')
        if not tags:
            tags.append('<span class="pill pill-green">An toàn</span>')
        ex = html_lib.escape(p.opening_excerpt[:90] + ("..." if len(p.opening_excerpt) > 90 else ""))
        rows.append(
            f'<tr><td><a class="page-link" href="#page-{p.page_num}">Trang {p.page_num}</a></td>'
            f'<td class="td-excerpt">{ex}</td>'
            f'<td class="num">{_fmt(p.bino_raw_score, "", 4)}</td>'
            f'<td class="num">{_fmt(p.fastdetect_ai_prob)}</td>'
            f'<td class="num">{_fmt(p.stylometry_ai_prob)}</td>'
            f'<td class="num"><strong>{p.ensemble_ai_prob:.1f}%</strong></td>'
            f'<td class="num">{p.plagiarism_pct:.1f}%</td>'
            f'<td class="num">{p.semantic_max_pct:.1f}%</td>'
            f'<td class="num">{p.web_max_pct:.1f}%</td>'
            f'<td>{" ".join(tags)}</td></tr>'
        )
    return "".join(rows)


def _render_paragraph_card(pa: ParagraphResult) -> str:
    cls = ["para-item", f"st-ai-{pa.ai_level}"]
    if pa.is_plagiarized:
        cls.append("st-plag")
    if pa.is_paraphrased:
        cls.append("st-para")
    if pa.is_web_plagiarized:
        cls.append("st-web")

    badges = [f'<span class="para-num">Đoạn #{pa.para_index} ({pa.word_count} từ)</span>']
    scope = f"đoạn + khối {pa.context_word_count} từ" if pa.context_word_count else "riêng đoạn"
    if pa.ai_level == "high":
        badges.append(
            f'<span class="pill pill-red">🔴 AI Cao: {pa.ensemble_ai_prob:.1f}% '
            f'({pa.model_votes}/{pa.active_models} nguồn nghi · {scope})</span>'
        )
    elif pa.ai_level == "medium":
        badges.append(
            f'<span class="pill pill-amber">🟡 AI TB: {pa.ensemble_ai_prob:.1f}% '
            f'({pa.model_votes}/{pa.active_models} nguồn nghi · {scope})</span>'
        )
    elif pa.ai_level == "insufficient":
        badges.append('<span class="pill pill-muted">⚪ Chưa đủ bằng chứng để chấm AI</span>')
    else:
        badges.append(f'<span class="pill pill-green">⚪ Chưa thấy dấu hiệu AI: {pa.ensemble_ai_prob:.1f}% ({scope})</span>')
    if pa.confidence == "low":
        reason = html_lib.escape(", ".join(pa.confidence_reasons) or "ít văn bản hiệu dụng")
        badges.append(f'<span class="pill">⚠️ Độ tin cậy thấp: {reason}</span>')

    if pa.is_plagiarized:
        srcs = list(dict.fromkeys(m.source_label for m in pa.plagiarism_matches))
        badges.append(
            f'<span class="pill pill-purple">🟣 Copy {pa.plagiarism_pct:.1f}% — {html_lib.escape(", ".join(srcs[:2]))}</span>'
        )
    if pa.is_paraphrased and pa.semantic_matches:
        first = pa.semantic_matches[0]
        ev = f" · {html_lib.escape(first.evidence)}" if first.evidence else ""
        badges.append(
            f'<span class="pill pill-blue">🔵 Viết lại nguồn {first.similarity_pct:.1f}%{ev} — '
            f'{html_lib.escape(first.source_label)}</span>'
        )
    if pa.is_web_plagiarized and pa.web_matches:
        first_w = pa.web_matches[0]
        ev_w = f" · {html_lib.escape(first_w.evidence)}" if first_w.evidence else ""
        badges.append(f'<span class="pill pill-orange">🌐 Trùng Web {first_w.similarity_pct:.1f}%{ev_w}</span>')

    meta = (
        f'Binoculars: <b>{_fmt(pa.bino_raw_score, "", 4)}</b> ({_fmt(pa.bino_ai_prob)}) · '
        f'Fast-DetectGPT: <b>{_fmt(pa.fastdetect_raw_score, "", 3)}</b> ({_fmt(pa.fastdetect_ai_prob)}) · '
        f'Stylometry: <b>{_fmt(pa.stylometry_ai_prob)}</b> '
        f'[Burst={pa.burstiness_std:.1f}, TTR={pa.ttr_value:.2f}, Từ nối={pa.cliche_hits}] · '
        f'Ngữ nghĩa: <b>{pa.semantic_max_pct:.1f}%</b>'
    )

    extras = ""
    if pa.edit_suggestions:
        tips_li = "".join(f"<li>{html_lib.escape(t)}</li>" for t in pa.edit_suggestions)
        extras += f'<div class="tips-box"><strong>💡 Gợi ý cải thiện văn phong & tính minh bạch:</strong><ul>{tips_li}</ul></div>'
    if pa.is_plagiarized and pa.plagiarism_matches:
        lis = "".join(
            f'<li><b>{html_lib.escape(m.source_label)}</b>: <em>“{html_lib.escape(m.matched_text[:150])}”</em></li>'
            for m in pa.plagiarism_matches[:5]
        )
        extras += f'<div class="plag-sources-box"><strong>🟣 Nguồn copy nguyên văn (CopyDetect):</strong><ul>{lis}</ul></div>'
    if pa.is_paraphrased and pa.semantic_matches:
        lis = "".join(
            f'<li><b>{html_lib.escape(sm.source_label)}</b> (tương đồng <b>{sm.similarity_pct:.1f}%</b>'
            + (f" · {html_lib.escape(sm.evidence)}" if sm.evidence else "")
            + f'): <em>“{html_lib.escape(sm.matched_excerpt[:160])}”</em></li>'
            for sm in pa.semantic_matches[:3]
        )
        extras += f'<div class="sem-sources-box"><strong>🔵 Nguồn bị viết lại / trùng ý (đã xác minh cấp câu, cụm từ):</strong><ul>{lis}</ul></div>'
    if pa.is_web_plagiarized and pa.web_matches:
        lis = "".join(
            f'<li><a href="{_safe_href(wm.url)}" target="_blank" rel="noopener noreferrer">'
            f'<b>{html_lib.escape(wm.title)}</b></a> '
            f'(khớp <b>{wm.similarity_pct:.1f}%</b>'
            + (f" · {html_lib.escape(wm.evidence)}" if wm.evidence else "")
            + f'): <em>“{html_lib.escape(wm.snippet[:160])}”</em></li>'
            for wm in pa.web_matches[:3]
        )
        extras += f'<div class="web-sources-box"><strong>🌐 Nguồn Internet phát hiện (Tầng 4C):</strong><ul>{lis}</ul></div>'

    return (
        f'<article class="{" ".join(cls)}" data-ai="{pa.ai_level}" '
        f'data-plag="{"1" if pa.is_plagiarized else "0"}" '
        f'data-para="{"1" if pa.is_paraphrased else "0"}" '
        f'data-web="{"1" if pa.is_web_plagiarized else "0"}" '
        f'data-text="{html_lib.escape(pa.text.lower())}">'
        f'<div class="para-head">{" ".join(badges)}</div>'
        f'<p class="para-body">{render_rich_paragraph_body(pa)}</p>'
        f'<div class="para-meta">{meta}</div>{extras}</article>'
    )


def _render_page_cards(valid_pages: List[PageResult]) -> Tuple[str, str]:
    page_cards = []
    page_opts = ['<option value="all">Đi tới trang PDF...</option>']
    for p in valid_pages:
        has_alert = (
            p.ai_level in ("high", "medium")
            or p.plagiarism_pct >= 12.0
            or p.paraphrase_count > 0
            or p.web_match_count > 0
            or any(
                pa.ai_level in ("high", "medium") or pa.is_plagiarized or pa.is_paraphrased or pa.is_web_plagiarized
                for pa in p.paragraphs
            )
        )
        ai_nav = "AI chưa đủ căn cứ" if p.ai_level == "insufficient" else f"AI {p.ensemble_ai_prob:.0f}%"
        page_opts.append(
            f'<option value="page-{p.page_num}">Trang PDF {p.page_num} '
            f'({ai_nav} | Copy {p.plagiarism_pct:.0f}% | Web {p.web_max_pct:.0f}%)</option>'
        )
        p_blocks = [_render_paragraph_card(pa) for pa in p.paragraphs]
        p_ai_cls = (
            "pill-red" if p.ai_level == "high"
            else "pill-amber" if p.ai_level == "medium"
            else "pill-muted" if p.ai_level == "insufficient"
            else "pill-green"
        )
        p_ai_text = "AI: Chưa đủ bằng chứng" if p.ai_level == "insufficient" else f"AI: {p.ensemble_ai_prob:.1f}% ({p.model_votes}/{p.active_models})"
        p_web_pill = f'<span class="pill pill-orange">Web: {p.web_match_count} đoạn</span>' if p.web_match_count > 0 else ""

        page_cards.append(
            f'<section class="page-card" id="page-{p.page_num}" data-has-alert="{"1" if has_alert else "0"}">'
            f'<div class="page-card-head"><div><div class="page-title-row">'
            f'<h3>Trang PDF #{p.page_num}</h3>'
            f'<span class="pill {p_ai_cls}">{p_ai_text}</span>'
            f'<span class="pill {"pill-purple" if p.plagiarism_pct > 0 else "pill-muted"}">Copy: {p.plagiarism_pct:.1f}%</span>'
            f'<span class="pill {"pill-blue" if p.paraphrase_count > 0 else "pill-muted"}">BGE-M3: {p.semantic_max_pct:.1f}%</span>'
            f'{p_web_pill}'
            f'</div><div class="page-opening">Trích đầu trang: “{html_lib.escape(p.opening_excerpt[:140])}...”</div></div>'
            f'<div class="page-model-scores"><span>Bino: <b>{_fmt(p.bino_raw_score, "", 4)}</b></span>'
            f'<span>Fast-Detect: <b>{_fmt(p.fastdetect_ai_prob)}</b></span>'
            f'<span>Stylo: <b>{_fmt(p.stylometry_ai_prob)}</b></span></div></div>'
            f'<div class="page-card-body">{"".join(p_blocks)}</div></section>'
        )
    return "".join(page_cards), "".join(page_opts)


def generate_html_report(
    pages: List[PageResult],
    summary: AuditSummary,
    output_html_path: str,
    semantic_threshold: float = 0.85,
) -> str:
    """Tạo file Dashboard HTML tương tác đầy đủ (KPI, biểu đồ, lọc đa tầng, gợi ý sửa)."""
    valid_pages = [p for p in pages if p.is_valid]
    skipped_pages = [p for p in pages if not p.is_valid]

    chart_html = _render_chart_bars(valid_pages)
    prio_rows_html = _render_priority_rows(valid_pages)
    page_cards_html, page_opts_html = _render_page_cards(valid_pages)
    skipped_rows_html = "".join(
        f'<tr><td><strong>Trang PDF {sp.page_num}</strong></td><td>{html_lib.escape(sp.skip_reason)}</td>'
        f'<td class="td-excerpt">{html_lib.escape(sp.opening_excerpt[:120])}</td></tr>'
        for sp in skipped_pages
    ) or '<tr><td colspan="3">Không có trang bị bỏ qua.</td></tr>'

    total_ai_flagged = summary.high_ai_paragraphs + summary.medium_ai_paragraphs
    verdict = summary.ai_verdict or "insufficient"
    verdict_label = {"high": "🔴 CAO", "medium": "🟡 TRUNG BÌNH", "low": "🟢 THẤP"}.get(verdict, "⚪ CHƯA ĐỦ DỮ LIỆU")
    verdict_color = {"high": "#dc2626", "medium": "#d97706", "low": "#16a34a"}.get(verdict, "#64748b")
    ai_display = f"{summary.overall_ai_pct:.1f}%" if summary.ai_scored_paragraphs else "Chưa đủ dữ liệu"

    # Các thông báo minh bạch: trạng thái lớp neural, tự hiệu chuẩn, phạm vi đối chiếu đạo văn.
    notices: List[str] = []
    layers = summary.neural_layers or {}
    if layers and not layers.get("binoculars"):
        notices.append(
            '<div class="disclaimer" style="border-left-color:#dc2626">⚠️ <b>Lớp neural không chạy được</b> '
            "(thiếu PyTorch, lỗi tải model hoặc hết VRAM): mọi đoạn được đánh dấu “chưa đủ căn cứ”, "
            "điểm AI tổng hợp không có ý nghĩa.</div>"
        )
    elif layers and not layers.get("extra_scorer"):
        notices.append(
            '<div class="disclaimer" style="border-left-color:#d97706">ℹ️ <b>Model chấm phụ (SeaLLMs) không nạp được</b>: '
            "mô hình tổng hợp vẫn chạy với bộ hệ số không cần nó (chính xác giảm nhẹ).</div>"
        )
    calib = (summary.ai_calibration or {}).get("scorer") or {}
    if calib.get("accepted"):
        notices.append(
            f'<div class="disclaimer" style="border-left-color:#0284c7">🎯 Đã tự hiệu chuẩn thang điểm trên '
            f"{calib['n']} mẫu tin tức tiếng Việt có nhãn: AUROC {calib['auroc']:.3f}, bắt "
            f"{calib['tpr_at_fpr5'] * 100:.0f}% văn AI khi báo nhầm ≤ 5%.</div>"
        )
    notices.append(
        f'<div class="disclaimer" style="border-left-color:#7c3aed">📚 <b>Phạm vi kiểm tra đạo văn:</b> '
        f"{html_lib.escape(summary.plagiarism_scope)} — “không phát hiện” chỉ có nghĩa là không trùng với "
        "các nguồn đã đối chiếu.</div>"
    )
    if summary.insufficient_ai_paragraphs > 0:
        notices.append(
            f'<div class="disclaimer">ℹ️ Có {summary.insufficient_ai_paragraphs} đoạn chưa đủ bằng chứng để chấm AI '
            "(quá ngắn, toàn bảng/số liệu, hoặc không có lớp neural); các đoạn này không tính vào điểm AI tổng hợp.</div>"
        )
    notices_html = "".join(notices)

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Báo cáo Sàng lọc AI &amp; Đạo văn v{__version__} — {html_lib.escape(summary.pdf_filename)}</title>
<style>
{DASHBOARD_CSS}
</style>
</head>
<body>
<header class="topbar"><div class="container">
  <div class="brand">Vietnamese AI &amp; Plagiarism Screening Report v{__version__}</div>
  <h1>{html_lib.escape(summary.pdf_filename)}</h1>
  <div class="meta-line">
    <span>🕒 {html_lib.escape(summary.scan_time)} ({summary.elapsed_seconds}s)</span>
    <span>🤖 AI: {html_lib.escape(" · ".join(summary.active_ai_models))}</span>
    <span>📚 Đạo văn: {html_lib.escape(summary.plagiarism_engine)} + {html_lib.escape(summary.semantic_engine)} + {html_lib.escape(summary.web_engine)}</span>
    <span>❝❞ Đã loại trừ: {summary.excluded_quotes_total} trích dẫn ngoặc kép</span>
  </div>
</div></header>
<div class="container"><div class="disclaimer">⚠️ <strong>Kết quả chỉ để sàng lọc, không phải bằng chứng.</strong>
Điểm AI đến từ mô hình được hiệu chuẩn trên văn bản tiếng Việt có nhãn (tin tức ICCIES-2025 và luận văn đồng chủ đề).
Ở cấp đoạn, mô hình đạt AUROC ~0,96 khi kiểm chứng chéo, nhưng vẫn có thể nhầm với văn người viết trang trọng, văn dịch,
văn kỹ thuật, và có thể lọt văn AI đã được người chỉnh sửa kỹ. Không dùng báo cáo này làm căn cứ duy nhất để kết luận
gian lận học thuật — cần đối chiếu bản nháp, nguồn trích dẫn và trao đổi trực tiếp với tác giả.</div>
{notices_html}</div>

<main class="container main">
  <section class="kpi-grid">
    <div class="card kpi-card"><div><div class="kpi-label">Nghi do AI sinh — toàn tài liệu</div>
      <div class="kpi-value" style="color:{verdict_color}">{verdict_label}</div>
      <div class="kpi-sub">{html_lib.escape(summary.ai_verdict_text)}</div>
      <div class="kpi-sub">Điểm TB (trọng số từ) {ai_display} · 🔴 {summary.high_ai_paragraphs} đoạn cao · 🟡 {summary.medium_ai_paragraphs} đoạn TB · ⚪ {summary.insufficient_ai_paragraphs} chưa đủ căn cứ</div></div>
      {_svg_donut(summary.overall_ai_pct, verdict_color)}</div>

    <div class="card kpi-card"><div><div class="kpi-label">Copy Nguyên văn (4A)</div>
      <div class="kpi-value" style="color:#6d28d9">{summary.overall_plagiarism_pct:.1f}%</div>
      <div class="kpi-sub">🟣 {summary.plagiarized_paragraphs} đoạn trùng mặt chữ</div></div>
      {_svg_donut(summary.overall_plagiarism_pct, "#7c3aed")}</div>

    <div class="card kpi-card"><div><div class="kpi-label">Từ thuộc đoạn Paraphrase (4B)</div>
      <div class="kpi-value" style="color:#0284c7">{summary.overall_paraphrase_pct:.1f}%</div>
      <div class="kpi-sub">🔵 {summary.paraphrased_paragraphs} đoạn trùng ý ≥{semantic_threshold * 100:.0f}% ({_semantic_label(summary.semantic_engine)})</div></div>
      {_svg_donut(summary.overall_paraphrase_pct, "#0284c7")}</div>

    <div class="card kpi-card"><div><div class="kpi-label">Từ thuộc đoạn trùng Web (4C)</div>
      <div class="kpi-value" style="color:#c2410c">{summary.overall_web_pct:.1f}%</div>
      <div class="kpi-sub">🌐 {summary.web_plagiarized_paragraphs} đoạn khớp nguồn Internet</div></div>
      {_svg_donut(summary.overall_web_pct, "#ea580c")}</div>

    <div class="card kpi-card"><div><div class="kpi-label">Phạm vi Phân tích</div>
      <div class="kpi-value">{summary.valid_pages_count} <span style="font-size:15px;color:var(--muted)">/ {summary.total_pdf_pages} trang</span></div>
      <div class="kpi-sub">{summary.total_paragraphs} đoạn · lọc {summary.skipped_pages_count} trang nhiễu/TLTK</div></div></div>
  </section>

  <section class="card section-card">
    <div class="section-title"><span>📊 Biểu đồ Rủi ro theo Trang PDF</span>
      <div class="legend"><span><i class="dot" style="background:#ef4444"></i>AI Cao</span><span><i class="dot" style="background:#f59e0b"></i>AI TB</span>
        <span><i class="dot" style="background:#7c3aed"></i>Copy nguyên văn</span><span><i class="dot" style="background:#0284c7"></i>Paraphrase</span><span><i class="dot" style="background:#ea580c"></i>Trùng Web</span></div>
    </div>
    <div class="bar-chart">{chart_html}</div>
  </section>

  <section class="card section-card">
    <div class="section-title"><span>🎯 Bảng các Trang cần Ưu tiên Biên tập</span>
      <span style="font-size:12px;color:var(--muted);font-weight:500">Gạch chân đứt đỏ = Câu nghi AI nhất · Nền vàng = Từ nối AI cần thay</span></div>
    <div class="table-wrap"><table>
      <thead><tr><th>Trang PDF</th><th>Đoạn trích đầu trang</th><th class="num">Binoculars</th><th class="num">Fast-Detect</th><th class="num">Stylo</th><th class="num">AI Tổng</th><th class="num">Copy %</th><th class="num">Ngữ nghĩa %</th><th class="num">Web %</th><th>Đánh giá</th></tr></thead>
      <tbody>{prio_rows_html}</tbody>
    </table></div>
  </section>

  <div class="filter-bar">
    <div class="filter-row">
      <div class="filter-buttons" id="filterButtons">
        <button class="fbtn active" data-filter="all">Tất cả ({summary.total_paragraphs})</button>
        <button class="fbtn" data-filter="ai-any">🔴🟡 Đoạn AI ({total_ai_flagged})</button>
        <button class="fbtn" data-filter="ai-high">🔴 AI Cao ({summary.high_ai_paragraphs})</button>
        <button class="fbtn" data-filter="ai-med">🟡 AI TB ({summary.medium_ai_paragraphs})</button>
        <button class="fbtn" data-filter="plag">🟣 Copy nguyên văn ({summary.plagiarized_paragraphs})</button>
        <button class="fbtn" data-filter="para">🔵 Chỉ xem Paraphrase ({summary.paraphrased_paragraphs})</button>
        <button class="fbtn" data-filter="web">🌐 Chỉ xem Trùng Web ({summary.web_plagiarized_paragraphs})</button>
        <button class="fbtn" data-filter="clean">⚪ An toàn ({summary.clean_paragraphs})</button>
      </div>
      <div class="filter-controls">
        <input id="searchBox" class="search-input" type="search" placeholder="🔎 Tìm từ khóa...">
        <select id="pageJump" class="page-select">{page_opts_html}</select>
        <label style="font-size:12.5px;cursor:pointer"><input id="onlyAlertPages" type="checkbox"> Chỉ hiện trang cảnh báo</label>
      </div>
    </div>
    <div id="filterStatus" style="font-size:12px;color:var(--muted)">Đang hiển thị toàn bộ {summary.total_paragraphs} đoạn văn.</div>
  </div>

  <div id="pagesContainer">{page_cards_html}</div>
  <div id="noMatchBox" class="empty-state hidden">Không tìm thấy đoạn văn nào khớp bộ lọc.</div>

  <details class="skipped-box" style="margin-top:22px;">
    <summary>🧹 Các trang đã tự động loại trừ ({summary.skipped_pages_count} trang: Bìa, Mục lục, Hình vẽ, Tài liệu tham khảo / Phụ lục)</summary>
    <div class="table-wrap" style="margin-top:10px;"><table>
      <thead><tr><th>Trang PDF</th><th>Lý do loại trừ</th><th>Nội dung nhận diện</th></tr></thead>
      <tbody>{skipped_rows_html}</tbody>
    </table></div>
  </details>
</main>
<script>
{DASHBOARD_JS}
</script></body></html>"""

    os.makedirs(os.path.dirname(os.path.abspath(output_html_path)), exist_ok=True)
    with open(output_html_path, "w", encoding="utf-8") as f:
        f.write(html_doc)
    return output_html_path
