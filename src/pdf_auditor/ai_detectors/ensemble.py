"""Điều phối chấm điểm AI: đơn vị (đoạn + khối ngữ cảnh) -> tín hiệu -> mô hình tổng hợp -> cấp trang.

Quy trình:
  1. Gộp các đoạn kề thành khối ngữ cảnh 110–280 từ. Đo trên dữ liệu có nhãn, tín hiệu của khối
     phân biệt AI/người rõ hơn tín hiệu của từng đoạn ngắn (AUROC ~0,95 so với ~0,91 ở cấp đoạn
     40–150 từ), nên mỗi đoạn được chấm bằng 12 tín hiệu: 6 của chính nó + 6 của khối.
  2. Một lượt forward cho cả Binoculars lẫn Fast-DetectGPT trên cặp model base/instruct, cho
     từng đoạn và từng khối (`neural.py`); model chấm phụ (SeaLLMs) nạp tuần tự sau đó.
  3. Stylometry (0 GB VRAM) cho từng đoạn và khối.
  4. Mô hình tổng hợp (`scorer.py`) kết hợp các tín hiệu thành xác suất AI của từng đoạn;
     cấp trang lấy trung bình theo số từ.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from tqdm import tqdm

from ..constants import MODEL_BINOCULARS_OBSERVER, SENTENCE_SPLIT_RE, VN_AI_CLICHES
from ..models import AuditConfig, PageResult, ParagraphResult
from ..runtime import cleanup_vram, ensure_safe_hf_cache, resolve_device
from ..text_utils import analysis_text, count_words, is_structural_paragraph, text_confidence
from .autocalibrate import (
    CALIBRATION_SOURCE,
    auto_calibrate_scorer,
    format_calibration_report,
    load_calibration_texts,
)
from .calibration import layer_probs
from .neural import SignalRun, run_sentence_drilldown, run_signal_extraction
from .scorer import AIScore, AIScorer, level_from_prob, page_level_from_probs
from .stylometry_layer import build_edit_suggestions, compute_stylometry_vn, get_vietnamese_tokenizer

Key = Tuple[int, int]


class Block(NamedTuple):
    """Khối ngữ cảnh: một hoặc nhiều đoạn kề nối lại (hoặc một phần của đoạn rất dài)."""

    keys: List[Key]
    text: str
    words: int
    split: bool = False  # True nếu là một phần của một đoạn dài bị chia nhỏ


def _split_long_text(text: str, max_words: int) -> List[str]:
    """Chia văn dài thành các phần ~`max_words` từ, dừng ở ranh giới câu."""
    sentences = [s for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    parts: List[str] = []
    current: List[str] = []
    n = 0
    for sent in sentences:
        w = len(sent.split())
        if current and n + w > max_words:
            parts.append(" ".join(current))
            current, n = [], 0
        current.append(sent)
        n += w
    if current:
        parts.append(" ".join(current))
    return parts or [text]


def build_blocks(
    valid_pages: Sequence[PageResult], own_texts: Dict[Key, str], config: AuditConfig
) -> Tuple[List[Block], Dict[Key, List[int]]]:
    """Gộp các đoạn văn kề nhau thành khối 110–280 từ (mặc định), trả kèm ánh xạ đoạn -> chỉ số khối.

    Tiêu đề/bảng/danh sách là ranh giới khối. Đoạn dài hơn mức tối đa được chia theo câu thành
    nhiều khối của riêng nó. Khối đuôi quá ngắn được gộp vào khối liền trước.
    """
    min_w, max_w = config.ai_block_min_words, config.ai_block_max_words
    blocks: List[Block] = []
    para_blocks: Dict[Key, List[int]] = {}
    current_keys: List[Key] = []
    current_parts: List[str] = []
    current_words = 0

    def flush() -> None:
        nonlocal current_keys, current_parts, current_words
        if current_keys:
            blocks.append(Block(list(current_keys), " ".join(current_parts), current_words))
            current_keys, current_parts, current_words = [], [], 0

    for page in valid_pages:
        for para in page.paragraphs:
            key = (page.page_num, para.para_index)
            own, words = own_texts.get(key, ""), para.effective_word_count
            if words < config.ai_min_own_words or not own.strip() or is_structural_paragraph(para.text):
                flush()
                continue
            if words > max_w:
                flush()
                for part in _split_long_text(own, max_w):
                    blocks.append(Block([key], part, count_words(part), split=True))
                continue
            if current_keys and current_words + words > max_w:
                flush()
            current_keys.append(key)
            current_parts.append(own)
            current_words += words
            if current_words >= min_w:
                flush()
    flush()

    if len(blocks) >= 2 and blocks[-1].words < min_w and not blocks[-1].split and not blocks[-2].split:
        tail = blocks.pop()
        head = blocks.pop()
        blocks.append(Block(head.keys + tail.keys, head.text + " " + tail.text, head.words + tail.words))
    for idx, block in enumerate(blocks):
        for key in block.keys:
            para_blocks.setdefault(key, []).append(idx)
    return blocks, para_blocks


def _merge_signals(*parts: Optional[Dict[str, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for part in parts:
        if part:
            out.update(part)
    return out


def _average_signals(signals: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Trung bình các trường số chung (đoạn dài bị chia thành nhiều khối)."""
    if not signals:
        return {}
    keys = set(signals[0])
    for item in signals[1:]:
        keys &= set(item)
    return {name: sum(item[name] for item in signals) / len(signals) for name in keys}


def _weighted_avg(vals: List[Tuple[Optional[float], int]], digits: int = 1) -> Optional[float]:
    valid = [(v, w) for v, w in vals if v is not None and w > 0]
    if not valid:
        return None
    return round(sum(v * w for v, w in valid) / max(1, sum(w for _, w in valid)), digits)


def _weighted_prob(vals: List[Tuple[Optional[float], float]], digits: int = 1) -> Optional[float]:
    valid = [(v, w) for v, w in vals if v is not None and w > 0]
    if not valid:
        return None
    return round(sum(v * w for v, w in valid) / sum(w for _, w in valid), digits)


def mock_signals(text: str) -> Dict[str, float]:
    """Tín hiệu giả lập (chế độ `--mock-ai`): văn nhiều cụm sáo AI -> tín hiệu giống văn AI."""
    low = (text or "").lower()
    hits = sum(1 for cliche in VN_AI_CLICHES if cliche in low)
    jitter = int(hashlib.md5(low[:120].encode("utf-8")).hexdigest()[:6], 16) / 0xFFFFFF
    if hits >= 3:
        return {"xppl": round(0.80 + 0.03 * jitter, 4), "llr": 1.06, "fd_base": round(2.3 + 0.4 * jitter, 4),
                "fd_ins": 2.2, "fd_sea": 2.3}
    if hits == 2:
        return {"xppl": round(0.885 + 0.02 * jitter, 4), "llr": 1.02, "fd_base": round(1.5 + 0.2 * jitter, 4),
                "fd_ins": 1.4, "fd_sea": 1.5}
    return {"xppl": round(0.99 + 0.10 * jitter, 4), "llr": 0.985, "fd_base": round(0.3 * jitter, 4),
            "fd_ins": -0.1, "fd_sea": 0.1}


def _mock_score(own_text: str, block_text: str) -> AIScore:
    """Xác suất giả lập: theo cụm sáo AI của chính đoạn, pha nhẹ theo khối ngữ cảnh."""
    def level_of(text: str) -> float:
        low = (text or "").lower()
        hits = sum(1 for cliche in VN_AI_CLICHES if cliche in low)
        return 92.0 if hits >= 3 else 64.0 if hits == 2 else 5.0

    own_level = level_of(own_text)
    ctx_level = level_of(block_text) if block_text else own_level
    prob = own_level if own_text.strip() else ctx_level
    if abs(ctx_level - own_level) >= 20.0:
        prob = 0.8 * prob + 0.2 * ctx_level
    return AIScore(round(min(99.0, max(1.0, prob)), 1), 0.0, "mock")


def _finalize_level(level: str, confidence: str, config: AuditConfig) -> str:
    """Hạ mức cảnh báo theo độ tin cậy của đoạn.

    - Đoạn tin cậy thấp: tối đa mức vàng (đoạn ngắn/bảng/danh sách không bao giờ lên đỏ);
      ở chế độ `strict` thì coi là không đủ căn cứ.
    """
    if confidence != "low":
        return level
    if config.allow_low_confidence_medium and level in ("medium", "high"):
        return "medium"
    return "insufficient"


def run_ai_detectors(
    pages: List[PageResult],
    config: AuditConfig,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], str]:
    """
    Chấm điểm AI từng đoạn (mô hình tổng hợp trên tín hiệu đoạn + khối ngữ cảnh) rồi tổng hợp
    lên cấp trang theo trung bình có trọng số số từ.

    `diagnostics` (nếu truyền vào) nhận khóa `calibration` (kết quả tự hiệu chuẩn, rỗng khi tắt)
    và `neural_layers` (nhóm tín hiệu nào thực sự đã chạy được) để in báo cáo.
    """
    report: Dict[str, Any] = {"source": CALIBRATION_SOURCE, "scorer": {}}
    neural_layers: Dict[str, bool] = {"binoculars": False, "fastdetect": False, "extra_scorer": False}

    def _publish() -> None:
        if diagnostics is not None:
            diagnostics["calibration"] = report
            diagnostics["neural_layers"] = neural_layers

    if config.skip_ai:
        print("⏭️  Bỏ qua bước kiểm tra AI (--skip-ai).")
        for page in pages:
            if not page.is_valid:
                continue
            page.ai_level = "insufficient"
            page.confidence = "low"
            for para in page.paragraphs:
                para.ai_level = "insufficient"
                para.confidence = "low"
                para.confidence_reasons = ["Đã bỏ qua bước kiểm tra AI"]
        _publish()
        return [], "skipped"

    valid_pages = [p for p in pages if p.is_valid and p.paragraphs]
    if not valid_pages:
        _publish()
        return [], "skipped"

    # Che trích dẫn/tham chiếu (nếu bật) trước khi chấm.
    own_texts: Dict[Key, str] = {}
    para_of: Dict[Key, ParagraphResult] = {}
    for page in valid_pages:
        for para in page.paragraphs:
            key = (page.page_num, para.para_index)
            text = analysis_text(para.text, config.exclude_quotes)
            own_texts[key] = text
            para_of[key] = para
            para.effective_word_count = count_words(text)
            para.confidence, para.confidence_reasons = text_confidence(text)

    blocks, para_blocks = build_blocks(valid_pages, own_texts, config)
    own_units: Dict[Key, str] = {
        key: text[: config.max_para_chars]
        for key, text in own_texts.items()
        if para_of[key].effective_word_count >= config.ai_min_own_words and text.strip()
    }
    unit_texts = list(dict.fromkeys(list(own_units.values()) + [block.text for block in blocks]))
    print(
        f"\n🔍 Chấm điểm AI trên {len(own_units)} đoạn văn + {len(blocks)} khối ngữ cảnh "
        f"({len(valid_pages)} trang hợp lệ)..."
    )

    tokenize_fn, stylo_label = get_vietnamese_tokenizer()
    stylo_full_cache: Dict[str, Tuple[float, float, float, int, List[str]]] = {}

    def stylo_full(text: str) -> Tuple[float, float, float, int, List[str]]:
        if text not in stylo_full_cache:
            stylo_full_cache[text] = compute_stylometry_vn(text, tokenize_fn)
        return stylo_full_cache[text]

    for text in tqdm(unit_texts, desc=f"Stylometry [{stylo_label}]", unit="đơn vị"):
        stylo_full(text)

    scorer = AIScorer()
    run = SignalRun()
    active_models: List[str] = []

    def features_of(key: Key, signals: Dict[str, Dict[str, float]]) -> Tuple[Dict[str, float], Dict[str, float]]:
        """(tín hiệu riêng đoạn, tín hiệu khối ngữ cảnh) kèm điểm văn phong."""
        own_text = own_units.get(key)
        own = _merge_signals(signals.get(own_text)) if own_text else {}
        ctx_list = [s for s in (_merge_signals(signals.get(blocks[i].text)) for i in para_blocks.get(key, [])) if s]
        ctx = _average_signals(ctx_list)
        own_feats = {**own, "stylo": stylo_full(own_text)[0]} if own else {}
        ctx_feats = (
            {**ctx, "stylo": sum(stylo_full(blocks[i].text)[0] for i in para_blocks[key]) / len(para_blocks[key])}
            if ctx
            else {}
        )
        return own_feats, ctx_feats

    if config.mock_ai:
        for text in unit_texts:
            sig = mock_signals(text)
            run.pair[text] = sig
            run.extra[text] = {"fd_sea": sig["fd_sea"]}
        run.pair_ok = run.extra_ok = True
        run.extra_model = "SeaLLMs-v3-1.5B (Mock)"
        active_models.extend(
            ["Binoculars Qwen2.5-1.5B (Mock)", "Fast-DetectGPT Qwen2.5 (Mock)", "SeaLLMs-v3 (Mock)"]
        )
        neural_layers.update(binoculars=True, fastdetect=True, extra_scorer=True)
    else:
        try:
            import torch
        except ImportError:
            torch = None  # type: ignore[assignment]
            print(
                "⚠️  Chưa cài PyTorch -> bỏ qua lớp neural. Cài bản đầy đủ: pip install -e \".[full]\""
            )

        device_str = resolve_device(config.device) if torch is not None else "cpu"
        if torch is not None and device_str == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            print(f"🖥️  GPU sẵn sàng: {gpu_name} ({vram_gb:.1f} GB VRAM)")
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        elif torch is not None:
            print("🖥️  Đang chạy trên CPU.")

        if torch is not None:
            ensure_safe_hf_cache()
            cleanup_vram("Khởi tạo")

            # Tự hiệu chuẩn (opt-in): chấm mẫu tiếng Việt có nhãn bằng chính các model đã nạp.
            calib: List[Tuple[str, int]] = []
            if config.auto_calibrate and config.calibration_per_class > 0 and scorer.models:
                calib = load_calibration_texts(config.calibration_per_class)
                if not calib:
                    print("⚠️  Không có mẫu tự hiệu chuẩn -> giữ thang điểm mặc định.")

            def _while_loaded(observer: Any, tokenizer: Any) -> None:
                """Soi cấp câu cho các đoạn nghi AI ngay khi cặp model còn trong VRAM."""
                if not config.enable_sentence_drilldown:
                    return
                suspects: List[ParagraphResult] = []
                for key, para in para_of.items():
                    if key not in own_units:
                        continue
                    own_feats, ctx_feats = features_of(key, run.pair)
                    prelim = scorer.score(own_feats, ctx_feats, config.ai_logit_midpoint, config.ai_logit_slope)
                    if prelim is not None and prelim.prob >= config.sentence_drilldown_min_prob:
                        suspects.append(para)
                run_sentence_drilldown(suspects, observer, tokenizer, config, config.exclude_quotes)

            run = run_signal_extraction(unit_texts, config, device_str, calib=calib, while_loaded=_while_loaded)
            if run.pair_ok:
                neural_layers["binoculars"] = neural_layers["fastdetect"] = True
                observer_name = (config.bino_observer_model or MODEL_BINOCULARS_OBSERVER).split("/")[-1]
                active_models.extend([f"Binoculars ({observer_name})", f"Fast-DetectGPT ({observer_name} + Instruct)"])
            if run.extra_ok:
                neural_layers["extra_scorer"] = True
                active_models.append(f"Fast-DetectGPT ({run.extra_model.split('/')[-1]})")

            if calib and run.calib and config.auto_calibrate and scorer.models:
                logits: List[Optional[float]] = []
                labels: List[int] = []
                for (text, label), sig in zip(calib, run.calib):
                    score = scorer.score({**sig, "stylo": stylo_full(text)[0]} if sig else {}, None)
                    if score is not None:
                        logits.append(score.logit)
                        labels.append(label)
                auto_calibrate_scorer(config, logits, labels, report)
    active_models.append(stylo_label)

    def signals_of(run: SignalRun) -> Dict[str, Dict[str, float]]:
        merged: Dict[str, Dict[str, float]] = {}
        for text, sig in run.pair.items():
            merged[text] = _merge_signals(sig, run.extra.get(text))
        return merged

    all_signals = signals_of(run)

    # Gán điểm đoạn văn + tổng hợp lên cấp Trang
    for page in valid_pages:
        for para in page.paragraphs:
            key = (page.page_num, para.para_index)
            own = own_texts[key]
            own_feats, ctx_feats = features_of(key, all_signals)
            own_sig = {name: value for name, value in own_feats.items() if name != "stylo"}
            stylo_prob, burst, ttr, cliche_hits, cliches = stylo_full(own)
            para.bino_raw_score = own_sig.get("xppl")
            para.fastdetect_raw_score = own_sig.get("fd_base")
            para.bino_ai_prob, para.fastdetect_ai_prob = layer_probs(own_sig, config)
            para.burstiness_std, para.ttr_value = burst, ttr
            para.cliche_hits, para.matched_cliches = cliche_hits, cliches

            score: Optional[AIScore] = None
            if run.pair_ok:
                if config.mock_ai:
                    block_text = " ".join(blocks[i].text for i in para_blocks.get(key, []))
                    score = _mock_score(own if key in own_units else "", block_text)
                else:
                    score = scorer.score(
                        own_feats or None, ctx_feats or None, config.ai_logit_midpoint, config.ai_logit_slope
                    )
            ctx_indices = para_blocks.get(key, [])
            if score is None:
                para.ai_level = "insufficient"
                para.ensemble_ai_prob = 0.0
                para.stylometry_ai_prob = stylo_prob
                para.confidence = "low"
                para.confidence_reasons.append("Không có tín hiệu neural; không đủ căn cứ chấm AI")
            else:
                para.ensemble_ai_prob = score.prob
                para.ai_pattern = score.pattern
                para.context_word_count = sum(blocks[i].words for i in ctx_indices)
                # Đoạn ngắn: lấy điểm văn phong theo khối (đủ dài cho mô hình hiệu chuẩn).
                para.stylometry_ai_prob = (
                    own_feats["stylo"] if "stylo" in own_feats
                    else ctx_feats.get("stylo", stylo_prob)
                )
                para.ai_level = level_from_prob(score.prob, config.ai_high_threshold, config.ai_medium_threshold)
                if score.pattern.startswith("ctx"):
                    para.confidence = "low"
                    para.confidence_reasons.append("Đoạn quá ngắn để chấm riêng: điểm lấy theo khối ngữ cảnh")
            para.active_models = sum(
                1 for value in (para.bino_ai_prob, para.fastdetect_ai_prob, para.stylometry_ai_prob)
                if value is not None
            )
            para.model_votes = sum(
                1 for value, threshold in (
                    (para.bino_ai_prob, 60.0), (para.fastdetect_ai_prob, 60.0), (para.stylometry_ai_prob, 70.0),
                )
                if value is not None and value >= threshold
            )
            para.ai_level = _finalize_level(para.ai_level, para.confidence, config)
            para.edit_suggestions = build_edit_suggestions(para)

        page.bino_raw_score = _weighted_avg([(pa.bino_raw_score, pa.effective_word_count) for pa in page.paragraphs], 4)
        page.fastdetect_raw_score = _weighted_avg(
            [(pa.fastdetect_raw_score, pa.effective_word_count) for pa in page.paragraphs], 4
        )
        page.burstiness_std = _weighted_avg([(pa.burstiness_std, pa.effective_word_count) for pa in page.paragraphs], 2) or 0.0
        page.ttr_value = _weighted_avg([(pa.ttr_value, pa.effective_word_count) for pa in page.paragraphs], 3) or 0.0
        page.cliche_hits = sum(pa.cliche_hits for pa in page.paragraphs)

        # Trung bình có trọng số XÁC SUẤT của các đoạn đã chấm (đoạn tin cậy thấp giảm nửa trọng số).
        scored = [
            (pa, pa.effective_word_count * (0.5 if pa.confidence == "low" else 1.0))
            for pa in page.paragraphs
            if pa.ai_level != "insufficient" and pa.effective_word_count > 0
        ]
        page.stylometry_ai_prob = _weighted_prob([(pa.stylometry_ai_prob, w) for pa, w in scored], 1)
        page.ensemble_ai_prob = _weighted_prob([(pa.ensemble_ai_prob, w) for pa, w in scored], 1) or 0.0
        page.active_models = len(scored)
        page.model_votes = sum(1 for pa, _ in scored if pa.ai_level in ("high", "medium"))
        page.ai_level = (
            page_level_from_probs(
                [pa.ensemble_ai_prob for pa, _ in scored],
                [w for _, w in scored],
                config.ai_high_threshold,
                config.ai_medium_threshold,
            )
            if scored
            else "insufficient"
        )
        confidences = [pa.confidence for pa in page.paragraphs]
        page.confidence = (
            "low" if confidences and all(c == "low" for c in confidences)
            else "high" if "high" in confidences
            else "medium"
        )
        if scored and neural_layers["binoculars"] is False:
            # Chỉ còn heuristic văn phong (không PyTorch/model): không đủ căn cứ chấm điểm AI.
            page.ai_level = "insufficient"
            page.confidence = "low"
        page.ai_level = _finalize_level(page.ai_level, page.confidence, config)

    if config.auto_calibrate and report.get("scorer"):
        summary_line = format_calibration_report(report)
        if summary_line:
            print(f"🎯 Tự hiệu chuẩn trên mẫu tiếng Việt có nhãn: {summary_line}")

    _publish()
    return active_models, run.extra_model
