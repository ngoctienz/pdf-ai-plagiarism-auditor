"""Điều phối 3 lớp phát hiện AI tiếng Việt & tổng hợp có trọng số lên cấp trang."""

from __future__ import annotations

import hashlib
import os
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from ..constants import SENTENCE_SPLIT_RE, VN_AI_CLICHES
from ..models import AuditConfig, PageResult, ParagraphResult, SentenceScore
from ..runtime import cleanup_vram, ensure_safe_hf_cache, resolve_device
from ..text_utils import analysis_text, count_words, text_confidence
from .binoculars_layer import run_binoculars_layer
from .calibration import compute_ensemble_from_probs, compute_ensemble_metrics
from .fastdetect_layer import run_fast_detect_and_sentence_layer
from .stylometry_layer import build_edit_suggestions, compute_stylometry_vn, get_vietnamese_tokenizer


def run_mock_neural_ai(
    para_items: List[Tuple[ParagraphResult, str]],
    config: AuditConfig,
) -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], float]]:
    """Chế độ giả lập nhanh Lớp 1 & Lớp 2 để kiểm thử không cần GPU hay tải model."""
    bino_scores: Dict[Tuple[int, int], float] = {}
    fd_scores: Dict[Tuple[int, int], float] = {}
    for para, text in tqdm(para_items, desc="AI Neural Mock (Test Mode)", unit="đoạn"):
        key = (para.page_num, para.para_index)
        low = text.lower()
        hits = sum(1 for c in VN_AI_CLICHES if c in low)
        h = int(hashlib.md5(text[:120].encode("utf-8")).hexdigest()[:6], 16) / 0xFFFFFF
        if hits >= 3:
            bino_scores[key] = round(0.79 + 0.04 * h, 4)
            fd_scores[key] = round(2.35 + 0.55 * h, 4)
            if config.enable_sentence_drilldown:
                sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if count_words(s) >= 8]
                if sents:
                    para.flagged_sentences = [SentenceScore(text=sents[0], ai_prob=86.5)]
        elif hits == 2:
            bino_scores[key] = round(0.88 + 0.03 * h, 4)
            fd_scores[key] = round(1.55 + 0.30 * h, 4)
            if config.enable_sentence_drilldown:
                sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if count_words(s) >= 8]
                if sents:
                    para.flagged_sentences = [SentenceScore(text=sents[0], ai_prob=67.0)]
        else:
            bino_scores[key] = round(0.99 + 0.12 * h, 4)
            fd_scores[key] = round(0.10 + 0.60 * h, 4)
    return bino_scores, fd_scores


def _weighted_avg(vals: List[Tuple[Optional[float], int]], digits: int = 1) -> Optional[float]:
    valid = [(v, w) for v, w in vals if v is not None and w > 0]
    if not valid:
        return None
    return round(sum(v * w for v, w in valid) / max(1, sum(w for _, w in valid)), digits)


def _finalize_level(level: str, confidence: str, config: AuditConfig) -> str:
    """Hạ mức cảnh báo theo độ tin cậy của đoạn.

    - Đoạn tin cậy thấp mặc định -> 'insufficient' (không đủ căn cứ).
    - Ở chế độ `screening` (allow_low_confidence_medium=True): đoạn tin cậy thấp
      được phép lên mức vàng (medium) để không bỏ sót, nhưng KHÔNG BAO GIỜ lên đỏ.
    """
    if confidence != "low":
        return level
    if config.allow_low_confidence_medium and level in ("medium", "high"):
        return "medium"
    return "insufficient"


def _apply_sentence_signal(para: ParagraphResult, config: AuditConfig) -> None:
    """Tín hiệu cấp câu thử nghiệm (tắt mặc định): trộn nhẹ xác suất ensemble với
    trung bình câu, và cho phép nâng đoạn từ 'low' lên 'medium' khi đa số câu đã
    được chấm là nghi AI mạnh (bắt đoạn trộn người + AI). Không bao giờ nâng lên đỏ.
    """
    if not config.use_sentence_signal or para.sentence_ai_mean is None:
        return
    if para.ai_level != "low":
        return
    w_s = max(0.0, min(1.0, config.sentence_signal_weight))
    para.ensemble_ai_prob = round((1.0 - w_s) * para.ensemble_ai_prob + w_s * para.sentence_ai_mean, 1)
    if para.ensemble_ai_prob >= config.ai_medium_threshold or (
        (para.sentence_ai_max or 0.0) >= 75.0 and (para.sentence_ai_ratio_high or 0.0) >= 0.5
    ):
        para.ai_level = "medium"


def _weighted_prob(vals: List[Tuple[Optional[float], float]], digits: int = 1) -> Optional[float]:
    """Trung bình có trọng số của các xác suất đã hiệu chuẩn; bỏ qua giá trị None."""
    valid = [(v, w) for v, w in vals if v is not None and w > 0]
    if not valid:
        return None
    return round(sum(v * w for v, w in valid) / sum(w for _, w in valid), digits)


def run_ai_detectors(pages: List[PageResult], config: AuditConfig) -> Tuple[List[str], str]:
    """
    Chạy tuần tự 3 lớp AI trên cấp đoạn văn (tiết kiệm ~25% thời gian GPU),
    sau đó tổng hợp điểm cấp trang theo trung bình có trọng số số từ.
    """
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
        return [], "skipped"

    valid_pages = [p for p in pages if p.is_valid and p.paragraphs]
    if not valid_pages:
        return [], "skipped"

    # Che trích dẫn/tham chiếu (nếu bật) trước khi chấm AI ở cả 3 lớp.
    own_texts: Dict[Tuple[int, int], str] = {}
    for p in valid_pages:
        for para in p.paragraphs:
            text = analysis_text(para.text, config.exclude_quotes)
            own_texts[(p.page_num, para.para_index)] = text
            para.effective_word_count = count_words(text)
            para.confidence, para.confidence_reasons = text_confidence(text)

    # Phân phạm vi chấm cho 2 lớp neural (rõ ràng, hạn chế pha loãng đoạn kề):
    # - Đoạn đã bị che trích dẫn (< 10 từ hiệu dụng): giữ tách riêng, không mượn điểm kề.
    # - Lớp 2 (Fast-DetectGPT): luôn chấm đúng token của CHÍNH ĐOẠN VĂN, chỉ mượn
    #   đuôi đoạn trước làm tiền tố (`prefix_contexts`) khi đoạn < 90 từ hiệu dụng.
    # - Lớp 1 (Binoculars, API chấm nguyên chuỗi): chấm riêng `own_text` cho mọi đoạn
    #   >= 50 từ hiệu dụng; chỉ ghép ngữ cảnh kề khi đoạn quá ngắn (10..49 từ, vốn đã
    #   gắn `confidence="low"` nên không thể lên cờ đỏ).
    # - Shrinkage xác suất LUÔN dùng độ dài hiệu dụng thật của chính đoạn (`para.effective_word_count`).
    window_words: Dict[Tuple[int, int], int] = {}
    prefix_contexts: Dict[Tuple[int, int], Tuple[str, str]] = {}
    para_items: List[Tuple[ParagraphResult, str]] = []
    for p in valid_pages:
        groups: List[List[ParagraphResult]] = []
        current: List[ParagraphResult] = []
        current_words = 0
        prev_own_text = ""
        for para in p.paragraphs:
            k = (p.page_num, para.para_index)
            own = own_texts[k]
            if 10 <= para.effective_word_count < 90 and prev_own_text:
                tail_words = prev_own_text.split()[-90:]
                prefix_contexts[k] = (" ".join(tail_words), own[: config.max_para_chars])
            if para.effective_word_count >= 15:
                prev_own_text = own

            # Đoạn rỗng sau khi che trích dẫn -> đứng riêng, không gộp vào nhóm kề
            if para.effective_word_count < 10:
                if current:
                    groups.append(current)
                    current, current_words = [], 0
                groups.append([para])
                continue

            # Đoạn >= 50 từ hiệu dụng chấm độc lập để không pha loãng AI/Người giữa các đoạn
            if para.effective_word_count >= 50:
                if current:
                    groups.append(current)
                    current, current_words = [], 0
                groups.append([para])
                continue

            current.append(para)
            current_words += para.effective_word_count
            if current_words >= 120:
                groups.append(current)
                current, current_words = [], 0
        if current:
            groups.append(current)
        for group in groups:
            window = " ".join(own_texts[(p.page_num, pa.para_index)] for pa in group).strip()
            window = window[: config.max_para_chars]
            w_words = count_words(window)
            for pa in group:
                window_words[(p.page_num, pa.para_index)] = w_words
                para_items.append((pa, window))
    print(f"\n🔍 Chấm điểm AI 3 lớp tiếng Việt trên {len(para_items)} đoạn văn ({len(valid_pages)} trang hợp lệ)...")

    active_models: List[str] = []
    bino_scores: Dict[Tuple[int, int], float] = {}
    bino_probs_map: Dict[Tuple[int, int], float] = {}
    fd_scores: Dict[Tuple[int, int], float] = {}
    fd_model_used = "unavailable"

    if config.mock_ai:
        bino_scores, fd_scores = run_mock_neural_ai(para_items, config)
        fd_model_used = "SeaLLMs-v3-1.5B (Mock)"
        active_models.extend(["Binoculars Qwen2.5-1.5B (Mock)", "Fast-DetectGPT SeaLLMs-v3 (Mock)"])
    else:
        try:
            import torch
        except ImportError:
            # Cài đặt tối thiểu (không PyTorch): hạ xuống Stylometry thay vì crash.
            print(
                "⚠️  Chưa cài PyTorch -> bỏ qua Lớp 1 & 2 (neural), "
                "chỉ chấm Stylometry. Cài bản đầy đủ: pip install -e \".[full]\""
            )
            torch = None  # type: ignore[assignment]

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

            # Lớp 1: Binoculars
            bino_scores, bino_probs_map, bino_ok = run_binoculars_layer(para_items, config, device_str)
            if bino_ok:
                active_models.append("Binoculars (Qwen2.5-1.5B)")

            # Lớp 2: Fast-DetectGPT + Soi cấp câu (có prefix context chống pha loãng đoạn ngắn)
            try:
                fd_scores, fd_model_used = run_fast_detect_and_sentence_layer(
                    para_items, bino_probs_map, config, device_str, prefix_contexts=prefix_contexts
                )
                if fd_scores:
                    active_models.append(f"Fast-DetectGPT ({fd_model_used.split('/')[-1]})")
            except Exception as exc:
                print(f"⚠️  Lỗi Lớp 2 (Fast-DetectGPT): {exc}")

    # Lớp 3: Stylometry tiếng Việt (0 GB VRAM)
    tokenize_fn, stylo_label = get_vietnamese_tokenizer()
    stylo_scores: Dict[Tuple[int, int], Tuple[float, float, float, int, List[str]]] = {}
    for para, window in tqdm(para_items, desc=f"Lớp 3 [{stylo_label}]", unit="đoạn"):
        own = own_texts[(para.page_num, para.para_index)]
        sp, sb, st, sc_hits, cliches = compute_stylometry_vn(own, tokenize_fn)
        if para.effective_word_count < 90 <= window_words[(para.page_num, para.para_index)]:
            # Đoạn ngắn: lấy điểm văn phong theo cửa sổ (đủ dài cho mô hình
            # hiệu chuẩn), nhưng cụm AI/gợi ý vẫn theo chính đoạn văn.
            sp = compute_stylometry_vn(window, tokenize_fn)[0]
        stylo_scores[(para.page_num, para.para_index)] = (sp, sb, st, sc_hits, cliches)
    active_models.append(stylo_label)

    # Gán điểm đoạn văn + tổng hợp có trọng số lên cấp Trang
    for p in valid_pages:
        for para in p.paragraphs:
            k = (p.page_num, para.para_index)
            para.bino_raw_score = bino_scores.get(k)
            para.fastdetect_raw_score = fd_scores.get(k)
            sp, sb, st, sc_hits, cliches = stylo_scores.get(k, (0.0, 0.0, 0.0, 0, []))
            para.stylometry_ai_prob = sp
            para.burstiness_std = sb
            para.ttr_value = st
            para.cliche_hits = sc_hits
            para.matched_cliches = cliches

            (
                para.bino_ai_prob,
                para.fastdetect_ai_prob,
                para.ensemble_ai_prob,
                para.model_votes,
                para.active_models,
                para.ai_level,
            ) = compute_ensemble_metrics(
                para.bino_raw_score,
                para.fastdetect_raw_score,
                para.stylometry_ai_prob,
                config,
                effective_words=min(
                    para.effective_word_count,
                    window_words.get(k, para.effective_word_count),
                ),
            )
            if para.active_models < 3 and (para.bino_ai_prob is None or para.fastdetect_ai_prob is None):
                para.confidence = "low"
                para.confidence_reasons.append("Chưa đủ hai lớp neural; kết quả AI chỉ mang tính tham khảo")
            _apply_sentence_signal(para, config)
            para.ai_level = _finalize_level(para.ai_level, para.confidence, config)
            para.edit_suggestions = build_edit_suggestions(para)

        p.bino_raw_score = _weighted_avg([(pa.bino_raw_score, pa.effective_word_count) for pa in p.paragraphs], 4)
        p.fastdetect_raw_score = _weighted_avg([(pa.fastdetect_raw_score, pa.effective_word_count) for pa in p.paragraphs], 4)
        p.burstiness_std = _weighted_avg([(pa.burstiness_std, pa.effective_word_count) for pa in p.paragraphs], 2) or 0.0
        p.ttr_value = _weighted_avg([(pa.ttr_value, pa.effective_word_count) for pa in p.paragraphs], 3) or 0.0
        p.cliche_hits = sum(pa.cliche_hits for pa in p.paragraphs)

        # Tổng hợp cấp trang = trung bình có trọng số XÁC SUẤT ĐÃ HIỆU CHUẨN của từng đoạn
        # (đoạn độ tin cậy thấp giảm nửa trọng số như KPI tổng). Không chuyển ngược điểm thô
        # trung bình rồi hiệu chuẩn lại theo tổng số từ trang — làm vậy sẽ khử mất shrinkage
        # của các đoạn ngắn và thổi phồng điểm AI cấp trang.
        para_weights = [
            (pa, pa.effective_word_count * (0.5 if pa.confidence == "low" else 1.0))
            for pa in p.paragraphs
            if pa.effective_word_count > 0
        ]
        page_bino_prob = _weighted_prob([(pa.bino_ai_prob, w) for pa, w in para_weights], 1)
        page_fd_prob = _weighted_prob([(pa.fastdetect_ai_prob, w) for pa, w in para_weights], 1)
        page_stylo_prob = _weighted_prob([(pa.stylometry_ai_prob, w) for pa, w in para_weights], 1)
        p.stylometry_ai_prob = page_stylo_prob
        (
            p.bino_ai_prob,
            p.fastdetect_ai_prob,
            p.ensemble_ai_prob,
            p.model_votes,
            p.active_models,
            p.ai_level,
        ) = compute_ensemble_from_probs(page_bino_prob, page_fd_prob, page_stylo_prob, config)
        confidences = [pa.confidence for pa in p.paragraphs]
        p.confidence = (
            "low" if confidences and all(c == "low" for c in confidences)
            else "high" if "high" in confidences else "medium"
        )
        p.ai_level = _finalize_level(p.ai_level, p.confidence, config)
        if any(
            pa.effective_word_count > 0
            and (pa.bino_ai_prob is None or pa.fastdetect_ai_prob is None)
            for pa in p.paragraphs
        ):
            p.ai_level = "insufficient"
            p.confidence = "low"

    return active_models, fd_model_used
