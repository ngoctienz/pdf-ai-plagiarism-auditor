"""Lớp 2: Fast-DetectGPT chuẩn hóa cửa sổ 128 token + soi chi tiết cấp câu."""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from ..constants import (
    MODEL_FASTDETECT_FALLBACK,
    MODEL_FASTDETECT_PRIMARY,
    MODEL_REVISIONS,
    SENTENCE_SPLIT_RE,
    VN_AI_CLICHES,
)
from ..models import AuditConfig, ParagraphResult, SentenceScore
from ..runtime import cleanup_vram, purge_hf_model_cache
from ..text_utils import analysis_text, count_words
from .calibration import fastdetect_score_to_prob


def aggregate_window_scores(scores: List[float], agg: str = "mean") -> float:
    """Gộp điểm các cửa sổ 128 token (pure Python, dễ kiểm thử).

    - mean: trung bình (mặc định, đã hiệu chuẩn).
    - p75 : bách phân vị 75 — giảm pha loãng khi chỉ một phần đoạn là AI.
    - max : cửa sổ AI mạnh nhất.
    """
    vals = [float(s) for s in scores if math.isfinite(float(s))]
    if not vals:
        return 0.0
    if agg == "mean":
        return float(np.mean(vals))
    if agg == "max":
        return float(np.max(vals))
    if agg == "p75":
        return float(np.percentile(vals, 75))
    raise ValueError(f"agg không hỗ trợ: {agg}")


def compute_fast_detect_gpt_windowed(
    logits: Any,
    labels: Any,
    window_tokens: int = 128,
    agg: str = "mean",
) -> float:
    """
    Fast-DetectGPT giải tích có chuẩn hóa cửa sổ độ dài (mặc định 128 token):
    Loại bỏ sai lệch tăng theo sqrt(L) giữa đoạn ngắn và đoạn dài.
    `agg` chọn cách gộp điểm các cửa sổ: mean | p75 | max.
    """
    import torch

    logits_f32 = logits.float()
    labels_idx = labels.unsqueeze(-1) if labels.ndim == logits_f32.ndim - 1 else labels

    lprobs = torch.log_softmax(logits_f32, dim=-1)
    probs = torch.softmax(logits_f32, dim=-1)

    ll = lprobs.gather(dim=-1, index=labels_idx).squeeze(-1).squeeze(0)  # (seq_len,)
    mu = (probs * lprobs).sum(dim=-1).squeeze(0)
    var = torch.clamp((probs * torch.square(lprobs)).sum(dim=-1).squeeze(0) - torch.square(mu), min=1e-8)

    seq_len = int(ll.shape[0])
    if seq_len < 6:
        return 0.0

    if seq_len <= window_tokens:
        raw_d = float((ll.sum() - mu.sum()) / torch.clamp(var.sum(), min=1e-8).sqrt())
        # Chuẩn hóa mềm (sàn 48 token) để văn/câu ngắn không bị khuếch đại nhiễu.
        norm_d = raw_d * math.sqrt(window_tokens / max(48.0, float(seq_len)))
        return round(norm_d, 4) if math.isfinite(norm_d) else 0.0

    stride = max(32, int(window_tokens * 0.75))
    win_scores: List[float] = []
    for start in range(0, seq_len - window_tokens + 1, stride):
        end = start + window_tokens
        d_w = float((ll[start:end].sum() - mu[start:end].sum()) / torch.clamp(var[start:end].sum(), min=1e-8).sqrt())
        if math.isfinite(d_w):
            win_scores.append(d_w)

    if (seq_len - window_tokens) % stride > 32:
        d_tail = float(
            (ll[-window_tokens:].sum() - mu[-window_tokens:].sum())
            / torch.clamp(var[-window_tokens:].sum(), min=1e-8).sqrt()
        )
        if math.isfinite(d_tail):
            win_scores.append(d_tail)

    return round(aggregate_window_scores(win_scores, agg), 4) if win_scores else 0.0


def load_fastdetect_model(device_str: str) -> Tuple[Any, Any, str]:
    """Nạp mô hình Lớp 2 (SeaLLMs-v3-1.5B, fallback Qwen2.5-3B) với cơ chế tự phục hồi cache."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float16 if device_str == "cuda" else torch.float32
    candidates = [MODEL_FASTDETECT_PRIMARY, MODEL_FASTDETECT_FALLBACK]
    last_error: Optional[Exception] = None

    for model_name in candidates:
        for attempt in (1, 2):
            model, tokenizer = None, None
            try:
                tag = "" if attempt == 1 else " [Thử tải lại sạch, tắt Xet]"
                print(
                    f"\n▶ Đang nạp Lớp 2 [Fast-DetectGPT chuẩn hóa cửa sổ]: "
                    f"{model_name} (fp16, device={device_str}){tag}..."
                )
                dl_kw: Dict[str, Any] = {"force_download": True} if attempt == 2 else {}
                rev = MODEL_REVISIONS.get(model_name)
                if rev:
                    dl_kw["revision"] = rev
                tokenizer = AutoTokenizer.from_pretrained(model_name, **dl_kw)
                cfg = AutoConfig.from_pretrained(model_name, **dl_kw)
                load_kwargs: Dict[str, Any] = {"config": cfg, "low_cpu_mem_usage": True, **dl_kw}
                if device_str == "cuda":
                    load_kwargs["device_map"] = {"": 0}
                try:
                    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **load_kwargs)
                except TypeError:
                    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, **load_kwargs)
                model.eval()
                if device_str == "cpu":
                    model.to("cpu")

                probe = tokenizer(
                    "Hệ thống đánh giá chất lượng văn bản tiếng Việt.",
                    return_tensors="pt",
                    truncation=True,
                    max_length=64,
                )
                probe_ids = probe["input_ids"].to(next(model.parameters()).device)
                with torch.inference_mode():
                    out = model(input_ids=probe_ids, use_cache=False)
                    _ = compute_fast_detect_gpt_windowed(out.logits[:, :-1, :], probe_ids[:, 1:], 128)
                print(f"   ✅ Sẵn sàng Lớp 2: {model_name}")
                return model, tokenizer, model_name
            except Exception as exc:
                last_error = exc
                print(f"   ⚠️ Không thể nạp {model_name} (lần {attempt}: {type(exc).__name__}: {exc}).")
                if model is not None:
                    del model
                if tokenizer is not None:
                    del tokenizer
                cleanup_vram(f"Rollback {model_name}")
                if attempt == 1 and ("header" in str(exc).lower() or "safetensor" in type(exc).__name__.lower()):
                    os.environ["HF_HUB_DISABLE_XET"] = "1"
                    purge_hf_model_cache(model_name)
                    continue
                break

    raise RuntimeError(f"Không nạp được mô hình Lớp 2: {last_error}")


def run_fast_detect_and_sentence_layer(
    para_items: List[Tuple[ParagraphResult, str]],
    bino_probs_by_para: Dict[Tuple[int, int], float],
    config: AuditConfig,
    device_str: str,
    prefix_contexts: Optional[Dict[Tuple[int, int], Tuple[str, str]]] = None,
) -> Tuple[Dict[Tuple[int, int], float], str]:
    """
    Chạy Lớp 2 (Fast-DetectGPT chuẩn hóa độ dài 128 token) cho toàn bộ đoạn văn,
    và ngay khi model còn trong VRAM, soi chi tiết cấp Câu cho các đoạn có dấu hiệu AI.

    Khi có `prefix_contexts` (ngữ cảnh đứng trước đoạn ngắn), mô hình chạy forward qua
    `prefix + own_text` để ổn định phân phối xác suất đầu đoạn, nhưng CHỈ tính điểm trên
    đúng phần token của `own_text` (không bị pha loãng bởi đoạn kề bên).
    """
    import torch

    scores: Dict[Tuple[int, int], float] = {}
    _cache: Dict[str, float] = {}
    model, tokenizer, model_used = None, None, "unavailable"
    try:
        model, tokenizer, model_used = load_fastdetect_model(device_str)
        model_device = next(model.parameters()).device

        with torch.inference_mode():
            for para, text in tqdm(
                para_items, desc=f"Lớp 2 [Fast-DetectGPT: {model_used.split('/')[-1]}]", unit="đoạn"
            ):
                key = (para.page_num, para.para_index)
                ctx_pair = prefix_contexts.get(key) if prefix_contexts else None
                cache_key = f"CTX::{ctx_pair[0]}|||{ctx_pair[1]}" if ctx_pair else text
                if cache_key in _cache:
                    scores[key] = _cache[cache_key]
                    continue

                if ctx_pair and ctx_pair[0] and ctx_pair[1]:
                    prefix_txt, own_txt = ctx_pair
                    own_ids = tokenizer(
                        own_txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=320
                    )["input_ids"]
                    max_prefix = max(0, config.fastdetect_max_tokens - int(own_ids.shape[1]) - 4)
                    pref_ids = (
                        tokenizer(
                            prefix_txt + "\n\n",
                            return_tensors="pt",
                            truncation=True,
                            max_length=max_prefix,
                        )["input_ids"]
                        if max_prefix >= 16
                        else torch.empty((1, 0), dtype=own_ids.dtype)
                    )
                    ctx_len = int(pref_ids.shape[1])
                    input_ids = torch.cat([pref_ids, own_ids], dim=1).to(model_device)
                    if int(own_ids.shape[1]) < 8 or int(input_ids.shape[1]) < 10:
                        scores[key] = 0.0
                        continue
                    try:
                        out = model(input_ids=input_ids, use_cache=False)
                        start_idx = max(0, ctx_len - 1) if ctx_len > 0 else 0
                        lbl_start = ctx_len if ctx_len > 0 else 1
                        scores[key] = compute_fast_detect_gpt_windowed(
                            out.logits[:, start_idx:-1, :],
                            input_ids[:, lbl_start:],
                            config.fastdetect_window_tokens,
                            config.fastdetect_window_agg,
                        )
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower() and device_str == "cuda":
                            torch.cuda.empty_cache()
                            short_ids = own_ids[:, :256].to(model_device)
                            out = model(input_ids=short_ids, use_cache=False)
                            scores[key] = compute_fast_detect_gpt_windowed(
                                out.logits[:, :-1, :],
                                short_ids[:, 1:],
                                config.fastdetect_window_tokens,
                                config.fastdetect_window_agg,
                            )
                        else:
                            raise
                    _cache[cache_key] = scores[key]
                    continue

                enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=config.fastdetect_max_tokens)
                input_ids = enc["input_ids"].to(model_device)
                if input_ids.shape[1] < 8:
                    scores[key] = 0.0
                    continue
                try:
                    out = model(input_ids=input_ids, use_cache=False)
                    scores[key] = compute_fast_detect_gpt_windowed(
                        out.logits[:, :-1, :],
                        input_ids[:, 1:],
                        config.fastdetect_window_tokens,
                        config.fastdetect_window_agg,
                    )
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and device_str == "cuda":
                        torch.cuda.empty_cache()
                        short_ids = input_ids[:, :256]
                        out = model(input_ids=short_ids, use_cache=False)
                        scores[key] = compute_fast_detect_gpt_windowed(
                            out.logits[:, :-1, :],
                            short_ids[:, 1:],
                            config.fastdetect_window_tokens,
                            config.fastdetect_window_agg,
                        )
                    else:
                        raise
                _cache[cache_key] = scores[key]

            # Soi chi tiết cấp Câu (Sentence-level) cho các đoạn có khả năng AI >= 55%
            if config.enable_sentence_drilldown:
                drill_min = config.sentence_drilldown_min_prob
                suspect_paras = [
                    para
                    for para, _ in para_items
                    if bino_probs_by_para.get((para.page_num, para.para_index), 0.0) >= drill_min
                    or fastdetect_score_to_prob(
                        scores.get((para.page_num, para.para_index), 0.0),
                        config.fastdetect_midpoint,
                        config.fastdetect_slope,
                    )
                    >= drill_min
                ]
                if suspect_paras:
                    for para in tqdm(suspect_paras, desc="Soi chi tiết cấp Câu (đoạn nghi AI)", unit="đoạn"):
                        scan = analysis_text(para.text, config.exclude_quotes)
                        sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(scan) if count_words(s) >= 12]
                        scored_sents: List[SentenceScore] = []
                        all_sent_probs: List[float] = []
                        for s in sents:
                            enc_s = tokenizer(s, return_tensors="pt", truncation=True, max_length=192)
                            s_ids = enc_s["input_ids"].to(model_device)
                            if s_ids.shape[1] < 8:
                                continue
                            out_s = model(input_ids=s_ids, use_cache=False)
                            d_s = compute_fast_detect_gpt_windowed(out_s.logits[:, :-1, :], s_ids[:, 1:], 128)
                            # Câu đơn lẻ rất nhiễu: dùng midpoint cao hơn cấp đoạn.
                            p_s = fastdetect_score_to_prob(d_s, config.fastdetect_midpoint + 0.35, config.fastdetect_slope)
                            if any(c in s.lower() for c in VN_AI_CLICHES):
                                p_s = min(99.0, round(p_s + 4.0, 1))
                            all_sent_probs.append(p_s)
                            if p_s >= 65.0:
                                scored_sents.append(SentenceScore(text=s, ai_prob=p_s))
                        if all_sent_probs:
                            para.sentence_ai_mean = round(float(np.mean(all_sent_probs)), 1)
                            para.sentence_ai_max = round(float(np.max(all_sent_probs)), 1)
                            para.sentence_ai_ratio_high = round(
                                sum(1 for p in all_sent_probs if p >= 65.0) / len(all_sent_probs), 3
                            )
                        scored_sents.sort(key=lambda x: x.ai_prob, reverse=True)
                        para.flagged_sentences = scored_sents[:3]
    finally:
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        cleanup_vram(f"Lớp 2 [Fast-DetectGPT: {model_used}]")

    return scores, model_used
