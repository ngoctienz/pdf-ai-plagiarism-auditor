"""Trích xuất tín hiệu AI từ các đơn vị văn bản (đoạn văn, khối ngữ cảnh) bằng model ngôn ngữ.

Một lượt forward dùng chung cho cả Binoculars lẫn Fast-DetectGPT trên cặp model cùng họ
(base = observer, instruct = performer):

  - `xppl`    : PPL(performer) / X-PPL(observer ‖ performer) — Hans et al., ICML 2024; thấp = AI.
  - `llr`     : LL(observer) / LL(performer) — tỉ lệ log-likelihood base/instruct; cao = AI.
  - `fd_base` : Fast-DetectGPT (Bao et al., ICLR 2024) trên model base; cao = AI.
  - `fd_ins`  : Fast-DetectGPT trên model instruct; cao = AI.
  - `fd_sea`  : Fast-DetectGPT trên model chấm phụ (SeaLLMs-v3-1.5B), nạp tuần tự sau cặp model chính.

Công thức Binoculars được cài đúng theo mã gốc của tác giả (commit c8ae2f90): PPL là
cross-entropy trung bình của performer với các token 1..T-1; X-PPL là cross-entropy trung bình
giữa phân phối của observer và của performer trên tất cả T vị trí. So với gói gốc, logits được
log-softmax theo khối 64 vị trí (không giữ cả ma trận T × 150k) và model nạp thẳng fp16.
"""

from __future__ import annotations

import gc
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from tqdm import tqdm

from ..constants import MODEL_FASTDETECT_PRIMARY, SENTENCE_SPLIT_RE
from ..models import AuditConfig, ParagraphResult, SentenceScore
from ..text_utils import count_words
from .binoculars_layer import _decoder, _lm_head, load_causal_lm
from .calibration import fastdetect_score_to_prob
from .fastdetect_layer import fast_detect_from_token_stats

_LOGIT_CHUNK = 64


def pair_signals(
    observer: Any,
    performer: Any,
    tokenizer: Any,
    text: str,
    device: Any,
    max_tokens: int = 512,
    window_tokens: int = 128,
    chunk: int = _LOGIT_CHUNK,
) -> Dict[str, float]:
    """Tín hiệu Binoculars + Fast-DetectGPT của một văn bản (rỗng nếu quá ngắn hoặc số học lỗi)."""
    import torch

    ids = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=max_tokens, return_token_type_ids=False
    )["input_ids"].to(device)
    n_tok = int(ids.shape[1])
    if n_tok < 8:
        return {}
    head_obs, head_perf = _lm_head(observer), _lm_head(performer)
    n_tgt = n_tok - 1
    ll = {0: torch.zeros(n_tgt, device=device), 1: torch.zeros(n_tgt, device=device)}
    mu = {0: torch.zeros(n_tgt, device=device), 1: torch.zeros(n_tgt, device=device)}
    var = {0: torch.zeros(n_tgt, device=device), 1: torch.zeros(n_tgt, device=device)}
    xppl_sum = 0.0
    with torch.inference_mode():
        h_obs = _decoder(observer)(input_ids=ids, use_cache=False).last_hidden_state
        h_perf = _decoder(performer)(input_ids=ids, use_cache=False).last_hidden_state
        for s in range(0, n_tok, chunk):
            e = min(n_tok, s + chunk)
            lp_obs = torch.log_softmax(head_obs(h_obs[0, s:e]).float(), dim=-1)
            lp_perf = torch.log_softmax(head_perf(h_perf[0, s:e]).float(), dim=-1)
            p_obs = lp_obs.exp()
            # X-PPL: entropy chéo giữa phân phối của observer và của performer tại mọi vị trí.
            xppl_sum += float((p_obs * lp_perf).sum().item()) * -1.0
            # Hàng t dự đoán token t+1: hàng cuối chuỗi không có token để dự đoán.
            k = e - s - (1 if e == n_tok else 0)
            if k > 0:
                tgt = ids[0, s + 1 : s + 1 + k]
                for idx, lp in ((0, lp_obs), (1, lp_perf)):
                    p = p_obs if idx == 0 else lp_perf.exp()
                    l_t = lp[:k].gather(1, tgt[:, None]).squeeze(1)
                    m_t = (p[:k] * lp[:k]).sum(-1)
                    v_t = torch.clamp((p[:k] * lp[:k] * lp[:k]).sum(-1) - m_t * m_t, min=1e-8)
                    ll[idx][s : s + k], mu[idx][s : s + k], var[idx][s : s + k] = l_t, m_t, v_t
            del lp_obs, lp_perf, p_obs
        ll_obs, ll_perf = float(ll[0].sum().item()), float(ll[1].sum().item())
    ppl = -ll_perf / n_tgt
    xppl = xppl_sum / n_tok
    if not (math.isfinite(ppl) and math.isfinite(xppl)) or xppl <= 0 or ll_perf >= 0 or ll_obs >= 0:
        return {}
    out = {
        "n_tok": n_tok,
        "xppl": round(ppl / xppl, 4),
        "llr": round(ll_obs / ll_perf, 4),
        "fd_base": fast_detect_from_token_stats(
            ll[0].cpu().numpy(), mu[0].cpu().numpy(), var[0].cpu().numpy(), window_tokens
        ),
        "fd_ins": fast_detect_from_token_stats(
            ll[1].cpu().numpy(), mu[1].cpu().numpy(), var[1].cpu().numpy(), window_tokens
        ),
    }
    if not all(math.isfinite(v) for v in (out["xppl"], out["llr"], out["fd_base"], out["fd_ins"])):
        return {}
    return out


def fd_signals(
    model: Any,
    tokenizer: Any,
    text: str,
    device: Any,
    key: str,
    max_tokens: int = 512,
    window_tokens: int = 128,
    chunk: int = _LOGIT_CHUNK,
) -> Dict[str, float]:
    """Chỉ điểm Fast-DetectGPT của một văn bản trên một model (dùng cho model chấm phụ)."""
    import torch

    ids = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=max_tokens, return_token_type_ids=False
    )["input_ids"].to(device)
    n_tok = int(ids.shape[1])
    if n_tok < 8:
        return {}
    head = _lm_head(model)
    n_tgt = n_tok - 1
    ll = torch.zeros(n_tgt, device=device)
    mu = torch.zeros(n_tgt, device=device)
    var = torch.zeros(n_tgt, device=device)
    with torch.inference_mode():
        hidden = _decoder(model)(input_ids=ids, use_cache=False).last_hidden_state
        for s in range(0, n_tok, chunk):
            e = min(n_tok, s + chunk)
            lp = torch.log_softmax(head(hidden[0, s:e]).float(), dim=-1)
            p = lp.exp()
            k = e - s - (1 if e == n_tok else 0)
            if k > 0:
                tgt = ids[0, s + 1 : s + 1 + k]
                m_t = (p[:k] * lp[:k]).sum(-1)
                ll[s : s + k] = lp[:k].gather(1, tgt[:, None]).squeeze(1)
                mu[s : s + k] = m_t
                var[s : s + k] = torch.clamp((p[:k] * lp[:k] * lp[:k]).sum(-1) - m_t * m_t, min=1e-8)
            del lp, p
    score = fast_detect_from_token_stats(ll.cpu().numpy(), mu.cpu().numpy(), var.cpu().numpy(), window_tokens)
    return {key: score, "n_tok": n_tok} if math.isfinite(score) else {}


class SignalRun:
    """Kết quả một lượt trích tín hiệu: ánh xạ văn bản -> tín hiệu, kèm trạng thái các model."""

    def __init__(self) -> None:
        self.pair: Dict[str, Dict[str, float]] = {}
        self.extra: Dict[str, Dict[str, float]] = {}
        self.pair_ok = False
        self.extra_ok = False
        self.extra_model = "unavailable"
        self.calib: List[Optional[Dict[str, float]]] = []


def run_signal_extraction(
    unit_texts: Sequence[str],
    config: AuditConfig,
    device_str: str,
    calib: Optional[Sequence[Tuple[str, int]]] = None,
    while_loaded: Optional[Callable[[Any, Any], None]] = None,
) -> SignalRun:
    """Chấm danh sách văn bản (đã duy nhất) bằng cặp model chính, rồi model chấm phụ (nạp tuần tự).

    `calib` là tập `(văn bản, nhãn)` tự hiệu chuẩn; tín hiệu của chúng được trả ở `run.calib`.
    `while_loaded(observer, tokenizer)` được gọi ngay khi cặp model còn trong VRAM (dùng để soi
    cấp câu). Trả `pair_ok=False` nếu không nạp được cặp model (thiếu PyTorch, lỗi tải, hết VRAM).
    """
    import torch

    run = SignalRun()
    observer = performer = None
    try:
        observer, tokenizer = load_causal_lm(config.bino_observer_model or _default_observer(), device_str)
        performer, _ = load_causal_lm(config.bino_performer_model or _default_performer(), device_str)
        device = next(observer.parameters()).device
        max_tokens = config.bino_max_tokens
        with torch.inference_mode():
            for text in tqdm(unit_texts, desc="Tín hiệu AI [Binoculars + Fast-DetectGPT]", unit="đơn vị"):
                if text not in run.pair:
                    run.pair[text] = pair_signals(
                        observer, performer, tokenizer, text, device, max_tokens, config.fastdetect_window_tokens
                    )
            if calib:
                # Tự hiệu chuẩn là phần bổ sung: lỗi ở đây không được làm sập phần chấm điểm chính.
                try:
                    with tqdm(calib, desc="Tự hiệu chuẩn [tín hiệu AI]", unit="mẫu") as bar:
                        for text, _label in bar:
                            run.calib.append(
                                pair_signals(
                                    observer, performer, tokenizer, text, device, max_tokens, config.fastdetect_window_tokens
                                )
                            )
                except Exception as exc:
                    print(
                        f"⚠️  Lỗi tự hiệu chuẩn ({type(exc).__name__}: {str(exc)[:160]}) -> giữ thang điểm mặc định."
                    )
                    run.calib = []
        run.pair_ok = True
        if while_loaded is not None:
            while_loaded(observer, tokenizer)
    except ImportError:
        print(
            "⚠️  Chưa cài `transformers`/PyTorch -> bỏ qua lớp neural. Cài bản đầy đủ: pip install -e \".[full]\""
        )
    except Exception as exc:
        print(f"⚠️  Lỗi lớp neural (Binoculars + Fast-DetectGPT): {type(exc).__name__}: {exc}")
        if device_str == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    finally:
        observer = performer = None
        _release()
    if not run.pair_ok:
        run.pair.clear()
        run.calib = []
        return run

    extra_name = (config.fastdetect_model or MODEL_FASTDETECT_PRIMARY).strip()
    if extra_name.lower() in ("", "none", "off"):
        run.extra_model = "disabled"
        return run
    model = None
    try:
        model, extra_tok = load_causal_lm(extra_name, device_str)
        device = next(model.parameters()).device
        with torch.inference_mode():
            for text in tqdm(unit_texts, desc=f"Tín hiệu AI [{extra_name.split('/')[-1]}]", unit="đơn vị"):
                if text not in run.extra:
                    run.extra[text] = fd_signals(
                        model, extra_tok, text, device, "fd_sea", config.bino_max_tokens, config.fastdetect_window_tokens
                    )
        run.extra_ok = True
        run.extra_model = extra_name
    except Exception as exc:
        print(f"⚠️  Không chấm được model phụ {extra_name} ({type(exc).__name__}: {str(exc)[:160]}) -> dùng bộ hệ số không có nó.")
        run.extra.clear()
    finally:
        model = None
        _release()
    return run


def _default_observer() -> str:
    from ..constants import MODEL_BINOCULARS_OBSERVER

    return MODEL_BINOCULARS_OBSERVER


def _default_performer() -> str:
    from ..constants import MODEL_BINOCULARS_PERFORMER

    return MODEL_BINOCULARS_PERFORMER


def _release() -> None:
    from ..runtime import cleanup_vram

    gc.collect()
    cleanup_vram("Tín hiệu AI")


def run_sentence_drilldown(
    suspect: Sequence[ParagraphResult],
    model: Any,
    tokenizer: Any,
    config: AuditConfig,
    exclude_quotes: bool = True,
) -> None:
    """Soi chi tiết cấp câu cho các đoạn nghi AI bằng Fast-DetectGPT trên model base.

    Điểm một câu đơn lẻ rất nhiễu nên chỉ mang tính tham khảo: dùng midpoint cao hơn cấp đoạn,
    không bao giờ tự nó nâng mức đoạn.
    """
    import torch

    from ..text_utils import analysis_text

    if model is None or not suspect:
        return
    device = next(model.parameters()).device
    for para in tqdm(suspect, desc="Soi chi tiết cấp câu (đoạn nghi AI)", unit="đoạn"):
        scan = analysis_text(para.text, exclude_quotes)
        sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(scan) if count_words(s) >= 12]
        scored: List[SentenceScore] = []
        probs: List[float] = []
        for sent in sents:
            sig = fd_signals(model, tokenizer, sent, device, "fd", max_tokens=192, window_tokens=128)
            if not sig:
                continue
            p_sent = fastdetect_score_to_prob(
                sig["fd"], config.fastdetect_midpoint + config.sentence_midpoint_shift, config.fastdetect_slope
            )
            probs.append(p_sent)
            if p_sent >= 65.0:
                scored.append(SentenceScore(text=sent, ai_prob=p_sent))
        if probs:
            para.sentence_ai_mean = round(float(np.mean(probs)), 1)
            para.sentence_ai_max = round(float(np.max(probs)), 1)
            para.sentence_ai_ratio_high = round(sum(1 for p in probs if p >= 65.0) / len(probs), 3)
        scored.sort(key=lambda x: x.ai_prob, reverse=True)
        para.flagged_sentences = scored[:3]
