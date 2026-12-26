"""Nạp model ngôn ngữ nhân quả và điểm Binoculars độc lập (Qwen2.5-1.5B + Instruct, fp16).

Điểm Binoculars theo công thức của Hans et al. (ICML 2024,
https://github.com/ahans30/Binoculars, BSD-3-Clause):

    score = PPL_performer(x) / X-PPL(observer ‖ performer)

điểm càng thấp càng nghi AI. So với gói `binoculars` gốc: nạp thẳng fp16 (tránh đỉnh VRAM
fp32 ~12GB trên T4), log-softmax theo khối để không giữ cả ma trận logits, và không cần cài
thêm gói ngoài (git clone + pip install --no-deps).

Pipeline chính không gọi `binoculars_score` nữa: tín hiệu Binoculars và Fast-DetectGPT được
tính chung trong một lượt forward ở `neural.py`. Hàm này giữ lại làm bản tham chiếu độc lập.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

from ..constants import MODEL_REVISIONS


def _decoder(model: Any) -> Any:
    """Thân decoder (trả hidden states) của một causal LM."""
    body = getattr(model, model.base_model_prefix, None)
    return body if body is not None and hasattr(body, "forward") else model.get_decoder()


def _lm_head(model: Any) -> Any:
    head = model.get_output_embeddings()
    return head if head is not None else model.lm_head


def load_causal_lm(model_name: str, device_str: str) -> Tuple[Any, Any]:
    """Nạp một model nhân quả (fp16 trên GPU, fp32 trên CPU) và tokenizer của nó."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float16 if device_str == "cuda" else torch.float32
    dl_kw: Dict[str, Any] = {}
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
    return model, tokenizer


def binoculars_score(
    observer: Any,
    performer: Any,
    tokenizer: Any,
    text: str,
    device: Any,
    max_tokens: int = 512,
    chunk: int = 64,
) -> float:
    """PPL_performer(text) / X-PPL(observer ‖ performer) trên tối đa `max_tokens` token.

    PPL là cross-entropy trung bình của performer với các token 1..T-1; X-PPL là
    cross-entropy trung bình giữa phân phối của observer và của performer trên tất cả
    T vị trí. Trả NaN nếu văn bản quá ngắn hoặc số học không hợp lệ.
    """
    import torch

    ids = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=max_tokens, return_token_type_ids=False
    )["input_ids"].to(device)
    T = int(ids.shape[1])
    if T < 8:
        return float("nan")
    head_obs, head_perf = _lm_head(observer), _lm_head(performer)
    with torch.inference_mode():
        h_obs = _decoder(observer)(input_ids=ids, use_cache=False).last_hidden_state
        h_perf = _decoder(performer)(input_ids=ids, use_cache=False).last_hidden_state
        ppl_sum, xppl_sum = 0.0, 0.0
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            lp_obs = torch.log_softmax(head_obs(h_obs[0, s:e]).float(), dim=-1)
            lp_perf = torch.log_softmax(head_perf(h_perf[0, s:e]).float(), dim=-1)
            xppl_sum += float((lp_obs.exp() * lp_perf).sum().item()) * -1.0
            # Hàng t dự đoán token t+1: hàng cuối cùng của chuỗi không có token để dự đoán.
            n_tgt = e - s - (1 if e == T else 0)
            if n_tgt > 0:
                tgt = ids[0, s + 1 : s + 1 + n_tgt]
                ppl_sum += float(lp_perf[:n_tgt].gather(1, tgt[:, None]).sum().item()) * -1.0
    if not (math.isfinite(ppl_sum) and math.isfinite(xppl_sum)) or xppl_sum <= 0:
        return float("nan")
    return round((ppl_sum / (T - 1)) / (xppl_sum / T), 4)
