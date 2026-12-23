"""Lớp 1: Phát hiện AI bằng Binoculars (Qwen2.5-1.5B + Instruct, tối ưu fp16)."""

from __future__ import annotations

import math
import os
import warnings
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from ..constants import (
    MODEL_BINOCULARS_OBSERVER,
    MODEL_BINOCULARS_PERFORMER,
    MODEL_REVISIONS,
)
from ..models import AuditConfig, ParagraphResult
from ..runtime import cleanup_vram, purge_hf_model_cache
from .calibration import binoculars_score_to_prob


def run_binoculars_layer(
    para_items: List[Tuple[ParagraphResult, str]],
    config: AuditConfig,
    device_str: str,
) -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], float], bool]:
    """
    Chạy Lớp 1 Binoculars (Qwen/Qwen2.5-1.5B & Qwen2.5-1.5B-Instruct, ép fp16 ~6.1GB VRAM).
    Trả về `(bino_scores, bino_probs_map, succeeded)`.
    """
    import torch

    bino_scores: Dict[Tuple[int, int], float] = {}
    bino_probs_map: Dict[Tuple[int, int], float] = {}
    succeeded = False
    bino = None

    try:
        from binoculars import Binoculars  # type: ignore

        for attempt in (1, 2):
            try:
                tag = "" if attempt == 1 else " [Thử tải lại sạch, tắt Xet]"
                print(
                    f"\n▶ Đang nạp Lớp 1 [Binoculars]: "
                    f"{MODEL_BINOCULARS_OBSERVER} + {MODEL_BINOCULARS_PERFORMER} (fp16){tag}..."
                )
                obs_path = MODEL_BINOCULARS_OBSERVER
                perf_path = MODEL_BINOCULARS_PERFORMER
                try:
                    from huggingface_hub import snapshot_download

                    obs_rev = MODEL_REVISIONS.get(MODEL_BINOCULARS_OBSERVER)
                    perf_rev = MODEL_REVISIONS.get(MODEL_BINOCULARS_PERFORMER)
                    if obs_rev:
                        obs_path = snapshot_download(MODEL_BINOCULARS_OBSERVER, revision=obs_rev)
                    if perf_rev:
                        perf_path = snapshot_download(MODEL_BINOCULARS_PERFORMER, revision=perf_rev)
                except Exception as rev_exc:
                    print(
                        f"   ⚠️  Không thể ghim revision Binoculars qua snapshot_download ({type(rev_exc).__name__}: {rev_exc}); "
                        "đang tải nhánh mặc định -> kết quả có thể không tái lập 100%."
                    )

                # Thư viện `binoculars` gọi from_pretrained với `torch_dtype=` -> transformers mới
                # in cảnh báo deprecation trông như lỗi; ẩn riêng cảnh báo đó khi nạp mô hình.
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=r".*`?torch_dtype`? is deprecated.*")
                    bino = Binoculars(
                        observer_name_or_path=obs_path,
                        performer_name_or_path=perf_path,
                        use_bfloat16=False,
                        max_token_observed=512,
                    )
                break
            except Exception as load_exc:
                if attempt == 1 and (
                    "header" in str(load_exc).lower() or "safetensor" in type(load_exc).__name__.lower()
                ):
                    print(f"   ⚠️ Cache Binoculars bị hỏng ({load_exc}) -> xóa cache & tải lại sạch...")
                    os.environ["HF_HUB_DISABLE_XET"] = "1"
                    purge_hf_model_cache(MODEL_BINOCULARS_OBSERVER)
                    purge_hf_model_cache(MODEL_BINOCULARS_PERFORMER)
                    cleanup_vram("Rollback Binoculars")
                    continue
                raise

        if device_str == "cuda":
            try:
                bino.observer_model.half()
                bino.performer_model.half()
                torch.cuda.empty_cache()
                probe_sc = bino.compute_score("Kiểm tra độ ổn định số học float16 cho mô hình tiếng Việt.")
                if isinstance(probe_sc, (list, tuple, np.ndarray)):
                    probe_sc = float(probe_sc[0])
                if not math.isfinite(float(probe_sc)):
                    raise ValueError("Binoculars fp16 trả về NaN/Inf")
                print(
                    f"   ✅ Binoculars fp16 sẵn sàng "
                    f"({torch.cuda.memory_allocated() / (1024 ** 3):.2f} GB VRAM — không OOM)"
                )
            except Exception as fp16_exc:
                print(f"   ⚠️ Giữ nguyên fp32 cho Binoculars ({fp16_exc}).")
                bino.observer_model.float()
                bino.performer_model.float()
                torch.cuda.empty_cache()

        with torch.inference_mode():
            _cache: Dict[str, float] = {}
            for idx_i, (para, text) in enumerate(
                tqdm(para_items, desc="Lớp 1 [Binoculars Qwen2.5-1.5B]", unit="đoạn")
            ):
                key = (para.page_num, para.para_index)
                if text in _cache:
                    bino_scores[key] = _cache[text]
                    bino_probs_map[key] = binoculars_score_to_prob(
                        bino_scores[key], config.bino_midpoint, config.bino_slope
                    )
                    continue
                try:
                    sc = bino.compute_score(text)
                    if isinstance(sc, (list, tuple, np.ndarray)):
                        sc = float(sc[0])
                    bino_scores[key] = round(float(sc), 4)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and device_str == "cuda":
                        torch.cuda.empty_cache()
                        sc = bino.compute_score(text[:900])
                        if isinstance(sc, (list, tuple, np.ndarray)):
                            sc = float(sc[0])
                        bino_scores[key] = round(float(sc), 4)
                    else:
                        raise
                _cache[text] = bino_scores[key]
                bino_probs_map[key] = binoculars_score_to_prob(
                    bino_scores[key], config.bino_midpoint, config.bino_slope
                )
                if device_str == "cuda" and (idx_i + 1) % 30 == 0:
                    torch.cuda.empty_cache()

        succeeded = True
    except ImportError:
        print("⚠️  Chưa cài `binoculars`. Bỏ qua Lớp 1.")
    except Exception as exc:
        print(f"⚠️  Lỗi Lớp 1 (Binoculars): {exc}")
    finally:
        if bino is not None:
            for attr in ("observer_model", "performer_model", "tokenizer"):
                if hasattr(bino, attr):
                    try:
                        delattr(bino, attr)
                    except Exception:
                        pass
            del bino
        cleanup_vram("Lớp 1 [Binoculars]")

    if not succeeded:
        bino_scores.clear()
        bino_probs_map.clear()
    return bino_scores, bino_probs_map, succeeded
