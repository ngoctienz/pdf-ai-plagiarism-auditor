"""Tầng 4B: Kiểm tra Paraphrase / đạo văn ngữ nghĩa bằng BAAI/bge-m3 (hoặc TF-IDF dự phòng)."""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np

from ..constants import MODEL_EMBEDDING_SEMANTIC
from ..models import AuditConfig, PageResult, SemanticMatch
from ..runtime import cleanup_vram, ensure_safe_hf_cache, purge_hf_model_cache, resolve_device
from ..text_utils import analysis_text


def tfidf_fallback_embeddings(texts: List[str]) -> np.ndarray:
    """Biểu diễn vector TF-IDF unigram + bigram dự phòng khi không chạy neural embedding."""
    docs_tokens: List[List[str]] = []
    df: Counter = Counter()
    for txt in texts:
        low = re.sub(r"[^\w\sà-ỹ]", " ", txt.lower())
        words = [w for w in low.split() if len(w) >= 2]
        toks = words + [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        docs_tokens.append(toks)
        for t in set(toks):
            df[t] += 1

    vocab = {tok: idx for idx, tok in enumerate(df.keys())}
    n_docs = len(texts)
    mat = np.zeros((n_docs, max(1, len(vocab))), dtype=np.float32)
    for r, toks in enumerate(docs_tokens):
        if not toks:
            continue
        tf = Counter(toks)
        for tok, cnt in tf.items():
            mat[r, vocab[tok]] = (1.0 + math.log(cnt)) * (math.log((n_docs + 1.0) / (df[tok] + 1.0)) + 1.0)
        norm = float(np.linalg.norm(mat[r]))
        if norm > 0:
            mat[r] /= norm
    return mat


def run_semantic_bge_layer(
    valid_pages: List[PageResult],
    mode: str,
    ref_chunks: List[Dict[str, Any]],
    config: AuditConfig,
) -> str:
    """Chạy Tầng 4B phát hiện Paraphrase ngữ nghĩa (Cosine >= config.semantic_threshold)."""
    all_paras = [pa for p in valid_pages for pa in p.paragraphs]
    if not all_paras or (mode == "self" and len(valid_pages) < 2) or (mode == "external" and not ref_chunks):
        return "skipped"

    target_texts = [analysis_text(pa.text, config.exclude_quotes)[:2500] for pa in all_paras]
    ref_texts = [rc["text"] for rc in ref_chunks] if mode == "external" else []
    target_embs, ref_embs = None, None
    engine_used = MODEL_EMBEDDING_SEMANTIC

    if config.mock_ai:
        engine_used = "tfidf-fallback (Mock)"
        comb = tfidf_fallback_embeddings(target_texts + ref_texts)
        target_embs = comb[: len(target_texts)]
        ref_embs = comb[len(target_texts) :] if mode == "external" else target_embs
    else:
        st_model = None
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            ensure_safe_hf_cache()
            device_str = resolve_device(config.device)
            for attempt in (1, 2):
                try:
                    tag = "" if attempt == 1 else " [Thử tải lại sạch, tắt Xet]"
                    print(
                        f"\n▶ Đang nạp Lớp 4B [Paraphrase / Ngữ nghĩa]: "
                        f"{MODEL_EMBEDDING_SEMANTIC} (fp16, device={device_str}){tag}..."
                    )
                    st_model = SentenceTransformer(MODEL_EMBEDDING_SEMANTIC, device=device_str)
                    if device_str == "cuda":
                        st_model.half()
                    break
                except Exception as st_exc:
                    if attempt == 1:
                        print(f"   ⚠️ Cache BGE-M3 lỗi ({st_exc}) -> xóa cache & tải lại sạch...")
                        os.environ["HF_HUB_DISABLE_XET"] = "1"
                        purge_hf_model_cache(MODEL_EMBEDDING_SEMANTIC)
                        cleanup_vram("Rollback BGE-M3")
                        continue
                    raise

            target_embs = st_model.encode(
                target_texts,
                batch_size=max(4, config.batch_size),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            ).astype(np.float32)
            ref_embs = (
                st_model.encode(
                    ref_texts,
                    batch_size=max(4, config.batch_size),
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=True,
                ).astype(np.float32)
                if mode == "external"
                else target_embs
            )
        except ImportError:
            engine_used = "tfidf-fallback"
            print("⚠️  Chưa cài `sentence-transformers` -> dùng TF-IDF dự phòng.")
            comb = tfidf_fallback_embeddings(target_texts + ref_texts)
            target_embs = comb[: len(target_texts)]
            ref_embs = comb[len(target_texts) :] if mode == "external" else target_embs
        except Exception as exc:
            print(f"⚠️  Lỗi Lớp 4B ({MODEL_EMBEDDING_SEMANTIC}): {exc}")
            return "failed"
        finally:
            if st_model is not None:
                del st_model
            cleanup_vram(f"Lớp 4B [{MODEL_EMBEDDING_SEMANTIC}]")

    if target_embs is None or ref_embs is None or ref_embs.shape[0] == 0:
        return engine_used

    threshold = config.semantic_threshold

    # Tính tương đồng theo khối hàng để tránh ma trận N x M khổng lồ trong RAM.
    def _sim_rows(start: int, stop: int) -> np.ndarray:
        return np.matmul(target_embs[start:stop], ref_embs.T)

    chunk = 256
    sim_block = _sim_rows(0, min(chunk, len(all_paras)))
    for i, para in enumerate(all_paras):
        if i > 0 and i % chunk == 0:
            sim_block = _sim_rows(i, min(i + chunk, len(all_paras)))
        row = sim_block[i % chunk]
        candidates: List[Tuple[float, str, str]] = []
        if mode == "self":
            for j, other in enumerate(all_paras):
                if other.page_num == para.page_num:
                    continue
                sim = float(row[j])
                if sim >= threshold:
                    candidates.append((sim, f"Trang PDF {other.page_num} (Trùng ý nội bộ)", other.text[:180]))
            other_sims = [float(row[j]) for j, o in enumerate(all_paras) if o.page_num != para.page_num]
            max_sim = max(other_sims, default=0.0)
        else:
            max_sim = float(np.max(row)) if row.size > 0 else 0.0
            for j in np.where(row >= threshold)[0]:
                rc = ref_chunks[int(j)]
                candidates.append((float(row[j]), rc["label"], rc["text"][:180]))

        para.semantic_max_pct = round(max(0.0, min(100.0, max_sim * 100.0)), 1)
        if candidates and not para.is_plagiarized:
            candidates.sort(key=lambda x: x[0], reverse=True)
            seen = set()
            for sim, lbl, ex in candidates:
                if lbl in seen:
                    continue
                seen.add(lbl)
                para.semantic_matches.append(SemanticMatch(lbl, round(min(100.0, sim * 100.0), 1), ex))
                if len(para.semantic_matches) >= 3:
                    break
            if para.semantic_matches:
                para.is_paraphrased = True

    for p in valid_pages:
        p.semantic_max_pct = max((pa.semantic_max_pct for pa in p.paragraphs), default=0.0)
        p.paraphrase_count = sum(1 for pa in p.paragraphs if pa.is_paraphrased)
        srcs: List[str] = []
        for pa in p.paragraphs:
            for sm in pa.semantic_matches:
                if sm.source_label not in srcs:
                    srcs.append(sm.source_label)
        p.semantic_sources = srcs[:6]

    return engine_used
