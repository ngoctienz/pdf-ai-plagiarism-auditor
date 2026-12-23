"""Tầng 4B: Kiểm tra Paraphrase / đạo văn ngữ nghĩa bằng BAAI/bge-m3 (hoặc TF-IDF dự phòng)."""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np

from ..constants import MODEL_EMBEDDING_SEMANTIC, MODEL_REVISIONS
from ..models import AuditConfig, PageResult, SemanticMatch
from ..runtime import cleanup_vram, ensure_safe_hf_cache, purge_hf_model_cache, resolve_device
from ..text_utils import analysis_text, count_words, is_structural_paragraph


def tfidf_fallback_embeddings(texts: List[str]) -> np.ndarray:
    """Biểu diễn vector TF-IDF unigram + bigram dự phòng khi không chạy neural embedding."""
    docs_tokens: List[List[str]] = []
    df: Counter = Counter()
    for txt in texts:
        low = re.sub(r"[^\w\sà-ỹ]", " ", txt.lower())
        words = [w for w in low.split() if len(w) >= 2]
        toks = words + [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        # N-gram ký tự giúp bắt biến thể từ/cụm gần nghĩa ở mức hình thái.
        joined = " ".join(words)
        toks += ["#" + joined[i : i + 4] for i in range(max(0, len(joined) - 3))]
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

    # Đoạn dài được chia cửa sổ ~110 từ chồng lấp để đoạn paraphrase cục bộ
    # không bị pha loãng trong embedding của cả đoạn.
    target_windows: List[Tuple[int, str]] = []  # (chỉ số đoạn, văn bản cửa sổ)
    for idx, pa in enumerate(all_paras):
        text = analysis_text(pa.text, config.exclude_quotes)
        words = text.split()
        if len(words) <= 140:
            target_windows.append((idx, text[:2500]))
        else:
            step = 75
            for start in range(0, len(words), step):
                window = " ".join(words[start : start + 110])
                if count_words(window) >= 30:
                    target_windows.append((idx, window))
                if start + 110 >= len(words):
                    break
    target_texts = [w for _, w in target_windows]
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
                        f"\n▶ Đang nạp Tầng 4B [Paraphrase / Ngữ nghĩa]: "
                        f"{MODEL_EMBEDDING_SEMANTIC} (fp16, device={device_str}){tag}..."
                    )
                    rev = MODEL_REVISIONS.get(MODEL_EMBEDDING_SEMANTIC)
                    try:
                        st_model = SentenceTransformer(
                            MODEL_EMBEDDING_SEMANTIC, device=device_str, revision=rev
                        )
                    except TypeError:
                        print(
                            "   ⚠️  Phiên bản sentence-transformers hiện tại không hỗ trợ tham số revision=...; "
                            "đang tải BGE-M3 nhánh mặc định -> kết quả có thể không tái lập 100%."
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
            print(f"⚠️  Lỗi Tầng 4B ({MODEL_EMBEDDING_SEMANTIC}): {exc}")
            return "failed"
        finally:
            if st_model is not None:
                del st_model
            cleanup_vram(f"Tầng 4B [{MODEL_EMBEDDING_SEMANTIC}]")

    if target_embs is None or ref_embs is None or ref_embs.shape[0] == 0:
        return engine_used

    # TF-IDF và BGE-M3 khác thang cosine: ngưỡng riêng cho dự phòng.
    threshold = (
        config.tfidf_semantic_threshold
        if engine_used.startswith("tfidf")
        else config.semantic_threshold
    )

    # Tính tương đồng theo khối hàng để tránh ma trận N x M khổng lồ trong RAM.
    def _sim_rows(start: int, stop: int) -> np.ndarray:
        return np.matmul(target_embs[start:stop], ref_embs.T)

    # Gộp điểm cửa sổ về cấp đoạn: lấy max theo từng cột tham chiếu.
    n_ref = ref_embs.shape[0]
    para_rows: Dict[int, np.ndarray] = {}
    chunk = 256
    for start in range(0, len(target_windows), chunk):
        block = _sim_rows(start, min(start + chunk, len(target_windows)))
        for r in range(block.shape[0]):
            para_idx = target_windows[start + r][0]
            if para_idx in para_rows:
                para_rows[para_idx] = np.maximum(para_rows[para_idx], block[r])
            else:
                para_rows[para_idx] = block[r].copy()
    for i, para in enumerate(all_paras):
        row = para_rows.get(i, np.zeros(n_ref, dtype=np.float32))
        candidates: List[Tuple[float, str, str]] = []
        if mode == "self":
            # Nội bộ: đoạn cấu trúc bảng/danh sách/boilerplate không phải paraphrase đạo văn.
            if is_structural_paragraph(para.text):
                para.semantic_max_pct = 0.0
                continue
            best_by_para: Dict[int, float] = {}
            for j, (other_idx, _w) in enumerate(target_windows):
                other = all_paras[other_idx]
                if other.page_num == para.page_num:
                    continue
                sim = float(row[j])
                if sim > best_by_para.get(other_idx, -1.0):
                    best_by_para[other_idx] = sim
            for other_idx, sim in best_by_para.items():
                other = all_paras[other_idx]
                if sim >= threshold and not is_structural_paragraph(other.text):
                    candidates.append((sim, f"Trang PDF {other.page_num} (Trùng ý nội bộ)", other.text[:180]))
            # Chỉ hiển thị độ tương đồng khi có cặp thực sự vượt ngưỡng (tránh bày con số
            # 70-85% gây hiểu nhầm dù không có phát hiện paraphrase nào).
            max_sim = max((c[0] for c in candidates), default=0.0)
        else:
            max_sim = float(np.max(row)) if row.size > 0 else 0.0
            for j in np.where(row >= threshold)[0]:
                rc = ref_chunks[int(j)]
                candidates.append((float(row[j]), rc["label"], rc["text"][:180]))

        para.semantic_max_pct = round(max(0.0, min(100.0, max_sim * 100.0)), 1)
        # Ghi nhận tín hiệu Paraphrase cả khi đoạn đã bị gắn cờ nguyên văn (4A):
        # một đoạn có thể vừa copy nguyên văn một phần vừa diễn đạt lại nguồn khác.
        if candidates:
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
