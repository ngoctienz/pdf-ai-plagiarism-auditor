"""Bộ nhúng ngữ nghĩa dùng chung cho các tầng đạo văn (bge-m3, hoặc TF-IDF dự phòng).

Tầng 4B (đối chiếu tham khảo) và 4C (nguồn Internet) đều cần nhúng câu/đoạn; nạp model một lần
rồi dùng chung để không tốn thêm lượt tải và ~1,2 GB VRAM.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np

from ..constants import MODEL_EMBEDDING_SEMANTIC, MODEL_REVISIONS
from ..models import AuditConfig
from ..runtime import cleanup_vram, ensure_safe_hf_cache, purge_hf_model_cache, resolve_device

TFIDF_ENGINE = "tfidf-fallback"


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


class SemanticEmbedder:
    """Nhúng văn bản thành vector L2-chuẩn hóa; nạp lười, tự phục hồi cache, giải phóng VRAM khi xong."""

    def __init__(self, config: AuditConfig) -> None:
        self.config = config
        self._model: Optional[Any] = None
        self.engine: str = ""
        self._cache: Dict[str, np.ndarray] = {}

    @property
    def is_neural(self) -> bool:
        return self._model is not None and not self.engine.startswith(TFIDF_ENGINE)

    def load(self) -> bool:
        """Nạp bge-m3 (fp16 trên GPU). Trả False nếu phải dùng TF-IDF dự phòng hoặc không nhúng được."""
        if self._model is not None or self.engine:
            return True
        if self.config.mock_ai:
            self.engine = f"{TFIDF_ENGINE} (Mock)"
            return True
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError:
            self.engine = TFIDF_ENGINE
            print("⚠️  Chưa cài `sentence-transformers` -> dùng TF-IDF dự phòng cho tầng ngữ nghĩa.")
            return True
        st_model = None
        try:
            ensure_safe_hf_cache()
            device_str = resolve_device(self.config.device)
            for attempt in (1, 2):
                try:
                    tag = "" if attempt == 1 else " [Thử tải lại sạch, tắt Xet]"
                    print(
                        f"\n▶ Đang nạp bộ nhúng ngữ nghĩa: {MODEL_EMBEDDING_SEMANTIC} "
                        f"(fp16, device={device_str}){tag}..."
                    )
                    rev = MODEL_REVISIONS.get(MODEL_EMBEDDING_SEMANTIC)
                    try:
                        st_model = SentenceTransformer(MODEL_EMBEDDING_SEMANTIC, device=device_str, revision=rev)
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
                    if st_model is not None:
                        del st_model
                        st_model = None
                    if attempt == 1:
                        print(f"   ⚠️ Cache BGE-M3 lỗi ({st_exc}) -> xóa cache & tải lại sạch...")
                        os.environ["HF_HUB_DISABLE_XET"] = "1"
                        purge_hf_model_cache(MODEL_EMBEDDING_SEMANTIC)
                        cleanup_vram("Rollback BGE-M3")
                        continue
                    raise
            self._model = st_model
            self.engine = MODEL_EMBEDDING_SEMANTIC
        except Exception as exc:
            if st_model is not None:
                del st_model
            cleanup_vram("Rollback BGE-M3")
            print(f"⚠️  Lỗi nạp {MODEL_EMBEDDING_SEMANTIC}: {exc} -> dùng TF-IDF dự phòng.")
            self.engine = TFIDF_ENGINE
            self._model = None
        return True

    def encode(self, texts: List[str], batch_size: Optional[int] = None, show_progress: bool = False) -> np.ndarray:
        """Ma trận (n × d) đã L2-chuẩn hóa; hàng 0 nếu không nhúng được. TF-IDF tính theo LÔ vừa gọi."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        if self.engine == "":
            self.load()
        if self._model is None:
            return tfidf_fallback_embeddings(list(texts)).astype(np.float32)
        size = batch_size or max(4, self.config.batch_size)
        out = self._model.encode(
            list(texts), batch_size=size, normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return (out.astype(np.float32) if isinstance(out, np.ndarray) else np.asarray(out, dtype=np.float32))

    def encode_cached(self, texts: List[str]) -> np.ndarray:
        """Nhúng nhiều câu có dùng bộ nhớ đệm theo chuỗi (các câu lặp lại không tính lại)."""
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            for text, vector in zip(missing, self.encode(missing, batch_size=64)):
                self._cache[text] = vector
        return np.vstack([self._cache[t] for t in texts]) if texts else np.zeros((0, 1), dtype=np.float32)

    def release(self) -> None:
        if self._model is not None:
            del self._model
        self._model = None
        self._cache.clear()
        if not self.engine.startswith(TFIDF_ENGINE):
            cleanup_vram(f"Bộ nhúng [{MODEL_EMBEDDING_SEMANTIC}]")
