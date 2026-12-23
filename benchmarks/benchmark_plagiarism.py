#!/usr/bin/env python3
"""Benchmark hiệu chuẩn tầng Đạo văn (4A nguyên văn, 4B ngữ nghĩa) trên cặp câu/đoạn có nhãn.

Dữ liệu vào JSONL/CSV mỗi dòng một cặp:
  {"source": "...", "candidate": "...", "label": 1, "type": "paraphrase|verbatim"}
  label = 1 nếu candidate chép/diễn đạt lại source (cặp liên quan), 0 nếu không liên quan.
  (Hỗ trợ tên cột: source_text/candidate_text, text_a/text_b, original/rewrite.)

Đo cho từng tín hiệu:
  - lexical  : Winnowing 4A (độ phủ chuỗi ký tự khớp, thang 0..100%)
  - tfidf    : Cosine TF-IDF dự phòng (thang 0..100%)
  - bge      : Cosine BAAI/bge-m3 nếu cài sentence-transformers (thang 0..100%)
  - hybrid   : max(semantic, lexical) — ứng viên cho quyết định gắn cờ
  - snippet  : compute_sentence_snippet_similarity (dùng cho Tầng 4C Web)

Ngưỡng được chọn trên tập hiệu chuẩn (theo FPR mục tiêu) rồi đánh giá trên tập kiểm tra.

Ví dụ:
  python benchmarks/benchmark_plagiarism.py --data benchmarks/plagiarism_seed_pairs.jsonl --engine tfidf
  python benchmarks/benchmark_plagiarism.py --data pairs.jsonl --engine auto --out benchmarks/results_plagiarism.json
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load_benchmark_module():
    bench_path = Path(__file__).resolve().parent / "benchmark.py"
    spec = importlib.util.spec_from_file_location("pdf_auditor_benchmark", bench_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench = _load_benchmark_module()

from pdf_auditor.plagiarism.semantic import tfidf_fallback_embeddings  # noqa: E402
from pdf_auditor.plagiarism.verbatim import winnowing_fallback_compare  # noqa: E402
from pdf_auditor.plagiarism.web import compute_sentence_snippet_similarity  # noqa: E402

Pair = Dict[str, object]


def _pick(row: Dict[str, object], names: Sequence[str]) -> str:
    for name in names:
        if row.get(name) is not None:
            return str(row[name])
    return ""


def _normalize_pair(row: Dict[str, object]) -> Optional[Pair]:
    source = _pick(row, ("source", "source_text", "text_a", "original", "ref"))
    candidate = _pick(row, ("candidate", "candidate_text", "text_b", "rewrite", "test"))
    if not source.strip() or not candidate.strip():
        return None
    raw_label = row.get("label", row.get("is_plagiarism"))
    if isinstance(raw_label, str):
        low = raw_label.strip().lower()
        label = 1 if low in ("1", "yes", "true", "plag", "paraphrase", "verbatim") else 0
    elif raw_label is not None:
        label = int(raw_label)  # type: ignore[arg-type]
    else:
        return None
    out: Pair = {
        "source": source,
        "candidate": candidate,
        "label": label,
        "type": str(row.get("type") or ("unrelated" if label == 0 else "related")),
    }
    return out


def load_pairs(path: str) -> List[Pair]:
    pairs: List[Pair] = []
    if path.endswith(".csv"):
        with open(path, encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                p = _normalize_pair(r)
                if p:
                    pairs.append(p)
    else:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    p = _normalize_pair(json.loads(line))
                    if p:
                        pairs.append(p)
    if not pairs:
        raise ValueError("Không có cặp hợp lệ nào (cần source + candidate + label).")
    return pairs


def _cosine_pair(embeddings) -> float:
    import numpy as np

    a, b = embeddings[0], embeddings[1]
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0:
        return 0.0
    return max(0.0, min(100.0, float(np.dot(a, b) / denom) * 100.0))


def _bge_scores(pairs: List[Pair], device: str = "auto") -> List[float]:
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError as exc:  # pragma: no cover - phụ thuộc môi trường
        raise RuntimeError(
            "Chưa cài sentence-transformers để chạy BGE-M3; dùng --engine tfidf hoặc cài extras [full]."
        ) from exc
    from pdf_auditor.constants import MODEL_EMBEDDING_SEMANTIC, MODEL_REVISIONS
    from pdf_auditor.runtime import resolve_device

    model = SentenceTransformer(
        MODEL_EMBEDDING_SEMANTIC,
        device=resolve_device(device),
        revision=MODEL_REVISIONS.get(MODEL_EMBEDDING_SEMANTIC),
    )
    texts = [str(p["source"]) for p in pairs] + [str(p["candidate"]) for p in pairs]
    embs = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
    n = len(pairs)
    scores: List[float] = []
    import numpy as np

    for i in range(n):
        sim = float(np.dot(embs[i], embs[n + i])) * 100.0
        scores.append(max(0.0, min(100.0, sim)))
    del model
    return scores


def score_pairs(
    pairs: List[Pair],
    engine: str = "auto",
    device: str = "auto",
    noise_t: int = 25,
) -> Tuple[Dict[str, List[float]], str]:
    """Trả về ({tên tín hiệu: điểm 0..100}, engine đã dùng)."""
    lexical: List[float] = []
    snippet: List[float] = []
    for p in pairs:
        cov, _, _ = winnowing_fallback_compare(str(p["source"]), str(p["candidate"]), noise_t)
        lexical.append(max(0.0, min(100.0, cov)))
        sim, _ = compute_sentence_snippet_similarity(str(p["source"]), str(p["candidate"]))
        snippet.append(sim)

    tfidf: List[float] = []
    for p in pairs:
        tfidf.append(_cosine_pair(tfidf_fallback_embeddings([str(p["source"]), str(p["candidate"])])))

    signals: Dict[str, List[float]] = {
        "lexical": lexical,
        "tfidf": tfidf,
        "snippet": snippet,
    }
    engine_used = "tfidf-fallback"
    if engine in ("bge", "auto"):
        if engine == "bge":
            signals["bge"] = _bge_scores(pairs, device=device)
            engine_used = "bge-m3"
        else:
            try:
                signals["bge"] = _bge_scores(pairs, device=device)
                engine_used = "bge-m3"
            except Exception as exc:  # thiếu thư viện/model -> fallback
                print(f"⚠️  Không chạy được BGE-M3 ({exc}); dùng TF-IDF dự phòng.", file=sys.stderr)
    semantic_key = "bge" if "bge" in signals else "tfidf"
    signals["semantic"] = signals[semantic_key]
    signals["hybrid"] = [max(s, l) for s, l in zip(signals["semantic"], lexical)]
    return signals, engine_used


def _split_pair_indices(pairs: List[Pair], seed: int = 42) -> Tuple[List[int], List[int]]:
    rng = random.Random(seed)
    calib, test = [], []
    for label in (0, 1):
        idx = [i for i, p in enumerate(pairs) if p["label"] == label]
        rng.shuffle(idx)
        half = len(idx) // 2
        calib.extend(idx[:half])
        test.extend(idx[half:])
    return calib, test


def _score_report(
    labels: List[int],
    scores: List[float],
    test_labels: List[int],
    test_scores: List[float],
) -> Dict[str, object]:
    report: Dict[str, object] = {
        "auroc_calib": round(bench.auroc(labels, scores), 4),
        "auroc_test": round(bench.auroc(test_labels, test_scores), 4),
        "pr_auc_test": round(bench.average_precision(test_labels, test_scores), 4),
        "calibration_test": {k: round(v, 4) for k, v in bench.calibration_metrics(test_labels, test_scores).items()},
        "operating_points": {},
    }
    for target in (0.01, 0.05, 0.10):
        thr = bench.threshold_for_fpr(labels, scores, target)
        m = bench.metrics_at(test_labels, test_scores, thr)
        report["operating_points"][f"calibration_fpr_target={target:.0%}"] = {  # type: ignore[index]
            k: round(v, 4) for k, v in m.items()
        }
    return report


def benchmark_plagiarism(
    pairs: List[Pair],
    engine: str = "auto",
    device: str = "auto",
    noise_t: int = 25,
    seed: int = 42,
    n_boot: int = 200,
) -> Dict[str, object]:
    labels = [int(p["label"]) for p in pairs]
    if len(set(labels)) < 2:
        raise ValueError("Cần cả cặp liên quan (label=1) và không liên quan (label=0).")
    signals, engine_used = score_pairs(pairs, engine=engine, device=device, noise_t=noise_t)
    calib_idx, test_idx = _split_pair_indices(pairs, seed=seed)
    calib_labels = [labels[i] for i in calib_idx]
    test_labels = [labels[i] for i in test_idx]

    scores_report: Dict[str, object] = {}
    for name, vals in signals.items():
        calib_scores = [vals[i] for i in calib_idx]
        test_scores = [vals[i] for i in test_idx]
        entry = _score_report(calib_labels, calib_scores, test_labels, test_scores)
        entry["bootstrap_test"] = bench.bootstrap_ci(test_labels, test_scores, n_boot=n_boot, seed=seed)
        scores_report[name] = entry

    # Ngưỡng gợi ý: chọn trên tập calib để FPR <= 5% cho semantic & hybrid.
    suggestions: Dict[str, float] = {}
    for name in ("semantic", "hybrid", "lexical"):
        if name in signals:
            vals = signals[name]
            calib_scores = [vals[i] for i in calib_idx]
            thr = bench.threshold_for_fpr(calib_labels, calib_scores, 0.05)
            suggestions[f"{name}_threshold_fpr5"] = thr

    type_slices: Dict[str, Dict[str, object]] = {}
    for typ in sorted({str(p.get("type", "related")) for p in pairs if p["label"] == 1}):
        idx = [i for i, p in enumerate(pairs) if p["label"] == 1 and str(p.get("type", "related")) == typ]
        neg_idx = [i for i, p in enumerate(pairs) if p["label"] == 0]
        sub = idx + neg_idx
        if len(idx) >= 2 and len(neg_idx) >= 2:
            block: Dict[str, object] = {"n_pos": len(idx), "n_neg": len(neg_idx)}
            for name, vals in signals.items():
                block[name] = {
                    "auroc": round(bench.auroc([labels[i] for i in sub], [vals[i] for i in sub]), 4)
                }
            type_slices[typ] = block

    return {
        "engine": engine_used,
        "n": len(pairs),
        "n_pos": labels.count(1),
        "n_neg": labels.count(0),
        "n_calib": len(calib_idx),
        "n_test": len(test_idx),
        "scores": scores_report,
        "suggested_thresholds": suggestions,
        "by_positive_type": type_slices,
        "note": (
            "Nhãn do người tạo; cần tập paraphrase tiếng Việt cùng miền (luận văn) để kết luận. "
            "TF-IDF dự phòng chỉ bắt trùng từ vựng — paraphrase đồng nghĩa cần BGE-M3."
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="JSONL/CSV cặp source/candidate/label")
    ap.add_argument("--engine", choices=["auto", "tfidf", "bge"], default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--noise-t", type=int, default=25, help="k-gram tối thiểu cho Winnowing (4A)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--out", default=None, help="Ghi kết quả JSON ra file này")
    args = ap.parse_args(argv)

    pairs = load_pairs(args.data)
    result = benchmark_plagiarism(
        pairs,
        engine=args.engine,
        device=args.device,
        noise_t=args.noise_t,
        seed=args.seed,
        n_boot=args.bootstrap,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Đã ghi {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
