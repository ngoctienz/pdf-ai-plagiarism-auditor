"""Cấu trúc dữ liệu trung tâm cho toàn bộ pipeline kiểm tra PDF."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class AuditConfig:
    """Cấu hình toàn bộ phiên kiểm tra AI & Đạo văn."""

    pdf_path: str
    ref_dir: Optional[str] = None
    out_dir: Optional[str] = None
    min_words: int = 40
    noise_t: int = 25
    guarantee_t: int = 25

    # Loại trừ thông minh chuẩn Turnitin
    exclude_quotes: bool = True
    exclude_references: bool = True
    enable_sentence_drilldown: bool = True

    # Tầng 4C — Quét nguồn Internet miễn phí
    enable_web_check: bool = True
    web_max_queries: int = 25
    web_min_similarity: float = 55.0  # % khớp token tối thiểu để ghi nhận trùng Web

    # Ngưỡng & hiệu chuẩn Lớp 1 (Binoculars)
    bino_midpoint: float = 0.91
    bino_slope: float = 18.0
    bino_vote_prob: float = 60.0
    bino_strong_prob: float = 80.0

    # Ngưỡng & hiệu chuẩn Lớp 2 (Fast-DetectGPT chuẩn hóa cửa sổ 128 token)
    fastdetect_window_tokens: int = 128
    fastdetect_midpoint: float = 1.45
    fastdetect_slope: float = 1.8
    fastdetect_vote_prob: float = 65.0
    fastdetect_strong_prob: float = 80.0

    # Ngưỡng Lớp 3 (Stylometry tiếng Việt)
    stylometry_vote_prob: float = 65.0
    stylometry_strong_prob: float = 85.0

    # Ngưỡng tổng hợp Ensemble AI
    ai_high_threshold: float = 75.0    # >= 75% VÀ >= 2/3 lớp
    ai_medium_threshold: float = 55.0  # 55-74.9% HOẶC 1 lớp mạnh

    # Ngưỡng Đạo văn (4A CopyDetect + 4B BGE-M3)
    plagiarism_para_pct_threshold: float = 12.0
    plagiarism_min_span_chars: int = 35
    semantic_threshold: float = 0.85

    # Tối ưu hiệu năng & VRAM
    batch_size: int = 8
    max_para_chars: int = 1500
    fastdetect_max_tokens: int = 512
    device: str = "auto"
    skip_ai: bool = False
    skip_plagiarism: bool = False
    mock_ai: bool = False


@dataclass
class PlagiarismMatch:
    """Một đoạn trùng nguyên văn phát hiện bởi Tầng 4A (CopyDetect / Winnowing)."""

    source_label: str
    matched_text: str
    rel_start: int
    rel_end: int
    pair_similarity: float


@dataclass
class SemanticMatch:
    """Một nguồn trùng ý / Paraphrase phát hiện bởi Tầng 4B (BGE-M3)."""

    source_label: str
    similarity_pct: float
    matched_excerpt: str


@dataclass
class WebPlagiarismMatch:
    """Một nguồn Internet phát hiện bởi Tầng 4C (DuckDuckGo / Wikipedia VN)."""

    url: str
    title: str
    matched_sentence: str
    similarity_pct: float
    snippet: str


@dataclass
class SentenceScore:
    """Điểm nghi ngờ AI cấp câu cho các đoạn bị cảnh báo."""

    text: str
    ai_prob: float


@dataclass
class ParagraphResult:
    """Kết quả phân tích đầy đủ của một đoạn văn trong trang PDF."""

    page_num: int
    para_index: int
    text: str
    word_count: int
    bbox: Tuple[float, float, float, float]
    line_bboxes: List[Tuple[float, float, float, float]] = field(default_factory=list)
    raw_lines: List[str] = field(default_factory=list)
    excluded_quotes_count: int = 0

    # Lớp 1: Binoculars
    bino_raw_score: Optional[float] = None
    bino_ai_prob: Optional[float] = None

    # Lớp 2: Fast-DetectGPT (chuẩn hóa cửa sổ độ dài)
    fastdetect_raw_score: Optional[float] = None
    fastdetect_ai_prob: Optional[float] = None

    # Lớp 3: Stylometry tiếng Việt (pyvi) + Gợi ý sửa
    stylometry_ai_prob: Optional[float] = None
    burstiness_std: float = 0.0
    ttr_value: float = 0.0
    cliche_hits: int = 0
    matched_cliches: List[str] = field(default_factory=list)
    edit_suggestions: List[str] = field(default_factory=list)
    flagged_sentences: List[SentenceScore] = field(default_factory=list)

    # Tổng hợp Ensemble (45% Bino + 40% Fast-DetectGPT + 15% Stylometry)
    ensemble_ai_prob: float = 0.0
    model_votes: int = 0
    active_models: int = 0
    ai_level: str = "low"

    # Lớp 4A: Copy nguyên văn (CopyDetect)
    plagiarism_pct: float = 0.0
    is_plagiarized: bool = False
    plagiarism_matches: List[PlagiarismMatch] = field(default_factory=list)

    # Lớp 4B: Paraphrase / Ngữ nghĩa (BGE-M3)
    semantic_max_pct: float = 0.0
    is_paraphrased: bool = False
    semantic_matches: List[SemanticMatch] = field(default_factory=list)

    # Lớp 4C: Trùng nguồn Internet (Web Check)
    web_max_pct: float = 0.0
    is_web_plagiarized: bool = False
    web_matches: List[WebPlagiarismMatch] = field(default_factory=list)


@dataclass
class PageResult:
    """Kết quả tổng hợp của một trang PDF (hợp lệ hoặc đã bị loại trừ)."""

    page_num: int
    page_width: float
    page_height: float
    full_text: str
    opening_excerpt: str
    word_count: int
    is_valid: bool = True
    skip_reason: str = ""
    paragraphs: List[ParagraphResult] = field(default_factory=list)

    # Tổng hợp có trọng số từ các đoạn hợp lệ (không cần quét GPU thừa 2 lần)
    bino_raw_score: Optional[float] = None
    bino_ai_prob: Optional[float] = None
    fastdetect_raw_score: Optional[float] = None
    fastdetect_ai_prob: Optional[float] = None
    stylometry_ai_prob: Optional[float] = None
    burstiness_std: float = 0.0
    ttr_value: float = 0.0
    cliche_hits: int = 0

    ensemble_ai_prob: float = 0.0
    model_votes: int = 0
    active_models: int = 0
    ai_level: str = "low"

    # Đạo văn 3 tầng cấp trang
    plagiarism_pct: float = 0.0
    plagiarism_sources: List[str] = field(default_factory=list)
    semantic_max_pct: float = 0.0
    paraphrase_count: int = 0
    semantic_sources: List[str] = field(default_factory=list)
    web_max_pct: float = 0.0
    web_match_count: int = 0
    web_sources: List[str] = field(default_factory=list)


@dataclass
class AuditSummary:
    """Thống kê tổng quan toàn bộ báo cáo kiểm tra."""

    pdf_filename: str
    pdf_path: str
    scan_time: str
    elapsed_seconds: float
    plagiarism_mode: str
    plagiarism_engine: str
    semantic_engine: str
    web_engine: str
    fastdetect_model_used: str
    ref_files_count: int
    total_pdf_pages: int
    valid_pages_count: int
    skipped_pages_count: int
    excluded_quotes_total: int
    total_paragraphs: int
    total_valid_words: int
    overall_ai_pct: float
    overall_plagiarism_pct: float
    overall_paraphrase_pct: float
    overall_web_pct: float
    high_ai_paragraphs: int
    medium_ai_paragraphs: int
    plagiarized_paragraphs: int
    paraphrased_paragraphs: int
    web_plagiarized_paragraphs: int
    clean_paragraphs: int
    high_ai_pages: int
    medium_ai_pages: int
    active_ai_models: List[str] = field(default_factory=list)
