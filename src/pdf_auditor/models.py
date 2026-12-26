"""Cấu trúc dữ liệu trung tâm cho toàn bộ pipeline kiểm tra PDF."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# Giá trị mặc định của chế độ "balanced" — dùng làm mốc để preset chỉ ghi đè
# các trường người dùng chưa tự đặt giá trị khác.
_BALANCED_DEFAULTS: Dict[str, object] = {
    "ai_high_threshold": 75.0,
    "ai_medium_threshold": 50.0,
    "bino_vote_prob": 60.0,
    "bino_strong_prob": 80.0,
    "fastdetect_vote_prob": 65.0,
    "fastdetect_strong_prob": 80.0,
    "stylometry_vote_prob": 70.0,
    "stylometry_strong_prob": 90.0,
    "shrinkage_k": 25.0,
    "sentence_drilldown_min_prob": 45.0,
    "allow_low_confidence_medium": True,
}

# Preset độ nhạy:
# - strict   : ưu tiên độ chính xác (giảm dương tính giả, chấp nhận bỏ sót).
# - balanced : mặc định hiện hành.
# - screening: ưu tiên độ nhạy sàng lọc — hạ ngưỡng cảnh báo vàng (medium),
#   giảm shrinkage văn ngắn, cho phép đoạn ngắn/độ tin cậy thấp chỉ lên mức vàng
#   (không bao giờ lên đỏ); giữ nguyên ngưỡng đỏ để bảo vệ precision.
_SENSITIVITY_PRESETS: Dict[str, Dict[str, object]] = {
    "strict": {
        "ai_high_threshold": 80.0,
        "ai_medium_threshold": 62.0,
        "shrinkage_k": 60.0,
        "sentence_drilldown_min_prob": 55.0,
        "allow_low_confidence_medium": False,
    },
    "balanced": dict(_BALANCED_DEFAULTS),
    "screening": {
        "ai_high_threshold": 75.0,
        "ai_medium_threshold": 45.0,
        "shrinkage_k": 15.0,
        "sentence_drilldown_min_prob": 40.0,
        "allow_low_confidence_medium": True,
    },
}


def apply_sensitivity_preset(config: "AuditConfig") -> None:
    """Áp preset độ nhạy lên các trường còn ở giá trị mặc định (không ghi đè tùy chỉnh)."""
    preset = _SENSITIVITY_PRESETS.get(config.sensitivity)
    if not preset or config.sensitivity == "balanced":
        return
    for name, value in preset.items():
        if getattr(config, name) == _BALANCED_DEFAULTS[name]:
            setattr(config, name, value)


@dataclass
class AuditConfig:
    """Cấu hình toàn bộ phiên kiểm tra AI & Đạo văn."""

    pdf_path: str
    ref_dir: Optional[str] = None
    out_dir: Optional[str] = None
    min_words: int = 40
    noise_t: int = 25
    guarantee_t: int = 25

    # Loại trừ trích dẫn / tài liệu tham khảo
    exclude_quotes: bool = True
    exclude_references: bool = True
    enable_sentence_drilldown: bool = True
    # OCR trang PDF dạng ảnh scan (cần cài Tesseract + gói ngôn ngữ `vie`/`eng`)
    enable_ocr: bool = False

    # Chế độ độ nhạy: strict | balanced | screening (xem _SENSITIVITY_PRESETS)
    sensitivity: str = "balanced"

    # Hiệu chuẩn bổ sung (có thể fit bằng benchmarks/fit_calibration.py)
    shrinkage_k: float = 25.0  # k trong factor = w / (w + k) khi kéo xác suất neural về 50%
    fastdetect_window_agg: str = "p75"  # mean | p75 | max — gộp điểm các cửa sổ 128 token
    sentence_drilldown_min_prob: float = 45.0  # ngưỡng nghi AI để soi cấp câu
    allow_low_confidence_medium: bool = True  # đoạn tin cậy thấp chỉ được lên mức vàng, không bao giờ lên đỏ
    use_sentence_signal: bool = True  # tín hiệu cấp câu nâng đoạn trộn người+AI lên mức vàng
    sentence_signal_weight: float = 0.3

    # Tầng 4C — Quét nguồn Internet (mặc định TẮT vì câu trích từ tài liệu
    # sẽ được gửi tới DuckDuckGo/Wikipedia; chỉ bật khi người dùng đồng ý)
    enable_web_check: bool = False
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

    # Ngưỡng Lớp 3 (Stylometry tiếng Việt) — hiệu chuẩn lại trên mẫu ICCIES lớn:
    # ngưỡng 70 cho TPR ~77,7% / FPR ~5,8% cấp lớp (trước đây 65: 61,6% / 2,4%)
    stylometry_vote_prob: float = 70.0
    stylometry_strong_prob: float = 90.0

    # Ngưỡng tổng hợp Ensemble AI
    ai_high_threshold: float = 75.0    # >= 75% VÀ >= 2/3 lớp
    ai_medium_threshold: float = 50.0  # 50-74.9% HOẶC 1 lớp mạnh

    # Ngưỡng Đạo văn (4A CopyDetect + 4B BGE-M3)
    plagiarism_para_pct_threshold: float = 15.0
    plagiarism_min_span_chars: int = 50
    semantic_threshold: float = 0.85
    tfidf_semantic_threshold: float = 0.35  # thang TF-IDF khác BGE-M3

    # Ngưỡng riêng cho chế độ NỘI BỘ (self): chỉ coi là đạo văn khi copy một khối văn xuôi
    # thực chất đủ dài, đã loại boilerplate thể chế/tiêu đề bảng/danh sách cấu trúc.
    # Tránh báo cáo giả việc lặp lại tên trường, học phần, tiêu đề Use Case, định nghĩa chuẩn.
    self_plagiarism_min_span_chars: int = 120
    self_plagiarism_para_pct_threshold: float = 30.0

    # Tối ưu hiệu năng & VRAM
    batch_size: int = 8
    max_para_chars: int = 2400
    fastdetect_max_tokens: int = 512
    device: str = "auto"
    skip_ai: bool = False
    skip_plagiarism: bool = False
    mock_ai: bool = False

    def __post_init__(self) -> None:
        """Kiểm tra tính hợp lệ của cấu hình, báo lỗi rõ thay vì chạy sai lặng lẽ."""
        if self.sensitivity not in _SENSITIVITY_PRESETS:
            raise ValueError("sensitivity phải là 'strict', 'balanced' hoặc 'screening'.")
        apply_sensitivity_preset(self)
        if not self.pdf_path:
            raise ValueError("pdf_path không được để trống.")
        if self.min_words <= 0:
            raise ValueError("min_words phải > 0.")
        if self.noise_t <= 0 or self.guarantee_t < self.noise_t:
            raise ValueError("Cần 0 < noise_t <= guarantee_t.")
        if not 0.0 < self.semantic_threshold <= 1.0:
            raise ValueError("semantic_threshold phải nằm trong (0, 1].")
        if self.batch_size <= 0 or self.web_max_queries < 0:
            raise ValueError("batch_size phải > 0 và web_max_queries phải >= 0.")
        if not 0.0 <= self.web_min_similarity <= 100.0:
            raise ValueError("web_min_similarity phải nằm trong [0, 100].")
        for name in (
            "bino_vote_prob", "bino_strong_prob", "fastdetect_vote_prob",
            "fastdetect_strong_prob", "stylometry_vote_prob",
            "stylometry_strong_prob", "ai_high_threshold",
            "ai_medium_threshold", "plagiarism_para_pct_threshold",
            "self_plagiarism_para_pct_threshold",
        ):
            if not 0.0 <= getattr(self, name) <= 100.0:
                raise ValueError(f"{name} phải nằm trong [0, 100].")
        if self.ai_medium_threshold > self.ai_high_threshold:
            raise ValueError("ai_medium_threshold không được lớn hơn ai_high_threshold.")
        if self.device not in ("auto", "cuda", "cpu"):
            raise ValueError("device phải là 'auto', 'cuda' hoặc 'cpu'.")
        if self.fastdetect_window_tokens <= 0 or self.fastdetect_max_tokens <= 0:
            raise ValueError("fastdetect_window_tokens/max_tokens phải > 0.")
        if self.max_para_chars <= 0 or self.plagiarism_min_span_chars <= 0:
            raise ValueError("max_para_chars và plagiarism_min_span_chars phải > 0.")
        if self.self_plagiarism_min_span_chars <= 0:
            raise ValueError("self_plagiarism_min_span_chars phải > 0.")
        if self.shrinkage_k <= 0:
            raise ValueError("shrinkage_k phải > 0.")
        if self.fastdetect_window_agg not in ("mean", "p75", "max"):
            raise ValueError("fastdetect_window_agg phải là 'mean', 'p75' hoặc 'max'.")
        if not 0.0 <= self.sentence_drilldown_min_prob <= 100.0:
            raise ValueError("sentence_drilldown_min_prob phải nằm trong [0, 100].")
        if not 0.0 <= self.sentence_signal_weight <= 1.0:
            raise ValueError("sentence_signal_weight phải nằm trong [0, 1].")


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
    # Thống kê điểm cấp câu (chỉ có khi bật soi cấp câu cho đoạn nghi AI)
    sentence_ai_mean: Optional[float] = None
    sentence_ai_max: Optional[float] = None
    sentence_ai_ratio_high: Optional[float] = None

    # Tổng hợp Ensemble (45% Bino + 40% Fast-DetectGPT + 15% Stylometry)
    ensemble_ai_prob: float = 0.0
    model_votes: int = 0
    active_models: int = 0
    ai_level: str = "low"
    confidence: str = "medium"  # high | medium | low (low = không đủ căn cứ gắn cờ đỏ)
    confidence_reasons: List[str] = field(default_factory=list)
    effective_word_count: int = 0

    # Tầng 4A: Copy nguyên văn (CopyDetect)
    plagiarism_pct: float = 0.0
    is_plagiarized: bool = False
    plagiarism_matches: List[PlagiarismMatch] = field(default_factory=list)

    # Tầng 4B: Paraphrase / Ngữ nghĩa (BGE-M3)
    semantic_max_pct: float = 0.0
    is_paraphrased: bool = False
    semantic_matches: List[SemanticMatch] = field(default_factory=list)

    # Tầng 4C: Trùng nguồn Internet (Web Check)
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
    confidence: str = "medium"

    # Đạo văn 3 tầng cấp trang
    plagiarism_pct: float = 0.0
    plagiarism_sources: List[str] = field(default_factory=list)
    semantic_max_pct: float = 0.0
    paraphrase_count: int = 0
    semantic_sources: List[str] = field(default_factory=list)
    web_max_pct: float = 0.0
    web_match_count: int = 0
    web_sources: List[str] = field(default_factory=list)
    omitted_short_paragraphs: int = 0
    omitted_short_words: int = 0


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
    low_confidence_paragraphs: int = 0
    omitted_short_paragraphs: int = 0
    omitted_short_words: int = 0
    insufficient_ai_paragraphs: int = 0
    ai_scored_paragraphs: int = 0
