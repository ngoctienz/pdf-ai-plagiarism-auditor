"""Cấu trúc dữ liệu trung tâm cho toàn bộ pipeline kiểm tra PDF."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# Giá trị mặc định của chế độ "balanced" — dùng làm mốc để preset chỉ ghi đè
# các trường người dùng chưa tự đặt giá trị khác.
_BALANCED_DEFAULTS: Dict[str, object] = {
    "ai_high_threshold": 85.0,
    "ai_medium_threshold": 60.0,
    "sentence_drilldown_min_prob": 55.0,
    "allow_low_confidence_medium": True,
}

# Preset độ nhạy (ngưỡng đặt trên xác suất AI % của mô hình tổng hợp — xem ai_detectors/scorer.py):
# - strict   : ưu tiên độ chính xác (giảm dương tính giả, chấp nhận bỏ sót).
# - balanced : mặc định.
# - screening: ưu tiên độ nhạy sàng lọc — hạ ngưỡng cảnh báo vàng, cho phép đoạn tin cậy thấp
#   lên mức vàng (không bao giờ lên đỏ); giữ ngưỡng đỏ khá cao để bảo vệ precision.
_SENSITIVITY_PRESETS: Dict[str, Dict[str, object]] = {
    "strict": {
        "ai_high_threshold": 92.0,
        "ai_medium_threshold": 70.0,
        "sentence_drilldown_min_prob": 70.0,
        "allow_low_confidence_medium": False,
    },
    "balanced": dict(_BALANCED_DEFAULTS),
    "screening": {
        "ai_high_threshold": 80.0,
        "ai_medium_threshold": 45.0,
        "sentence_drilldown_min_prob": 45.0,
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

    sentence_drilldown_min_prob: float = 55.0  # xác suất AI (%) để soi chi tiết cấp câu
    allow_low_confidence_medium: bool = True  # đoạn tin cậy thấp chỉ được lên mức vàng, không bao giờ lên đỏ

    # Tầng 4C — Quét nguồn Internet (mặc định TẮT vì câu trích từ tài liệu
    # sẽ được gửi tới DuckDuckGo/Wikipedia; chỉ bật khi người dùng đồng ý)
    enable_web_check: bool = False
    web_max_queries: int = 25
    web_min_similarity: float = 55.0  # % khớp token tối thiểu để ghi nhận trùng Web
    web_fetch_pages: int = 3  # số trang nguồn tải đầy đủ để xác minh mỗi truy vấn
    web_fetch_timeout: float = 10.0  # giây tải mỗi trang nguồn
    web_paragraph_min_coverage: float = 20.0  # % từ của đoạn văn trong khối trùng để ghi nhận copy rải rác
    web_time_budget: float = 900.0  # giây; dừng quét web khi vượt ngân sách thời gian
    web_semantic_verify: bool = True  # xác minh trang nguồn cả về ngữ nghĩa (bắt bản viết lại từ web)

    # Cặp model chấm tín hiệu (base = observer, instruct = performer) — hệ số trong
    # ai_detectors/coefficients.py gắn với đúng cặp này; đổi model thì phải khớp lại hệ số.
    bino_observer_model: Optional[str] = None  # None -> MODEL_BINOCULARS_OBSERVER
    bino_performer_model: Optional[str] = None  # None -> MODEL_BINOCULARS_PERFORMER
    bino_max_tokens: int = 512
    # Hiệu chuẩn HIỂN THỊ từng lớp (xác suất % để báo cáo giải thích); mức cảnh báo do
    # mô hình tổng hợp quyết định. Có thể khớp lại bằng benchmarks/fit_ai_model.py.
    bino_midpoint: float = 0.91
    bino_slope: float = 18.0
    fastdetect_model: Optional[str] = None  # model chấm phụ: None -> MODEL_FASTDETECT_PRIMARY, "none" -> tắt
    fastdetect_window_tokens: int = 128
    fastdetect_midpoint: float = 1.45
    fastdetect_slope: float = 1.8
    sentence_midpoint_shift: float = 0.35  # câu đơn lẻ rất nhiễu: midpoint cao hơn cấp đoạn

    # Mô hình tổng hợp (ai_detectors/scorer.py): khối ngữ cảnh để hạ nhiễu khi chấm từng đoạn
    ai_block_min_words: int = 110  # gộp các đoạn kề thành khối tối thiểu 110 từ
    ai_block_max_words: int = 280  # ... và tối đa 280 từ
    ai_min_own_words: int = 12  # đoạn ngắn hơn không chấm riêng, chỉ lấy điểm của khối
    ai_logit_midpoint: float = 0.0  # dịch điểm z (tự hiệu chuẩn)
    ai_logit_slope: float = 1.0

    # Tự hiệu chuẩn thang điểm lúc chạy (khi đổi model/môi trường; xem ai_detectors/autocalibrate.py)
    auto_calibrate: bool = False
    calibration_per_class: int = 60  # số mẫu mỗi lớp (người/AI); 0 = không hiệu chuẩn

    # Ngưỡng tổng hợp AI (xác suất % của mô hình tổng hợp)
    ai_high_threshold: float = 85.0    # đỏ
    ai_medium_threshold: float = 60.0  # vàng

    # Ngưỡng Đạo văn (4A CopyDetect + 4B ngữ nghĩa)
    plagiarism_para_pct_threshold: float = 15.0
    plagiarism_min_span_chars: int = 50
    # 4B: sàng lọc bằng cosine rồi XÁC MINH cấp câu + cụm từ (plagiarism/verification.py).
    # Ngưỡng đo trên 7.888 cặp (đoạn, nguồn) luận văn có tín hiệu bge-m3: bản AI viết lại (Qwen-3B,
    # Qwen-1.5B, Phi-4-mini) với đúng nguồn, văn người với nhau, nội dung mới cùng chủ đề. Quy tắc
    # kết hợp bắt 97-99% bản viết lại; văn người bị gắn cờ giữa hai tài liệu khác nhau 3,8% (kiểm
    # tay: 11/13 là trùng lặp thật, 2 còn lại là lời cảm ơn văn mẫu).
    semantic_threshold: float = 0.85  # cosine bge-m3 rất cao -> ghi nhận viết lại, không cần thêm khớp câu
    semantic_candidate_threshold: float = 0.65  # cosine tối thiểu để thành ứng viên được xác minh
    semantic_sentence_threshold: float = 0.70  # cosine câu-câu (bge-m3) để tính là câu khớp
    semantic_min_sentence_coverage: float = 50.0  # % câu của đoạn phải khớp nguồn (nhánh cosine trung bình)
    semantic_min_sentence_mean: float = 0.74  # tương đồng TB của câu khớp tốt nhất, tính trên mọi câu
    semantic_web_sentence_mean: float = 0.76  # như trên nhưng khi đối chiếu cả trang web (nhiều câu hơn)
    semantic_cross_lingual_sentence_mean: float = 0.70  # khi đoạn và nguồn khác ngôn ngữ (bản dịch)
    semantic_verbatim_bigram_pct: float = 50.0  # >= 50% bigram nội dung trùng -> sao chép nguyên văn
    semantic_max_candidates: int = 5  # số nguồn ứng viên được xác minh cho mỗi đoạn
    tfidf_semantic_threshold: float = 0.35  # thang TF-IDF khác BGE-M3

    # Ngưỡng riêng cho chế độ NỘI BỘ (self): chỉ coi là đạo văn khi copy một khối văn xuôi
    # thực chất đủ dài, đã loại boilerplate thể chế/tiêu đề bảng/danh sách cấu trúc.
    # Tránh báo cáo giả việc lặp lại tên trường, học phần, tiêu đề Use Case, định nghĩa chuẩn.
    self_plagiarism_min_span_chars: int = 120
    self_plagiarism_para_pct_threshold: float = 30.0
    self_plagiarism_min_run_tokens: int = 12  # trùng ý nội bộ cần chuỗi trùng >= 12 từ...
    self_plagiarism_min_matched_pct: float = 30.0  # ...và >= 30% từ nằm trong khối trùng

    # Tối ưu hiệu năng & VRAM
    batch_size: int = 8
    max_para_chars: int = 2400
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
        if not 0.0 <= self.semantic_candidate_threshold <= self.semantic_threshold:
            raise ValueError("Cần 0 <= semantic_candidate_threshold <= semantic_threshold.")
        if not 0.0 < self.semantic_sentence_threshold <= 1.0 or not all(
            0.0 <= v <= 1.0
            for v in (self.semantic_min_sentence_mean, self.semantic_web_sentence_mean, self.semantic_cross_lingual_sentence_mean)
        ):
            raise ValueError(
                "semantic_sentence_threshold phải nằm trong (0, 1]; semantic_min_sentence_mean, "
                "semantic_web_sentence_mean và semantic_cross_lingual_sentence_mean trong [0, 1]."
            )
        if self.semantic_max_candidates < 1 or self.self_plagiarism_min_run_tokens < 1:
            raise ValueError("semantic_max_candidates và self_plagiarism_min_run_tokens phải >= 1.")
        if self.batch_size <= 0 or self.web_max_queries < 0:
            raise ValueError("batch_size phải > 0 và web_max_queries phải >= 0.")
        if not 0.0 <= self.web_min_similarity <= 100.0:
            raise ValueError("web_min_similarity phải nằm trong [0, 100].")
        for name in (
            "ai_high_threshold",
            "ai_medium_threshold", "plagiarism_para_pct_threshold",
            "self_plagiarism_para_pct_threshold", "self_plagiarism_min_matched_pct",
            "semantic_min_sentence_coverage", "semantic_verbatim_bigram_pct",
        ):
            if not 0.0 <= getattr(self, name) <= 100.0:
                raise ValueError(f"{name} phải nằm trong [0, 100].")
        if self.ai_medium_threshold > self.ai_high_threshold:
            raise ValueError("ai_medium_threshold không được lớn hơn ai_high_threshold.")
        if self.device not in ("auto", "cuda", "cpu"):
            raise ValueError("device phải là 'auto', 'cuda' hoặc 'cpu'.")
        if self.fastdetect_window_tokens <= 0:
            raise ValueError("fastdetect_window_tokens phải > 0.")
        if self.max_para_chars <= 0 or self.plagiarism_min_span_chars <= 0:
            raise ValueError("max_para_chars và plagiarism_min_span_chars phải > 0.")
        if self.self_plagiarism_min_span_chars <= 0:
            raise ValueError("self_plagiarism_min_span_chars phải > 0.")
        if self.bino_max_tokens < 64:
            raise ValueError("bino_max_tokens phải >= 64.")
        if not 0 < self.ai_min_own_words <= self.ai_block_min_words <= self.ai_block_max_words:
            raise ValueError("Cần 0 < ai_min_own_words <= ai_block_min_words <= ai_block_max_words.")
        if self.ai_logit_slope <= 0:
            raise ValueError("ai_logit_slope phải > 0.")
        if self.calibration_per_class < 0:
            raise ValueError("calibration_per_class phải >= 0.")
        if self.web_fetch_pages < 0 or self.web_fetch_timeout <= 0 or self.web_time_budget <= 0:
            raise ValueError("web_fetch_pages phải >= 0; web_fetch_timeout và web_time_budget phải > 0.")
        if not 0.0 <= self.web_paragraph_min_coverage <= 100.0:
            raise ValueError("web_paragraph_min_coverage phải nằm trong [0, 100].")
        if not 0.0 <= self.sentence_drilldown_min_prob <= 100.0:
            raise ValueError("sentence_drilldown_min_prob phải nằm trong [0, 100].")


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
    # Bằng chứng bổ sung sau khi xét cấp câu / cụm từ (None khi engine dự phòng không tính được)
    sentence_coverage: Optional[float] = None  # % câu của đoạn có câu khớp trong nguồn
    lexical_overlap_pct: Optional[float] = None  # % bigram nội dung của đoạn xuất hiện trong nguồn
    evidence: str = ""  # quy tắc đã ghi nhận (vd "khớp ý cấp câu", "trùng cụm từ")


@dataclass
class WebPlagiarismMatch:
    """Một nguồn Internet phát hiện bởi Tầng 4C (DuckDuckGo / Serper / Brave / Wikipedia VN)."""

    url: str
    title: str
    matched_sentence: str
    similarity_pct: float
    snippet: str
    matched_run_tokens: int = 0  # độ dài chuỗi từ trùng liên tiếp dài nhất với trang nguồn
    paragraph_coverage_pct: float = 0.0  # % từ của đoạn văn nằm trong các khối trùng >= 4 từ
    evidence: str = ""  # quy tắc đã ghi nhận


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

    # Tổng hợp: mô hình logistic trên tín hiệu của đoạn + khối ngữ cảnh + văn phong (ai_detectors/scorer.py)
    ensemble_ai_prob: float = 0.0
    model_votes: int = 0  # số nguồn tín hiệu riêng lẻ nghi AI (hiển thị "x/y")
    active_models: int = 0
    ai_level: str = "low"
    ai_pattern: str = ""  # bộ hệ số đã dùng: full12 | full10 | own6 | own5 | ctx6 | ctx5
    context_word_count: int = 0  # số từ của khối ngữ cảnh đã dùng khi chấm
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
    # Minh bạch: lớp neural nào thực sự chạy được, kết quả tự hiệu chuẩn và phạm vi đối chiếu đạo văn
    neural_layers: Dict[str, bool] = field(default_factory=dict)
    ai_calibration: Dict[str, Any] = field(default_factory=dict)
    plagiarism_scope: str = ""
    # Đánh giá toàn tài liệu (theo tỷ lệ số từ trong các đoạn bị gắn cờ)
    ai_verdict: str = ""  # low | medium | high | insufficient
    ai_verdict_text: str = ""  # diễn giải kèm căn cứ
    high_ai_word_pct: float = 0.0  # % số từ nằm trong đoạn đỏ
    flagged_ai_word_pct: float = 0.0  # % số từ nằm trong đoạn đỏ + vàng
