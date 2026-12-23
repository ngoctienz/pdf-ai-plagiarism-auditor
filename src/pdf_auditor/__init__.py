"""PDF AI & Plagiarism Auditor — Công cụ sàng lọc văn bản AI 3 lớp & Đạo văn 3 tầng tiếng Việt."""

from ._version import __version__
from .runtime import configure_runtime_env

# Đặt biến môi trường & bộ lọc cảnh báo TRƯỚC khi bất kỳ mô hình/thư viện nào được nạp
# (tránh log TensorFlow/torch_dtype trông như lỗi khi chạy trên Colab).
configure_runtime_env()

from .models import (
    AuditConfig,
    AuditSummary,
    PageResult,
    ParagraphResult,
    PlagiarismMatch,
    SemanticMatch,
    SentenceScore,
    WebPlagiarismMatch,
)
from .pipeline import run_pipeline

__all__ = [
    "__version__",
    "AuditConfig",
    "AuditSummary",
    "PageResult",
    "ParagraphResult",
    "PlagiarismMatch",
    "SemanticMatch",
    "SentenceScore",
    "WebPlagiarismMatch",
    "run_pipeline",
]
