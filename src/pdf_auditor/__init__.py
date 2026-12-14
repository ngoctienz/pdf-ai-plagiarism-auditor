"""PDF AI & Plagiarism Auditor — Hệ thống Kiểm tra AI & Đạo văn Tiếng Việt 4 lớp."""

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

__version__ = "3.0.0"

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
