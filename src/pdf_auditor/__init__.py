"""PDF AI & Plagiarism Auditor — Hệ thống Kiểm tra AI & Đạo văn Tiếng Việt 4 lớp."""

from ._version import __version__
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
