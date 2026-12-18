"""PDF AI & Plagiarism Auditor — Công cụ sàng lọc văn bản AI 3 lớp & Đạo văn 3 tầng tiếng Việt."""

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
