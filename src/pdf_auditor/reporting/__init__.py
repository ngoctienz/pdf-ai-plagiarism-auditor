"""Module 5: Tổng hợp thống kê, xuất CSV và Dashboard HTML v3.0."""

from .csv_report import generate_csv_report
from .html_report import generate_html_report, render_rich_paragraph_body
from .summary import build_audit_summary

__all__ = [
    "build_audit_summary",
    "generate_csv_report",
    "generate_html_report",
    "render_rich_paragraph_body",
]
