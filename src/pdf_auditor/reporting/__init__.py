"""Module 5: Tổng hợp thống kê, xuất CSV, JSON và Dashboard HTML."""

from .csv_report import generate_csv_report
from .html_report import generate_html_report, render_rich_paragraph_body
from .json_report import generate_json_report
from .summary import build_audit_summary

__all__ = [
    "build_audit_summary",
    "generate_csv_report",
    "generate_html_report",
    "generate_json_report",
    "render_rich_paragraph_body",
]
