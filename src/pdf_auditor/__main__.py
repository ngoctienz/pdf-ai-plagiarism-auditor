"""Hỗ trợ chạy trực tiếp dưới dạng module: `python -m pdf_auditor --pdf ...`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
