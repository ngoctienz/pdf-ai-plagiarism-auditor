"""Hằng số mô hình, bảng màu tô sáng PDF và biểu thức chính quy tiếng Việt."""

from __future__ import annotations

import re
from typing import Dict, Tuple

# ==============================================================================
# Mô hình AI & Embedding mặc định (đỉnh VRAM ~6,5 GB trên Colab T4 15GB)
# ==============================================================================

# Cặp model chấm tín hiệu (base = observer, instruct = performer): một lượt forward cho cả
# Binoculars lẫn Fast-DetectGPT. Đổi cặp model -> phải khớp lại hệ số (benchmarks/fit_ai_model.py).
MODEL_BINOCULARS_OBSERVER = "Qwen/Qwen2.5-1.5B"
MODEL_BINOCULARS_PERFORMER = "Qwen/Qwen2.5-1.5B-Instruct"
# Model chấm phụ (Fast-DetectGPT), nạp tuần tự sau cặp model chính; thiếu nó vẫn chấm được.
MODEL_FASTDETECT_PRIMARY = "SeaLLMs/SeaLLMs-v3-1.5B"
MODEL_EMBEDDING_SEMANTIC = "BAAI/bge-m3"

# Ghim đúng commit SHA của từng model trên Hugging Face Hub để kết quả tái lập ổn định
MODEL_REVISIONS: Dict[str, str] = {
    MODEL_BINOCULARS_OBSERVER: "8faed761d45a263340a0528343f099c05c9a4323",
    MODEL_BINOCULARS_PERFORMER: "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    MODEL_FASTDETECT_PRIMARY: "c703175b0e87fddcbc0a7f94df4075b9b2e3f709",
    MODEL_EMBEDDING_SEMANTIC: "5617a9f61b028005a4858fdac845db406aefb181",
}

# ==============================================================================
# 5 màu tô sáng trực tiếp lên PDF (RGB chuẩn hóa 0..1)
# ==============================================================================

COLOR_PDF_AI_HIGH: Tuple[float, float, float] = (1.00, 0.70, 0.70)     # Đỏ nhạt: AI mức cao
COLOR_PDF_AI_MEDIUM: Tuple[float, float, float] = (1.00, 0.92, 0.55)   # Vàng nhạt: AI mức trung bình
COLOR_PDF_PLAGIARISM: Tuple[float, float, float] = (0.76, 0.68, 1.00)  # Tím nhạt: Copy nguyên văn (4A)
COLOR_PDF_PARAPHRASE: Tuple[float, float, float] = (0.68, 0.86, 1.00)  # Xanh dương nhạt: Paraphrase (4B)
COLOR_PDF_WEB_PLAG: Tuple[float, float, float] = (1.00, 0.81, 0.58)    # Cam nhạt: Trùng nguồn Internet (4C)

# ==============================================================================
# Biểu thức chính quy lọc nhiễu tài liệu & tách câu tiếng Việt
# ==============================================================================

CAPTION_RE = re.compile(
    r"^\s*(hình|bảng|sơ\s*đồ|biểu\s*đồ|lược\s*đồ|figure|fig\.|table|chart|diagram)"
    r"\s*\d+(?:[\.\-]\d+)*\s*[:\.\-–—]?\s*",
    re.IGNORECASE,
)

PAGE_NUMBER_ONLY_RE = re.compile(
    r"^\s*(?:[-–—|]?\s*(?:trang|page|tr\.?)?\s*\d+(?:\s*/\s*\d+)?\s*[-–—|]?)\s*$",
    re.IGNORECASE,
)

TOC_HEADING_RE = re.compile(
    r"\b(mục\s+lục|danh\s+mục\s+(?:hình|bảng|sơ\s*đồ|biểu\s*đồ|từ\s+viết\s+tắt|ký\s+hiệu)"
    r"|table\s+of\s+contents|list\s+of\s+(?:figures|tables|abbreviations))\b",
    re.IGNORECASE,
)

REFERENCES_HEADING_RE = re.compile(
    r"^\s*(?:[IVX\d\.\s]{0,6})?(?:danh\s+mục\s+)?(?:tài\s+liệu\s+tham\s+khảo|references|bibliography|phụ\s+lục|appendix)\b",
    re.IGNORECASE,
)

DOT_LEADER_RE = re.compile(r"(?:\.{4,}|…{2,}|(?:\.\s){4,})\s*\d*\s*$")

COVER_KEYWORDS_RE = re.compile(
    r"\b(bộ\s+giáo\s+dục|trường\s+đại\s+học|học\s+viện|phân\s+hiệu|"
    r"báo\s+cáo\s+(?:bài\s+tập\s+lớn|thực\s+tập|đồ\s+án|môn\s+học|học\s+phần)|"
    r"khóa\s+luận\s+tốt\s+nghiệp|luận\s+văn|đồ\s+án\s+tốt\s+nghiệp|"
    r"giảng\s+viên\s+hướng\s+dẫn|sinh\s+viên\s+thực\s+hiện|người\s+hướng\s+dẫn|"
    r"university\s+of|faculty\s+of|bachelor\s+thesis|master\s+thesis|supervisor)\b",
    re.IGNORECASE,
)

# Boilerplate thể chế & tiêu đề báo cáo: tên trường/khoa/bộ môn, tên học phần/đề tài,
# lời cảm ơn... lặp lại tự nhiên giữa các trang nên KHÔNG phải đạo văn khi đối chiếu nội bộ.
INSTITUTION_BOILERPLATE_RE = re.compile(
    r"(trường\s+đại\s+học|học\s+viện|phân\s+hiệu|bộ\s+môn|khoa\s+kỹ\s+thuật|"
    r"giảng\s+viên\s+hướng\s+dẫn|sinh\s+viên\s+thực\s+hiện|người\s+hướng\s+dẫn|"
    r"bài\s+tập\s+lớn|học\s+phần|đồ\s+án|khóa\s+luận|luận\s+văn|"
    r"phân\s+tích\s+và\s+thiết\s+kế\s+yêu\s+cầu|lời\s+cảm\s+ơn|lời\s+cam\s+đoan)",
    re.IGNORECASE,
)

# Nhãn/tiêu đề bảng đặc tả Use Case & bảng biểu: cấu trúc bảng lặp lại, không phải nội dung đạo văn.
TABLE_HEADER_RE = re.compile(
    r"(thuộc\s+tính\s+use\s+case|nội\s+dung\s+đặc\s+tả|tên\s+use\s+case|mã\s+use\s+case|"
    r"tác\s+nhân\s+chính|tác\s+nhân\s+phụ|điều\s+kiện\s+tiên\s+quyết|tiền\s+điều\s+kiện|"
    r"hậu\s+điều\s+kiện|luồng\s+sự\s+kiện|kịch\s+bản\s+chính|use\s+case\s+tổng\s+quát)",
    re.IGNORECASE,
)

# Tiêu đề trang front-matter đầu báo cáo (lời cảm ơn, cam đoan, nhận xét GVHD, mục lục, danh mục).
FRONT_MATTER_HEADING_RE = re.compile(
    r"^\s*(?:[ivx\d.\s]{0,6})?"
    r"(lời\s+cảm\s+ơn|lời\s+cam\s+đoan|lời\s+cảm\s+tạ|nhận\s+xét\s+của\s+giảng\s+viên|"
    r"mục\s+lục|danh\s+mục\s+(?:hình|bảng|sơ\s+đồ|biểu\s+đồ|từ\s+viết\s+tắt|ký\s+hiệu|tài\s+liệu))\b",
    re.IGNORECASE,
)

SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?…])\s+(?=[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ0-9\"“])"
)

# Nhận diện trích dẫn hợp lệ trong ngoặc kép (dài 18..550 ký tự)
QUOTED_SPAN_RE = re.compile(r"(?:“[^”]{18,550}”|\"[^\"]{18,550}\"|«[^»]{18,550}»)")

# Danh sách cụm từ nối rập khuôn đặc trưng văn bản do AI sinh ra (Việt & Anh)
VN_AI_CLICHES: Tuple[str, ...] = (
    "trong bối cảnh",
    "ngoài ra,",
    "bên cạnh đó,",
    "nhằm mục đích",
    "đóng vai trò quan trọng",
    "đóng vai trò then chốt",
    "tổng kết lại",
    "tóm lại,",
    "có thể thấy rằng",
    "một cách toàn diện",
    "một cách hiệu quả",
    "tối ưu hóa hiệu quả",
    "góp phần nâng cao",
    "hơn thế nữa,",
    "thêm vào đó,",
    "mang lại nhiều lợi ích",
    "đáp ứng nhu cầu ngày càng",
    "giải pháp tối ưu",
    "nền tảng vững chắc",
    "yếu tố then chốt",
    "cần lưu ý rằng",
    "điều này cho thấy",
    "nhìn chung,",
    "không chỉ",
    "mà còn",
    "từ đó giúp",
    "qua đó,",
    "nhờ đó,",
    "hướng tới mục tiêu",
    "đảm bảo tính",
    "nâng cao hiệu suất",
    "đặc biệt quan trọng",
    "không thể phủ nhận",
    "đáng chú ý là",
    "furthermore,",
    "moreover,",
    "in conclusion,",
    "plays a crucial role",
    "it is worth noting",
    "comprehensive",
)
