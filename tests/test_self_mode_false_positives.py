"""Kiểm thử hồi quy: chế độ NỘI BỘ (self) không báo cáo giả boilerplate/cấu trúc là đạo văn.

Tái hiện các dương tính giả trên báo cáo BTL PTTKYC: lời cảm ơn, tên trường/học phần,
tiêu đề bảng Use Case, danh sách chức năng BFD/DFD, định nghĩa 1NF/2NF/3NF, bảng CSDL.
Đồng thời bảo đảm copy văn xuôi thực chất đủ dài vẫn bị phát hiện (cả self lẫn external).
"""

from pathlib import Path

import pymupdf as fitz

from pdf_auditor.extractor import extract_pdf
from pdf_auditor.models import AuditConfig, PageResult, ParagraphResult
from pdf_auditor.plagiarism import run_plagiarism_check
from pdf_auditor.plagiarism.semantic import run_semantic_bge_layer
from pdf_auditor.text_utils import (
    is_boilerplate_or_structural,
    is_front_matter_start,
    is_structural_paragraph,
)

# Văn xuôi thực chất, không chứa boilerplate thể chế / cấu trúc bảng / danh sách.
GENUINE_PROSE = (
    "Kết quả khảo sát tại ba xưởng cơ khí ở Hải Phòng cho thấy thời gian chờ máy cắt CNC "
    "trung bình lên tới mười tám phút mỗi ca làm việc. Nguyên nhân chính không nằm ở phần "
    "cứng mà do quy trình bàn giao bản vẽ giấy bị chồng chéo giữa tổ thiết kế và kho vật tư."
)
INSTITUTION = (
    "Phân hiệu Trường Đại học Giao thông Vận tải tại TP. Hồ Chí Minh, số 450–451 đường "
    "Lê Văn Việt, phường Tăng Nhơn Phú, TP. Thủ Đức, TP. Hồ Chí Minh."
)
USECASE_HEADER = (
    "Thuộc tính Use Case Nội dung đặc tả chi tiết Tên Use Case 1.1 Đăng nhập hệ thống "
    "Tác nhân chính Giảng viên, Sinh viên, Phòng Đào tạo Mục tiêu Xác thực phiên làm việc."
)


def _mkpage(page_num: int, texts: list[str]) -> PageResult:
    paras = [
        ParagraphResult(
            page_num=page_num, para_index=i + 1, text=t,
            word_count=len(t.split()), bbox=(0, 0, 100, 100),
        )
        for i, t in enumerate(texts)
    ]
    return PageResult(
        page_num=page_num, page_width=595, page_height=842,
        full_text="\n".join(texts), opening_excerpt=texts[0][:80],
        word_count=sum(p.word_count for p in paras), is_valid=True, paragraphs=paras,
    )


def _cfg(**kw) -> AuditConfig:
    return AuditConfig(pdf_path="x.pdf", mock_ai=True, device="cpu", **kw)


# ---------------------------------------------------------------------------
# Bộ phân loại boilerplate / cấu trúc
# ---------------------------------------------------------------------------

def test_boilerplate_and_structure_classifier():
    assert is_boilerplate_or_structural(INSTITUTION)
    assert is_boilerplate_or_structural(USECASE_HEADER)
    assert is_boilerplate_or_structural("- 1.0 Quản lý tài khoản + 1.1 Xác thực đăng nhập + 1.2 Phân quyền")
    assert is_boilerplate_or_structural("MSSV CHAR(10) PK NOT NULL HoTen NVARCHAR(100) NOT NULL")
    # Văn xuôi thực chất không bị coi là boilerplate.
    assert not is_boilerplate_or_structural(GENUINE_PROSE)


def test_structural_paragraph_classifier():
    assert is_structural_paragraph(USECASE_HEADER)
    assert is_structural_paragraph("MSSV CHAR(10) PK NOT NULL HoTen NVARCHAR(100) NOT NULL NgaySinh DATE")
    assert is_structural_paragraph("- Dạng chuẩn 1 (1NF): mọi thuộc tính nguyên tố. - Dạng chuẩn 2 (2NF): đạt 1NF. - Dạng chuẩn 3 (3NF): đạt 2NF.")
    # Đoạn văn xuôi dài nhắc tên trường một lần KHÔNG bị loại nhầm.
    long_prose = GENUINE_PROSE + " " + GENUINE_PROSE + " Bộ môn Công nghệ Thông tin đã hỗ trợ nhóm khảo sát."
    assert not is_structural_paragraph(long_prose)


def test_front_matter_heading_detection():
    assert is_front_matter_start(["i", "LỜI CẢM ƠN", "Trong suốt quá trình học tập..."], 3, 59)
    assert is_front_matter_start(["iv", "MỤC LỤC", "LỜI CẢM ƠN ...."], 6, 59)
    assert is_front_matter_start(["NHẬN XÉT CỦA GIẢNG VIÊN HƯỚNG DẪN", "...."], 5, 59)
    # Tiêu đề chương ở thân bài (xa phần đầu) không bị nhầm là front-matter.
    assert not is_front_matter_start(["CHƯƠNG 3: PHÂN TÍCH HỆ THỐNG", "3.1. Khảo sát hiện trạng"], 20, 59)


# ---------------------------------------------------------------------------
# Tầng 4A self: boilerplate không bị gắn cờ, văn xuôi copy dài vẫn bị bắt
# ---------------------------------------------------------------------------

def test_self_mode_boilerplate_not_flagged_plagiarized():
    p1 = _mkpage(1, [INSTITUTION + " Nhóm thực hiện đề tài tại đây.", USECASE_HEADER])
    p2 = _mkpage(2, [INSTITUTION + " Địa điểm khảo sát của nhóm.", USECASE_HEADER])
    run_plagiarism_check([p1, p2], None, _cfg())
    for p in (p1, p2):
        for pa in p.paragraphs:
            assert not pa.is_plagiarized, f"Boilerplate bị báo giả: {pa.text[:50]}"


def test_self_mode_genuine_long_copy_still_flagged():
    p1 = _mkpage(1, [GENUINE_PROSE + " Đây là nhận định riêng của nhóm khảo sát."])
    p2 = _mkpage(2, [GENUINE_PROSE + " Phần bình luận thêm của tác giả bài viết."])
    run_plagiarism_check([p1, p2], None, _cfg())
    assert p1.paragraphs[0].is_plagiarized
    assert p2.paragraphs[0].is_plagiarized
    assert p1.paragraphs[0].plagiarism_pct >= 30.0


def test_external_mode_short_copy_still_detected(tmp_path: Path):
    # Chế độ external giữ ngưỡng span gốc (50 ký tự): copy ngắn vẫn bị bắt.
    shared = "quy trình bàn giao bản vẽ giấy bị chồng chéo giữa tổ thiết kế và kho vật tư"
    ref_dir = tmp_path / "refs"
    ref_dir.mkdir()
    (ref_dir / "ref.txt").write_text(f"Tài liệu gốc ghi nhận: {shared}. Hết trích dẫn.", encoding="utf-8")
    p1 = _mkpage(1, [f"Phần mở đầu bài báo cáo sinh viên. {shared} Ngoài ra nhóm còn bổ sung nhiều chỉ số."])
    mode, *_ = run_plagiarism_check([p1], str(ref_dir), _cfg())
    assert mode == "external"
    assert p1.paragraphs[0].is_plagiarized


# ---------------------------------------------------------------------------
# Tầng 4B self: tiêu đề bảng / danh sách không bị gắn cờ paraphrase
# ---------------------------------------------------------------------------

def test_self_mode_table_headers_not_paraphrased():
    p1 = _mkpage(1, [USECASE_HEADER])
    p2 = _mkpage(2, [USECASE_HEADER])
    run_semantic_bge_layer([p1, p2], "self", [], _cfg())
    assert not p1.paragraphs[0].is_paraphrased
    assert not p2.paragraphs[0].is_paraphrased
    # Không bày con số tương đồng gây hiểu nhầm khi không có phát hiện thực sự.
    assert p1.paragraphs[0].semantic_max_pct == 0.0


def test_self_mode_subthreshold_similarity_not_displayed():
    # Hai đoạn văn xuôi khác nhau nhưng cùng chủ đề: cosine dưới ngưỡng -> không hiển thị %.
    p1 = _mkpage(1, [GENUINE_PROSE])
    p2 = _mkpage(2, ["Công thức nấu phở bò truyền thống miền Bắc với nước dùng hầm xương ninh nhiều giờ."])
    run_semantic_bge_layer([p1, p2], "self", [], _cfg())
    assert not p1.paragraphs[0].is_paraphrased
    assert p1.paragraphs[0].semantic_max_pct == 0.0


# ---------------------------------------------------------------------------
# Tích hợp: trang lời cảm ơn bị loại khỏi trích xuất
# ---------------------------------------------------------------------------

def test_acknowledgments_page_excluded_from_extraction(tmp_path: Path):
    import pytest

    # Cần font Unicode để PDF hiển thị đúng dấu tiếng Việt (font mặc định Helvetica thay dấu bằng '?').
    font = next((f for f in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/times.ttf",
                             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                             "/Library/Fonts/Arial.ttf") if Path(f).is_file()), None)
    if font is None:
        pytest.skip("Không có font Unicode để dựng PDF tiếng Việt thử nghiệm")
    fk = {"fontfile": font, "fontname": "VN"}

    pdf_path = tmp_path / "report.pdf"
    doc = fitz.open()
    # Trang bìa
    pg = doc.new_page()
    pg.insert_textbox(fitz.Rect(60, 60, 530, 300),
                      "TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI\nPHÂN HIỆU TẠI TP. HỒ CHÍ MINH\n"
                      "BÁO CÁO BÀI TẬP LỚN\nMÔN: PHÂN TÍCH VÀ THIẾT KẾ YÊU CẦU\n"
                      "Giảng viên hướng dẫn: ThS. Nguyễn Văn A\nSinh viên thực hiện: Trần Văn B", fontsize=12, **fk)
    # Trang lời cảm ơn
    pg = doc.new_page()
    pg.insert_textbox(fitz.Rect(60, 60, 530, 400),
                      "LỜI CẢM ƠN\nTrong suốt quá trình học tập và hoàn thiện Bài tập lớn học phần "
                      "Phân tích và Thiết kế Yêu cầu, em đã nhận được sự dạy dỗ tận tâm từ quý thầy cô "
                      "Bộ môn Công nghệ Thông tin, Phân hiệu Trường Đại học Giao thông Vận tải tại TP. Hồ Chí Minh.",
                      fontsize=11, **fk)
    # Trang nội dung thực chất
    pg = doc.new_page()
    pg.insert_textbox(fitz.Rect(60, 60, 530, 400), GENUINE_PROSE, fontsize=11, **fk)
    doc.save(str(pdf_path))
    doc.close()

    pages = extract_pdf(str(pdf_path), AuditConfig(pdf_path=str(pdf_path), min_words=30))
    assert pages[1].is_valid is False
    assert "front-matter" in pages[1].skip_reason
    assert pages[2].is_valid is True