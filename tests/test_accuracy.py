"""Kiểm thử các cải tiến độ chính xác v3.1.0."""

import unicodedata

import pymupdf as fitz

from pdf_auditor.ai_detectors import (
    binoculars_score_to_prob,
    compute_ensemble_from_probs,
    compute_ensemble_metrics,
    compute_stylometry_vn,
    fastdetect_score_to_prob,
)
from pdf_auditor.ai_detectors.ensemble import run_ai_detectors
from pdf_auditor.cli import parse_args
from pdf_auditor.extractor import extract_pdf
from pdf_auditor.models import AuditConfig, PageResult, ParagraphResult
from pdf_auditor.plagiarism.semantic import run_semantic_bge_layer
from pdf_auditor.plagiarism.verbatim import read_reference_file, winnowing_fallback_compare
from pdf_auditor.plagiarism.web import compute_sentence_snippet_similarity, select_web_query_candidates
from pdf_auditor.text_utils import analysis_text, normalize_unicode, text_confidence

AI_LONG = (
    "Trong bối cảnh chuyển đổi số, giải pháp tối ưu đóng vai trò quan trọng trong "
    "doanh nghiệp hiện đại. Ngoài ra, hệ thống mang lại nhiều lợi ích một cách toàn "
    "diện và một cách hiệu quả. Bên cạnh đó, có thể thấy rằng nền tảng vững chắc góp "
    "phần nâng cao năng suất lao động. Điều này cho thấy tầm quan trọng của việc đầu "
    "tư công nghệ một cách bài bản. Nhìn chung, doanh nghiệp cần có chiến lược phát "
    "triển phù hợp để thích ứng với xu hướng mới. Tóm lại, chuyển đổi số là yêu cầu "
    "tất yếu trong giai đoạn hiện nay."
)
HUMAN_LONG = (
    "Sáng nay tôi đến xưởng lúc bảy giờ, trời còn mưa nhỏ. Anh thợ bảo máy cắt lại "
    "kẹt phoi, lần thứ ba trong tháng này. Chúng tôi tháo nắp, vệ sinh mất gần nửa "
    "tiếng rồi mới chạy tiếp được lô hàng đầu tiên. Đến trưa thì xong hai phần ba "
    "kế hoạch. Chiều nay còn phải giao 40 chi tiết cho khách ở KCN Tràng Duệ, "
    "xe tải hẹn bốn giờ rưỡi qua lấy. Nếu máy lại kẹt thì chắc phải gọi thợ ngoài."
)


def _page(texts, page_num=1):
    paras = [
        ParagraphResult(page_num=page_num, para_index=i + 1, text=t,
                        word_count=len(t.split()), bbox=(0, 0, 100, 100))
        for i, t in enumerate(texts)
    ]
    return PageResult(page_num=page_num, page_width=595, page_height=842,
                      full_text="\n".join(texts), opening_excerpt=texts[0][:80],
                      word_count=sum(p.word_count for p in paras), is_valid=True,
                      paragraphs=paras)


def test_nfc_normalization_for_vietnamese():
    nfd = unicodedata.normalize("NFD", "tiếng Việt đóng vai trò quan trọng")
    assert normalize_unicode(nfd) == "tiếng Việt đóng vai trò quan trọng"
    assert "đóng vai trò quan trọng" in analysis_text(nfd)
    assert normalize_unicode("ﬁle") == "file"


def test_citations_and_urls_masked_in_analysis():
    text = "Kết quả này đã được báo cáo trước đó [1, 2] và tại https://example.com/paper.pdf hôm qua."
    masked = analysis_text(text)
    assert "[1" not in masked and "example.com" not in masked
    assert len(masked) == len(text)


def test_text_confidence_levels():
    assert text_confidence(" ".join(["từ"] * 30))[0] == "low"
    assert text_confidence(" ".join(["từ"] * 90))[0] == "medium"
    assert text_confidence(" ".join(["từ"] * 150))[0] == "high"
    numeric = " ".join(f"{i}.5" for i in range(80))
    assert text_confidence(numeric)[0] == "low"


def test_length_shrinkage_pulls_neural_prob_to_neutral():
    cfg = AuditConfig(pdf_path="x.pdf")
    _, _, ens_short, *_ = compute_ensemble_metrics(0.80, 2.6, 70.0, cfg, effective_words=40)
    _, _, ens_long, *_ = compute_ensemble_metrics(0.80, 2.6, 70.0, cfg, effective_words=400)
    assert ens_short < ens_long


def test_short_ai_paragraph_not_red_flagged_but_long_is():
    short = _page([AI_LONG.split(". ")[0] + ". " + AI_LONG.split(". ")[1] + "."])
    run_ai_detectors([short], AuditConfig(pdf_path="x.pdf", mock_ai=True))
    assert short.paragraphs[0].confidence == "low"
    assert short.paragraphs[0].ai_level != "high"

    long_page = _page([AI_LONG, AI_LONG.replace("doanh nghiệp", "tổ chức")])
    run_ai_detectors([long_page], AuditConfig(pdf_path="x.pdf", mock_ai=True))
    assert long_page.paragraphs[0].ai_level == "high"
    assert long_page.paragraphs[0].confidence in ("medium", "high")


def test_stylometry_long_ai_scores_higher_than_human():
    ai = compute_stylometry_vn(AI_LONG + " " + AI_LONG, lambda s: s)[0]
    human = compute_stylometry_vn(HUMAN_LONG + " " + HUMAN_LONG, lambda s: s)[0]
    assert ai > human + 20


def test_winnowing_ignores_punctuation_changes():
    original = ("Hệ thống kiểm tra tự động giúp giảm thời gian rà soát tài liệu, "
                "đồng thời nâng cao tính nhất quán giữa các lần đánh giá khác nhau.")
    copied = original.replace(",", " -").replace(".", "!")
    pct, spans_a, _ = winnowing_fallback_compare(copied, original, noise_t=25)
    assert pct > 60 and spans_a


def test_semantic_tfidf_threshold_catches_paraphrase():
    ref_text = (
        "Chương trình đào tạo kỹ năng số cho giáo viên tiểu học được triển khai tại "
        "ba tỉnh miền núi phía Bắc trong năm học vừa qua với sự tham gia của hơn "
        "hai nghìn học viên đến từ các trường vùng sâu vùng xa."
    )
    target = (
        "Khóa bồi dưỡng năng lực công nghệ cho thầy cô cấp một đã diễn ra ở ba tỉnh "
        "miền núi phía Bắc suốt năm học trước, thu hút trên hai nghìn giáo viên từ "
        "những trường thuộc khu vực vùng sâu vùng xa tham dự đầy đủ."
    )
    page = _page([target])
    cfg = AuditConfig(pdf_path="x.pdf", mock_ai=True)
    engine = run_semantic_bge_layer([page], "external", [{"label": "ref.txt", "text": ref_text}], cfg)
    assert engine.startswith("tfidf")
    # TF-IDF chỉ là dự phòng từ vựng: paraphrase đồng nghĩa cho tín hiệu
    # vừa phải (~28%) so với văn không liên quan (~5%); BGE-M3 là engine chính.
    assert page.paragraphs[0].semantic_max_pct > 25


def test_reference_chunks_are_overlapping_windows(tmp_path):
    long_ref = " ".join(f"câu số {i} nói về chủ đề kiểm tra chất lượng phần mềm." for i in range(60))
    ref_file = tmp_path / "ref.txt"
    ref_file.write_text(long_ref, encoding="utf-8")
    _, _, chunks = read_reference_file(ref_file)
    assert len(chunks) >= 3
    assert all(len(c["text"].split()) <= 140 for c in chunks)


def test_web_similarity_sequence_beats_bag_of_words():
    sentence = "học sinh trường trung học phổ thông chuyên lê hồng phong đạt giải nhất cuộc thi sáng tạo khoa học kỹ thuật cấp quốc gia"
    exact = "Tin vui: " + sentence + " năm nay."
    shuffled = "khoa học kỹ thuật sáng tạo cuộc thi cấp quốc gia giải nhất đạt học sinh trường trung học phổ thông chuyên lê hồng phong"
    sim_exact, _ = compute_sentence_snippet_similarity(sentence, exact)
    sim_shuffled, _ = compute_sentence_snippet_similarity(sentence, shuffled)
    assert sim_exact > 85
    assert sim_exact > sim_shuffled + 15


def test_zero_effective_words_shrinks_neural_probs_to_neutral():
    cfg = AuditConfig(pdf_path="x.pdf")
    bino, fd, ens, _votes, _active, level = compute_ensemble_metrics(0.75, 2.8, 99.0, cfg, effective_words=0)
    assert bino == 50.0 and fd == 50.0
    assert ens < 60.0
    assert level != "high"


def test_ensemble_from_probs_matches_metrics_without_shrinkage():
    cfg = AuditConfig(pdf_path="x.pdf")
    via_raw = compute_ensemble_metrics(0.75, 2.8, 82.0, cfg, effective_words=500)
    via_probs = compute_ensemble_from_probs(
        binoculars_score_to_prob(0.75), fastdetect_score_to_prob(2.8), 82.0, cfg
    )
    assert via_raw == via_probs


def test_stylometry_strong_alone_does_not_force_medium():
    cfg = AuditConfig(pdf_path="x.pdf")
    *_, level = compute_ensemble_metrics(1.2, 0.1, 99.0, cfg)
    assert level == "low"


def test_page_score_is_weighted_average_of_paragraph_probs():
    short_ai = (
        "Trong bối cảnh chuyển đổi số, giải pháp tối ưu đóng vai trò quan trọng. "
        "Ngoài ra, hệ thống mang lại nhiều lợi ích một cách toàn diện và hiệu quả. "
        "Bên cạnh đó, nền tảng vững chắc góp phần nâng cao năng suất lao động."
    )
    page = _page([short_ai, short_ai.replace("năng suất", "chất lượng")])
    run_ai_detectors([page], AuditConfig(pdf_path="x.pdf", mock_ai=True))
    max_para = max(p.ensemble_ai_prob for p in page.paragraphs)
    # Trang không được "thổi phồng" cao hơn mọi đoạn con sau khi đoạn ngắn bị shrinkage.
    assert page.ensemble_ai_prob <= max_para + 0.2
    assert page.ai_level == "medium"  # đoạn ngắn tin cậy thấp: tối đa vàng ở balanced


def test_semantic_keeps_paraphrase_signal_on_verbatim_paragraph():
    ref_text = (
        "Chương trình đào tạo kỹ năng số cho giáo viên tiểu học được triển khai tại "
        "ba tỉnh miền núi phía Bắc trong năm học vừa qua với sự tham gia của hơn "
        "hai nghìn học viên đến từ các trường vùng sâu vùng xa."
    )
    page = _page([ref_text])
    para = page.paragraphs[0]
    para.is_plagiarized = True
    cfg = AuditConfig(pdf_path="x.pdf", mock_ai=True)
    run_semantic_bge_layer([page], "external", [{"label": "ref.txt", "text": ref_text}], cfg)
    assert para.is_paraphrased


def test_web_candidates_take_multiple_sentences_per_page_and_round_robin():
    s1 = "Trong dot khao sat tai ba xuong co khi o Hai Phong thang truoc chung toi ghi nhan thoi gian cho may cat CNC trung binh len toi 18 phut moi ca."
    s2 = "Khi nhom thu nghiem quet ma QR truc tiep tai ban gia cong ty le sai lech phoi giam xuong con 1.9 phan tram sau hai tuan."
    s3 = "Nguyen nhan khong nam o phan cung ma do quy trinh ban giao ban ve giay bi chong cheo giua to thiet ke va kho vat tu."
    p1 = _page([s1, s2, s3], page_num=1)
    p2 = _page([s1.replace("Hai Phong", "Da Nang"), s2.replace("1.9", "2.4")], page_num=2)
    cands = select_web_query_candidates([p1, p2], max_queries=3)
    assert len(cands) == 3
    assert [para.page_num for para, _ in cands] == [1, 2, 1]

    # Không chọn lại đoạn đã bị gắn cờ nguyên văn và khử câu trùng trong cùng trang
    p1.paragraphs[0].is_plagiarized = True
    p1.paragraphs[1].text = p1.paragraphs[2].text
    cands2 = select_web_query_candidates([p1], max_queries=10)
    assert len(cands2) == 1 and cands2[0][0].para_index in (2, 3)


def test_ocr_flag_and_image_only_pdf_do_not_crash(tmp_path):
    assert parse_args(["--pdf", "x.pdf"]).enable_ocr is False
    assert parse_args(["--pdf", "x.pdf", "--ocr"]).enable_ocr is True

    pdf_path = tmp_path / "blank.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(pdf_path))
    doc.close()
    pages = extract_pdf(str(pdf_path), AuditConfig(pdf_path=str(pdf_path), enable_ocr=True))
    assert len(pages) == 1 and not pages[0].is_valid
