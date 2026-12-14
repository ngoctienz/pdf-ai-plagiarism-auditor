"""Kiểm thử các cải tiến độ chính xác v3.1.0."""

import unicodedata

from pdf_auditor.ai_detectors import compute_ensemble_metrics, compute_stylometry_vn
from pdf_auditor.ai_detectors.ensemble import run_ai_detectors
from pdf_auditor.models import AuditConfig, PageResult, ParagraphResult
from pdf_auditor.plagiarism.semantic import run_semantic_bge_layer
from pdf_auditor.plagiarism.verbatim import read_reference_file, winnowing_fallback_compare
from pdf_auditor.plagiarism.web import compute_sentence_snippet_similarity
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
