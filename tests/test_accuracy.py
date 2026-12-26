"""Kiểm thử các cải tiến độ chính xác: chấm AI, xác minh đạo văn ngữ nghĩa, trích xuất."""

import unicodedata

import pymupdf as fitz

from pdf_auditor.ai_detectors import compute_stylometry_vn
from pdf_auditor.ai_detectors.ensemble import run_ai_detectors
from pdf_auditor.cli import parse_args
from pdf_auditor.extractor import extract_pdf
from pdf_auditor.models import AuditConfig, PageResult, ParagraphResult
from pdf_auditor.plagiarism.evidence import content_tokens
from pdf_auditor.plagiarism.semantic import run_semantic_bge_layer
from pdf_auditor.plagiarism.verification import (
    KIND_REWRITE,
    KIND_VERBATIM,
    PairEvidence,
    classify,
    is_cross_lingual,
    lexical_evidence,
    split_content_sentences,
    vietnamese_diacritic_ratio,
)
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
REF_TEXT = (
    "Chương trình đào tạo kỹ năng số cho giáo viên tiểu học được triển khai tại "
    "ba tỉnh miền núi phía Bắc trong năm học vừa qua với sự tham gia của hơn "
    "hai nghìn học viên đến từ các trường vùng sâu vùng xa."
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


def test_short_ai_paragraph_not_red_flagged_but_long_is():
    short = _page([AI_LONG.split(". ")[0] + ". " + AI_LONG.split(". ")[1] + "."])
    run_ai_detectors([short], AuditConfig(pdf_path="x.pdf", mock_ai=True))
    assert short.paragraphs[0].confidence == "low"
    assert short.paragraphs[0].ai_level != "high"

    long_page = _page([AI_LONG, AI_LONG.replace("doanh nghiệp", "tổ chức")])
    run_ai_detectors([long_page], AuditConfig(pdf_path="x.pdf", mock_ai=True))
    assert long_page.paragraphs[0].ai_level == "high"
    assert long_page.paragraphs[0].confidence in ("medium", "high")
    assert long_page.paragraphs[0].context_word_count == 2 * len(AI_LONG.split())


def test_mock_mode_marks_pattern_and_page_level():
    page = _page([AI_LONG])
    run_ai_detectors([page], AuditConfig(pdf_path="x.pdf", mock_ai=True))
    assert page.paragraphs[0].ai_level == "high"
    assert page.paragraphs[0].ai_pattern == "mock"
    assert page.ai_level == "high"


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


def test_semantic_fallback_flags_copy_but_not_unrelated_text():
    cfg = AuditConfig(pdf_path="x.pdf", mock_ai=True)
    lightly_edited = REF_TEXT.replace("được triển khai tại", "được tổ chức ở") + " Đây là câu bổ sung của người viết."
    page = _page([lightly_edited])
    engine = run_semantic_bge_layer([page], "external", [{"label": "ref.txt", "text": REF_TEXT}], cfg)
    assert engine.startswith("tfidf")
    assert page.paragraphs[0].is_paraphrased
    assert page.paragraphs[0].semantic_matches[0].evidence

    unrelated = _page([HUMAN_LONG])
    run_semantic_bge_layer([unrelated], "external", [{"label": "ref.txt", "text": REF_TEXT}], cfg)
    assert not unrelated.paragraphs[0].is_paraphrased
    assert unrelated.paragraphs[0].semantic_max_pct == 0.0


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


def test_page_score_is_weighted_average_of_paragraph_probs():
    short_ai = (
        "Trong bối cảnh chuyển đổi số, giải pháp tối ưu đóng vai trò quan trọng. "
        "Ngoài ra, hệ thống mang lại nhiều lợi ích một cách toàn diện và hiệu quả. "
        "Bên cạnh đó, nền tảng vững chắc góp phần nâng cao năng suất lao động."
    )
    page = _page([short_ai, short_ai.replace("năng suất", "chất lượng")])
    run_ai_detectors([page], AuditConfig(pdf_path="x.pdf", mock_ai=True))
    max_para = max(p.ensemble_ai_prob for p in page.paragraphs)
    # Trang là trung bình theo từ của các đoạn: không cao hơn mọi đoạn con.
    assert page.ensemble_ai_prob <= max_para + 0.2
    assert page.ai_level == "high" and page.model_votes == 2 and page.active_models == 2

    # Đoạn dưới 40 từ -> tin cậy thấp: đoạn và trang chỉ lên tối đa vàng (không bao giờ đỏ)
    tiny = _page([short_ai.split(". ")[0] + "."])
    run_ai_detectors([tiny], AuditConfig(pdf_path="x.pdf", mock_ai=True))
    assert tiny.paragraphs[0].confidence == "low" and tiny.paragraphs[0].ai_level == "medium"
    assert tiny.ai_level == "medium"


def test_semantic_keeps_signal_on_verbatim_paragraph():
    page = _page([REF_TEXT])
    para = page.paragraphs[0]
    para.is_plagiarized = True
    cfg = AuditConfig(pdf_path="x.pdf", mock_ai=True)
    run_semantic_bge_layer([page], "external", [{"label": "ref.txt", "text": REF_TEXT}], cfg)
    assert para.is_paraphrased
    assert "nguyên văn" in para.semantic_matches[0].evidence


def test_self_semantic_check_maps_windows_back_to_paragraphs():
    # Đoạn dài > 140 từ bị chia thành nhiều cửa sổ: chế độ NỘI BỘ phải quy cửa sổ về đúng đoạn
    # (hồi quy IndexError: dùng chỉ số cửa sổ để truy cập danh sách đoạn).
    long_a = " ".join(f"Đoạn kiểm tra thứ {i} mô tả quy trình kiểm thử phần mềm ở xưởng sản xuất." for i in range(14))
    filler = " ".join(f"Nội dung khác số {i} nói về thời tiết và giao thông trong tuần." for i in range(12))
    other = " ".join(f"Cuộc thi marathon thứ {i} được tổ chức tại thành phố vào tháng Ba." for i in range(12))
    pages = [
        _page([long_a, filler], page_num=1),
        _page([other, long_a.replace("phần mềm", "thiết bị")], page_num=2),
    ]
    run_semantic_bge_layer(pages, "self", [], AuditConfig(pdf_path="x.pdf", mock_ai=True))
    assert pages[0].paragraphs[0].is_paraphrased and pages[1].paragraphs[1].is_paraphrased
    # Đoạn khác hẳn nội dung không bị gắn cờ
    assert not pages[0].paragraphs[1].is_paraphrased and not pages[1].paragraphs[0].is_paraphrased


def test_verification_rules_separate_copy_rewrite_and_same_topic():
    cfg = AuditConfig(pdf_path="x.pdf")
    # Sao chép nguyên văn: trùng bigram cao, không cần cosine cao hay khớp cấp câu
    verbatim = PairEvidence(cosine=0.80, bigram_pct=62.0, longest_run=14, matched_pct=70.0)
    assert classify(verbatim, cfg)[0] == KIND_VERBATIM
    # Viết lại nguồn: cosine rất cao là đủ (đo lường: đòi khớp câu chỉ làm bỏ sót đoạn 2-3 câu)
    rewrite = PairEvidence(cosine=0.87, sentence_coverage=40.0, sentence_mean=0.80, bigram_pct=8.0)
    assert classify(rewrite, cfg)[0] == KIND_REWRITE
    assert "87%" in classify(rewrite, cfg)[1]
    # Viết lại ở cosine trung bình nhưng đa số câu khớp dày
    dense = PairEvidence(cosine=0.72, sentence_coverage=70.0, sentence_mean=0.84, bigram_pct=10.0)
    assert classify(dense, cfg)[0] == KIND_REWRITE
    # Bản dịch nặng: không trùng từ, cosine trung bình, nhưng từng câu vẫn khớp nguồn
    translated = PairEvidence(cosine=0.78, sentence_coverage=100.0, sentence_mean=0.76, bigram_pct=0.0)
    assert classify(translated, cfg)[0] == KIND_REWRITE
    # Cùng chủ đề: cosine khá cao nhưng hầu hết câu không khớp, không trùng cụm từ -> không ghi nhận
    assert classify(PairEvidence(cosine=0.82, sentence_coverage=30.0, sentence_mean=0.72, bigram_pct=9.0), cfg) == ("", "")
    assert classify(PairEvidence(cosine=0.79, sentence_coverage=60.0, sentence_mean=0.70, bigram_pct=5.0), cfg) == ("", "")
    # Đối chiếu cả trang web: cosine rất cao vẫn cần >= 50% câu khớp và tương đồng câu TB >= 0.76
    assert classify(PairEvidence(cosine=0.86, sentence_coverage=20.0), cfg, page=True) == ("", "")
    weak = PairEvidence(cosine=0.75, sentence_coverage=75.0, sentence_mean=0.75, bigram_pct=4.0)
    assert classify(weak, cfg)[0] == KIND_REWRITE
    assert classify(weak, cfg, page=True) == ("", "")
    # Bản dịch sang ngôn ngữ khác: cosine câu-câu của bge-m3 thấp hơn hẳn nên có ngưỡng riêng (0,70)
    assert vietnamese_diacritic_ratio(REF_TEXT) > 0.1
    assert is_cross_lingual(REF_TEXT, "The programme trained primary school teachers in three northern provinces.")
    assert not is_cross_lingual(REF_TEXT, REF_TEXT.replace("ba tỉnh", "năm tỉnh"))
    translated_low = PairEvidence(cosine=0.79, sentence_coverage=75.0, sentence_mean=0.73, cross_lingual=True)
    assert classify(translated_low, cfg)[0] == KIND_REWRITE
    assert "bản dịch" in classify(translated_low, cfg)[1]
    assert classify(PairEvidence(cosine=0.79, sentence_coverage=75.0, sentence_mean=0.73), cfg) == ("", "")


def test_lexical_evidence_folds_diacritics():
    with_diacritics = "Hệ thống quản lý kho hàng được triển khai tại ba xưởng của nhà máy."
    without_diacritics = "He thong quan ly kho hang duoc trien khai tai ba xuong cua nha may."
    bigram, longest, matched, pct = lexical_evidence(with_diacritics, without_diacritics)
    assert longest == 15 and pct == 100.0 and bigram == 100.0
    # "máy", "hệ" là từ khóa kỹ thuật, không bị coi là từ dừng (tránh đụng "may"/"he" tiếng Anh)
    assert "may" in content_tokens("Hệ thống máy tính") and "he" in content_tokens("Hệ thống máy tính")
    unrelated, longest_u, _, _ = lexical_evidence(with_diacritics, "Trời chiều nay mưa to lắm nên tổ nghỉ sớm.")
    assert longest_u <= 2 and unrelated < 10.0
    assert len(split_content_sentences(with_diacritics + " " + without_diacritics)) == 2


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


def test_web_excerpt_handles_tuple_match_blocks():
    # Hồi quy: trang nguồn có khối trùng thật thì tầng 4C crash vì _excerpt đọc khối như đối tượng .b/.size
    from pdf_auditor.plagiarism.web import _excerpt, page_match_stats, tokens_with_spans

    copied = "Hệ thống kiểm thử tự động giúp giảm thời gian rà soát tài liệu và nâng cao tính nhất quán."
    page_text = "Giới thiệu chung về quy trình. " + copied + " Kết luận và hướng phát triển."
    probe_toks, _ = tokens_with_spans(copied)
    page_toks, page_spans = tokens_with_spans(page_text)
    longest, matched, blocks = page_match_stats(probe_toks, page_toks)
    assert longest >= 12 and blocks and isinstance(blocks[0], tuple)
    excerpt = _excerpt(page_text, page_spans, blocks)
    assert excerpt.startswith("Hệ thống kiểm thử") and "nhất quán" in excerpt
    assert _excerpt(page_text, page_spans, [(0, 10_000, 5)]) == ""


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
