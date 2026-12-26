# In tóm tắt kết quả e2e (so với nhãn kỳ vọng trong manifest.json) từ các báo cáo JSON.
import glob
import json
import sys

OUT = "/content/e2e"
manifest = json.load(open(f"{OUT}/manifest.json", encoding="utf-8"))
names = sys.argv[1:] or sorted(manifest)
for name in names:
    files = glob.glob(f"{OUT}/out_{name}/{name}_report.json")
    if not files:
        print(f"\n### {name}: CHƯA CÓ BÁO CÁO")
        continue
    r = json.load(open(files[0], encoding="utf-8"))
    s = r["summary"]
    exp = manifest[name]
    print(
        f"\n### {name}: AI toàn tài liệu = {s['ai_verdict'].upper()} | điểm AI TB {s['overall_ai_pct']}% | "
        f"đoạn đỏ/vàng {s['high_ai_paragraphs']}/{s['medium_ai_paragraphs']} | nguyên văn {s['overall_plagiarism_pct']}% | "
        f"viết lại {s['overall_paraphrase_pct']}% | web {s['overall_web_pct']}% | {s['elapsed_seconds']:.0f}s"
    )
    print(f"    {s['ai_verdict_text']}")
    print(f"    lớp neural: {s['neural_layers']} | model phụ: {s['fastdetect_model_used']} | hiệu chuẩn: {s.get('ai_calibration', {}).get('source', '-')}")
    print(f"    phạm vi đạo văn: {s['plagiarism_scope']}")
    paras = [pa for p in r["pages"] if p["is_valid"] for pa in p["paragraphs"]]
    for i, pa in enumerate(paras):
        e = exp[i]["kind"] if i < len(exp) else "?"
        ai, pl = pa["ai"], pa["plagiarism"]
        flags = []
        if pl["is_plagiarized"]:
            flags.append(f"NGUYÊN VĂN {pl['verbatim_pct']:.0f}%")
        if pl["is_paraphrased"]:
            m = pl["semantic_matches"][0] if pl["semantic_matches"] else {}
            flags.append(f"VIẾT LẠI {m.get('similarity_pct', 0):.0f}% [{m.get('evidence', '')[:80]}]")
        if pl["is_web_plagiarized"]:
            flags.append(f"WEB {pl['web_max_pct']:.0f}%")
        print(
            f"    {i + 1:2d}. [{e[:36]:36s}] {pa['word_count']:3d}t | AI {ai['ensemble_prob']:5.1f} "
            f"{ai['level']:11s} {ai['confidence']:6s} {ai['scorer_pattern'] or '-':6s} | {' + '.join(flags) or 'sạch'}"
        )
