# Chạy trên VM Colab (CPU): báo cáo chuyển miền tin tức -> học thuật (dùng analyze_acad với dữ liệu học thuật đã sửa khoá).
import sys

sys.path.insert(0, "/content")
import analyze_acad as AA  # noqa: E402
import build_rows as B  # noqa: E402

NAME = {"xppl": "xppl", "llr": "inv", "fd_base": "fdb", "fd_ins": "fdi", "fd_sea": "fds", "stylo": "stylo"}


def items():
    out = []
    for u in B.acad_units():
        it = {"group": u["group"], "doc": u["doc"], "label": u["label"], "words": u["words"]}
        it.update({f"d_{NAME[k]}": (-v if k == "xppl" else v) for k, v in u["p"].items()})
        if u["b"]:
            it.update({f"c_{NAME[k]}": (-v if k == "xppl" else v) for k, v in u["b"].items()})
            it["ctx_words"] = u["b_words"]
        out.append(it)
    return out


AA.acad_items = items
AA.main()
