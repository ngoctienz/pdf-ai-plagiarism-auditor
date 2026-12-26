"""Hệ số mô hình chấm AI: hồi quy logistic trên tín hiệu đã chuẩn hóa.

TỰ SINH BỞI benchmarks/fit_ai_model.py — đừng sửa tay. Khớp lại bằng::

    python benchmarks/fit_ai_model.py --data <tín hiệu>.jsonl --write-coefficients \
        src/pdf_auditor/ai_detectors/coefficients.py

Ngày khớp: 2026-12-26 | số đoạn huấn luyện: 2890

Mỗi mô hình là một bộ `(features, mean, std, weight, bias)`; điểm logit

    z = b + Σ_i w_i · (x_i − mean_i) / std_i ,      P(AI) = 1 / (1 + e^(−z))

Tên tín hiệu có tiền tố phạm vi: `p_` = chính đoạn văn, `b_` = khối ngữ cảnh (110–280 từ
gồm đoạn đó và các đoạn kề). Tên mô hình nói lên tín hiệu nó cần:

  - `full12` : 6 tín hiệu của đoạn + 6 của khối (dùng khi có cả hai)
  - `full10` : như trên nhưng bỏ điểm Fast-DetectGPT của model chấm phụ
  - `own6` / `own5` : chỉ tín hiệu của riêng đoạn (đoạn đứng một mình giữa các tiêu đề)
  - `ctx6` / `ctx5` : chỉ tín hiệu của khối (đoạn quá ngắn để chấm riêng)

Hệ số gắn với đúng cặp model trong `constants.MODEL_BINOCULARS_*`; đổi model chấm thì phải khớp lại.
"""

from __future__ import annotations

from typing import Dict, List

SIGNAL_NAMES = ("xppl", "llr", "fd_base", "fd_ins", "fd_sea", "stylo")

AI_MODELS: Dict[str, Dict[str, List[float]]] = {
    "full12": {
        "features": ["p_xppl", "p_llr", "p_fd_base", "p_fd_ins", "p_fd_sea", "p_stylo", "b_xppl", "b_llr", "b_fd_base", "b_fd_ins", "b_fd_sea", "b_stylo"],
        "mean": [
            0.900560, 1.000779, 0.852088, -0.381155,
            1.097935, 36.109253, 0.908195, 1.000882,
            0.749431, -0.378094, 1.017868, 49.552697,
        ],
        "std": [
            0.113050, 0.031450, 1.272114, 1.423217,
            1.191935, 20.346256, 0.093357, 0.023623,
            1.039766, 1.151074, 0.987450, 35.797366,
        ],
        "weight": [
            -0.335844, 0.784337, -0.173826, -0.066937,
            0.067705, 0.104982, -0.917373, 1.657412,
            0.014716, -0.057110, -0.170798, 0.629613,
        ],
        "bias": 1.267384,
    },
    "full10": {
        "features": ["p_xppl", "p_llr", "p_fd_base", "p_fd_ins", "p_stylo", "b_xppl", "b_llr", "b_fd_base", "b_fd_ins", "b_stylo"],
        "mean": [
            0.900560, 1.000779, 0.852088, -0.381155,
            36.109253, 0.908195, 1.000882, 0.749431,
            -0.378094, 49.552697,
        ],
        "std": [
            0.113050, 0.031450, 1.272114, 1.423217,
            20.346256, 0.093357, 0.023623, 1.039766,
            1.151074, 35.797366,
        ],
        "weight": [
            -0.333696, 0.787915, -0.151837, -0.044554,
            0.105461, -0.890537, 1.668491, -0.048334,
            -0.106683, 0.625026,
        ],
        "bias": 1.267903,
    },
    "own6": {
        "features": ["p_xppl", "p_llr", "p_fd_base", "p_fd_ins", "p_fd_sea", "p_stylo"],
        "mean": [
            0.898569, 1.002004, 0.851725, -0.371552,
            1.086079, 36.572042,
        ],
        "std": [
            0.114341, 0.032472, 1.271363, 1.433770,
            1.189564, 20.584178,
        ],
        "weight": [
            -0.631159, 1.367842, -0.082857, 0.414266,
            0.095481, 0.597810,
        ],
        "bias": 0.798691,
    },
    "own5": {
        "features": ["p_xppl", "p_llr", "p_fd_base", "p_fd_ins", "p_stylo"],
        "mean": [
            0.898569, 1.002004, 0.851725, -0.371552,
            36.572042,
        ],
        "std": [
            0.114341, 0.032472, 1.271363, 1.433770,
            20.584178,
        ],
        "weight": [
            -0.659805, 1.362071, -0.048040, 0.440274,
            0.599453,
        ],
        "bias": 0.800733,
    },
    "ctx6": {
        "features": ["b_xppl", "b_llr", "b_fd_base", "b_fd_ins", "b_fd_sea", "b_stylo"],
        "mean": [
            0.908195, 1.000882, 0.749431, -0.378094,
            1.017868, 49.552697,
        ],
        "std": [
            0.093357, 0.023623, 1.039766, 1.151074,
            0.987450, 35.797366,
        ],
        "weight": [
            -1.074625, 1.957198, -0.009132, -0.120394,
            -0.113640, 0.714616,
        ],
        "bias": 1.063831,
    },
    "ctx5": {
        "features": ["b_xppl", "b_llr", "b_fd_base", "b_fd_ins", "b_stylo"],
        "mean": [
            0.908195, 1.000882, 0.749431, -0.378094,
            49.552697,
        ],
        "std": [
            0.093357, 0.023623, 1.039766, 1.151074,
            35.797366,
        ],
        "weight": [
            -1.050914, 1.964534, -0.056230, -0.153788,
            0.710961,
        ],
        "bias": 1.062738,
    },
}

AI_MODEL_INFO: Dict[str, object] = {
    "trained_on": "đoạn tiếng Việt có nhãn: tin tức ICCIES (người và AI) + luận văn thu thập trên GitHub (người viết; bản AI viết mới và viết lại nguồn bởi Qwen2.5-3B-Instruct, Qwen2.5-1.5B-Instruct, Phi-4-mini-instruct)",
    "n_rows": 2890,
    "cv_metrics": {
        "full12": {"n": 2410, "auroc": 0.9302, "tpr_fpr1": 0.551, "tpr_fpr5": 0.767, "fpr_tpr80": 0.0},
        "full10": {"n": 2410, "auroc": 0.9298, "tpr_fpr1": 0.56, "tpr_fpr5": 0.773, "fpr_tpr80": 0.0},
        "own6": {"n": 2890, "auroc": 0.857, "tpr_fpr1": 0.292, "tpr_fpr5": 0.539, "fpr_tpr80": 0.0042},
        "own5": {"n": 2890, "auroc": 0.8589, "tpr_fpr1": 0.292, "tpr_fpr5": 0.542, "fpr_tpr80": 0.0042},
        "ctx6": {"n": 2410, "auroc": 0.9245, "tpr_fpr1": 0.548, "tpr_fpr5": 0.747, "fpr_tpr80": 0.0},
        "ctx5": {"n": 2410, "auroc": 0.9241, "tpr_fpr1": 0.542, "tpr_fpr5": 0.751, "fpr_tpr80": 0.0},
    },
}
