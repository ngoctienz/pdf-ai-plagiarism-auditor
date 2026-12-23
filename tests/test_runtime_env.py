"""Kiểm thử cấu hình môi trường chạy: tắt log ồn ào của TensorFlow & cảnh báo torch_dtype."""

import os
import warnings

from pdf_auditor.runtime import configure_runtime_env


def test_configure_runtime_env_silences_tensorflow_and_torch_dtype_noise(monkeypatch):
    for key in ("USE_TF", "TRANSFORMERS_VERBOSITY", "TF_CPP_MIN_LOG_LEVEL", "TOKENIZERS_PARALLELISM"):
        monkeypatch.delenv(key, raising=False)
    configure_runtime_env()
    assert os.environ["USE_TF"] == "0"
    assert os.environ["TRANSFORMERS_VERBOSITY"] == "error"
    assert os.environ["TF_CPP_MIN_LOG_LEVEL"] == "3"
    assert os.environ["TOKENIZERS_PARALLELISM"] == "false"

    # Cảnh báo deprecation do thư viện bên thứ ba phát ra phải bị lọc (không lọt ra log).
    with warnings.catch_warnings(record=True) as caught:
        warnings.warn("`torch_dtype` is deprecated! Use `dtype` instead!", FutureWarning)
    assert not caught

    # Cảnh báo khác KHÔNG bị lọc nhầm.
    with warnings.catch_warnings(record=True) as caught_other:
        warnings.warn("canh bao khac", UserWarning)
    assert len(caught_other) == 1


def test_configure_runtime_env_respects_explicit_user_values(monkeypatch):
    monkeypatch.setenv("USE_TF", "1")
    configure_runtime_env()
    # setdefault: không ghi đè giá trị người dùng đã đặt tường minh.
    assert os.environ["USE_TF"] == "1"