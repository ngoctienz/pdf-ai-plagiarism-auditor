"""Quản lý thiết bị (GPU/CPU), dọn dẹp VRAM và bảo vệ cache HuggingFace."""

from __future__ import annotations

import gc
import os
import shutil
from pathlib import Path


def cleanup_vram(stage_label: str = "") -> None:
    """Giải phóng RAM & GPU VRAM sau khi kết thúc mỗi tầng mô hình."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
            if stage_label:
                alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
                resv_mb = torch.cuda.memory_reserved() / (1024 ** 2)
                print(
                    f"   [VRAM Cleanup] Sau {stage_label}: "
                    f"Allocated={alloc_mb:.1f} MB | Reserved={resv_mb:.1f} MB"
                )
    except Exception:
        pass


def ensure_safe_hf_cache() -> str:
    """
    Đảm bảo HF_HOME luôn nằm trên ổ cục bộ (không chạy trực tiếp trên
    Google Drive FUSE `/content/drive/...` vì FUSE làm hỏng symlink + mmap
    của safetensors gây lỗi `SafetensorError: header too large`).
    """
    hf_home = os.environ.get("HF_HOME", "")
    if "/content/drive" in hf_home.replace("\\", "/"):
        safe_dir = "/content/hf_cache_local"
        os.makedirs(safe_dir, exist_ok=True)
        os.environ["HF_HOME"] = safe_dir
        print(
            f"⚠️  Phát hiện HF_HOME đang trỏ vào Google Drive FUSE ({hf_home}) — dễ gây hỏng .safetensors.\n"
            f"   -> Tự động chuyển HF_HOME sang ổ cục bộ an toàn: {safe_dir}"
        )
        hf_home = safe_dir
    elif not hf_home:
        hf_home = os.path.expanduser("~/.cache/huggingface")
    return hf_home


def purge_hf_model_cache(repo_id: str) -> None:
    """Xóa sạch thư mục cache bị hỏng của 1 model cụ thể để tải lại sạch."""
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    folder_name = "models--" + repo_id.replace("/", "--")
    for sub in ("hub", ""):
        cand = Path(hf_home) / sub / folder_name if sub else Path(hf_home) / folder_name
        if cand.exists():
            shutil.rmtree(cand, ignore_errors=True)
            print(f"   🧹 Đã xóa cache hỏng của {repo_id} tại: {cand}")


def resolve_device(device_pref: str) -> str:
    """Xác định thiết bị chạy thực tế ('cuda' hoặc 'cpu') từ tùy chọn cấu hình."""
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False
    if device_pref == "cpu":
        return "cpu"
    if device_pref == "cuda":
        return "cuda" if has_cuda else "cpu"
    return "cuda" if has_cuda else "cpu"
