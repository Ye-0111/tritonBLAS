from __future__ import annotations

import importlib.util
import os
from typing import Any, Dict, Optional


def is_rocm_backend() -> bool:
    """Return True when running on ROCm/HIP rather than NVIDIA CUDA."""
    override = os.environ.get("TRITONBLAS_BACKEND", "").strip().lower()
    if override in ("rocm", "hip"):
        return True
    if override == "cuda":
        return False
    try:
        import torch

        return getattr(torch.version, "hip", None) is not None
    except ImportError:
        return False


def is_cuda_backend() -> bool:
    """Return True when running on NVIDIA CUDA (or defaulting to CUDA on non-HIP hosts)."""
    return not is_rocm_backend()


def has_origami_package() -> bool:
    """Return True if AMD's rocm-origami extension is installed and importable."""
    return importlib.util.find_spec("origami") is not None


def default_selector_mode() -> str:
    """Choose default selector backend ('analytical' or 'origami')."""
    override = os.environ.get("TRITONBLAS_SELECTOR", "").strip().lower()
    if override in ("analytical", "origami"):
        return override
    if is_rocm_backend() and has_origami_package():
        return "origami"
    return "analytical"


def build_launch_kwargs(
    num_stages: int,
    num_warps: int,
    waves_per_eu: int = 0,
    matrix_instr_nonkdim: int = 16,
    kpack: int = 1,
    backend: Optional[str] = None,
) -> Dict[str, Any]:
    """Build Triton kernel launch kwargs, stripping AMD-only hints on NVIDIA CUDA."""
    kwargs: Dict[str, Any] = {
        "num_stages": int(num_stages),
        "num_warps": int(num_warps),
    }
    use_rocm = (backend == "rocm") if backend is not None else is_rocm_backend()
    if use_rocm:
        kwargs["waves_per_eu"] = int(waves_per_eu)
        kwargs["matrix_instr_nonkdim"] = int(matrix_instr_nonkdim)
        kwargs["kpack"] = int(kpack)
    return kwargs
