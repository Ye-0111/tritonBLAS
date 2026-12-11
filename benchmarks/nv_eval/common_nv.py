"""Shared CUDA tensor generation, ManualSelector wrapper, accuracy check, and cold-L2 bench."""

from __future__ import annotations

import os
import sys
from typing import Any, Callable, Optional, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INCLUDE_DIR = os.path.join(ROOT, "include")
if INCLUDE_DIR not in sys.path:
    sys.path.insert(0, INCLUDE_DIR)

from tritonblas.analytical import CandidateConfig, HardwareProfile  # noqa: E402


class ManualSelector:
    """Adapter exposing any explicit CandidateConfig with full Origami/Analytical selector attributes."""

    COUNTERS_PER_XCD = 4

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        cfg: CandidateConfig,
        hw: HardwareProfile,
        sk_grid: Optional[int] = None,
    ):
        self._m = int(m)
        self._n = int(n)
        self._k = int(k)
        self._cfg = cfg
        self.hardware_profile = hw
        self._hardware = hw.to_origami_stub()
        self._N_CU = int(hw.num_sms)
        self._ACTIVE_CU = int(hw.num_sms)
        self._sk_grid = min(int(sk_grid), hw.num_sms) if sk_grid is not None else int(hw.num_sms)
        total_tiles = ((m + cfg.block_m - 1) // cfg.block_m) * ((n + cfg.block_n - 1) // cfg.block_n)
        if total_tiles <= 512:
            self.COUNTERS_PER_XCD = 8
        elif total_tiles <= 1536:
            self.COUNTERS_PER_XCD = 4
        elif total_tiles <= 2048:
            self.COUNTERS_PER_XCD = 2
        else:
            self.COUNTERS_PER_XCD = 1

    @property
    def block_m(self) -> int:
        return self._cfg.block_m

    @property
    def block_n(self) -> int:
        return self._cfg.block_n

    @property
    def block_k(self) -> int:
        return self._cfg.block_k

    @property
    def group_m(self) -> int:
        return self._cfg.group_m

    @property
    def num_sms(self) -> int:
        return self.hardware_profile.num_xcds

    @property
    def num_stages(self) -> int:
        return self._cfg.num_stages

    @property
    def num_warps(self) -> int:
        return self._cfg.num_warps

    @property
    def waves_per_eu(self) -> int:
        return 0

    @property
    def even_k(self) -> bool:
        return self._k % self._cfg.block_k == 0

    @property
    def sk_grid(self) -> int:
        return self._sk_grid


def _torch_dtype(name: str):
    import torch

    clean = str(name).replace("torch.", "").strip()
    if not hasattr(torch, clean):
        raise ValueError(f"Unsupported torch dtype in current PyTorch build: {name}")
    return getattr(torch, clean)


def make_tensors(
    m: int,
    n: int,
    k: int,
    in_dtype_str: str,
    out_dtype_str: str,
    transA: str = "N",
    transB: str = "T",
    device: str = "cuda",
):
    """Allocate A, B, C and optional per-row/per-col scales for standard and FP8 GEMM."""
    import torch

    in_dt = _torch_dtype(in_dtype_str)
    out_dt = _torch_dtype(out_dtype_str)
    is_fp8 = "float8" in str(in_dt)

    if is_fp8:
        a_f32 = torch.randn((m, k), device=device, dtype=torch.float32) * 0.5
        b_f32 = torch.randn((n, k), device=device, dtype=torch.float32) * 0.5
        fp8_max = float(torch.finfo(in_dt).max)
        scale_a = (a_f32.abs().amax(dim=1).clamp(min=1e-6) / fp8_max).to(torch.float32)
        scale_b = (b_f32.abs().amax(dim=1).clamp(min=1e-6) / fp8_max).to(torch.float32)
        A = (a_f32 / scale_a[:, None]).to(in_dt)
        B = (b_f32 / scale_b[:, None]).to(in_dt).t()  # (K, N) col-major
        C = torch.empty((m, n), device=device, dtype=out_dt)
        return A, B, C, scale_a, scale_b, True

    scale = float(k) ** -0.25
    A = (
        (torch.randn((m, k), device=device, dtype=in_dt) * scale)
        if transA == "N"
        else (torch.randn((k, m), device=device, dtype=in_dt) * scale).t()
    )
    B = (
        (torch.randn((n, k), device=device, dtype=in_dt) * scale).t()
        if transB == "T"
        else (torch.randn((k, n), device=device, dtype=in_dt) * scale)
    )
    C = torch.empty((m, n), device=device, dtype=out_dt)
    return A, B, C, None, None, False


def run_cublas_ref(A, B, scaleA, scaleB, out_dtype, is_quantized: bool):
    """Execute PyTorch cuBLASLt reference matmul for FP16/BF16/FP32 or FP8."""
    import torch

    if not is_quantized:
        return torch.matmul(A, B)
    try:
        return torch._scaled_mm(
            A,
            B,
            scale_a=scaleA[:, None],
            scale_b=scaleB[None, :],
            out_dtype=out_dtype,
            use_fast_accum=True,
        )
    except TypeError:
        return torch._scaled_mm(
            A,
            B,
            scale_a=scaleA[:, None],
            scale_b=scaleB[None, :],
            out_dtype=out_dtype,
        )


def compute_ground_truth_ref(A, B, scaleA, scaleB, out_dtype, is_quantized: bool):
    """Compute exact FP32-accumulated reference output (handles FP8 scaling accurately)."""
    import torch

    if not is_quantized:
        return torch.matmul(A, B)
    ref_fp32 = torch.matmul(A.float(), B.float()) * (scaleA[:, None] * scaleB[None, :])
    return ref_fp32.to(out_dtype)


def verify_correctness(C, ref, in_dtype_str: str, out_dtype_str: str) -> bool:
    """Validate numerical accuracy against reference with precision-appropriate tolerances."""
    import torch

    try:
        if "float8" in in_dtype_str or "float8" in out_dtype_str:
            torch.testing.assert_close(C.to(torch.float32), ref.to(torch.float32), atol=2.0, rtol=0.2)
        elif "float32" in in_dtype_str and "float32" in out_dtype_str:
            torch.testing.assert_close(C.to(torch.float32), ref.to(torch.float32), atol=1e-2, rtol=1e-3)
        else:
            torch.testing.assert_close(C.to(torch.float32), ref.to(torch.float32), atol=0.5, rtol=0.05)
        return True
    except AssertionError:
        return False


def bench_cold_l2(
    fn: Callable[[], Any],
    reset_fn: Optional[Callable[[], None]] = None,
    n_warmup: int = 25,
    n_repeat: int = 100,
) -> Tuple[float, float, float]:
    """Benchmark fn using tritonblas.do_bench (512 MB L2 flush) returning (p50_ms, p20_ms, p80_ms)."""
    import tritonblas

    kwargs = {
        "n_warmup": n_warmup,
        "n_repeat": n_repeat,
        "quantiles": [0.5, 0.2, 0.8],
    }
    if reset_fn is not None:
        kwargs["reset_fn"] = reset_fn
    res = tritonblas.do_bench(fn, **kwargs)
    return float(res[0]), float(res[1]), float(res[2])


def tflops_from_ms(m: int, n: int, k: int, ms: float) -> float:
    """Compute achieved TFLOPS from matrix shape and latency in milliseconds."""
    if ms <= 0.0:
        return 0.0
    return (2.0 * m * n * k) / (ms * 1e-3) / 1e12
