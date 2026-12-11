#!/usr/bin/env python3
"""Micro-benchmark hardware calibrator for tritonBLAS AnalyticalMatmulSelector."""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "include"))

from tritonblas.analytical.hardware import (  # noqa: E402
    HYGON_DCU_64G_PROFILE,
    RTX_4090_PROFILE,
    HardwareProfile,
)


def _median_cuda_ms(fn, n_warmup: int = 15, n_repeat: int = 50) -> float:
    import torch

    torch.cuda.synchronize()
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeat)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeat)]
    for i in range(n_repeat):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return float(statistics.median(times))


def _measure_copy_bandwidth_gbps(num_bytes: int, device: "torch.device", n_repeat: int = 50) -> float:
    import torch

    n_elems = max(1, num_bytes // 4)
    src = torch.randn(n_elems, device=device, dtype=torch.float32)
    dst = torch.empty_like(src)
    ms = _median_cuda_ms(lambda: dst.copy_(src), n_warmup=15, n_repeat=n_repeat)
    # Read + write = 2 * num_bytes
    return (2.0 * n_elems * 4) / (ms * 1e-3) / 1e9


def _measure_l2_read_bandwidth_gbps(num_bytes: int, device: "torch.device", n_repeat: int = 30) -> float:
    """Measure read-only L2 cache bandwidth via Triton .cg streaming kernel."""
    try:
        import torch
        import triton
        import triton.language as tl

        is_hip = getattr(torch.version, "hip", None) is not None

        @triton.jit
        def _l2_read_kernel(x_ptr, out_ptr, n_elems, REPS: tl.constexpr, BLOCK: tl.constexpr, USE_CG: tl.constexpr):
            pid = tl.program_id(0)
            base = (pid * BLOCK) % n_elems
            acc = tl.zeros((BLOCK,), dtype=tl.float32)
            for r in range(REPS):
                offs = (base + r * 4096 + tl.arange(0, BLOCK)) % n_elems
                if USE_CG:
                    acc += tl.load(x_ptr + offs, cache_modifier=".cg")
                else:
                    acc += tl.load(x_ptr + offs)
            if pid == 0:
                tl.store(out_ptr, tl.sum(acc, axis=0))

        n_elems = max(4096, num_bytes // 4)
        x = torch.randn(n_elems, device=device, dtype=torch.float32)
        out = torch.empty(1, device=device, dtype=torch.float32)
        reps, block, grid = 32, 1024, 4096
        total_bytes = grid * block * reps * 4
        ms = _median_cuda_ms(
            lambda: _l2_read_kernel[(grid,)](
                x, out, x.numel(), REPS=reps, BLOCK=block, USE_CG=(not is_hip), num_warps=8
            ),
            n_warmup=10,
            n_repeat=n_repeat,
        )
        return total_bytes / (ms * 1e-3) / 1e9
    except Exception:
        return _measure_copy_bandwidth_gbps(num_bytes, device, n_repeat=n_repeat)


def _measure_gemm_tflops(size: int, dtype_name: str, device: "torch.device") -> float:
    import torch

    m = n = k = int(size)
    flops = 2.0 * m * n * k

    if dtype_name == "fp8":
        if not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "_scaled_mm"):
            return 0.0
        a = torch.randn((m, k), device=device, dtype=torch.float16).to(torch.float8_e4m3fn)
        b = torch.randn((n, k), device=device, dtype=torch.float16).to(torch.float8_e4m3fn).t()
        scale_a = torch.ones((), device=device, dtype=torch.float32)
        scale_b = torch.ones((), device=device, dtype=torch.float32)

        def _run_fp8():
            try:
                return torch._scaled_mm(
                    a, b, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.float16, use_fast_accum=True
                )
            except TypeError:
                return torch._scaled_mm(a, b, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.float16)

        ms = _median_cuda_ms(_run_fp8, n_warmup=15, n_repeat=40)
        return flops / (ms * 1e-3) / 1e12

    dtype_map = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    tdtype = dtype_map[dtype_name]
    a = torch.randn((m, k), device=device, dtype=tdtype)
    b = torch.randn((k, n), device=device, dtype=tdtype)
    ms = _median_cuda_ms(lambda: torch.matmul(a, b), n_warmup=15, n_repeat=40)
    return flops / (ms * 1e-3) / 1e12


def calibrate(device_idx: int = 0, gemm_size: int = 4096) -> HardwareProfile:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm GPU is required to run hardware calibration.")

    device = torch.device(f"cuda:{device_idx}")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    is_hip = getattr(torch.version, "hip", None) is not None
    base = HYGON_DCU_64G_PROFILE if is_hip else RTX_4090_PROFILE

    l2_bytes = int(getattr(props, "L2_cache_size", 0) or base.l2_bytes)
    triton_smem = 0
    try:
        import triton
        triton_smem = int(triton.runtime.driver.active.utils.get_device_properties(device_idx).get("max_shared_mem", 0) or 0)
    except Exception:
        triton_smem = 0
    smem_optin = int(getattr(props, "max_shared_memory_per_block_optin", 0) or 0)
    smem_std = int(getattr(props, "shared_memory_per_block", 0) or 0)
    max_smem = triton_smem or smem_optin or smem_std or base.max_smem_bytes

    # DRAM copy size: at least 4x L2 cache (minimum 256 MB) to bypass L2 completely
    dram_bytes = max(256 * 1024 * 1024, 4 * l2_bytes)
    bw_dram_gbps = round(_measure_copy_bandwidth_gbps(dram_bytes, device, n_repeat=40), 2)

    # L2 read size: ~1/4 of L2 cache (at least 2 MB, max 16 MB) to stay resident inside L2
    l2_probe_bytes = max(2 * 1024 * 1024, min(16 * 1024 * 1024, l2_bytes // 4))
    bw_l2_gbps = round(_measure_l2_read_bandwidth_gbps(l2_probe_bytes, device, n_repeat=30), 2)

    tflops_fp32_acc = dict(base.tflops_fp32_acc)
    for dt in ("fp16", "bf16", "fp32", "fp8"):
        try:
            measured = _measure_gemm_tflops(gemm_size, dt, device)
            if measured > 0.0:
                tflops_fp32_acc[dt] = round(measured, 2)
        except Exception as exc:
            print(f"[warn] Skipping {dt} calibration: {exc}")

    # Note: on Ada RTX 4090, cuBLAS torch.matmul for FP16/BF16 defaults to FP32 acc (~165 TFLOPS)
    return HardwareProfile(
        name=str(props.name),
        backend="rocm" if is_hip else "cuda",
        num_sms=int(props.multi_processor_count),
        warp_size=int(getattr(props, "warp_size", base.warp_size) or base.warp_size),
        num_xcds=1,
        max_smem_bytes=max_smem,
        l2_bytes=l2_bytes,
        bw_dram_gbps=bw_dram_gbps,
        bw_l2_gbps=max(bw_l2_gbps, bw_dram_gbps * 1.5),
        l2_latency_ns=base.l2_latency_ns,
        dram_latency_ns=base.dram_latency_ns,
        max_regs_per_thread=base.max_regs_per_thread,
        regs_per_sm=int(getattr(props, "regs_per_multiprocessor", base.regs_per_sm) or base.regs_per_sm),
        tflops_fp32_acc=tflops_fp32_acc,
        mi_shapes=dict(base.mi_shapes),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate GPU hardware parameters for tritonBLAS.")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index (default: 0)")
    parser.add_argument("--size", type=int, default=4096, help="Square GEMM size for TFLOPS probe (default: 4096)")
    parser.add_argument(
        "--out",
        type=str,
        default="results/rtx4090/hw_profile.json",
        help="Output JSON path (default: results/rtx4090/hw_profile.json)",
    )
    args = parser.parse_args()

    profile = calibrate(device_idx=args.device, gemm_size=args.size)
    profile.to_json(args.out)
    print(f"Calibrated profile saved to {Path(args.out).resolve()}")
    print(
        f"  name={profile.name}, backend={profile.backend}, num_sms={profile.num_sms}, "
        f"warp={profile.warp_size}, smem={profile.max_smem_bytes} B, l2={profile.l2_bytes // (1024*1024)} MB"
    )
    print(
        f"  bw_dram={profile.bw_dram_gbps} GB/s, bw_l2={profile.bw_l2_gbps} GB/s, "
        f"tflops={profile.tflops_fp32_acc}"
    )


if __name__ == "__main__":
    main()
