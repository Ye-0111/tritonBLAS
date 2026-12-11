#!/usr/bin/env python3
"""Exp-1: Kernel optimization ladder on RTX 4090 (V0 Naive -> V1 Swizzle -> V2 Persistent -> V3 WS -> V4 Stream-K)."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
INCLUDE_DIR = os.path.join(ROOT, "include")
if INCLUDE_DIR not in sys.path:
    sys.path.insert(0, INCLUDE_DIR)

from benchmarks.nv_eval.common_nv import (  # noqa: E402
    ManualSelector,
    bench_cold_l2,
    make_tensors,
    run_cublas_ref,
    tflops_from_ms,
    verify_correctness,
)
from benchmarks.nv_eval.metrics import load_yaml_dataset, relative_throughput_pct  # noqa: E402
from tritonblas.analytical import AnalyticalMatmulSelector, CandidateConfig, load_hardware_profile  # noqa: E402

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
import tritonblas  # noqa: E402


@triton.jit
def _v0_v1_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    USE_SWIZZLE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    if USE_SWIZZLE:
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
    else:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_step in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k_step * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = acc.to(c_ptr.dtype.element_ty)
    c_ptrs = c_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def run_exp1(hw_profile_arg: str, datasets: list[str], out_csv: str, n_repeat: int) -> None:
    hw = load_hardware_profile(hw_profile_arg)
    fixed_cfg = CandidateConfig(block_m=128, block_n=128, block_k=32, group_m=8, num_stages=3, num_warps=8)

    cases = []
    for ds_path in datasets:
        ds_name = Path(ds_path).stem
        for row in load_yaml_dataset(ds_path):
            if "float8" in row["in_dtype"]:
                continue
            cases.append((ds_name, row))

    rows_out = []
    for idx, (ds_name, case) in enumerate(cases, 1):
        m, n, k = int(case["m"]), int(case["n"]), int(case["k"])
        in_dt, out_dt = case["in_dtype"], case["out_dtype"]
        A, B, C, scaleA, scaleB, is_quant = make_tensors(m, n, k, in_dt, out_dt, case["transA"], case["transB"])
        ref = run_cublas_ref(A, B, scaleA, scaleB, C.dtype, is_quant)
        ref_p50, ref_p20, ref_p80 = bench_cold_l2(
            lambda: run_cublas_ref(A, B, scaleA, scaleB, C.dtype, is_quant), n_repeat=n_repeat
        )
        rows_out.append(
            {
                "dataset": ds_name,
                "m": m,
                "n": n,
                "k": k,
                "in_dtype": in_dt,
                "variant": "Ref_cuBLASLt",
                "p50_ms": round(ref_p50, 6),
                "p20_ms": round(ref_p20, 6),
                "p80_ms": round(ref_p80, 6),
                "tflops": round(tflops_from_ms(m, n, k, ref_p50), 3),
                "rel_cublas_pct": 100.0,
                "correct": True,
            }
        )

        # Compute safe sk_grid matching AnalyticalMatmulSelector
        sk_sel = AnalyticalMatmulSelector(
            m, n, k, in_dt, in_dt, out_dt, streamk=True, hardware_profile=hw, candidates=[fixed_cfg]
        )
        sel = ManualSelector(m, n, k, fixed_cfg, hw, sk_grid=sk_sel.sk_grid)
        preamble_cfg = tritonblas.matmul_preamble(sel)

        grid_2d = (triton.cdiv(m, fixed_cfg.block_m) * triton.cdiv(n, fixed_cfg.block_n),)
        variants = [
            (
                "V0_naive",
                lambda: _v0_v1_gemm_kernel[grid_2d](
                    A, B, C, m, n, k,
                    A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1),
                    BLOCK_M=fixed_cfg.block_m, BLOCK_N=fixed_cfg.block_n, BLOCK_K=fixed_cfg.block_k,
                    GROUP_M=1, USE_SWIZZLE=False, num_stages=fixed_cfg.num_stages, num_warps=fixed_cfg.num_warps,
                ),
                None,
            ),
            (
                "V1_swizzle",
                lambda: _v0_v1_gemm_kernel[grid_2d](
                    A, B, C, m, n, k,
                    A.stride(0), A.stride(1), B.stride(0), B.stride(1), C.stride(0), C.stride(1),
                    BLOCK_M=fixed_cfg.block_m, BLOCK_N=fixed_cfg.block_n, BLOCK_K=fixed_cfg.block_k,
                    GROUP_M=fixed_cfg.group_m, USE_SWIZZLE=True, num_stages=fixed_cfg.num_stages, num_warps=fixed_cfg.num_warps,
                ),
                None,
            ),
            (
                "V2_persistent",
                lambda: tritonblas.matmul_lt(A, B, C, sel, preamble_cfg, enable_streamk=False, work_stealing=False),
                None,
            ),
            (
                "V3_work_stealing",
                lambda: tritonblas.matmul_lt(A, B, C, sel, preamble_cfg, enable_streamk=False, work_stealing=True),
                lambda: preamble_cfg.reset(streamk=False, work_stealing=True),
            ),
            (
                "V4_streamk",
                lambda: tritonblas.matmul_lt(A, B, C, sel, preamble_cfg, enable_streamk=True, work_stealing=False),
                lambda: preamble_cfg.reset(streamk=True, work_stealing=False),
            ),
        ]

        for vname, fn, reset_fn in variants:
            try:
                if reset_fn is not None:
                    reset_fn()
                C.zero_()
                fn()
                torch.cuda.synchronize()
                ok = verify_correctness(C, ref, in_dt, out_dt)
                p50, p20, p80 = bench_cold_l2(fn, reset_fn=reset_fn, n_repeat=n_repeat)
                tf = tflops_from_ms(m, n, k, p50)
                rel = relative_throughput_pct(ref_p50, p50)
            except Exception as exc:
                print(f"[warn] {vname} failed on ({m},{n},{k},{in_dt}): {exc}")
                ok, p50, p20, p80, tf, rel = False, float("nan"), float("nan"), float("nan"), 0.0, 0.0

            rows_out.append(
                {
                    "dataset": ds_name,
                    "m": m,
                    "n": n,
                    "k": k,
                    "in_dtype": in_dt,
                    "variant": vname,
                    "p50_ms": round(p50, 6) if ok else "",
                    "p20_ms": round(p20, 6) if ok else "",
                    "p80_ms": round(p80, 6) if ok else "",
                    "tflops": round(tf, 3),
                    "rel_cublas_pct": round(rel, 2),
                    "correct": ok,
                }
            )
        print(f"[{idx}/{len(cases)}] {ds_name} ({m},{n},{k}) {in_dt} done | cuBLASLt={tflops_from_ms(m,n,k,ref_p50):.1f} TF")

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"Saved Exp-1 results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp-1: Triton GEMM optimization ladder on RTX 4090.")
    parser.add_argument("--hw-profile", type=str, default="rtx4090")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["datasets/nv_exp1_square.yaml", "datasets/nv_exp3_tail_128sm.yaml"],
    )
    parser.add_argument("--out", type=str, default="results/rtx4090/exp1_kernel_ladder.csv")
    parser.add_argument("--n-repeat", type=int, default=80)
    args = parser.parse_args()
    run_exp1(args.hw_profile, args.datasets, args.out, args.n_repeat)
