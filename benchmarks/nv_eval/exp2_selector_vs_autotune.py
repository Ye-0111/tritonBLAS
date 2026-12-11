#!/usr/bin/env python3
"""Exp-2: AnalyticalMatmulSelector vs @triton.autotune, Fixed Heuristic, and cuBLASLt on RTX 4090."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
from benchmarks.nv_eval.metrics import (  # noqa: E402
    break_even_calls,
    load_yaml_dataset,
    relative_throughput_pct,
    selection_loss_pct,
    summarize_losses,
)
from tritonblas.analytical import (  # noqa: E402
    AnalyticalMatmulSelector,
    CandidateConfig,
    generate_candidate_space,
    load_hardware_profile,
    normalize_dtype,
)
from tritonblas.analytical.cost_model import _compute_safe_sk_grid  # noqa: E402


def _bench_search_probe(fn, reset_fn=None, n_warmup: int = 3, n_repeat: int = 10) -> float:
    """Fast CUDA-event median latency probe (ms) for internal candidate search."""
    import torch

    for _ in range(n_warmup):
        if reset_fn is not None:
            reset_fn()
        fn()
    torch.cuda.synchronize()

    times_ms: List[float] = []
    for _ in range(n_repeat):
        if reset_fn is not None:
            reset_fn()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    times_ms.sort()
    return float(times_ms[len(times_ms) // 2])


def _run_selector_kernel(A, B, C, sel, preamble_cfg, mode: str) -> None:
    import tritonblas

    if mode == "streamk":
        tritonblas.matmul_lt(A, B, C, sel, preamble_cfg, enable_streamk=True, work_stealing=False)
    else:
        tritonblas.matmul_lt(A, B, C, sel, preamble_cfg, enable_streamk=False, work_stealing=False)


def run_exp2a(
    hw_profile_arg: str,
    datasets: List[str],
    out_dir: Path,
    n_repeat: int = 80,
    max_candidates: int = 0,
) -> None:
    import torch
    import tritonblas

    hw = load_hardware_profile(hw_profile_arg)
    fixed_cfg = CandidateConfig(block_m=128, block_n=128, block_k=32, group_m=8, num_stages=2, num_warps=8)

    cases = []
    for ds_path in datasets:
        ds_name = Path(ds_path).stem
        for row in load_yaml_dataset(ds_path):
            if "float8" in row["in_dtype"]:
                continue
            cases.append((ds_name, row))

    summary_rows: List[Dict] = []
    candidate_rows: List[Dict] = []

    for idx, (ds_name, case) in enumerate(cases, 1):
        m, n, k = int(case["m"]), int(case["n"]), int(case["k"])
        in_dt, out_dt = case["in_dtype"], case["out_dtype"]
        _, b_elem = normalize_dtype(in_dt)

        A, B, C, scaleA, scaleB, is_quant = make_tensors(m, n, k, in_dt, out_dt, case["transA"], case["transB"])
        ref = run_cublas_ref(A, B, scaleA, scaleB, C.dtype, is_quant)
        cublas_p50, cublas_p20, cublas_p80 = bench_cold_l2(
            lambda: run_cublas_ref(A, B, scaleA, scaleB, C.dtype, is_quant), n_repeat=n_repeat
        )

        # 1. Build shared candidate pool (persistent + streamk for promising tiles on tail/small shapes)
        pool = generate_candidate_space(hw, b_elem, b_elem)
        if max_candidates > 0:
            pool = pool[:max_candidates]

        # 2. Analytical selector timing (CPU) over the shared candidate pool
        sel_ana = AnalyticalMatmulSelector(
            m, n, k, in_dt, in_dt, out_dt, streamk=True, hardware_profile=hw, candidates=pool
        )
        ana_mode = sel_ana.best_breakdown.mode
        ana_cfg = sel_ana.best_breakdown.config
        if ana_cfg not in pool:
            pool.append(ana_cfg)

        cand_entries: List[Tuple[CandidateConfig, str, int]] = [(c, "persistent", hw.num_sms) for c in pool]
        # Add Stream-K option for top tile geometry candidates (group_m == 8) when grid is not wave-aligned
        n_sm = hw.num_sms
        seen_sk = set()
        for c in pool:
            if c.group_m != 8:
                continue
            nt = ((m + c.block_m - 1) // c.block_m) * ((n + c.block_n - 1) // c.block_n)
            if nt % n_sm != 0 or nt < n_sm:
                key = (c.block_m, c.block_n, c.block_k, c.group_m, c.num_stages, c.num_warps)
                if key not in seen_sk:
                    seen_sk.add(key)
                    sk_g = _compute_safe_sk_grid(nt, max(1, (k + c.block_k - 1) // c.block_k), c.block_m, c.block_n, b_elem, hw)
                    cand_entries.append((c, "streamk", sk_g))

        # 3. Exhaustive autotune search over shared candidate pool
        torch.cuda.synchronize()
        t_search_start = time.perf_counter()
        best_entry = None
        best_search_ms = float("inf")

        for cfg_c, mode_c, sk_g in cand_entries:
            msel = ManualSelector(m, n, k, cfg_c, hw, sk_grid=sk_g)
            pcfg = tritonblas.matmul_preamble(msel)
            fn = (
                (lambda s=msel, p=pcfg: tritonblas.matmul_lt(A, B, C, s, p, enable_streamk=True))
                if mode_c == "streamk"
                else (lambda s=msel, p=pcfg: tritonblas.matmul_lt(A, B, C, s, p, enable_streamk=False))
            )
            rst = (lambda p=pcfg: p.reset(streamk=True)) if mode_c == "streamk" else None
            try:
                if rst is not None:
                    rst()
                C.zero_()
                fn()
                torch.cuda.synchronize()
                ok = verify_correctness(C, ref, in_dt, out_dt)
                if not ok:
                    continue
                p50 = _bench_search_probe(fn, reset_fn=rst, n_warmup=3, n_repeat=10)
                candidate_rows.append(
                    {
                        "dataset": ds_name,
                        "m": m,
                        "n": n,
                        "k": k,
                        "in_dtype": in_dt,
                        "block_m": cfg_c.block_m,
                        "block_n": cfg_c.block_n,
                        "block_k": cfg_c.block_k,
                        "group_m": cfg_c.group_m,
                        "num_stages": cfg_c.num_stages,
                        "num_warps": cfg_c.num_warps,
                        "mode": mode_c,
                        "sk_grid": sk_g,
                        "search_p50_ms": round(p50, 6),
                    }
                )
                if p50 < best_search_ms:
                    best_search_ms = p50
                    best_entry = (cfg_c, mode_c, sk_g)
            except Exception:
                continue

        torch.cuda.synchronize()
        autotune_search_ms = (time.perf_counter() - t_search_start) * 1e3
        if best_entry is None:
            best_entry = (ana_cfg, ana_mode, sel_ana.sk_grid)

        # 4. Independent high-precision cold-L2 re-benchmark of Fixed, Analytical, and Oracle Winner
        ora_cfg, ora_mode, ora_sk = best_entry
        sel_ora = ManualSelector(m, n, k, ora_cfg, hw, sk_grid=ora_sk)
        pcfg_ora = tritonblas.matmul_preamble(sel_ora)
        pcfg_ana = tritonblas.matmul_preamble(sel_ana)
        sel_fix = ManualSelector(m, n, k, fixed_cfg, hw, sk_grid=hw.num_sms)
        pcfg_fix = tritonblas.matmul_preamble(sel_fix)

        ana_p50, ana_p20, ana_p80 = bench_cold_l2(
            lambda: _run_selector_kernel(A, B, C, sel_ana, pcfg_ana, ana_mode),
            reset_fn=(lambda: pcfg_ana.reset(streamk=True)) if ana_mode == "streamk" else None,
            n_repeat=n_repeat,
        )
        ora_p50, ora_p20, ora_p80 = bench_cold_l2(
            lambda: _run_selector_kernel(A, B, C, sel_ora, pcfg_ora, ora_mode),
            reset_fn=(lambda: pcfg_ora.reset(streamk=True)) if ora_mode == "streamk" else None,
            n_repeat=n_repeat,
        )
        fix_p50, _, _ = bench_cold_l2(
            lambda: _run_selector_kernel(A, B, C, sel_fix, pcfg_fix, "persistent"),
            n_repeat=n_repeat,
        )

        # Anchor oracle floor at min(ana_p50, ora_p50) in case analytical picked outside capped subset
        true_best_p50 = min(ana_p50, ora_p50)
        ana_loss = selection_loss_pct(ana_p50, true_best_p50)
        fix_loss = selection_loss_pct(fix_p50, true_best_p50)
        jitter_pct = ((ana_p80 - ana_p20) / ana_p50) * 100.0 if ana_p50 > 0 else 0.0
        be_calls = break_even_calls(
            autotune_search_ms * 1e-3, sel_ana.selection_time_us * 1e-6, ana_p50, ora_p50
        )

        summary_rows.append(
            {
                "dataset": ds_name,
                "m": m,
                "n": n,
                "k": k,
                "in_dtype": in_dt,
                "ana_tile": f"{ana_cfg.block_m}x{ana_cfg.block_n}x{ana_cfg.block_k}",
                "ana_gm": ana_cfg.group_m,
                "ana_stages": ana_cfg.num_stages,
                "ana_warps": ana_cfg.num_warps,
                "ana_mode": ana_mode,
                "ora_tile": f"{ora_cfg.block_m}x{ora_cfg.block_n}x{ora_cfg.block_k}",
                "ora_stages": ora_cfg.num_stages,
                "ora_mode": ora_mode,
                "selection_us": round(sel_ana.selection_time_us, 1),
                "autotune_search_ms": round(autotune_search_ms, 2),
                "ana_p50_ms": round(ana_p50, 6),
                "ana_p20_ms": round(ana_p20, 6),
                "ana_p80_ms": round(ana_p80, 6),
                "ora_p50_ms": round(ora_p50, 6),
                "fix_p50_ms": round(fix_p50, 6),
                "cublas_p50_ms": round(cublas_p50, 6),
                "ana_tflops": round(tflops_from_ms(m, n, k, ana_p50), 3),
                "ora_tflops": round(tflops_from_ms(m, n, k, ora_p50), 3),
                "cublas_tflops": round(tflops_from_ms(m, n, k, cublas_p50), 3),
                "ana_loss_pct": round(ana_loss, 3),
                "fix_loss_pct": round(fix_loss, 3),
                "rel_cublas_ana_pct": round(relative_throughput_pct(cublas_p50, ana_p50), 2),
                "rel_cublas_ora_pct": round(relative_throughput_pct(cublas_p50, ora_p50), 2),
                "jitter_pct": round(jitter_pct, 2),
                "break_even_calls": "" if be_calls is None else round(be_calls, 1),
            }
        )
        print(
            f"[{idx}/{len(cases)}] {ds_name} ({m},{n},{k}) {in_dt} | "
            f"loss={ana_loss:.2f}% | rel_cuBLAS={relative_throughput_pct(cublas_p50, ana_p50):.1f}% | "
            f"sel={sel_ana.selection_time_us:.0f}us vs tune={autotune_search_ms:.0f}ms"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "exp2_summary.csv"
    with sum_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    cand_path = out_dir / "exp2_all_candidates.csv"
    if candidate_rows:
        with cand_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(candidate_rows[0].keys()))
            writer.writeheader()
            writer.writerows(candidate_rows)

    ana_stats = summarize_losses([r["ana_loss_pct"] for r in summary_rows])
    fix_stats = summarize_losses([r["fix_loss_pct"] for r in summary_rows])
    print(f"\n=== Exp-2A Summary ({len(summary_rows)} shapes) ===")
    print(f"  Analytical Loss -> P50={ana_stats['p50']:.2f}%, P90={ana_stats['p90']:.2f}%, <=5%={ana_stats['within_threshold_pct']:.1f}%")
    print(f"  Fixed      Loss -> P50={fix_stats['p50']:.2f}%, P90={fix_stats['p90']:.2f}%, <=5%={fix_stats['within_threshold_pct']:.1f}%")


def run_exp2b_dynamic(
    hw_profile_arg: str,
    dataset_path: str,
    out_csv: str,
    cache_mode: str = "cold",
    max_candidates: int = 24,
) -> None:
    """Measure Cold JIT vs Warm JIT first-call latency across 50 unseen dynamic M shapes."""
    if cache_mode == "cold":
        tmp_cache = tempfile.mkdtemp(prefix="triton_cold_cache_")
        os.environ["TRITON_CACHE_DIR"] = tmp_cache

    import torch
    import triton
    from tritonblas.kernels.persistent_gemm_monolithic import persistent_matmul as mono_matmul

    hw = load_hardware_profile(hw_profile_arg)
    cases = load_yaml_dataset(dataset_path)
    pool = [c for c in generate_candidate_space(hw, 2, 2) if c.group_m == 8]
    # Build shared persistent candidate space used by BOTH Analytical and @triton.autotune
    if max_candidates > 0:
        pool = pool[:max_candidates]
    at_configs = [
        triton.Config(
            {
                "BLOCK_SIZE_M": c.block_m,
                "BLOCK_SIZE_N": c.block_n,
                "BLOCK_SIZE_K": c.block_k,
                "GROUP_SIZE_M": c.group_m,
                "NUM_SMS": hw.num_sms,
                "NUM_XCDS": hw.num_xcds,
                "CHUNK_SIZE": c.group_m * c.group_m,
                "BIAS": False,
                "EVEN_K": True,
                "CACHE_MODIFIER_A": None,
                "CACHE_MODIFIER_B": None,
                "QUANTIZED": False,
                "ALLOW_TF32": True,
            },
            num_stages=c.num_stages,
            num_warps=c.num_warps,
        )
        for c in pool
    ]
    autotuned_kernel = triton.autotune(configs=at_configs, key=["M", "N", "K"], warmup=5, rep=15)(mono_matmul)

    # For Warm JIT mode, pre-compile all configs on aligned (M=256) and unaligned (M=257) dummy shapes
    if cache_mode == "warm":
        for warm_m in (256, 257):
            wa = torch.randn((warm_m, 4096), device="cuda", dtype=torch.bfloat16)
            wb = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16).t()
            wc = torch.empty((warm_m, 4096), device="cuda", dtype=torch.bfloat16)
            for cfg in at_configs:
                mono_matmul[(hw.num_sms,)](
                    wa, wb, wc, None, None, None, warm_m, 4096, 4096,
                    wa.stride(0), wb.stride(1), wc.stride(0), wc.stride(1), 0,
                    stride_ak=wa.stride(1), stride_bk=wb.stride(0), **cfg.kwargs,
                    num_stages=cfg.num_stages, num_warps=cfg.num_warps,
                )
        torch.cuda.synchronize()
        autotuned_kernel.cache.clear()

    rows_out = []
    cum_ana_ms = 0.0
    cum_at_ms = 0.0
    for step, case in enumerate(cases, 1):
        m, n, k = int(case["m"]), int(case["n"]), int(case["k"])
        A, B, C, _, _, _ = make_tensors(m, n, k, case["in_dtype"], case["out_dtype"])
        torch.cuda.synchronize()

        # Analytical first call on the exact same mono_matmul kernel & pool
        t0 = time.perf_counter()
        sel = AnalyticalMatmulSelector(
            m, n, k, A.dtype, B.dtype, C.dtype, streamk=False, hardware_profile=hw, candidates=pool
        )
        mono_matmul[(hw.num_sms,)](
            A, B, C, None, None, None, m, n, k,
            A.stride(0), B.stride(1), C.stride(0), C.stride(1), 0,
            stride_ak=A.stride(1), stride_bk=B.stride(0),
            BLOCK_SIZE_M=sel.block_m,
            BLOCK_SIZE_N=sel.block_n,
            BLOCK_SIZE_K=sel.block_k,
            GROUP_SIZE_M=sel.group_m,
            NUM_SMS=hw.num_sms,
            NUM_XCDS=hw.num_xcds,
            CHUNK_SIZE=sel.group_m * sel.group_m,
            BIAS=False,
            EVEN_K=(k % sel.block_k == 0),
            CACHE_MODIFIER_A=None,
            CACHE_MODIFIER_B=None,
            QUANTIZED=False,
            ALLOW_TF32=True,
            num_stages=sel.num_stages,
            num_warps=sel.num_warps,
        )
        torch.cuda.synchronize()
        ana_first_ms = (time.perf_counter() - t0) * 1e3

        # Autotune first call
        t1 = time.perf_counter()
        autotuned_kernel[(hw.num_sms,)](
            A, B, C, None, None, None, m, n, k,
            A.stride(0), B.stride(1), C.stride(0), C.stride(1), 0,
            stride_ak=A.stride(1), stride_bk=B.stride(0),
        )
        torch.cuda.synchronize()
        at_first_ms = (time.perf_counter() - t1) * 1e3

        cum_ana_ms += ana_first_ms
        cum_at_ms += at_first_ms
        rows_out.append(
            {
                "step": step,
                "cache_mode": cache_mode,
                "m": m,
                "n": n,
                "k": k,
                "selection_us": round(sel.selection_time_us, 1),
                "ana_first_ms": round(ana_first_ms, 3),
                "autotune_first_ms": round(at_first_ms, 3),
                "cum_ana_ms": round(cum_ana_ms, 2),
                "cum_autotune_ms": round(cum_at_ms, 2),
            }
        )

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"Saved Exp-2B ({cache_mode}) to {out_path} | cum_ana={cum_ana_ms:.1f}ms vs cum_autotune={cum_at_ms:.1f}ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp-2: Analytical vs Autotune benchmark.")
    parser.add_argument("--hw-profile", type=str, default="rtx4090")
    parser.add_argument("--out-dir", type=str, default="results/rtx4090")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["datasets/nv_exp1_square.yaml", "datasets/nv_exp2_llm.yaml", "datasets/nv_exp3_tail_128sm.yaml"],
    )
    parser.add_argument("--dynamic-dataset", type=str, default="datasets/nv_exp4_dynamic50.yaml")
    parser.add_argument("--n-repeat", type=int, default=80)
    parser.add_argument("--max-candidates", type=int, default=0)
    parser.add_argument("--mode", choices=["all", "2a", "2b_cold", "2b_warm"], default="all")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.mode in ("all", "2a"):
        run_exp2a(args.hw_profile, args.datasets, out_dir, args.n_repeat, args.max_candidates)
    if args.mode in ("all", "2b_cold"):
        run_exp2b_dynamic(args.hw_profile, args.dynamic_dataset, str(out_dir / "exp2b_dynamic50_cold.csv"), "cold")
    if args.mode in ("all", "2b_warm"):
        run_exp2b_dynamic(args.hw_profile, args.dynamic_dataset, str(out_dir / "exp2b_dynamic50_warm.csv"), "warm")
