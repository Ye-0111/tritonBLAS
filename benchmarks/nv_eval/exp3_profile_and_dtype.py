#!/usr/bin/env python3
"""Exp-3: Hardware profile calibration mismatch (3A) & Ada multi-dtype FP16/BF16/FP8 (3B)."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
INCLUDE_DIR = os.path.join(ROOT, "include")
if INCLUDE_DIR not in sys.path:
    sys.path.insert(0, INCLUDE_DIR)

from benchmarks.nv_eval.common_nv import (  # noqa: E402
    ManualSelector,
    bench_cold_l2,
    compute_ground_truth_ref,
    make_tensors,
    run_cublas_ref,
    tflops_from_ms,
    verify_correctness,
)
from benchmarks.nv_eval.metrics import (  # noqa: E402
    load_yaml_dataset,
    relative_throughput_pct,
    selection_loss_pct,
    summarize_losses,
)
from tritonblas.analytical import (  # noqa: E402
    AnalyticalMatmulSelector,
    MI300X_LEGACY_PROFILE,
    RTX_4090_UNCALIBRATED_PROFILE,
    load_hardware_profile,
)


def _load_oracle_map(exp2_summary_csv: Path) -> Dict[Tuple[int, int, int, str], float]:
    oracle_map: Dict[Tuple[int, int, int, str], float] = {}
    if not exp2_summary_csv.is_file():
        return oracle_map
    with exp2_summary_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (int(row["m"]), int(row["n"]), int(row["k"]), row["in_dtype"])
            oracle_map[key] = min(float(row["ana_p50_ms"]), float(row["ora_p50_ms"]))
    return oracle_map


def run_exp3a(hw_profile_arg: str, datasets: list[str], out_csv: str, exp2_csv: str, n_repeat: int) -> None:
    import torch
    import tritonblas

    hw_calibrated = load_hardware_profile(hw_profile_arg)
    profiles = [
        ("MI300X_Legacy", MI300X_LEGACY_PROFILE),
        ("4090_Uncalibrated_330T", RTX_4090_UNCALIBRATED_PROFILE),
        ("4090_Calibrated_165T", hw_calibrated),
    ]
    oracle_map = _load_oracle_map(Path(exp2_csv))

    cases = []
    for ds_path in datasets:
        ds_name = Path(ds_path).stem
        for row in load_yaml_dataset(ds_path):
            if "float8" in row["in_dtype"]:
                continue
            cases.append((ds_name, row))

    rows_out = []
    for ds_name, case in cases:
        m, n, k = int(case["m"]), int(case["n"]), int(case["k"])
        in_dt, out_dt = case["in_dtype"], case["out_dtype"]
        A, B, C, scaleA, scaleB, is_quant = make_tensors(m, n, k, in_dt, out_dt, case["transA"], case["transB"])
        ref = run_cublas_ref(A, B, scaleA, scaleB, C.dtype, is_quant)
        cublas_p50, _, _ = bench_cold_l2(lambda: run_cublas_ref(A, B, scaleA, scaleB, C.dtype, is_quant), n_repeat=n_repeat)
        ora_ms = oracle_map.get((m, n, k, in_dt))

        for pname, prof in profiles:
            sel = AnalyticalMatmulSelector(m, n, k, in_dt, in_dt, out_dt, streamk=True, hardware_profile=prof)
            # Launch on actual 4090 using real physical SM count, keeping the profile's chosen tile/stages/xcd
            exec_sel = ManualSelector(m, n, k, sel.best_breakdown.config, prof, sk_grid=min(sel.sk_grid, hw_calibrated.num_sms))
            pcfg = tritonblas.matmul_preamble(exec_sel)
            use_sk = sel.best_breakdown.mode == "streamk"
            fn = lambda: tritonblas.matmul_lt(A, B, C, exec_sel, pcfg, enable_streamk=use_sk)
            rst = (lambda: pcfg.reset(streamk=True)) if use_sk else None
            try:
                if rst is not None:
                    rst()
                C.zero_()
                fn()
                torch.cuda.synchronize()
                ok = verify_correctness(C, ref, in_dt, out_dt)
                p50, _, _ = bench_cold_l2(fn, reset_fn=rst, n_repeat=n_repeat)
                loss = selection_loss_pct(p50, ora_ms) if ora_ms else 0.0
                rel = relative_throughput_pct(cublas_p50, p50)
                tf = tflops_from_ms(m, n, k, p50)
            except Exception:
                ok, p50, loss, rel, tf = False, float("nan"), float("nan"), 0.0, 0.0

            rows_out.append(
                {
                    "dataset": ds_name,
                    "m": m,
                    "n": n,
                    "k": k,
                    "in_dtype": in_dt,
                    "profile": pname,
                    "tile": f"{sel.block_m}x{sel.block_n}x{sel.block_k}",
                    "num_stages": sel.num_stages,
                    "num_xcds": sel.num_sms,
                    "mode": sel.best_breakdown.mode,
                    "p50_ms": round(p50, 6) if ok else "",
                    "tflops": round(tf, 3),
                    "rel_cublas_pct": round(rel, 2),
                    "loss_pct": round(loss, 3) if ok else "",
                    "correct": ok,
                }
            )

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    for pname, _ in profiles:
        losses = [r["loss_pct"] for r in rows_out if r["profile"] == pname and isinstance(r["loss_pct"], float)]
        if losses and oracle_map:
            st = summarize_losses(losses)
            print(f"  {pname}: P50 loss={st['p50']:.2f}%, P90={st['p90']:.2f}%")
    print(f"Saved Exp-3A to {out_path}")


def run_exp3b(hw_profile_arg: str, dataset_path: str, out_csv: str, n_repeat: int) -> None:
    import torch
    import tritonblas

    hw = load_hardware_profile(hw_profile_arg)
    cases = load_yaml_dataset(dataset_path)
    rows_out = []

    for case in cases:
        m, n, k = int(case["m"]), int(case["n"]), int(case["k"])
        in_dt, out_dt = case["in_dtype"], case["out_dtype"]
        try:
            A, B, C, scaleA, scaleB, is_quant = make_tensors(m, n, k, in_dt, out_dt, case["transA"], case["transB"])
            ref = compute_ground_truth_ref(A, B, scaleA, scaleB, C.dtype, is_quant)
            cublas_p50, _, _ = bench_cold_l2(lambda: run_cublas_ref(A, B, scaleA, scaleB, C.dtype, is_quant), n_repeat=n_repeat)
        except Exception as exc:
            print(f"[skip] {in_dt} ({m},{n},{k}) unavailable: {exc}")
            continue

        sel = AnalyticalMatmulSelector(m, n, k, in_dt, in_dt, out_dt, streamk=True, hardware_profile=hw)
        pcfg = tritonblas.matmul_preamble(sel)
        use_sk = sel.best_breakdown.mode == "streamk"
        if is_quant:
            fn = lambda: tritonblas.matmul_a8w8_lt(A, B, scaleA, scaleB, C, sel, pcfg, enable_streamk=use_sk)
        else:
            fn = lambda: tritonblas.matmul_lt(A, B, C, sel, pcfg, enable_streamk=use_sk)
        rst = (lambda: pcfg.reset(streamk=True)) if use_sk else None
        if rst is not None:
            rst()
        C.zero_()
        fn()
        torch.cuda.synchronize()
        ok = verify_correctness(C, ref, in_dt, out_dt)
        p50, p20, p80 = bench_cold_l2(fn, reset_fn=rst, n_repeat=n_repeat)
        rows_out.append(
            {
                "m": m,
                "n": n,
                "k": k,
                "in_dtype": in_dt,
                "out_dtype": out_dt,
                "tile": f"{sel.block_m}x{sel.block_n}x{sel.block_k}",
                "block_m": sel.block_m,
                "block_n": sel.block_n,
                "block_k": sel.block_k,
                "num_stages": sel.num_stages,
                "num_warps": sel.num_warps,
                "mode": sel.best_breakdown.mode,
                "p50_ms": round(p50, 6),
                "tflops": round(tflops_from_ms(m, n, k, p50), 3),
                "cublas_tflops": round(tflops_from_ms(m, n, k, cublas_p50), 3),
                "rel_cublas_pct": round(relative_throughput_pct(cublas_p50, p50), 2),
                "correct": ok,
            }
        )
        print(
            f"[3B] {in_dt:14s} ({m},{n},{k}) -> tile={sel.block_m}x{sel.block_n}x{sel.block_k} "
            f"stg={sel.num_stages} | {tflops_from_ms(m,n,k,p50):.1f} TF ({relative_throughput_pct(cublas_p50, p50):.1f}% cuBLAS)"
        )

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if rows_out:
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            writer.writeheader()
            writer.writerows(rows_out)
    print(f"Saved Exp-3B to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp-3: Profile calibration mismatch & Ada multi-dtype.")
    parser.add_argument("--hw-profile", type=str, default="rtx4090")
    parser.add_argument("--out-dir", type=str, default="results/rtx4090")
    parser.add_argument("--datasets-3a", nargs="+", default=["datasets/nv_exp1_square.yaml", "datasets/nv_exp3_tail_128sm.yaml"])
    parser.add_argument("--dataset-3b", type=str, default="datasets/nv_exp1_square.yaml")
    parser.add_argument("--n-repeat", type=int, default=80)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    run_exp3a(args.hw_profile, args.datasets_3a, str(out_dir / "exp3a_profile_mismatch.csv"), str(out_dir / "exp2_summary.csv"), args.n_repeat)
    run_exp3b(args.hw_profile, args.dataset_3b, str(out_dir / "exp3b_multidtype.csv"), args.n_repeat)
