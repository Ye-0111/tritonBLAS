#!/usr/bin/env python3
"""Exp-4: Analytical model ablation study and Spearman rank correlation (runs on GPU or Mac CPU)."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
INCLUDE_DIR = os.path.join(ROOT, "include")
if INCLUDE_DIR not in sys.path:
    sys.path.insert(0, INCLUDE_DIR)

from benchmarks.nv_eval.metrics import (  # noqa: E402
    percentile,
    selection_loss_pct,
    spearman_rank_corr,
    summarize_losses,
)
from tritonblas.analytical import (  # noqa: E402
    AblationFlags,
    CandidateConfig,
    evaluate_candidate,
    load_hardware_profile,
)


def run_exp4(candidates_csv: str, hw_profile_arg: str, out_dir: str) -> None:
    hw = load_hardware_profile(hw_profile_arg)
    grouped: Dict[Tuple[str, int, int, int, str], List[Dict]] = defaultdict(list)

    with Path(candidates_csv).open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], int(row["m"]), int(row["n"]), int(row["k"]), row["in_dtype"])
            grouped[key].append(row)

    variants = [
        ("Full_Model", AblationFlags(use_l2_model=True, use_wave_tail=True, use_streamk=True)),
        ("wo_L2_HitRate", AblationFlags(use_l2_model=False, use_wave_tail=True, use_streamk=True)),
        ("wo_Wave_Tail", AblationFlags(use_l2_model=True, use_wave_tail=False, use_streamk=True)),
        ("wo_StreamK_Switch", AblationFlags(use_l2_model=True, use_wave_tail=True, use_streamk=False)),
    ]

    ablation_rows = []
    point_rows = []

    for vname, flags in variants:
        losses: List[float] = []
        rhos: List[float] = []

        for (ds_name, m, n, k, in_dt), cand_rows in grouped.items():
            best_measured_ms = min(float(r["search_p50_ms"]) for r in cand_rows)
            preds_us: List[float] = []
            meas_ms: List[float] = []

            best_pred = float("inf")
            picked_meas = best_measured_ms

            for r in cand_rows:
                # For wo_StreamK_Switch, disallow Stream-K mode candidates when picking Top-1
                mode = r["mode"]
                cfg = CandidateConfig(
                    block_m=int(r["block_m"]),
                    block_n=int(r["block_n"]),
                    block_k=int(r["block_k"]),
                    group_m=int(r["group_m"]),
                    num_stages=int(r["num_stages"]),
                    num_warps=int(r["num_warps"]),
                )
                bd = evaluate_candidate(m, n, k, in_dt, in_dt, in_dt, cfg, hw, flags)
                if bd is None:
                    continue
                pred_us = bd.sk_time_us if (mode == "streamk" and flags.use_streamk) else bd.dp_time_us
                actual_ms = float(r["search_p50_ms"])
                preds_us.append(pred_us)
                meas_ms.append(actual_ms)

                if vname == "Full_Model":
                    point_rows.append(
                        {
                            "dataset": ds_name,
                            "m": m,
                            "n": n,
                            "k": k,
                            "in_dtype": in_dt,
                            "mode": mode,
                            "predicted_us": round(pred_us, 3),
                            "measured_ms": round(actual_ms, 6),
                        }
                    )

                if not flags.use_streamk and mode == "streamk":
                    continue
                if pred_us < best_pred:
                    best_pred = pred_us
                    picked_meas = actual_ms

            if len(preds_us) >= 2:
                rhos.append(spearman_rank_corr(preds_us, meas_ms))
            losses.append(selection_loss_pct(picked_meas, best_measured_ms))

        stats = summarize_losses(losses)
        rho_p50 = percentile(rhos, 50.0) if rhos else 0.0
        rho_mean = sum(rhos) / len(rhos) if rhos else 0.0
        ablation_rows.append(
            {
                "variant": vname,
                "num_shapes": stats["count"],
                "loss_p50_pct": round(stats["p50"], 3),
                "loss_p90_pct": round(stats["p90"], 3),
                "loss_mean_pct": round(stats["mean"], 3),
                "within_5pct_ratio": round(stats["within_threshold_pct"], 2),
                "spearman_rho_p50": round(rho_p50, 4),
                "spearman_rho_mean": round(rho_mean, 4),
            }
        )
        print(
            f"[Exp-4] {vname:18s} | P50={stats['p50']:.2f}% P90={stats['p90']:.2f}% "
            f"<=5%={stats['within_threshold_pct']:.1f}% | Spearman rho(P50)={rho_p50:.3f}"
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with (out_path / "exp4_ablation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_rows)
    if point_rows:
        with (out_path / "exp4_spearman_points.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(point_rows[0].keys()))
            writer.writeheader()
            writer.writerows(point_rows)
    print(f"Saved Exp-4 results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp-4: Model ablation & Spearman rank correlation.")
    parser.add_argument("--candidates-csv", type=str, default="results/rtx4090/exp2_all_candidates.csv")
    parser.add_argument("--hw-profile", type=str, default="rtx4090")
    parser.add_argument("--out-dir", type=str, default="results/rtx4090")
    args = parser.parse_args()
    run_exp4(args.candidates_csv, args.hw_profile, args.out_dir)
