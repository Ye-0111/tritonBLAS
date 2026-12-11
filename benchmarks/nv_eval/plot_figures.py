#!/usr/bin/env python3
"""Render the 6 RTX 4090 evaluation figures from CSV outputs in results/rtx4090/."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


def _read_csv(path: Path) -> List[Dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_all(results_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: Kernel Optimization Ladder (Exp-1)
    r1 = _read_csv(results_dir / "exp1_kernel_ladder.csv")
    if r1:
        variants = ["V0_naive", "V1_swizzle", "V2_persistent", "V3_work_stealing", "V4_streamk", "Ref_cuBLASLt"]
        by_ds = defaultdict(lambda: defaultdict(list))
        for row in r1:
            if row["correct"] == "True":
                by_ds[row["dataset"]][row["variant"]].append(float(row["tflops"]))

        fig, ax = plt.subplots(figsize=(9, 4.8))
        x = list(range(len(variants)))
        width = 0.35
        ds_names = sorted(by_ds.keys())
        for idx, ds in enumerate(ds_names):
            vals = [sum(by_ds[ds][v]) / max(1, len(by_ds[ds][v])) for v in variants]
            offsets = [xi + (idx - (len(ds_names) - 1) / 2) * width for xi in x]
            ax.bar(offsets, vals, width=width, label=ds)
        ax.set_xticks(x)
        ax.set_xticklabels(variants, rotation=15)
        ax.set_ylabel("Mean TFLOPS")
        ax.set_title("Exp-1: Triton GEMM Optimization Ladder on RTX 4090")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig1_kernel_ladder.png", dpi=160)
        plt.close(fig)

    # Fig 2: Selection Loss & Relative cuBLASLt Throughput (Exp-2A)
    r2 = _read_csv(results_dir / "exp2_summary.csv")
    if r2:
        ana_losses = sorted(float(x["ana_loss_pct"]) for x in r2)
        fix_losses = sorted(float(x["fix_loss_pct"]) for x in r2)
        rel_ana = [float(x["rel_cublas_ana_pct"]) for x in r2]
        rel_ora = [float(x["rel_cublas_ora_pct"]) for x in r2]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        cdf = [(i + 1) / len(ana_losses) * 100.0 for i in range(len(ana_losses))]
        ax1.plot(ana_losses, cdf, label="AnalyticalSelector", linewidth=2)
        ax1.plot(fix_losses, cdf, label="Fixed (128x128x32)", linestyle="--", linewidth=2)
        ax1.axvline(5.0, color="gray", linestyle=":", label="5% threshold")
        ax1.set_xlabel("Selection Loss (%)")
        ax1.set_ylabel("Cumulative Shapes (%)")
        ax1.set_title("Exp-2A: Selection Loss CDF (Lower is Better)")
        ax1.legend()
        ax1.grid(alpha=0.3)

        try:
            ax2.boxplot([rel_ana, rel_ora], tick_labels=["Analytical", "Oracle Autotune"])
        except TypeError:
            ax2.boxplot([rel_ana, rel_ora], labels=["Analytical", "Oracle Autotune"])
        ax2.set_ylabel("Relative Throughput vs cuBLASLt (%)")
        ax2.set_title("Exp-2A: Throughput Retention vs cuBLASLt")
        ax2.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig2_selection_loss_and_cublas.png", dpi=160)
        plt.close(fig)

    # Fig 3: Cold vs Warm JIT Dynamic 50-Shape Cumulative Time (Exp-2B)
    r2_cold = _read_csv(results_dir / "exp2b_dynamic50_cold.csv")
    r2_warm = _read_csv(results_dir / "exp2b_dynamic50_warm.csv")
    if r2_cold or r2_warm:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        if r2_cold:
            steps = [int(x["step"]) for x in r2_cold]
            ax.plot(steps, [float(x["cum_autotune_ms"]) / 1e3 for x in r2_cold], label="Autotune (Cold JIT)", linewidth=2)
            ax.plot(steps, [float(x["cum_ana_ms"]) / 1e3 for x in r2_cold], label="Analytical (Cold JIT)", linewidth=2)
        if r2_warm:
            steps = [int(x["step"]) for x in r2_warm]
            ax.plot(steps, [float(x["cum_autotune_ms"]) / 1e3 for x in r2_warm], label="Autotune (Warm JIT)", linestyle="--", linewidth=2)
            ax.plot(steps, [float(x["cum_ana_ms"]) / 1e3 for x in r2_warm], label="Analytical (Warm JIT)", linestyle="--", linewidth=2)
        ax.set_xlabel("Dynamic Request Index (Unseen M)")
        ax.set_ylabel("Cumulative First-Call Wall Time (s)")
        ax.set_title("Exp-2B: 50-Shape Dynamic Stream Cumulative Time (Cold vs Warm JIT)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig3_dynamic_cold_warm.png", dpi=160)
        plt.close(fig)

    # Fig 4: Hardware Profile Calibration Mismatch (Exp-3A)
    r3a = _read_csv(results_dir / "exp3a_profile_mismatch.csv")
    if r3a:
        by_prof = defaultdict(list)
        for row in r3a:
            if row["correct"] == "True" and row["rel_cublas_pct"]:
                by_prof[row["profile"]].append(float(row["rel_cublas_pct"]))
        profs = list(by_prof.keys())
        means = [sum(by_prof[p]) / max(1, len(by_prof[p])) for p in profs]
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.bar(profs, means, width=0.5)
        ax.set_ylabel("Mean Relative Throughput vs cuBLASLt (%)")
        ax.set_title("Exp-3A: Impact of Hardware Profile Calibration on RTX 4090")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_profile_mismatch.png", dpi=160)
        plt.close(fig)

    # Fig 5: Ada Multi-Dtype FP16 / BF16 / FP8 (Exp-3B)
    r3b = _read_csv(results_dir / "exp3b_multidtype.csv")
    if r3b:
        by_dt = defaultdict(list)
        for row in r3b:
            if row["correct"] == "True":
                by_dt[row["in_dtype"]].append((int(row["m"]), float(row["tflops"]), float(row["cublas_tflops"])))
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        for dt, pts in sorted(by_dt.items()):
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=f"Analytical ({dt})")
            ax.plot([p[0] for p in pts], [p[2] for p in pts], linestyle=":", marker="x", label=f"cuBLAS ({dt})")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Square Size M=N=K")
        ax.set_ylabel("TFLOPS")
        ax.set_title("Exp-3B: Ada Multi-Precision Scaling (FP16 / BF16 / FP8)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig5_multidtype_ada.png", dpi=160)
        plt.close(fig)

    # Fig 6: Model Ablation & Spearman Scatter (Exp-4)
    r4 = _read_csv(results_dir / "exp4_ablation.csv")
    r4_pts = _read_csv(results_dir / "exp4_spearman_points.csv")
    if r4:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        names = [x["variant"] for x in r4]
        p50s = [float(x["loss_p50_pct"]) for x in r4]
        p90s = [float(x["loss_p90_pct"]) for x in r4]
        xi = list(range(len(names)))
        ax1.bar([i - 0.18 for i in xi], p50s, width=0.35, label="Loss P50 (%)")
        ax1.bar([i + 0.18 for i in xi], p90s, width=0.35, label="Loss P90 (%)")
        ax1.set_xticks(xi)
        ax1.set_xticklabels(names, rotation=15)
        ax1.set_ylabel("Selection Loss (%)")
        ax1.set_title("Exp-4: Analytical Model Ablation")
        ax1.legend()
        ax1.grid(axis="y", alpha=0.3)

        if r4_pts:
            px = [float(p["predicted_us"]) for p in r4_pts[:500]]
            py = [float(p["measured_ms"]) * 1000.0 for p in r4_pts[:500]]
            ax2.scatter(px, py, s=14, alpha=0.55)
            ax2.set_xscale("log")
            ax2.set_yscale("log")
            ax2.set_xlabel("Model Predicted Latency (us)")
            ax2.set_ylabel("Measured RTX 4090 Latency (us)")
            ax2.set_title("Exp-4: Predicted vs Measured Latency (Log-Log)")
            ax2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig6_ablation_spearman.png", dpi=160)
        plt.close(fig)

    print(f"Figures written to {fig_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot RTX 4090 tritonBLAS experiment figures.")
    parser.add_argument("--results-dir", type=str, default="results/rtx4090")
    args = parser.parse_args()
    plot_all(Path(args.results_dir))
