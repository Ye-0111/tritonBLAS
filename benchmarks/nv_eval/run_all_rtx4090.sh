#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

OUT_DIR="${OUT_DIR:-results/rtx4090}"
HW_JSON="${OUT_DIR}/hw_profile.json"
mkdir -p "$OUT_DIR"

echo "=== [1/7] GPU & Triton Environment Check ==="
nvidia-smi --query-gpu=name,memory.total,power.limit,clocks.max.sm --format=csv,noheader || true
python3 -c "import torch, triton; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'triton:', triton.__version__)"
python3 -c "from triton.language.core import _aggregate; print('triton _aggregate: OK')" || echo "triton _aggregate unavailable -> will auto-fallback to persistent_gemm_monolithic"

echo "=== [2/7] Editable Install (no ROCm deps) + Extra Bench Deps ==="
pip install --no-deps --no-build-isolation -e . || true
python3 -c "import yaml, matplotlib, numpy; print('Bench deps: OK')" || pip install -q pyyaml matplotlib pandas

echo "=== [3/7] Generate Datasets & Hardware Micro-benchmark Calibration ==="
python3 datasets/generate_nv_exp_datasets.py
python3 tools/calibrate_hw.py --out "$HW_JSON"

echo "=== [4/7] Exp-1: Kernel Optimization Ladder ==="
python3 benchmarks/nv_eval/exp1_kernel_ladder.py --hw-profile "$HW_JSON" --out "${OUT_DIR}/exp1_kernel_ladder.csv"

echo "=== [5/7] Exp-2: AnalyticalSelector vs Autotune (2A Static + 2B Cold/Warm Dynamic) ==="
python3 benchmarks/nv_eval/exp2_selector_vs_autotune.py --hw-profile "$HW_JSON" --out-dir "$OUT_DIR" --mode 2a
python3 benchmarks/nv_eval/exp2_selector_vs_autotune.py --hw-profile "$HW_JSON" --out-dir "$OUT_DIR" --mode 2b_cold
python3 benchmarks/nv_eval/exp2_selector_vs_autotune.py --hw-profile "$HW_JSON" --out-dir "$OUT_DIR" --mode 2b_warm

echo "=== [6/7] Exp-3: Profile Mismatch & Multi-Dtype (FP16/BF16/FP8) ==="
python3 benchmarks/nv_eval/exp3_profile_and_dtype.py --hw-profile "$HW_JSON" --out-dir "$OUT_DIR"

echo "=== [7/7] Exp-4: Model Ablation + Plot 6 Figures ==="
python3 benchmarks/nv_eval/exp4_ablation_spearman.py --candidates-csv "${OUT_DIR}/exp2_all_candidates.csv" --hw-profile "$HW_JSON" --out-dir "$OUT_DIR"
python3 benchmarks/nv_eval/plot_figures.py --results-dir "$OUT_DIR"

echo "=== ALL RTX 4090 EXPERIMENTS COMPLETED -> ${OUT_DIR} ==="
