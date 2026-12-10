#!/usr/bin/env python3
"""Generate standardized RTX 4090 evaluation YAML datasets (pure Python stdlib)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List


def _write_yaml_cases(path: Path, cases: List[Dict]) -> None:
    lines = []
    for c in cases:
        lines.append(f"- m: {c['m']}")
        lines.append(f"  n: {c['n']}")
        lines.append(f"  k: {c['k']}")
        lines.append(f"  in_dtype: \"{c['in_dtype']}\"")
        lines.append(f"  out_dtype: \"{c['out_dtype']}\"")
        lines.append(f"  transA: \"{c['transA']}\"")
        lines.append(f"  transB: \"{c['transB']}\"")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_all(out_dir: Path) -> Dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}

    # 1. Square grid (Exp-1, Exp-2A, Exp-3B)
    exp1_cases = []
    for size in (256, 512, 1024, 2048, 4096, 8192):
        for in_dt, out_dt in (
            ("float16", "float16"),
            ("bfloat16", "bfloat16"),
            ("float8_e4m3fn", "float16"),
        ):
            exp1_cases.append(
                {
                    "m": size,
                    "n": size,
                    "k": size,
                    "in_dtype": in_dt,
                    "out_dtype": out_dt,
                    "transA": "N",
                    "transB": "T",
                }
            )
    _write_yaml_cases(out_dir / "nv_exp1_square.yaml", exp1_cases)
    counts["nv_exp1_square.yaml"] = len(exp1_cases)

    # 2. Llama-3-8B / Qwen-2.5-7B projection layers across Decode & Prefill (Exp-2A)
    exp2_cases = []
    llm_nk = [(4096, 4096), (6144, 4096), (14336, 4096), (4096, 14336)]
    for (n, k) in llm_nk:
        for m in (1, 8, 16, 32, 128, 512, 2048, 4096):
            exp2_cases.append(
                {
                    "m": m,
                    "n": n,
                    "k": k,
                    "in_dtype": "bfloat16",
                    "out_dtype": "bfloat16",
                    "transA": "N",
                    "transB": "T",
                }
            )
    for (n, k) in ((4096, 4096), (14336, 4096)):
        for m in (16, 128, 1024, 4096):
            exp2_cases.append(
                {
                    "m": m,
                    "n": n,
                    "k": k,
                    "in_dtype": "float16",
                    "out_dtype": "float16",
                    "transA": "N",
                    "transB": "T",
                }
            )
    _write_yaml_cases(out_dir / "nv_exp2_llm.yaml", exp2_cases)
    counts["nv_exp2_llm.yaml"] = len(exp2_cases)

    # 3. 128-SM tail-wave stress and skinny high-K matrices (Exp-1, Exp-2A, Exp-4)
    tail_shapes = [
        (1024, 2176, 8192),   # 136 tiles at 128x128 (1 full wave + 8 tail tiles)
        (1152, 2048, 8192),   # 144 tiles at 128x128 (1 full wave + 16 tail tiles)
        (1408, 3072, 4096),   # 264 tiles at 128x128 (2 full waves + 8 tail tiles)
        (2048, 2176, 4096),   # 272 tiles at 128x128 (2 full waves + 16 tail tiles)
        (512, 2048, 8192),    # 64 tiles (< 128 SMs) with deep K
        (256, 4096, 16384),   # 64 tiles (< 128 SMs) with very deep K
        (128, 2048, 16384),   # 16 tiles skinny high-K
    ]
    exp3_cases = []
    for (m, n, k) in tail_shapes:
        for dt in ("float16", "bfloat16"):
            exp3_cases.append(
                {
                    "m": m,
                    "n": n,
                    "k": k,
                    "in_dtype": dt,
                    "out_dtype": dt,
                    "transA": "N",
                    "transB": "T",
                }
            )
    _write_yaml_cases(out_dir / "nv_exp3_tail_128sm.yaml", exp3_cases)
    counts["nv_exp3_tail_128sm.yaml"] = len(exp3_cases)

    # 4. 50 distinct non-power-of-two M values for dynamic serving cold/warm JIT test (Exp-2B)
    rng = random.Random(20261210)
    candidates = [m for m in range(33, 4094) if (m & (m - 1)) != 0]
    m_list = rng.sample(candidates, 50)
    exp4_cases = []
    for idx, m in enumerate(m_list):
        n, k = (4096, 4096) if idx < 25 else (14336, 4096)
        exp4_cases.append(
            {
                "m": m,
                "n": n,
                "k": k,
                "in_dtype": "bfloat16",
                "out_dtype": "bfloat16",
                "transA": "N",
                "transB": "T",
            }
        )
    _write_yaml_cases(out_dir / "nv_exp4_dynamic50.yaml", exp4_cases)
    counts["nv_exp4_dynamic50.yaml"] = len(exp4_cases)
    return counts


if __name__ == "__main__":
    counts = generate_all(Path(__file__).resolve().parent)
    for fname, cnt in counts.items():
        print(f"Generated {fname}: {cnt} cases")
