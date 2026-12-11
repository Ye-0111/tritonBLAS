from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence, Tuple

from .hardware import HardwareProfile


_DTYPE_INFO = {
    "float16": ("fp16", 2),
    "fp16": ("fp16", 2),
    "f16": ("fp16", 2),
    "torch.float16": ("fp16", 2),
    "bfloat16": ("bf16", 2),
    "bf16": ("bf16", 2),
    "torch.bfloat16": ("bf16", 2),
    "float32": ("fp32", 4),
    "fp32": ("fp32", 4),
    "f32": ("fp32", 4),
    "torch.float32": ("fp32", 4),
    "float8_e4m3fn": ("fp8", 1),
    "float8_e4m3fnuz": ("fp8", 1),
    "float8_e5m2": ("fp8", 1),
    "float8_e5m2fnuz": ("fp8", 1),
    "torch.float8_e4m3fn": ("fp8", 1),
    "torch.float8_e4m3fnuz": ("fp8", 1),
    "torch.float8_e5m2": ("fp8", 1),
    "torch.float8_e5m2fnuz": ("fp8", 1),
    "fp8": ("fp8", 1),
    "f8": ("fp8", 1),
    "int8": ("int8", 1),
    "i8": ("int8", 1),
    "torch.int8": ("int8", 1),
}


def normalize_dtype(dtype: Any) -> Tuple[str, int]:
    """Normalize a torch.dtype or string name to (canonical_name, bytes_per_element)."""
    key = str(dtype).strip().lower()
    if key in _DTYPE_INFO:
        return _DTYPE_INFO[key]
    raise ValueError(f"Unsupported GEMM dtype for analytical model: {dtype!r}")


@dataclass(frozen=True)
class AblationFlags:
    """Feature switches used in Exp-4 to ablate individual physical model terms."""

    use_l2_model: bool = True
    use_wave_tail: bool = True
    use_streamk: bool = True
    use_register_check: bool = True


@dataclass(frozen=True)
class CandidateConfig:
    """One Triton GEMM kernel configuration in the discrete search space."""

    block_m: int
    block_n: int
    block_k: int
    group_m: int
    num_stages: int
    num_warps: int


@dataclass(frozen=True)
class ScoreBreakdown:
    """Detailed analytical latency and resource breakdown for a candidate configuration."""

    config: CandidateConfig
    mode: str  # "persistent" or "streamk"
    sk_grid: int
    total_time_us: float
    dp_time_us: float
    sk_time_us: float
    t_comp_step_us: float
    t_mem_step_us: float
    l2_hit_rate: float
    num_waves: int
    last_wave_active: int
    smem_bytes: int
    regs_per_thread: float


def estimate_smem_bytes(
    block_m: int,
    block_n: int,
    block_k: int,
    bytes_a: int,
    bytes_b: int,
    num_stages: int,
    backend: str,
) -> int:
    """Estimate Triton shared memory / LDS usage in bytes."""
    a_bytes = block_m * block_k * bytes_a
    b_bytes = block_k * block_n * bytes_b
    if num_stages <= 1:
        return int(max(a_bytes, b_bytes))
    if backend == "cuda":
        # Triton CUDA cp.async allocates num_stages operand buffers; add 1 KB alignment slack.
        return int(num_stages * (a_bytes + b_bytes))
    return int((num_stages - 1) * (a_bytes + b_bytes))


def estimate_regs_per_thread(
    block_m: int,
    block_n: int,
    block_k: int,
    num_warps: int,
    warp_size: int,
) -> float:
    """Estimate per-thread register pressure (FP32 accumulator + operand fragments + state)."""
    threads = max(1, num_warps * warp_size)
    acc_regs = (block_m * block_n) / threads
    frag_regs = ((block_m * block_k + block_k * block_n) * 0.25) / threads
    return acc_regs + frag_regs + 24.0


def generate_candidate_space(
    hw: HardwareProfile,
    bytes_a: int,
    bytes_b: int,
    num_stages_override: Optional[int] = None,
    ablation: Optional[AblationFlags] = None,
) -> List[CandidateConfig]:
    """Generate all hardware-feasible candidate configurations."""
    ablation = ablation or AblationFlags()
    mn_pairs = [(64, 64), (64, 128), (128, 64), (128, 128), (128, 256), (256, 128)]
    k_choices = [32, 64, 128] if (bytes_a == 1 and bytes_b == 1) else [32, 64]
    group_choices = [8, 1]
    if num_stages_override is not None:
        stage_choices = [int(num_stages_override)]
    elif hw.backend == "cuda":
        stage_choices = [2, 3, 4]
    else:
        stage_choices = [2, 3]

    candidates: List[CandidateConfig] = []
    for bm, bn in mn_pairs:
        tile_area = bm * bn
        if tile_area <= 64 * 128:
            warp_choices = [4]
        elif tile_area <= 128 * 128:
            warp_choices = [4, 8]
        else:
            warp_choices = [8]
        for bk, gm, stages, warps in itertools.product(
            k_choices, group_choices, stage_choices, warp_choices
        ):
            smem = estimate_smem_bytes(bm, bn, bk, bytes_a, bytes_b, stages, hw.backend)
            if smem > hw.max_smem_bytes:
                continue
            if ablation.use_register_check:
                regs = estimate_regs_per_thread(bm, bn, bk, warps, hw.warp_size)
                if regs > hw.max_regs_per_thread:
                    continue
            candidates.append(CandidateConfig(bm, bn, bk, gm, stages, warps))

    if not candidates:
        candidates.append(CandidateConfig(64, 64, 32, 4, 2, 4))
    return candidates


def _swizzle_unique_counts(
    n_active: int,
    num_pid_m: int,
    num_pid_n: int,
    group_m: int,
) -> Tuple[int, int]:
    """Compute exact unique A row-tiles and B col-tiles visited by n_active swizzled tiles in O(1)."""
    total = num_pid_m * num_pid_n
    count = min(max(1, n_active), total)
    gm = max(1, group_m)
    num_pid_in_group = gm * num_pid_n
    full_groups = count // num_pid_in_group
    rem = count % num_pid_in_group
    if full_groups == 0:
        span = min(num_pid_m, gm)
        return min(count, span), math.ceil(count / span)
    unique_n = num_pid_n
    if rem == 0:
        unique_m = min(num_pid_m, full_groups * gm)
    else:
        first_pid_m = full_groups * gm
        span = min(num_pid_m - first_pid_m, gm)
        unique_m = min(num_pid_m, first_pid_m + min(rem, span))
    return unique_m, unique_n


def _compute_safe_sk_grid(
    n_tiles: int,
    iters_per_tile: int,
    bm: int,
    bn: int,
    bytes_out: int,
    hw: HardwareProfile,
) -> int:
    """Compute Stream-K grid size bounded strictly by hw.num_sms to prevent spinlock deadlock."""
    n_sm = max(1, hw.num_sms)
    max_workspace = 128 * 1024 * 1024
    # Workspace uses float32 partial accumulators (4 bytes per element) matching config.py
    partial_bytes = bm * bn * max(4, bytes_out)

    if n_tiles >= n_sm:
        for frac in (0.0, 0.5, 1.0 / 8.0, 1.0 / 5.0, 1.0 / 4.0, 1.0 / 3.0):
            cand = int((n_tiles / ((n_tiles / n_sm) + frac)) + 0.5)
            cand = max(1, min(cand, n_sm))
            if cand * partial_bytes <= max_workspace:
                return cand
        return n_sm

    for factor in (8, 6, 4, 3, 2, 1):
        cand = n_tiles * factor
        if cand <= n_sm and (iters_per_tile // factor) >= 8 and cand * partial_bytes <= max_workspace:
            return cand
    return max(1, min(n_tiles, n_sm))


def evaluate_candidate(
    m: int,
    n: int,
    k: int,
    a_dtype: Any,
    b_dtype: Any,
    out_dtype: Any,
    cfg: CandidateConfig,
    hw: HardwareProfile,
    ablation: Optional[AblationFlags] = None,
) -> Optional[ScoreBreakdown]:
    """Evaluate expected execution latency (microseconds) for a single configuration."""
    ablation = ablation or AblationFlags()
    a_name, bytes_a = normalize_dtype(a_dtype)
    b_name, bytes_b = normalize_dtype(b_dtype)
    _, bytes_out = normalize_dtype(out_dtype)

    smem = estimate_smem_bytes(
        cfg.block_m, cfg.block_n, cfg.block_k, bytes_a, bytes_b, cfg.num_stages, hw.backend
    )
    if smem > hw.max_smem_bytes:
        return None

    regs_per_thread = estimate_regs_per_thread(
        cfg.block_m, cfg.block_n, cfg.block_k, cfg.num_warps, hw.warp_size
    )
    if ablation.use_register_check and regs_per_thread > hw.max_regs_per_thread:
        return None

    mi_dtype = a_name if bytes_a <= bytes_b else b_name
    mi_m, mi_n, mi_k = hw.mi_shape(mi_dtype)

    nm = math.ceil(m / cfg.block_m)
    nn = math.ceil(n / cfg.block_n)
    nk = math.ceil(k / cfg.block_k)
    n_tiles = nm * nn
    n_sm = max(1, hw.num_sms)

    # Occupancy, register/SMEM pressure, and instruction alignment efficiency
    threads_per_cta = cfg.num_warps * hw.warp_size
    total_regs_cta = regs_per_thread * threads_per_cta
    raw_reg_ctas = hw.regs_per_sm // max(1.0, total_regs_cta)
    raw_smem_ctas = hw.max_smem_bytes // max(1, smem)
    active_ctas = max(1, min(int(raw_reg_ctas), int(raw_smem_ctas)))

    smem_util = smem / max(1.0, float(hw.max_smem_bytes))
    smem_pressure = 1.0 + (0.14 * max(0.0, smem_util - 0.72))
    reg_util = total_regs_cta / max(1.0, float(hw.regs_per_sm))
    reg_pressure = 1.0 + (0.25 * max(0.0, reg_util - 0.48))

    if hw.backend == "cuda":
        warp_eff = 0.92 if (cfg.num_warps >= 8 and cfg.block_m * cfg.block_n <= 16384) else 1.0
        if cfg.block_m * cfg.block_n >= 32768:
            warp_eff *= 0.88
    else:
        warp_eff = 0.94 if (cfg.block_m * cfg.block_n >= 16384 and cfg.num_warps == 4) else 1.0
        if cfg.block_m * cfg.block_n <= 4096 and cfg.num_warps == 8:
            warp_eff *= 0.92

    n_inst = math.ceil(cfg.block_m / mi_m) * math.ceil(cfg.block_n / mi_n) * math.ceil(cfg.block_k / mi_k)
    aligned_flops = 2.0 * n_inst * mi_m * mi_n * mi_k
    sm_flops_per_s = (hw.peak_tflops(mi_dtype) * 1e12) / n_sm
    k_loop_oh_s = 30e-9 if hw.backend == "cuda" else 20e-9
    t_comp_step_s = (aligned_flops * smem_pressure * reg_pressure) / max(1.0, sm_flops_per_s * warp_eff) + k_loop_oh_s

    stage_overlap = min(0.80, 0.58 + 0.07 * max(0, cfg.num_stages - 2))
    occ_lat_scale = 1.0 / math.sqrt(float(active_ctas))
    eff_l2_cap = max(1.0, 0.85 * hw.l2_bytes)

    def step_latency_s(n_active: int) -> Tuple[float, float, float]:
        if ablation.use_l2_model:
            u_m, u_n = _swizzle_unique_counts(n_active, nm, nn, cfg.group_m)
            w_wave = cfg.block_k * (u_m * cfg.block_m * bytes_a + u_n * cfg.block_n * bytes_b)
            v_read = n_active * cfg.block_k * (cfg.block_m * bytes_a + cfg.block_n * bytes_b)
            h_ideal = max(0.0, 1.0 - (w_wave / max(1.0, float(v_read))))
            h_l2 = h_ideal * min(1.0, eff_l2_cap / max(1.0, float(w_wave)))
        else:
            v_read = n_active * cfg.block_k * (cfg.block_m * bytes_a + cfg.block_n * bytes_b)
            h_l2 = 0.0

        t_l2 = (h_l2 * v_read) / max(1.0, hw.bw_l2_gbps * 1e9)
        t_dram = ((1.0 - h_l2) * v_read) / max(1.0, hw.bw_dram_gbps * 1e9)
        l_eff_s = (h_l2 * hw.l2_latency_ns + (1.0 - h_l2) * hw.dram_latency_ns) * 1e-9
        t_mem = max(t_l2, t_dram) + (1.0 - stage_overlap) * occ_lat_scale * l_eff_s
        t_step = max(t_comp_step_s, t_mem) + 0.12 * min(t_comp_step_s, t_mem)
        return t_step, t_mem, h_l2

    def epilogue_s(n_active: int) -> float:
        store_bytes = n_active * cfg.block_m * cfg.block_n * bytes_out
        return (store_bytes / max(1.0, hw.bw_dram_gbps * 1e9)) + (hw.dram_latency_ns * 1e-9)

    n_waves = math.ceil(n_tiles / n_sm)
    n_last = ((n_tiles - 1) % n_sm) + 1

    t_step_full, t_mem_full, h_l2_full = step_latency_s(min(n_tiles, n_sm))
    t_tile_full = nk * t_step_full + epilogue_s(min(n_tiles, n_sm))

    if ablation.use_wave_tail:
        if n_waves == 1:
            t_step_last, t_mem_last, h_l2_last = step_latency_s(n_last)
            dp_s = nk * t_step_last + epilogue_s(n_last)
            t_mem_rep = t_mem_last
            h_l2_rep = h_l2_last
        else:
            t_step_last, _, _ = step_latency_s(n_last)
            t_tile_last = nk * t_step_last + epilogue_s(n_last)
            dp_s = (n_waves - 1) * t_tile_full + t_tile_last
            t_mem_rep = t_mem_full
            h_l2_rep = h_l2_full
    else:
        dp_s = (n_tiles / n_sm) * t_tile_full
        t_mem_rep = t_mem_full
        h_l2_rep = h_l2_full

    # Launch / persistent loop overhead (~3 us base)
    launch_overhead_s = 3e-6
    dp_us = (dp_s + launch_overhead_s) * 1e6

    # Evaluate Stream-K alternative
    sk_grid = _compute_safe_sk_grid(n_tiles, nk, cfg.block_m, cfg.block_n, bytes_out, hw)
    sk_us = dp_us
    mode = "persistent"
    if ablation.use_streamk and (n_tiles % sk_grid != 0 or n_tiles < sk_grid):
        if n_tiles < sk_grid:
            sk_tiles = n_tiles
            full_tiles = 0
        else:
            sk_tiles = n_tiles % sk_grid
            full_tiles = n_tiles - sk_tiles
        full_waves = full_tiles // max(1, sk_grid)
        t_step_sk, _, _ = step_latency_s(sk_grid)
        t_tile_sk = nk * t_step_sk + epilogue_s(sk_grid)
        dp_part_s = full_waves * t_tile_sk if full_waves > 0 else 0.0

        total_sk_iters = sk_tiles * nk
        iters_per_sm = math.ceil(total_sk_iters / max(1, sk_grid)) if sk_tiles > 0 else 0
        # Cross-SM FP32 partial-sum write (.wt) + spinlock wait + quadrant read (.cv)
        partial_sync_bytes = 2.0 * sk_grid * cfg.block_m * cfg.block_n * 4.0
        sk_sync_base_s = 14e-6 if hw.backend == "cuda" else 5e-6
        sk_reduce_s = (
            ((partial_sync_bytes / max(1.0, hw.bw_l2_gbps * 1e9)) + sk_sync_base_s)
            if sk_tiles > 0
            else 0.0
        )
        sk_part_s = (iters_per_sm * t_step_sk + epilogue_s(sk_tiles) + sk_reduce_s) if sk_tiles > 0 else 0.0
        sk_us = (dp_part_s + sk_part_s + launch_overhead_s + 2e-6) * 1e6
        if sk_us < dp_us * 0.97:
            mode = "streamk"
    else:
        sk_us = dp_us + 8.0

    total_us = min(dp_us, sk_us) if mode == "streamk" else dp_us
    return ScoreBreakdown(
        config=cfg,
        mode=mode,
        sk_grid=sk_grid,
        total_time_us=total_us,
        dp_time_us=dp_us,
        sk_time_us=sk_us,
        t_comp_step_us=t_comp_step_s * 1e6,
        t_mem_step_us=t_mem_rep * 1e6,
        l2_hit_rate=h_l2_rep,
        num_waves=n_waves,
        last_wave_active=n_last,
        smem_bytes=smem,
        regs_per_thread=regs_per_thread,
    )


def rank_candidates(
    m: int,
    n: int,
    k: int,
    a_dtype: Any,
    b_dtype: Any,
    out_dtype: Any,
    hw: HardwareProfile,
    candidates: Optional[Sequence[CandidateConfig]] = None,
    num_stages_override: Optional[int] = None,
    ablation: Optional[AblationFlags] = None,
    allow_streamk: bool = True,
) -> List[ScoreBreakdown]:
    """Score and rank all feasible configurations ascending by predicted total latency."""
    _, bytes_a = normalize_dtype(a_dtype)
    _, bytes_b = normalize_dtype(b_dtype)
    pool: Iterable[CandidateConfig] = (
        candidates
        if candidates is not None
        else generate_candidate_space(hw, bytes_a, bytes_b, num_stages_override, ablation)
    )
    eff_ablation = ablation or AblationFlags()
    if not allow_streamk and eff_ablation.use_streamk:
        eff_ablation = AblationFlags(
            use_l2_model=eff_ablation.use_l2_model,
            use_wave_tail=eff_ablation.use_wave_tail,
            use_streamk=False,
            use_register_check=eff_ablation.use_register_check,
        )

    scored: List[ScoreBreakdown] = []
    for cfg in pool:
        res = evaluate_candidate(m, n, k, a_dtype, b_dtype, out_dtype, cfg, hw, eff_ablation)
        if res is not None:
            scored.append(res)

    scored.sort(key=lambda item: item.total_time_us)
    return scored
