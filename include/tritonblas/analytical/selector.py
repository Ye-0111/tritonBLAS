from __future__ import annotations

import time
from typing import Any, Optional, Sequence

from .cost_model import (
    AblationFlags,
    CandidateConfig,
    ScoreBreakdown,
    evaluate_candidate,
    rank_candidates,
)
from .hardware import HardwareProfile, load_hardware_profile


class AnalyticalMatmulSelector:
    """Pure-Python analytical GEMM configuration selector compatible with OrigamiMatmulSelector."""

    COUNTERS_PER_XCD = 4

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        a_dtype: Any,
        b_dtype: Any,
        out_dtype: Any,
        device: Optional[Any] = None,
        mx_block_size: int = 0,
        streamk: bool = False,
        total_cus: Optional[int] = None,
        active_cus: Optional[int] = None,
        num_stages: Optional[int] = None,
        hardware_profile: Optional[Any] = None,
        candidates: Optional[Sequence[CandidateConfig]] = None,
        ablation: Optional[AblationFlags] = None,
    ):
        t0 = time.perf_counter()
        self._m = int(m)
        self._n = int(n)
        self._k = int(k)
        self._mx_block_size = mx_block_size
        self.streamk = bool(streamk)

        hw = load_hardware_profile(hardware_profile, device=device)
        if total_cus is not None and int(total_cus) != hw.num_sms:
            hw = HardwareProfile(
                name=hw.name,
                backend=hw.backend,
                num_sms=int(total_cus),
                warp_size=hw.warp_size,
                num_xcds=hw.num_xcds,
                max_smem_bytes=hw.max_smem_bytes,
                l2_bytes=hw.l2_bytes,
                bw_dram_gbps=hw.bw_dram_gbps,
                bw_l2_gbps=hw.bw_l2_gbps,
                l2_latency_ns=hw.l2_latency_ns,
                dram_latency_ns=hw.dram_latency_ns,
                max_regs_per_thread=hw.max_regs_per_thread,
                regs_per_sm=hw.regs_per_sm,
                tflops_fp32_acc=dict(hw.tflops_fp32_acc),
                mi_shapes=dict(hw.mi_shapes),
            )

        self.hardware_profile = hw
        self._hardware = hw.to_origami_stub()
        self._N_CU = int(hw.num_sms)
        self._ACTIVE_CU = int(active_cus) if active_cus is not None else self._N_CU

        eff_ablation = ablation or AblationFlags()
        # First score with Stream-K awareness enabled to know whether Stream-K is recommended
        full_ranked = rank_candidates(
            self._m,
            self._n,
            self._k,
            a_dtype,
            b_dtype,
            out_dtype,
            hw,
            candidates=candidates,
            num_stages_override=num_stages,
            ablation=eff_ablation,
            allow_streamk=True,
        )
        if not full_ranked:
            raise RuntimeError(f"No feasible tile configuration found for ({m}, {n}, {k}) on {hw.name}")

        self.recommend_streamk = full_ranked[0].mode == "streamk"
        if streamk or not eff_ablation.use_streamk:
            self.ranked_breakdowns = full_ranked
        else:
            self.ranked_breakdowns = rank_candidates(
                self._m,
                self._n,
                self._k,
                a_dtype,
                b_dtype,
                out_dtype,
                hw,
                candidates=candidates,
                num_stages_override=num_stages,
                ablation=eff_ablation,
                allow_streamk=False,
            )

        self.best_breakdown: ScoreBreakdown = self.ranked_breakdowns[0]
        self._cfg: CandidateConfig = self.best_breakdown.config
        self._select_ws_params()
        self.selection_time_us = (time.perf_counter() - t0) * 1e6

    def _select_ws_params(self) -> None:
        bm, bn = self._cfg.block_m, self._cfg.block_n
        total_tiles = ((self._m + bm - 1) // bm) * ((self._n + bn - 1) // bn)
        if total_tiles <= 512:
            self.COUNTERS_PER_XCD = 8
        elif total_tiles <= 1536:
            self.COUNTERS_PER_XCD = 4
        elif total_tiles <= 2048:
            self.COUNTERS_PER_XCD = 2
        else:
            self.COUNTERS_PER_XCD = 1

    def hierarchical_split(self, num_xcds: int) -> tuple:
        """Compute local/global tile split for hierarchical work-stealing."""
        bm, bn = self._cfg.block_m, self._cfg.block_n
        total_tiles = ((self._m + bm - 1) // bm) * ((self._n + bn - 1) // bn)
        tiles_per_cu = total_tiles / max(self._N_CU, 1)
        local_frac = max(0.5, 1.0 - max(0.0, tiles_per_cu - 4.0) * 0.05)
        local_per_xcd = max(1, int(total_tiles * local_frac) // max(1, num_xcds))
        global_tiles = total_tiles - local_per_xcd * num_xcds
        return local_per_xcd, global_tiles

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
        # Note: config.py / matmul.py use selector.num_sms as NUM_XCDS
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
        return self.best_breakdown.sk_grid

    def score_config(
        self,
        cfg: CandidateConfig,
        a_dtype: Any,
        b_dtype: Any,
        out_dtype: Any,
        ablation: Optional[AblationFlags] = None,
    ) -> Optional[ScoreBreakdown]:
        """Evaluate an arbitrary CandidateConfig under this selector's problem & hardware."""
        return evaluate_candidate(
            self._m,
            self._n,
            self._k,
            a_dtype,
            b_dtype,
            out_dtype,
            cfg,
            self.hardware_profile,
            ablation,
        )
