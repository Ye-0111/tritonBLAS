from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


@dataclass
class _OrigamiHardwareStub:
    """Minimal hardware descriptor mirroring the attributes read by config.py and matmul.py."""

    N_CU: int
    NUM_XCD: int
    CU_per_L2: int
    lds_capacity: int


@dataclass
class HardwareProfile:
    """Architecture-agnostic GPU hardware model used by AnalyticalMatmulSelector."""

    name: str
    backend: str  # "cuda" or "rocm"
    num_sms: int
    warp_size: int
    num_xcds: int
    max_smem_bytes: int
    l2_bytes: int
    bw_dram_gbps: float
    bw_l2_gbps: float
    l2_latency_ns: float
    dram_latency_ns: float
    max_regs_per_thread: int
    regs_per_sm: int
    tflops_fp32_acc: Dict[str, float] = field(default_factory=dict)
    mi_shapes: Dict[str, Tuple[int, int, int]] = field(default_factory=dict)

    def peak_tflops(self, dtype_str: str) -> float:
        """Return effective Tensor/Matrix Core peak TFLOPS for FP32 accumulation."""
        if dtype_str in self.tflops_fp32_acc:
            return float(self.tflops_fp32_acc[dtype_str])
        return float(self.tflops_fp32_acc.get("fp16", 100.0))

    def mi_shape(self, dtype_str: str) -> Tuple[int, int, int]:
        """Return hardware matrix instruction tile shape (M_i, N_i, K_i)."""
        raw = self.mi_shapes.get(dtype_str) or self.mi_shapes.get("fp16") or (16, 8, 16)
        return (int(raw[0]), int(raw[1]), int(raw[2]))

    def to_origami_stub(self) -> _OrigamiHardwareStub:
        """Build compatibility stub matching Origami's hardware_t fields."""
        cu_per_l2 = max(1, self.num_sms // max(1, self.num_xcds))
        return _OrigamiHardwareStub(
            N_CU=int(self.num_sms),
            NUM_XCD=int(self.num_xcds),
            CU_per_L2=cu_per_l2,
            lds_capacity=int(self.max_smem_bytes),
        )

    def to_json(self, path: str) -> None:
        """Persist profile as formatted JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        out.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: str) -> "HardwareProfile":
        """Load HardwareProfile from JSON file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        mi = {k: tuple(int(x) for x in v) for k, v in raw.get("mi_shapes", {}).items()}
        tflops = {k: float(v) for k, v in raw.get("tflops_fp32_acc", {}).items()}
        return cls(
            name=str(raw["name"]),
            backend=str(raw["backend"]),
            num_sms=int(raw["num_sms"]),
            warp_size=int(raw["warp_size"]),
            num_xcds=int(raw["num_xcds"]),
            max_smem_bytes=int(raw["max_smem_bytes"]),
            l2_bytes=int(raw["l2_bytes"]),
            bw_dram_gbps=float(raw["bw_dram_gbps"]),
            bw_l2_gbps=float(raw["bw_l2_gbps"]),
            l2_latency_ns=float(raw["l2_latency_ns"]),
            dram_latency_ns=float(raw["dram_latency_ns"]),
            max_regs_per_thread=int(raw["max_regs_per_thread"]),
            regs_per_sm=int(raw["regs_per_sm"]),
            tflops_fp32_acc=tflops,
            mi_shapes=mi,
        )


RTX_4090_PROFILE = HardwareProfile(
    name="NVIDIA GeForce RTX 4090 (Ada AD102)",
    backend="cuda",
    num_sms=128,
    warp_size=32,
    num_xcds=1,
    max_smem_bytes=101376,  # 99 KB opt-in SMEM per SM on Ada SM89
    l2_bytes=72 * 1024 * 1024,
    bw_dram_gbps=910.0,
    bw_l2_gbps=4443.0,
    l2_latency_ns=45.0,
    dram_latency_ns=350.0,
    max_regs_per_thread=255,
    regs_per_sm=65536,
    tflops_fp32_acc={
        "fp16": 165.2,
        "bf16": 165.2,
        "fp8": 330.3,
        "fp32": 82.6,
        "int8": 330.3,
    },
    mi_shapes={
        "fp16": (16, 8, 16),
        "bf16": (16, 8, 16),
        "fp8": (16, 8, 32),
        "fp32": (16, 8, 8),
        "int8": (16, 8, 32),
    },
)

RTX_4090_UNCALIBRATED_PROFILE = HardwareProfile(
    name="NVIDIA GeForce RTX 4090 (Uncalibrated 330T Paper Spec)",
    backend="cuda",
    num_sms=128,
    warp_size=32,
    num_xcds=1,
    max_smem_bytes=101376,
    l2_bytes=72 * 1024 * 1024,
    bw_dram_gbps=1008.0,
    bw_l2_gbps=4500.0,
    l2_latency_ns=45.0,
    dram_latency_ns=350.0,
    max_regs_per_thread=255,
    regs_per_sm=65536,
    tflops_fp32_acc={
        # Deliberate mismatch for Exp-3A: ignores half-rate FP32 accumulator on consumer Ada
        "fp16": 330.3,
        "bf16": 330.3,
        "fp8": 660.6,
        "fp32": 82.6,
        "int8": 660.6,
    },
    mi_shapes=dict(RTX_4090_PROFILE.mi_shapes),
)

MI300X_LEGACY_PROFILE = HardwareProfile(
    name="AMD Instinct MI300X (Legacy Baseline Assumptions)",
    backend="rocm",
    num_sms=304,
    warp_size=64,
    num_xcds=8,
    max_smem_bytes=65536,
    l2_bytes=4 * 1024 * 1024,
    bw_dram_gbps=5300.0,
    bw_l2_gbps=12000.0,
    l2_latency_ns=60.0,
    dram_latency_ns=320.0,
    max_regs_per_thread=256,
    regs_per_sm=65536,
    tflops_fp32_acc={
        "fp16": 1307.0,
        "bf16": 1307.0,
        "fp8": 2614.0,
        "fp32": 163.0,
        "int8": 2614.0,
    },
    mi_shapes={
        "fp16": (16, 16, 16),
        "bf16": (16, 16, 16),
        "fp8": (16, 16, 32),
        "fp32": (16, 16, 4),
        "int8": (16, 16, 32),
    },
)

HYGON_DCU_64G_PROFILE = HardwareProfile(
    name="Hygon DCU 64GB (Stage-2 Preset)",
    backend="rocm",
    num_sms=120,
    warp_size=64,
    num_xcds=1,
    max_smem_bytes=65536,
    l2_bytes=16 * 1024 * 1024,
    bw_dram_gbps=1400.0,
    bw_l2_gbps=4200.0,
    l2_latency_ns=55.0,
    dram_latency_ns=340.0,
    max_regs_per_thread=256,
    regs_per_sm=65536,
    tflops_fp32_acc={
        "fp16": 120.0,
        "bf16": 120.0,
        "fp32": 30.0,
    },
    mi_shapes={
        "fp16": (16, 16, 16),
        "bf16": (16, 16, 16),
        "fp32": (16, 16, 4),
    },
)

PRESET_PROFILES: Dict[str, HardwareProfile] = {
    "rtx4090": RTX_4090_PROFILE,
    "rtx4090_uncalibrated": RTX_4090_UNCALIBRATED_PROFILE,
    "mi300x_legacy": MI300X_LEGACY_PROFILE,
    "hygon_dcu_64g": HYGON_DCU_64G_PROFILE,
}


def load_hardware_profile(
    profile_or_path: Optional[Any] = None,
    device: Optional[Any] = None,
) -> HardwareProfile:
    """Resolve a HardwareProfile from an object, preset name, JSON file, env var, or active device."""
    if isinstance(profile_or_path, HardwareProfile):
        return profile_or_path

    if isinstance(profile_or_path, str):
        key = profile_or_path.strip().lower()
        if key in PRESET_PROFILES:
            return PRESET_PROFILES[key]
        if os.path.isfile(profile_or_path):
            return HardwareProfile.from_json(profile_or_path)
        raise ValueError(f"Unknown hardware profile preset or missing JSON path: {profile_or_path!r}")

    env_profile = os.environ.get("TRITONBLAS_HW_PROFILE", "").strip()
    if env_profile:
        return load_hardware_profile(env_profile, device=device)

    try:
        import torch

        if torch.cuda.is_available():
            idx = device.index if (device is not None and getattr(device, "index", None) is not None) else torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            is_hip = getattr(torch.version, "hip", None) is not None
            if not is_hip:
                l2_bytes = getattr(props, "L2_cache_size", 0) or RTX_4090_PROFILE.l2_bytes
                triton_smem = 0
                try:
                    import triton
                    triton_smem = int(
                        triton.runtime.driver.active.utils.get_device_properties(idx).get("max_shared_mem", 0) or 0
                    )
                except Exception:
                    triton_smem = 0
                smem_optin = getattr(props, "max_shared_memory_per_block_optin", 0)
                smem_std = getattr(props, "shared_memory_per_block", 49152)
                max_smem = int(triton_smem or smem_optin or smem_std or RTX_4090_PROFILE.max_smem_bytes)
                return HardwareProfile(
                    name=props.name,
                    backend="cuda",
                    num_sms=int(props.multi_processor_count),
                    warp_size=int(getattr(props, "warp_size", 32) or 32),
                    num_xcds=1,
                    max_smem_bytes=max_smem,
                    l2_bytes=int(l2_bytes),
                    bw_dram_gbps=RTX_4090_PROFILE.bw_dram_gbps,
                    bw_l2_gbps=RTX_4090_PROFILE.bw_l2_gbps,
                    l2_latency_ns=RTX_4090_PROFILE.l2_latency_ns,
                    dram_latency_ns=RTX_4090_PROFILE.dram_latency_ns,
                    max_regs_per_thread=int(getattr(props, "regs_per_multiprocessor", 65536) // 256) or 255,
                    regs_per_sm=int(getattr(props, "regs_per_multiprocessor", 65536) or 65536),
                    tflops_fp32_acc=dict(RTX_4090_PROFILE.tflops_fp32_acc),
                    mi_shapes=dict(RTX_4090_PROFILE.mi_shapes),
                )
    except Exception:
        pass

    return RTX_4090_PROFILE
