"""Offline unit tests for AnalyticalMatmulSelector and CUDA/ROCm backend helpers (no GPU needed)."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = ROOT / "include" / "tritonblas"


def _load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Load analytical package and backend module without importing torch-dependent matmul.py
import types

_pkg_tb = types.ModuleType("tritonblas")
_pkg_tb.__path__ = [str(PKG_ROOT)]
sys.modules["tritonblas"] = _pkg_tb

_pkg_ana = _load_module("tritonblas.analytical", PKG_ROOT / "analytical" / "__init__.py")
hardware = sys.modules["tritonblas.analytical.hardware"]
cost_model = sys.modules["tritonblas.analytical.cost_model"]
selector_mod = sys.modules["tritonblas.analytical.selector"]
backend = _load_module("tritonblas.backend", PKG_ROOT / "backend.py")

AblationFlags = cost_model.AblationFlags
AnalyticalMatmulSelector = selector_mod.AnalyticalMatmulSelector
HardwareProfile = hardware.HardwareProfile
HYGON_DCU_64G_PROFILE = hardware.HYGON_DCU_64G_PROFILE
MI300X_LEGACY_PROFILE = hardware.MI300X_LEGACY_PROFILE
RTX_4090_PROFILE = hardware.RTX_4090_PROFILE
RTX_4090_UNCALIBRATED_PROFILE = hardware.RTX_4090_UNCALIBRATED_PROFILE


class TestAnalyticalSelectorOffline(unittest.TestCase):
    def test_hardware_profile_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "hw.json")
            RTX_4090_PROFILE.to_json(out_path)
            loaded = HardwareProfile.from_json(out_path)
            self.assertEqual(loaded.name, RTX_4090_PROFILE.name)
            self.assertEqual(loaded.num_sms, 128)
            self.assertEqual(loaded.num_xcds, 1)
            self.assertEqual(loaded.max_smem_bytes, 101376)
            self.assertEqual(loaded.l2_bytes, 72 * 1024 * 1024)
            self.assertAlmostEqual(loaded.peak_tflops("fp16"), 165.2)
            self.assertAlmostEqual(loaded.peak_tflops("fp8"), 330.3)

    def test_selector_contract_matches_config_and_matmul(self):
        sel = AnalyticalMatmulSelector(
            4096, 4096, 4096, "fp16", "fp16", "fp16", hardware_profile=RTX_4090_PROFILE
        )
        required_attrs = [
            "block_m",
            "block_n",
            "block_k",
            "group_m",
            "num_sms",
            "num_stages",
            "num_warps",
            "waves_per_eu",
            "even_k",
            "sk_grid",
            "COUNTERS_PER_XCD",
            "_N_CU",
            "_ACTIVE_CU",
            "_hardware",
        ]
        for attr in required_attrs:
            self.assertTrue(hasattr(sel, attr), f"Missing required selector attr: {attr}")
        self.assertEqual(sel._hardware.N_CU, 128)
        self.assertEqual(sel._hardware.NUM_XCD, 1)
        self.assertEqual(sel.num_sms, 1)
        self.assertTrue(sel.even_k)
        self.assertEqual(len(sel.hierarchical_split(1)), 2)

    def test_sk_grid_never_exceeds_num_sms(self):
        shapes = [
            (256, 256, 256),
            (512, 512, 512),
            (1024, 2176, 8192),
            (1152, 2048, 8192),
            (1408, 3072, 4096),
            (4096, 4096, 4096),
            (8192, 8192, 8192),
            (16, 4096, 14336),
            (128, 14336, 4096),
        ]
        for m, n, k in shapes:
            sel = AnalyticalMatmulSelector(
                m, n, k, "fp16", "fp16", "fp16", streamk=True, hardware_profile=RTX_4090_PROFILE
            )
            self.assertGreaterEqual(sel.sk_grid, 1)
            self.assertLessEqual(
                sel.sk_grid,
                RTX_4090_PROFILE.num_sms,
                f"sk_grid={sel.sk_grid} exceeded num_sms for {(m, n, k)}",
            )

    def test_selection_latency_under_5ms(self):
        shapes = [(128 + i * 97, 4096, 4096) for i in range(30)]
        times_us = []
        for m, n, k in shapes:
            sel = AnalyticalMatmulSelector(
                m, n, k, "bf16", "bf16", "bf16", hardware_profile=RTX_4090_PROFILE
            )
            times_us.append(sel.selection_time_us)
        avg_ms = (sum(times_us) / len(times_us)) / 1000.0
        self.assertLess(avg_ms, 5.0, f"Pure-Python selection too slow: {avg_ms:.3f} ms")

    def test_rtx4090_fp16_fp8_and_tail_behavior(self):
        sel_fp16 = AnalyticalMatmulSelector(
            4096, 4096, 4096, "fp16", "fp16", "fp16", hardware_profile=RTX_4090_PROFILE
        )
        sel_fp8 = AnalyticalMatmulSelector(
            4096, 4096, 4096, "float8_e4m3fn", "float8_e4m3fn", "fp16", hardware_profile=RTX_4090_PROFILE
        )
        self.assertLessEqual(sel_fp16.best_breakdown.smem_bytes, RTX_4090_PROFILE.max_smem_bytes)
        self.assertLessEqual(sel_fp8.best_breakdown.smem_bytes, RTX_4090_PROFILE.max_smem_bytes)
        self.assertGreaterEqual(sel_fp16.num_stages, 2)
        self.assertLess(sel_fp8.best_breakdown.total_time_us, sel_fp16.best_breakdown.total_time_us)

        # Deep-K small-tile tail shape (128x2048x16384 -> 32 tiles on 128 SMs) should favor Stream-K
        sel_tail = AnalyticalMatmulSelector(
            128, 2048, 16384, "fp16", "fp16", "fp16", streamk=True, hardware_profile=RTX_4090_PROFILE
        )
        self.assertTrue(sel_tail.recommend_streamk)
        self.assertEqual(sel_tail.best_breakdown.mode, "streamk")

    def test_hygon_dcu_respects_64kb_lds_and_ablation_modes(self):
        for m, n, k in [(2048, 2048, 2048), (4096, 4096, 4096), (128, 14336, 4096)]:
            sel_dcu = AnalyticalMatmulSelector(
                m, n, k, "fp16", "fp16", "fp16", hardware_profile=HYGON_DCU_64G_PROFILE
            )
            self.assertLessEqual(sel_dcu.best_breakdown.smem_bytes, 65536)

        ablation_sets = [
            AblationFlags(True, True, True, True),
            AblationFlags(False, True, True, True),
            AblationFlags(True, False, True, True),
            AblationFlags(True, True, False, True),
        ]
        for ab in ablation_sets:
            sel = AnalyticalMatmulSelector(
                1024, 2176, 8192, "fp16", "fp16", "fp16",
                streamk=True, hardware_profile=RTX_4090_PROFILE, ablation=ab,
            )
            self.assertGreater(len(sel.ranked_breakdowns), 0)

        # Sanity check uncalibrated and legacy presets also run cleanly
        sel_uncal = AnalyticalMatmulSelector(
            4096, 4096, 4096, "fp16", "fp16", "fp16", hardware_profile=RTX_4090_UNCALIBRATED_PROFILE
        )
        sel_legacy = AnalyticalMatmulSelector(
            4096, 4096, 4096, "fp16", "fp16", "fp16", hardware_profile=MI300X_LEGACY_PROFILE
        )
        self.assertEqual(sel_uncal.num_sms, 1)
        self.assertEqual(sel_legacy.num_sms, 8)

    def test_swizzle_o1_matches_simulation(self):
        for nm, nn in [(4, 4), (7, 9), (16, 16), (32, 32)]:
            for gm in (1, 2, 4, 8):
                for n_active in (1, 3, 8, 17, 64, 128):
                    got = cost_model._swizzle_unique_counts(n_active, nm, nn, gm)
                    # Brute-force simulation
                    count = min(n_active, nm * nn)
                    num_in_group = gm * nn
                    um, un = set(), set()
                    for tid in range(count):
                        gid = tid // num_in_group
                        fm = gid * gm
                        span = min(nm - fm, gm)
                        um.add(fm + ((tid % num_in_group) % span))
                        un.add((tid % num_in_group) // span)
                    self.assertEqual(got, (len(um), len(un)))

    def test_backend_launch_kwargs_filtering(self):
        cuda_kw = backend.build_launch_kwargs(num_stages=3, num_warps=8, backend="cuda")
        self.assertEqual(cuda_kw, {"num_stages": 3, "num_warps": 8})
        rocm_kw = backend.build_launch_kwargs(
            num_stages=2, num_warps=8, waves_per_eu=0, matrix_instr_nonkdim=16, kpack=1, backend="rocm"
        )
        self.assertEqual(
            rocm_kw,
            {
                "num_stages": 2,
                "num_warps": 8,
                "waves_per_eu": 0,
                "matrix_instr_nonkdim": 16,
                "kpack": 1,
            },
        )


if __name__ == "__main__":
    unittest.main()
