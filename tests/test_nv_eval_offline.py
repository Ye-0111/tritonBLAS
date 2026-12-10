"""Offline tests for YAML datasets, evaluation metrics, and Exp-4 ablation pipeline."""

from __future__ import annotations

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
INCLUDE_DIR = ROOT / "include"
if str(INCLUDE_DIR) not in sys.path:
    sys.path.insert(0, str(INCLUDE_DIR))

# Ensure pure-Python analytical package is loaded without requiring torch/triton on Mac
import tests.test_analytical_selector as _ana_bootstrap  # noqa: F401
from benchmarks.nv_eval import metrics  # noqa: E402


def _load_exp4():
    spec = importlib.util.spec_from_file_location(
        "exp4_ablation_spearman", str(ROOT / "benchmarks" / "nv_eval" / "exp4_ablation_spearman.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestNvEvalOffline(unittest.TestCase):
    def test_generated_yaml_datasets_load_cleanly(self):
        expected = {
            "nv_exp1_square.yaml": 18,
            "nv_exp2_llm.yaml": 40,
            "nv_exp3_tail_128sm.yaml": 14,
            "nv_exp4_dynamic50.yaml": 50,
        }
        for fname, count in expected.items():
            rows = metrics.load_yaml_dataset(str(ROOT / "datasets" / fname))
            self.assertEqual(len(rows), count, f"Unexpected count in {fname}")
            for row in rows:
                for key in ("m", "n", "k", "in_dtype", "out_dtype", "transA", "transB"):
                    self.assertIn(key, row)
        dyn = metrics.load_yaml_dataset(str(ROOT / "datasets" / "nv_exp4_dynamic50.yaml"))
        self.assertEqual(len({r["m"] for r in dyn}), 50)

    def test_metrics_calculations(self):
        self.assertAlmostEqual(metrics.selection_loss_pct(104.0, 100.0), 4.0)
        self.assertAlmostEqual(metrics.relative_throughput_pct(80.0, 100.0), 80.0)
        self.assertAlmostEqual(metrics.percentile([0.0, 1.0, 2.0, 3.0, 4.0], 50.0), 2.0)

        summary = metrics.summarize_losses([0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 9.0, 35.0])
        self.assertEqual(summary["count"], 10)
        self.assertAlmostEqual(summary["p50"], 1.75)
        self.assertAlmostEqual(summary["within_threshold_pct"], 80.0)

        # Autotune takes 10s more on first call, saves 4us steady -> 2,500,000 calls
        be = metrics.break_even_calls(10.001, 0.001, 0.104, 0.100)
        self.assertIsNotNone(be)
        self.assertAlmostEqual(be, 2_500_000.0, delta=1.0)
        self.assertIsNone(metrics.break_even_calls(10.0, 0.001, 0.099, 0.100))

        self.assertAlmostEqual(metrics.spearman_rank_corr([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(metrics.spearman_rank_corr([1, 2, 3, 4], [40, 30, 20, 10]), -1.0)

    def test_exp4_ablation_end_to_end_on_synthetic_candidates(self):
        exp4 = _load_exp4()
        hw = _ana_bootstrap.RTX_4090_PROFILE
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cand_csv = tmp / "exp2_all_candidates.csv"
            rows = []
            for m, n, k in [(4096, 4096, 4096), (1024, 2176, 8192)]:
                for bm, bn, bk, gm, stg, wrp, mode in [
                    (128, 256, 32, 4, 4, 8, "persistent"),
                    (128, 128, 32, 8, 3, 8, "persistent"),
                    (64, 64, 32, 1, 2, 4, "persistent"),
                    (128, 128, 32, 4, 3, 8, "streamk"),
                ]:
                    bd = _ana_bootstrap.cost_model.evaluate_candidate(
                        m, n, k, "fp16", "fp16", "fp16",
                        _ana_bootstrap.cost_model.CandidateConfig(bm, bn, bk, gm, stg, wrp),
                        hw,
                    )
                    assert bd is not None
                    meas_ms = (bd.sk_time_us if mode == "streamk" else bd.dp_time_us) / 1000.0
                    rows.append(
                        {
                            "dataset": "synthetic",
                            "m": m,
                            "n": n,
                            "k": k,
                            "in_dtype": "fp16",
                            "block_m": bm,
                            "block_n": bn,
                            "block_k": bk,
                            "group_m": gm,
                            "num_stages": stg,
                            "num_warps": wrp,
                            "mode": mode,
                            "sk_grid": bd.sk_grid,
                            "search_p50_ms": round(meas_ms, 6),
                        }
                    )
            with cand_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            exp4.run_exp4(str(cand_csv), "rtx4090", str(tmp))
            ab_csv = tmp / "exp4_ablation.csv"
            pts_csv = tmp / "exp4_spearman_points.csv"
            self.assertTrue(ab_csv.is_file())
            self.assertTrue(pts_csv.is_file())
            with ab_csv.open("r", encoding="utf-8") as f:
                ab_rows = list(csv.DictReader(f))
            self.assertEqual(len(ab_rows), 4)
            self.assertEqual(ab_rows[0]["variant"], "Full_Model")
            self.assertAlmostEqual(float(ab_rows[0]["loss_p50_pct"]), 0.0)


if __name__ == "__main__":
    unittest.main()
