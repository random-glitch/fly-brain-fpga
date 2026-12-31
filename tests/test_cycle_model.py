"""Unit tests for the Phase 1 cycle-level bank-clash and DDR3 go/no-go simulator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "tools"))

from cycle_model import (  # noqa: E402
    ArchConfig,
    CycleModel,
    bank_of_neuron,
    ddr3_burst_afi_cycles,
    make_uniform_trace,
)
import sram_budget  # noqa: E402


class TestCycleModel(unittest.TestCase):
    def test_ddr3_burst_cycles_monotonic_and_matches_storey_measurements(self):
        c1 = ddr3_burst_afi_cycles(1)
        c3 = ddr3_burst_afi_cycles(3)
        c8 = ddr3_burst_afi_cycles(8)
        c64 = ddr3_burst_afi_cycles(64)
        c128 = ddr3_burst_afi_cycles(128)

        self.assertAlmostEqual(c1, 200.0 / 45.5, places=3)
        self.assertAlmostEqual(c3, 200.0 / 26.6, places=3)
        self.assertAlmostEqual(c64, 200.0 / 2.6, places=3)
        self.assertAlmostEqual(c128, 2.0 * c64, places=3)
        self.assertLess(c1, c3)
        self.assertLess(c3, c8)
        self.assertLess(c8, c64)
        self.assertEqual(ddr3_burst_afi_cycles(0), 0.0)

    def test_bank_hash_breaks_strided_hotspots(self):
        # All targets are multiples of 16 -> mod-16 puts 100% of load on bank 0!
        strided_targets = np.arange(0, 16 * 64, 16, dtype=np.int32)
        b_mod = bank_of_neuron(strided_targets, 16, mode="mod")
        b_hash = bank_of_neuron(strided_targets, 16, mode="hash")

        self.assertTrue((b_mod == 0).all())
        counts_hash = np.bincount(b_hash, minlength=16)
        self.assertGreater(np.count_nonzero(counts_hash), 8)
        self.assertLess(int(counts_hash.max()), 16)

    def test_cycle_model_replay_on_synthetic_graph(self):
        n = 256
        rng = np.random.default_rng(0)
        rows = np.repeat(np.arange(n), 32)
        cols = rng.integers(0, n, size=len(rows), dtype=np.int32)
        indptr = np.arange(0, len(rows) + 1, 32, dtype=np.int64)

        arch = ArchConfig(n_lanes=16, core_mhz=200.0, bank_mode="hash")
        cm = CycleModel(n, indptr, cols, n_banks=16, bank_mode="hash")
        trace = make_uniform_trace(n, rate_hz=10.0, n_steps=50, seed=1)
        res = cm.replay_steps(trace, arch)

        self.assertEqual(res["n_steps"], 50)
        self.assertTrue(res["beats_rt_30pct_headroom"])
        self.assertGreater(res["realtime_x"], 10.0)
        self.assertGreater(res["lif_us"], 0.0)

    def test_sram_budget_packing_fits_stratix_v(self):
        # Exact M20K mode checks: 512x40 -> 1 block, 8703x22 -> 9 (1024x20) + 2 (8192x2) = 11 blocks
        self.assertEqual(sram_budget.min_m20k_blocks(512, 40), 1)
        self.assertEqual(sram_budget.min_m20k_blocks(8703, 22), 11)

        b16 = sram_budget.compute_budget(n_lanes=16, v_bits=22, g_bits=22, acc_bits=22)
        b32 = sram_budget.compute_budget(n_lanes=32, v_bits=22, g_bits=22, acc_bits=22)
        self.assertTrue(b16["fits"])
        self.assertTrue(b32["fits"])
        self.assertLess(b16["m20k_total"], b32["m20k_total"])


if __name__ == "__main__":
    unittest.main()
