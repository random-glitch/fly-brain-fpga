"""Unit tests for Phase 2 RTL simulation, slice extraction, and vector generation."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import extract_slice  # noqa: E402
import phase2_vectors  # noqa: E402

HAS_IVERILOG = shutil.which("iverilog") is not None and shutil.which("vvp") is not None


class TestPhase2RTL(unittest.TestCase):
    def test_arx_hash_deterministic_and_order_sensitive(self):
        h1 = phase2_vectors.arx_hash_step(phase2_vectors.HASH_INIT, 0x00000001_00000005)
        h2 = phase2_vectors.arx_hash_step(phase2_vectors.HASH_INIT, 0x00000001_00000005)
        h3 = phase2_vectors.arx_hash_step(phase2_vectors.HASH_INIT, 0x00000001_00000006)
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)

    def test_synthetic_slice_and_vector_generation(self):
        sl = extract_slice.make_synthetic_slice(n_neurons=64, seed=42)
        self.assertEqual(sl["n_neurons"], 64)
        self.assertGreater(len(sl["static_weights"]), 0)
        self.assertGreater(len(sl["plastic_w0"]), 0)
        lines, summary = phase2_vectors.build_verification_suite(
            sl, n_steps_trial=50, n_train_trials=1, eta=5e-5, full_count_check=False
        )
        self.assertTrue(any(l.startswith("E 00000 fb020001") for l in lines))
        self.assertEqual(summary["n_neurons"], 64)

    @unittest.skipUnless(HAS_IVERILOG, "iverilog/vvp not installed")
    def test_iverilog_bit_exact_lif_rng_and_plasticity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            sim_bin = tmp_p / "tb_fly_slice"
            cmd_path = tmp_p / "synth.cmd"

            sl = extract_slice.make_synthetic_slice(n_neurons=64, seed=42)
            lines, _ = phase2_vectors.build_verification_suite(
                sl, n_steps_trial=200, n_train_trials=2, eta=5e-5, full_count_check=True
            )
            cmd_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            rtl_files = [
                ROOT / "hw/sim/tb_fly_slice.sv",
                ROOT / "hw/rtl/fly_slice_host.sv",
                ROOT / "hw/rtl/fly_slice_engine.sv",
                ROOT / "hw/rtl/fly_rng.sv",
                ROOT / "hw/rtl/sdp_ram.sv",
            ]
            subprocess.run(
                ["iverilog", "-g2012", "-o", str(sim_bin), *[str(p) for p in rtl_files]],
                check=True,
                capture_output=True,
                text=True,
            )
            res = subprocess.run(
                ["vvp", str(sim_bin), f"+CMD={cmd_path}"],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("PASS:", res.stdout)
            self.assertIn("0 mismatches", res.stdout)


if __name__ == "__main__":
    unittest.main()
