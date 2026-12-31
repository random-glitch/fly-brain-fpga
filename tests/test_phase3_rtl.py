"""Offline unit & iverilog RTL bit-exact verification tests for Phase 3 16-lane DDR3 engine."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim.fixed_point_model import rate_hz_to_prob_u24
from tools.pack_brain import (
    emit_sim_cmd,
    pack_csr_to_ddr_beats,
    pack_stim_groups,
    run_golden_16lane,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_collision_heavy_network(n_neurons: int = 203, seed: int = 123):
    """Build a non-multiple-of-16 synthetic connectome with dense same-bank/same-row collisions."""
    rng = np.random.default_rng(seed)
    pre_list, post_list, w_list = [], [], []
    # Sensory group 1 (0..11) -> excitatory relay (16..95), including deliberate multi-edge
    # fan-in onto the exact same target neuron inside a single 16-edge DDR3 beat.
    for pre in range(n_neurons):
        deg = int(rng.integers(0, 38)) if pre >= 12 else 28
        if deg == 0:
            continue
        if pre < 12:
            # Force heavy same-bank and same-row collisions (multiple hits to targets 16..31)
            tgts = rng.integers(16, 48, size=deg)
            wts = rng.integers(8, 36, size=deg)
        else:
            tgts = rng.integers(12, n_neurons, size=deg)
            wts = rng.integers(-28, 34, size=deg)
            wts = np.where(wts == 0, 5, wts)
        # Keep duplicate targets inside the same CSR row to stress-test 1-cycle RMW forwarding
        order = np.argsort(tgts)
        pre_list.append(np.full(deg, pre, dtype=np.int64))
        post_list.append(tgts[order].astype(np.int64))
        w_list.append(wts[order].astype(np.int64))

    pre_all = np.concatenate(pre_list)
    post_all = np.concatenate(post_list)
    w_all = np.concatenate(w_list)
    counts = np.bincount(pre_all, minlength=n_neurons)
    indptr = np.zeros(n_neurons + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(counts)
    stim_grp = np.zeros(n_neurons, dtype=np.uint8)
    stim_grp[:12] = 1
    stim_grp[12:16] = 2
    return n_neurons, indptr, post_all.astype(np.int32), w_all.astype(np.int32), stim_grp


class TestPhase3RTL(unittest.TestCase):
    def test_pack_csr_roundtrip_and_alignment(self) -> None:
        n, indptr, indices, weights, stim_grp = _make_collision_heavy_network(n_neurons=103)
        csr_ptr, ddr_words = pack_csr_to_ddr_beats(n, indptr, indices, weights)
        self.assertEqual(len(csr_ptr), n)
        self.assertEqual(len(ddr_words) % 16, 0)

        # Unpack every row and confirm exact edge + signed int13 weight fidelity
        for pre in range(n):
            entry = int(csr_ptr[pre])
            base = entry & 0x3FFFFF
            n_beats = (entry >> 22) & 0x3FF
            s, e = int(indptr[pre]), int(indptr[pre + 1])
            expected_beats = (e - s + 15) // 16
            self.assertEqual(n_beats, expected_beats)
            unpacked_idx, unpacked_w = [], []
            for word in ddr_words[base * 16 : (base + n_beats) * 16]:
                val = int(word)
                if val & (1 << 31):
                    dst = val & 0x3FFFF
                    raw_w = (val >> 18) & 0x1FFF
                    if raw_w & 0x1000:
                        raw_w -= 0x2000
                    unpacked_idx.append(dst)
                    unpacked_w.append(raw_w)
            np.testing.assert_array_equal(unpacked_idx, indices[s:e])
            np.testing.assert_array_equal(unpacked_w, weights[s:e])

        stim_rows = pack_stim_groups(n, stim_grp)
        self.assertEqual(stim_rows.shape, ((n + 15) // 16, 2))

    @unittest.skipUnless(
        shutil.which("iverilog") and shutil.which("vvp"),
        "iverilog/vvp not installed",
    )
    def test_iverilog_16lane_ddr3_bit_exact(self) -> None:
        n, indptr, indices, weights, stim_grp = _make_collision_heavy_network(n_neurons=203)
        csr_ptr, ddr_words = pack_csr_to_ddr_beats(n, indptr, indices, weights)
        stim_rows = pack_stim_groups(n, stim_grp)

        # Run 1: targeted sensory stimulus groups 1 & 2 (200 Hz / 150 Hz) -> recurrent cascades
        p1 = rate_hz_to_prob_u24(200.0)
        p2 = rate_hz_to_prob_u24(150.0)
        r_grp = run_golden_16lane(
            n, indptr, indices, weights, stim_grp, {1: p1, 2: p2},
            n_steps=250, seed=42,
        )
        self.assertGreater(r_grp["total_spikes"], 100)
        r_grp["label"] = "group_stim"
        r_grp["stim_probs"] = {1: p1, 2: p2}
        r_grp["check_counts"] = True

        # Run 2: uniform 40 Hz Poisson firing across all neurons (heavy DDR3 & bank-collision load)
        p40 = rate_hz_to_prob_u24(40.0)
        r_u40 = run_golden_16lane(
            n, indptr, indices, weights, stim_grp, {},
            n_steps=150, seed=99, uniform_prob=p40,
        )
        self.assertGreater(r_u40["total_spikes"], 50)
        r_u40["label"] = "uniform_40hz"
        r_u40["stim_probs"] = {}
        r_u40["check_counts"] = True

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cmd_file = tdp / "phase3.cmd"
            vvp_bin = tdp / "tb_fly_brain.vvp"
            emit_sim_cmd(cmd_file, n, csr_ptr, ddr_words, stim_rows, [r_grp, r_u40])

            rtl = [
                str(REPO_ROOT / "hw/rtl/sdp_ram.sv"),
                str(REPO_ROOT / "hw/rtl/fly_rng.sv"),
                str(REPO_ROOT / "hw/rtl/fly_brain_lane.sv"),
                str(REPO_ROOT / "hw/rtl/fly_brain_engine.sv"),
                str(REPO_ROOT / "hw/rtl/fly_brain_host.sv"),
                str(REPO_ROOT / "hw/sim/tb_fly_brain.sv"),
            ]
            comp = subprocess.run(
                ["iverilog", "-g2012", "-o", str(vvp_bin), *rtl],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(comp.returncode, 0, msg=f"iverilog failed:\n{comp.stderr}")

            sim = subprocess.run(
                ["vvp", str(vvp_bin), f"+CMD={cmd_file}"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(sim.returncode, 0, msg=f"vvp failed:\n{sim.stdout}\n{sim.stderr}")
            self.assertIn("0 mismatches", sim.stdout, msg=sim.stdout)
            self.assertIn("PASS:", sim.stdout, msg=sim.stdout)


if __name__ == "__main__":
    unittest.main()
