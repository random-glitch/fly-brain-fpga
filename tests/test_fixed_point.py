"""Unit tests for the Phase 1 bit-exact fixed-point integer LIF, plasticity, and RNG model."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))

from fixed_point_model import (  # noqa: E402
    FixedPointBrainCPU,
    FixedPointBrainGPU,
    FixedPointConfig,
    FixedPointPlastic,
    counter_rng_u24_numpy,
    rate_hz_to_prob_u24,
)

try:
    import torch

    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_CUDA = False


def _toy_csr(n: int = 32, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows = []
    cols = []
    wts = []
    for i in range(n):
        targets = rng.choice(n, size=6, replace=False)
        targets.sort()
        for j in targets:
            if j == i:
                continue
            rows.append(i)
            cols.append(int(j))
            w = int(rng.integers(20, 80))
            if i % 4 == 3:
                w = -w
            wts.append(w)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr[1:], rows, 1)
    np.cumsum(indptr, out=indptr)
    return indptr, np.array(cols, dtype=np.int32), np.array(wts, dtype=np.int64)


class TestFixedPointModel(unittest.TestCase):
    def test_counter_rng_deterministic_and_rate_accurate(self):
        ids = np.arange(1000, dtype=np.uint32)
        a = counter_rng_u24_numpy(seed=42, step=17, neuron_ids=ids)
        b = counter_rng_u24_numpy(seed=42, step=17, neuron_ids=ids)
        np.testing.assert_array_equal(a, b)
        self.assertTrue((a < (1 << 24)).all())

        # Empirical rate check: 200 Hz over 1000 neurons x 100 steps = 10s neuron-time -> ~2000 hits
        p24 = rate_hz_to_prob_u24(200.0)
        hits = sum(int((counter_rng_u24_numpy(0, t, ids) < p24).sum()) for t in range(100))
        self.assertGreater(hits, 1800)
        self.assertLess(hits, 2200)

    def test_cpu_overflow_counters_detect_saturation(self):
        # Deliberately tiny 12-bit g_bits with huge positive weight -> must saturate and log
        cfg = FixedPointConfig(v_bits=16, v_frac=8, g_bits=12, g_frac=6, w_frac=6, c_bits=14)
        indptr = np.array([0, 1, 1], dtype=np.int64)
        indices = np.array([1], dtype=np.int32)
        weights = np.array([500], dtype=np.int64)  # 500 << 6 = 32000 >> g_max (2047)

        sim = FixedPointBrainCPU(2, indptr, indices, weights, cfg=cfg)
        stim_idx = np.array([0], dtype=np.int64)
        stim_prob = np.array([rate_hz_to_prob_u24(500.0)], dtype=np.uint32)
        counts, ovf, trace = sim.run_trial(stim_idx, stim_prob, seed=1, n_steps=400, record_spikes=True)
        self.assertGreater(counts[0], 0)
        self.assertGreater(ovf.g_add_sat, 0)
        self.assertIsNotNone(trace)
        self.assertEqual(len(trace), 400)

    def test_integer_plasticity_depression_floor_recovery_and_lesion(self):
        cfg = FixedPointConfig(v_bits=22, v_frac=10, g_bits=22, g_frac=8, w_frac=8, c_bits=16)
        plastic = FixedPointPlastic.from_arrays(
            cfg=cfg,
            offsets=np.array([0, 1], dtype=np.int64),
            kc_of_edge=np.array([0, 1], dtype=np.int64),
            mbon_of_edge=np.array([2, 3], dtype=np.int64),
            is_approach_edge=np.array([True, False]),
            is_avoid_edge=np.array([False, True]),
            raw_weights=np.array([20, 20], dtype=np.int64),
            punish_dan_idx=np.array([4], dtype=np.int64),
            reward_dan_idx=np.array([5], dtype=np.int64),
        )
        # Active KC0 + punish DAN4 -> approach edge 0 depresses, avoid edge 1 untouched
        counts = np.array([30, 30, 0, 0, 30, 0], dtype=np.int32)
        w0_before = int(plastic.w_q[0])
        plastic.update_from_counts(counts, eta=1e-4, lam=0.01, lesion="none")
        self.assertLess(int(plastic.w_q[0]), w0_before)
        self.assertEqual(int(plastic.w_q[1]), int(plastic.w0_q[1]))

        # Lesion disables depression and lets recovery move weight back toward w0
        depressed = int(plastic.w_q[0])
        plastic.update_from_counts(counts, eta=1e-4, lam=0.05, lesion="all")
        self.assertGreater(int(plastic.w_q[0]), depressed)

        # Repeated strong drive clamps at 10% floor + recovery, never goes negative
        for _ in range(50):
            plastic.update_from_counts(counts, eta=1e-2, lam=0.01, lesion="none")
        self.assertGreater(int(plastic.w_q[0]), 0)
        self.assertLessEqual(int(plastic.w_q[0]), int(plastic.w0_q[0]) // 5)

    @unittest.skipUnless(HAS_CUDA, "CUDA GPU not available")
    def test_cpu_and_gpu_bit_identical_on_synthetic_network(self):
        indptr, indices, weights = _toy_csr(n=64, seed=11)
        cfg = FixedPointConfig(v_bits=22, v_frac=10, g_bits=22, g_frac=8, w_frac=8, c_bits=16, round_nearest=True)
        stim_idx = np.array([0, 1, 2, 3], dtype=np.int64)
        stim_prob = np.full(4, rate_hz_to_prob_u24(150.0), dtype=np.uint32)

        cpu = FixedPointBrainCPU(64, indptr, indices, weights, cfg=cfg)
        gpu = FixedPointBrainGPU(64, indptr, indices, weights, cfg=cfg, device="cuda")

        c_cpu, o_cpu, t_cpu = cpu.run_trial(stim_idx, stim_prob, seed=99, n_steps=500, record_spikes=True)
        c_gpu, o_gpu, t_gpu = gpu.run_trial(stim_idx, stim_prob, seed=99, n_steps=500, record_spikes=True)

        np.testing.assert_array_equal(c_cpu, c_gpu)
        self.assertEqual(o_cpu.to_dict(), o_gpu.to_dict())
        self.assertGreater(int(c_cpu.sum()), 50)
        for s_cpu, s_gpu in zip(t_cpu, t_gpu):
            np.testing.assert_array_equal(s_cpu, s_gpu)


if __name__ == "__main__":
    unittest.main()
