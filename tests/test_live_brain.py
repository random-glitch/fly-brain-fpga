"""Software-reference checks for the live-life and sequential protocols."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from sim.fixed_point_model import FixedPointBrainCPU, FixedPointConfig, rate_hz_to_prob_u24
from tools.pack_brain import pack_stim_groups, pack_stim_groups32
from tools.phase4_pack import K_DEP_Q, LAM_Q, hash_from_trace, plastic_update_punish
from tools.phase4_sequential import run_sequential_arm


def make_net(n: int = 32) -> dict:
    rng = np.random.default_rng(123)
    pre = np.repeat(np.arange(n, dtype=np.int64), 2)
    post = rng.integers(0, n, size=len(pre)).astype(np.int64)
    weights = rng.integers(-12, 35, size=len(pre)).astype(np.int64)
    order = np.lexsort((post, pre))
    pre, post, weights = pre[order], post[order], weights[order]
    counts = np.bincount(pre, minlength=n)
    indptr = np.zeros(n + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(counts)
    plastic_offs = np.arange(0, len(pre), 5, dtype=np.int64)
    edges = []
    for off in plastic_offs:
        edges.append({
            "kc": int(pre[off]), "dst": int(post[off]), "is_appr": bool(off % 2),
            "sign_neg": bool(weights[off] < 0), "w0_q": int(abs(weights[off]) << 8),
            "kc_shuf": int(pre[off]),
        })
    return {
        "n": n, "full_indptr": indptr, "full_indices": post.astype(np.int32),
        "full_weights": weights, "plastic_offs": plastic_offs, "plastic_edges": edges,
        "dan_nids": [n - 4, n - 3, n - 2, n - 1],
        "dan_reward": [n - 8, n - 7],
        "odour_idx": {"dc2": [0, 1, 2], "d": [3, 4, 5], "da1": [6, 7, 8]},
        "approach_mbons": [n - 2], "avoid_mbons": [n - 1],
        "k_dep_q": K_DEP_Q, "lam_q": LAM_Q,
    }


def brain_for(net: dict) -> FixedPointBrainCPU:
    return FixedPointBrainCPU(
        net["n"], net["full_indptr"], net["full_indices"], net["full_weights"],
        cfg=FixedPointConfig(),
    )


def stim(net: dict) -> tuple[np.ndarray, np.ndarray]:
    idx = np.asarray(net["odour_idx"]["dc2"], dtype=np.int64)
    return idx, np.full(len(idx), rate_hz_to_prob_u24(80), dtype=np.uint32)


class TestLiveBrain(unittest.TestCase):
    def test_100_short_runs_equal_one_noisy_life(self) -> None:
        net = make_net()
        idx, prob = stim(net)
        one = brain_for(net)
        counts_one, ovf_one, trace_one = one.run_trial(
            idx, prob, seed=77, n_steps=50_000, record_spikes=True
        )
        split = brain_for(net)
        counts_split = np.zeros(net["n"], dtype=np.int32)
        trace_split: list[np.ndarray] = []
        total_split = 0
        for run in range(100):
            counts, ovf, trace = split.run_life(
                idx, prob, seed=77, n_steps=500, record_spikes=True, reset=(run == 0)
            )
            assert trace is not None
            counts_split += counts
            total_split += int(ovf.total_spikes)
            trace_split.extend(trace)
        self.assertTrue(np.array_equal(counts_one, counts_split))
        self.assertEqual(int(ovf_one.total_spikes), total_split)
        self.assertEqual(hash_from_trace(trace_one), hash_from_trace(trace_split))
        self.assertEqual(split.life_step, 50_000)
        self.assertTrue(np.array_equal(one.w_g, split.w_g))

    def test_count_clear_does_not_disturb_life(self) -> None:
        net = make_net()
        idx, prob = stim(net)
        a = brain_for(net)
        b = brain_for(net)
        a.run_life(idx, prob, seed=9, n_steps=200, reset=True, record_spikes=True)
        b.run_life(idx, prob, seed=9, n_steps=200, reset=True, record_spikes=True)
        first_counts = a.life_counts_since_learn()
        self.assertGreater(int(first_counts.sum()), 0)
        a.clear_life_counts()
        ca, _, ta = a.run_life(idx, prob, seed=9, n_steps=200, record_spikes=True)
        cb, _, tb = b.run_life(idx, prob, seed=9, n_steps=200, record_spikes=True)
        self.assertTrue(np.array_equal(ca, cb))
        self.assertEqual(len(ta), len(tb))
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(ta, tb)))
        self.assertTrue(np.array_equal(a.life_counts_since_learn(), cb))
        self.assertEqual(a.life_step, b.life_step)

    def test_32_group_packing_keeps_legacy_rows(self) -> None:
        n = 40
        groups = np.arange(n, dtype=np.uint32) % 32
        low, high = pack_stim_groups32(n, groups)
        self.assertTrue(np.array_equal(low, pack_stim_groups(n, groups & 7)))
        for nid in range(n):
            row, lane = divmod(nid, 16)
            self.assertEqual((int(high[row]) >> (2 * lane)) & 3, int(groups[nid]) >> 3)
        with self.assertRaises(ValueError):
            pack_stim_groups32(1, np.array([32], dtype=np.uint32))

    def test_sequential_arms_do_not_forget_between_stages(self) -> None:
        net = make_net()
        for arm in ("dc2_then_d", "d_then_dc2"):
            brain = brain_for(net)
            original = brain.set_plastic_weights
            calls = []

            def record(offsets, values, original=original, calls=calls):
                calls.append(np.asarray(values).copy())
                original(offsets, values)

            brain.set_plastic_weights = record
            with patch("tools.phase4_pack.N_STEPS", 100):
                result = run_sequential_arm(net, brain, arm, 0, 5, 30)
            # 45 probes + 60 pairings; one initial load and one LEARN update
            # per pairing, with no additional reset between the two stages.
            self.assertEqual(len(result["trials"]), 105)
            self.assertEqual(len(calls), 61)
            tags = [r["tag"] for r in result["trials"]]
            self.assertEqual(sum(tag.startswith("train") for tag in tags), 60)
            self.assertEqual(sum("_j" in tag for tag in tags), 45)
            first = "train1_dc2" if arm == "dc2_then_d" else "train1_d"
            second = "train31_d" if arm == "dc2_then_d" else "train31_dc2"
            self.assertIn(first, tags)
            self.assertIn(second, tags)
            self.assertIn("stage2_da1_j4", tags)


if __name__ == "__main__":
    unittest.main()
