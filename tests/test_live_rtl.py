"""RTL checks for continuous life, LEARN between runs, and selective counts."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:  # unittest discovery puts tests/ on sys.path; direct invocation may not.
    from test_phase4_rtl import (
        REG_CTRL,
        build_stim,
        build_synthetic_network,
        emit_phase4_cmd,
        golden_weight_hash,
        pack_pmeta,
    )
except ImportError:  # pragma: no cover - depends on invocation style
    from tests.test_phase4_rtl import (
        REG_CTRL,
        build_stim,
        build_synthetic_network,
        emit_phase4_cmd,
        golden_weight_hash,
        pack_pmeta,
    )

from sim.fixed_point_model import FixedPointBrainCPU, FixedPointConfig, rate_hz_to_prob_u24
from tools.pack_brain import pack_csr_to_ddr_beats, pack_stim_groups, pack_stim_groups32
from tools.phase4_pack import (
    K_DEP_Q,
    LAM_Q,
    STIM_GROUPS,
    hash_from_trace,
    plastic_update_punish,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_fixture() -> dict:
    """Build the same small plastic network used by the Phase 4 RTL test."""
    net = build_synthetic_network()
    n = net["n"]
    edges = net["plastic_edges"]
    is_plastic = np.zeros(len(net["full_weights"]), dtype=bool)
    is_plastic[net["plastic_offs"]] = True
    pre_all = np.repeat(np.arange(n), np.diff(net["full_indptr"]))
    keep = ~is_plastic
    static_counts = np.bincount(pre_all[keep], minlength=n)
    static_indptr = np.zeros(n + 1, dtype=np.int64)
    static_indptr[1:] = np.cumsum(static_counts)
    csr_ptr, ddr_words = pack_csr_to_ddr_beats(
        n, static_indptr, net["full_indices"][keep], net["full_weights"][keep].astype(np.int32)
    )
    stim_grp = np.zeros(n, dtype=np.uint8)
    stim_grp[net["odour_idx"]["dc2"]] = STIM_GROUPS["dc2"]
    stim_grp[net["odour_idx"]["d"]] = STIM_GROUPS["d"]
    stim_grp[net["odour_idx"]["da1"]] = STIM_GROUPS["da1"]
    stim_grp[net["dan_nids"]] = STIM_GROUPS["punish"]
    stim_grp[net["dan_reward"]] = STIM_GROUPS["reward"]
    stim_rows = pack_stim_groups(n, stim_grp)
    pptr = np.zeros(n, dtype=np.uint32)
    base = 0
    for nid in range(n):
        cnt = sum(1 for e in edges if e["kc"] == nid)
        if cnt:
            pptr[nid] = np.uint32((cnt << 15) | base)
            base += cnt
    assert base == len(edges)
    return {
        "net": net,
        "csr_ptr": csr_ptr,
        "ddr_words": ddr_words,
        "stim_rows": stim_rows,
        "pptr": pptr,
    }


def make_boundary_fixture() -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """Make a tiny net with plastic arrivals at every continuous-run boundary.

    Neuron 0 is the plastic presynaptic cell and drives MBON 1.  Twelve DANs
    are initialized because the RTL LEARN rule always sums twelve slots.  The
    deterministic stimulus makes both the KC and DAN counts nonzero.
    """
    n = 16
    indptr = np.ones(n + 1, dtype=np.int64)
    indptr[0] = 0
    indices = np.array([1], dtype=np.int32)
    weights = np.array([255], dtype=np.int64)
    edges = [dict(kc=0, dst=1, is_appr=True, sign_neg=False,
                  w0_q=255 << 8, kc_shuf=0)]
    dan_nids = [2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    net = {
        "n": n, "full_indptr": indptr, "full_indices": indices,
        "full_weights": weights, "plastic_offs": np.array([0], dtype=np.int64),
        "plastic_edges": edges, "dan_nids": dan_nids, "dan_reward": [3],
        "odour_idx": {"dc2": [0], "d": [4], "da1": [5]},
        "approach_mbons": [1], "avoid_mbons": [6],
    }
    static_indptr = np.zeros(n + 1, dtype=np.int64)
    csr_ptr, ddr_words = pack_csr_to_ddr_beats(
        n, static_indptr, np.array([], dtype=np.int32), np.array([], dtype=np.int64)
    )
    stim_grp = np.zeros(n, dtype=np.uint8)
    stim_grp[0] = STIM_GROUPS["dc2"]
    stim_grp[4] = STIM_GROUPS["d"]
    stim_grp[5] = STIM_GROUPS["da1"]
    for nid in dan_nids:
        stim_grp[nid] = STIM_GROUPS["punish"]
    stim_grp[3] = STIM_GROUPS["reward"]
    pptr = np.zeros(n, dtype=np.uint32)
    pptr[0] = 1 << 15
    fixture = {
        "n": n, "csr_ptr": csr_ptr, "ddr_words": ddr_words,
        "stim_rows": pack_stim_groups(n, stim_grp), "pptr": pptr,
    }
    idx = np.array([0] + dan_nids, dtype=np.int64)
    prob = np.full(len(idx), 0xFFFFFF, dtype=np.uint32)
    return net, fixture, idx, prob


def new_brain(net: dict) -> FixedPointBrainCPU:
    return FixedPointBrainCPU(
        net["n"], net["full_indptr"], net["full_indices"], net["full_weights"],
        cfg=FixedPointConfig(),
    )


def selected_count_pairs(brain: FixedPointBrainCPU, nids: list[int]) -> list[tuple[int, int]]:
    """Return (pair address, packed even/odd counts) for a small readout set."""
    counts = np.minimum(brain.life_counts_since_learn().astype(np.int64), 0xFFFF)
    pairs: dict[int, int] = {}
    for nid in nids:
        addr = nid // 2
        shift = 16 if nid & 1 else 0
        pairs[addr] = pairs.get(addr, 0) | (int(counts[nid]) << shift)
    return sorted(pairs.items())


def run_dict(brain: FixedPointBrainCPU, idx: np.ndarray, prob: np.ndarray,
             seed: int, steps: int, reset: bool, trace_so_far: list[np.ndarray],
             spike_total: int, g_sat: int, v_sat: int,
             stim_probs: dict[int, int] | None = None,
             count_nids: list[int] | None = None) -> tuple[dict, list[np.ndarray], int, int, int]:
    """Run one reference segment and describe its cumulative RTL telemetry."""
    counts, ovf, trace = brain.run_life(
        idx, prob, seed=seed, n_steps=steps, record_spikes=True, reset=reset
    )
    assert trace is not None
    trace_so_far.extend(trace)
    spike_total += int(ovf.total_spikes)
    g_sat += int(ovf.g_add_sat)
    v_sat += int(ovf.v_update_sat)
    result = {
        "kind": "run",
        "n_steps": steps,
        "seed": seed,
        "uniform_prob": 0,
        "flags": 0x13 if reset else 0x10,
        "stim_probs": stim_probs if stim_probs is not None else {
            STIM_GROUPS["dc2"]: rate_hz_to_prob_u24(80.0),
            STIM_GROUPS["punish"]: rate_hz_to_prob_u24(100.0),
        },
        "total_spikes": spike_total,
        "spike_hash": hash_from_trace(trace_so_far),
        "g_sat": g_sat,
        "v_sat": v_sat,
        "count_pairs": selected_count_pairs(
            brain, [0, 1, 20, 21, 199, 200, 229, 230, 255] if count_nids is None else count_nids
        ),
    }
    return result, trace, spike_total, g_sat, v_sat


class TestLiveRTL(unittest.TestCase):
    def setUp(self) -> None:
        if shutil.which("iverilog") is None:
            self.skipTest("iverilog not found")
        self.fixture = make_fixture()
        self.net = self.fixture["net"]
        self.idx, self.prob = build_stim(self.net, "dc2", "punish")

    def run_rtl(self, runs: list[dict], *, stim_rows: np.ndarray | None = None,
                stim_rows_hi: np.ndarray | None = None, stim32: bool = False,
                per_lane: int | None = None, fixture: dict | None = None,
                net: dict | None = None) -> str:
        f = self.fixture if fixture is None else fixture
        net = self.net if net is None else net
        if stim_rows is None:
            stim_rows = f["stim_rows"]
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            cmd_path = tmpdir / "cmd.txt"
            emit_phase4_cmd(
                cmd_path, net["n"], f["csr_ptr"], f["ddr_words"], stim_rows,
                net["plastic_edges"], f["pptr"], net["dan_nids"], runs,
                stim_rows_hi=stim_rows_hi, stim32=stim32,
            )
            sim = tmpdir / "sim.vvp"
            compile_cmd = [
                "iverilog", "-g2012", "-o", str(sim),
                str(REPO_ROOT / "hw/rtl/sdp_ram.sv"),
                str(REPO_ROOT / "hw/rtl/fly_rng.sv"),
                str(REPO_ROOT / "hw/rtl/fly_brain_lane.sv"),
                str(REPO_ROOT / "hw/rtl/fly_brain_engine.sv"),
                str(REPO_ROOT / "hw/rtl/fly_brain_host.sv"),
                str(REPO_ROOT / "hw/sim/tb_fly_brain.sv"),
            ]
            if per_lane is not None:
                compile_cmd.insert(1, f"-Ptb_fly_brain.PER_LANE={per_lane}")
            subprocess.run(compile_cmd, check=True, capture_output=True, text=True)
            res = subprocess.run(
                ["vvp", str(sim), f"+CMD={cmd_path}"], check=True,
                capture_output=True, text=True, timeout=600,
            )
            self.assertIn("PASS:", res.stdout, msg=res.stdout)
            return res.stdout

    def test_continuous_runs_match_one_life(self) -> None:
        split = new_brain(self.net)
        whole = new_brain(self.net)
        runs: list[dict] = []
        trace_so_far: list[np.ndarray] = []
        spike_total = g_sat = v_sat = 0
        for i, steps in enumerate((20, 20, 20)):
            result, _, spike_total, g_sat, v_sat = run_dict(
                split, self.idx, self.prob, 11, steps, i == 0,
                trace_so_far, spike_total, g_sat, v_sat,
            )
            runs.append(result)
        whole_counts, whole_ovf, whole_trace = whole.run_life(
            self.idx, self.prob, seed=11, n_steps=60, record_spikes=True, reset=True
        )
        self.assertEqual(split.life_step, whole.life_step)
        np.testing.assert_array_equal(split._life_state["v"], whole._life_state["v"])
        np.testing.assert_array_equal(split._life_state["g"], whole._life_state["g"])
        np.testing.assert_array_equal(split._life_state["r"], whole._life_state["r"])
        np.testing.assert_array_equal(split.life_counts_since_learn(), whole.life_counts_since_learn())
        self.assertEqual(len(trace_so_far), len(whole_trace))
        for a, b in zip(trace_so_far, whole_trace):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(spike_total, int(whole_ovf.total_spikes))
        self.run_rtl(runs)

    def test_learn_and_clear_counts_preserve_life(self) -> None:
        split = new_brain(self.net)
        whole = new_brain(self.net)
        edges = self.net["plastic_edges"]
        w_q = np.array([e["w0_q"] for e in edges], dtype=np.int32)
        runs: list[dict] = []
        trace_so_far: list[np.ndarray] = []
        spike_total = g_sat = v_sat = 0

        # Two short invocations before LEARN must be equivalent to one 40-step
        # invocation, including the counts used by the learning rule.
        for i in range(2):
            result, _, spike_total, g_sat, v_sat = run_dict(
                split, self.idx, self.prob, 19, 20, i == 0,
                trace_so_far, spike_total, g_sat, v_sat,
            )
            runs.append(result)
        counts = split.life_counts_since_learn()
        dan_sum = int(counts[np.asarray(self.net["dan_nids"], dtype=np.int64)].sum())
        w_q = plastic_update_punish(
            edges, w_q, counts, self.net["dan_nids"], "none", K_DEP_Q, LAM_Q
        )
        split.set_plastic_weights(
            self.net["plastic_offs"],
            np.array([int(w_q[i]) * (-1 if e["sign_neg"] else 1) for i, e in enumerate(edges)], dtype=np.int64),
        )
        runs.append({
            "kind": "learn", "n_steps": 0, "seed": 0, "uniform_prob": 0,
            "stim_probs": {}, "learn_flags": 0, "dan_sum": dan_sum,
            "weight_hash": golden_weight_hash(w_q, edges),
        })
        split.clear_life_counts()
        runs.append({
            "kind": "clear_counts", "n_steps": 0, "seed": 0, "uniform_prob": 0,
            "stim_probs": {}, "count_pairs": selected_count_pairs(split, [0, 1, 20, 21, 199, 200, 229, 230, 255]),
        })
        for i in range(2):
            result, _, spike_total, g_sat, v_sat = run_dict(
                split, self.idx, self.prob, 19, 20, False,
                trace_so_far, spike_total, g_sat, v_sat,
            )
            runs.append(result)

        # Independent whole-life reference: one 40-step run, LEARN, clear, one
        # 40-step run.  The split command sequence must finish identically.
        whole.run_life(self.idx, self.prob, seed=19, n_steps=40, record_spikes=True, reset=True)
        whole_counts = whole.life_counts_since_learn()
        whole_w_q = plastic_update_punish(
            edges, np.array([e["w0_q"] for e in edges], dtype=np.int32), whole_counts,
            self.net["dan_nids"], "none", K_DEP_Q, LAM_Q,
        )
        whole.set_plastic_weights(
            self.net["plastic_offs"],
            np.array([int(whole_w_q[i]) * (-1 if e["sign_neg"] else 1) for i, e in enumerate(edges)], dtype=np.int64),
        )
        whole.clear_life_counts()
        whole.run_life(self.idx, self.prob, seed=19, n_steps=40, record_spikes=True, reset=False)
        np.testing.assert_array_equal(split._life_state["v"], whole._life_state["v"])
        np.testing.assert_array_equal(split._life_state["g"], whole._life_state["g"])
        np.testing.assert_array_equal(split._life_state["r"], whole._life_state["r"])
        np.testing.assert_array_equal(split.life_counts_since_learn(), whole.life_counts_since_learn())
        self.assertEqual(split.life_step, whole.life_step)
        self.run_rtl(runs)

    def test_learn_replays_pending_plastic_arrivals(self) -> None:
        """A pending next-step plastic delivery must use post-LEARN weights."""
        net, fixture, idx, prob = make_boundary_fixture()
        brain = new_brain(net)
        edges = net["plastic_edges"]
        w_q = np.array([e["w0_q"] for e in edges], dtype=np.int32)
        runs: list[dict] = []
        trace_so_far: list[np.ndarray] = []
        spike_total = g_sat = v_sat = 0
        nids = [0, 1, 2, 3, 14, 15]
        stim = {STIM_GROUPS["dc2"]: 0xFFFFFF, STIM_GROUPS["punish"]: 0xFFFFFF}

        # Repeated pairings make the weight change large enough to affect the
        # first arrival after the final LEARN.  Each boundary also has plastic
        # rows waiting in the delay ring, so this exercises the replay path.
        for pairing in range(12):
            result, _, spike_total, g_sat, v_sat = run_dict(
                brain, idx, prob, 31, 100, pairing == 0, trace_so_far,
                spike_total, g_sat, v_sat, stim_probs=stim, count_nids=nids,
            )
            runs.append(result)
            counts = brain.life_counts_since_learn()
            dan_sum = int(counts[np.asarray(net["dan_nids"], dtype=np.int64)].sum())
            w_q = plastic_update_punish(
                edges, w_q, counts, net["dan_nids"], "none", K_DEP_Q, LAM_Q
            )
            brain.set_plastic_weights(
                net["plastic_offs"],
                np.array([int(w_q[i]) * (-1 if e["sign_neg"] else 1)
                          for i, e in enumerate(edges)], dtype=np.int64),
            )
            runs.append({
                "kind": "learn", "n_steps": 0, "seed": 0, "uniform_prob": 0,
                "stim_probs": {}, "learn_flags": 0, "dan_sum": dan_sum,
                "weight_hash": golden_weight_hash(w_q, edges),
            })
            brain.clear_life_counts()
            runs.append({
                "kind": "clear_counts", "n_steps": 0, "seed": 0, "uniform_prob": 0,
                "stim_probs": {}, "count_pairs": selected_count_pairs(brain, nids),
            })

        result, _, spike_total, g_sat, v_sat = run_dict(
            brain, idx, prob, 31, 40, False, trace_so_far,
            spike_total, g_sat, v_sat, stim_probs=stim, count_nids=nids,
        )
        runs.append(result)
        self.assertLess(int(w_q[0]), edges[0]["w0_q"] // 2)
        self.run_rtl(runs, fixture=fixture, net=net, per_lane=1)

    def test_continuous_input_changes_match_one_life(self) -> None:
        """Changing odours between runs must preserve the same absolute life."""
        split = new_brain(self.net)
        whole = new_brain(self.net)
        split_trace: list[np.ndarray] = []
        whole_trace: list[np.ndarray] = []
        split_spikes = split_g = split_v = 0
        whole_spikes = whole_g = whole_v = 0
        runs: list[dict] = []
        stimuli = (
            ("dc2", "punish"),
            ("d", None),
            ("da1", "reward"),
            ("dc2", None),
        )
        for i, (odour, us) in enumerate(stimuli):
            idx, prob = build_stim(self.net, odour, us)
            probs = {STIM_GROUPS[odour]: rate_hz_to_prob_u24(80.0)}
            if us is not None:
                probs[STIM_GROUPS[us]] = rate_hz_to_prob_u24(100.0)
            sr, _, split_spikes, split_g, split_v = run_dict(
                split, idx, prob, 23, 12, i == 0, split_trace,
                split_spikes, split_g, split_v, probs,
            )
            wr, _, whole_spikes, whole_g, whole_v = run_dict(
                whole, idx, prob, 23, 12, i == 0, whole_trace,
                whole_spikes, whole_g, whole_v, probs,
            )
            runs.append(sr)
            self.assertEqual(sr["total_spikes"], wr["total_spikes"])
            self.assertEqual(sr["spike_hash"], wr["spike_hash"])
            self.assertEqual(sr["g_sat"], wr["g_sat"])
            self.assertEqual(sr["v_sat"], wr["v_sat"])
        self.assertEqual(split.life_step, whole.life_step)
        np.testing.assert_array_equal(split._life_state["v"], whole._life_state["v"])
        np.testing.assert_array_equal(split._life_state["g"], whole._life_state["g"])
        np.testing.assert_array_equal(split._life_state["r"], whole._life_state["r"])
        np.testing.assert_array_equal(
            split.life_counts_since_learn(), whole.life_counts_since_learn()
        )
        self.assertEqual(len(split_trace), len(whole_trace))
        for a, b in zip(split_trace, whole_trace):
            np.testing.assert_array_equal(a, b)
        self.run_rtl(runs)

    def test_32_groups_drive_only_their_own_cells(self) -> None:
        n = self.net["n"]
        # Every neuron has a different group modulo 32.  Each run enables just
        # one group, so the counts outside that group must remain exactly zero.
        stim_grp = (np.arange(n, dtype=np.int64) % 32).astype(np.uint8)
        stim_rows, stim_rows_hi = pack_stim_groups32(n, stim_grp)
        runs: list[dict] = []
        for gid in range(32):
            brain = new_brain(self.net)
            idx = np.flatnonzero(stim_grp == gid)
            prob_value = rate_hz_to_prob_u24(20.0 + gid)
            probs = np.full(len(idx), prob_value, dtype=np.uint32)
            counts, ovf, trace = brain.run_life(
                idx, probs, seed=1000 + gid, n_steps=16,
                record_spikes=True, reset=True,
            )
            assert trace is not None
            outside = np.ones(n, dtype=bool)
            outside[idx] = False
            self.assertTrue(np.all(counts[outside] == 0), f"group {gid} leaked spikes")
            runs.append({
                "kind": "run", "n_steps": 16, "seed": 1000 + gid,
                "uniform_prob": 0, "flags": 0x13,
                "stim_probs": {gid: int(prob_value)},
                "total_spikes": int(ovf.total_spikes),
                "spike_hash": hash_from_trace(trace),
                "g_sat": int(ovf.g_add_sat), "v_sat": int(ovf.v_update_sat),
                "count_pairs": selected_count_pairs(brain, list(range(n))),
            })
        self.run_rtl(
            runs, stim_rows=stim_rows, stim_rows_hi=stim_rows_hi, stim32=True,
        )

    def test_one_row_delay_write_collision(self) -> None:
        # Sixteen neurons with PER_LANE=1 give every lane exactly one row.
        # The delayed delay-RAM write must not lose a same-row read/write.
        n = 16
        indptr = np.zeros(n + 1, dtype=np.int64)
        indices = np.array([], dtype=np.int32)
        weights = np.array([], dtype=np.int64)
        net = {
            "n": n, "full_indptr": indptr, "full_indices": indices,
            "full_weights": weights, "plastic_edges": [],
            "dan_nids": list(range(12)),
        }
        csr_ptr, ddr_words = pack_csr_to_ddr_beats(
            n, indptr, indices, weights.astype(np.int32),
        )
        stim_grp = np.array([8 if i % 2 == 0 else 31 for i in range(n)], dtype=np.uint8)
        stim_rows, stim_rows_hi = pack_stim_groups32(n, stim_grp)
        fixture = {
            "csr_ptr": csr_ptr, "ddr_words": ddr_words,
            "stim_rows": stim_rows, "pptr": np.zeros(n, dtype=np.uint32),
        }
        brain = new_brain(net)
        idx = np.arange(n, dtype=np.int64)
        probs = np.full(n, 0xFFFFFF, dtype=np.uint32)
        counts, ovf, trace = brain.run_life(
            idx, probs, seed=77, n_steps=40, record_spikes=True, reset=True,
        )
        assert trace is not None
        self.assertGreater(int(counts.sum()), 0)
        runs = [{
            "kind": "run", "n_steps": 40, "seed": 77,
            "uniform_prob": 0, "flags": 0x13,
            "stim_probs": {8: 0xFFFFFF, 31: 0xFFFFFF},
            "total_spikes": int(ovf.total_spikes),
            "spike_hash": hash_from_trace(trace),
            "g_sat": int(ovf.g_add_sat), "v_sat": int(ovf.v_update_sat),
            "count_pairs": selected_count_pairs(brain, list(range(n))),
        }]
        self.run_rtl(
            runs, stim_rows=stim_rows, stim_rows_hi=stim_rows_hi, stim32=True,
            per_lane=1, fixture=fixture, net=net,
        )


if __name__ == "__main__":
    unittest.main()
