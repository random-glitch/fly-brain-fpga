"""Phase 4 RTL test: plastic KC->MBON delivery + LEARN bit-exact vs Python golden.

Builds a small synthetic network (256 neurons) with a plastic KC->MBON subset,
packs the static CSR + plastic table in the hardware formats, runs two identical
odour+punnish trials separated by a LEARN, and checks spike_hash / counts /
weight_hash / dan_sum against the Python golden (FixedPointBrainCPU +
punish-only LEARN update, mirroring the RTL LEARN FSM).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim.fixed_point_model import FixedPointBrainCPU, FixedPointConfig, rate_hz_to_prob_u24
from tools.pack_brain import (
    emit_sim_cmd,  # noqa: F401  (kept for parity with test_phase3_rtl)
    pack_csr_to_ddr_beats,
    pack_stim_groups,
)
from tools.phase2_vectors import HASH_INIT, arx_hash_step
from tools.phase4_pack import (
    K_DEP_Q,
    LAM_Q,
    STIM_GROUPS,
    hash_from_trace,
    plastic_update_punish,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Register byte offsets (see hw/rtl/fly_brain_host.sv)
REG_CTRL = 0x0008
REG_N_STEPS = 0x0010
REG_SEED = 0x0014
REG_UNIFORM_PROB = 0x0018
REG_FLAGS = 0x001C
REG_STIM_PROB_1 = 0x0020
REG_SPIKES_LO = 0x0048
REG_SPIKES_HI = 0x004C
REG_SHASH_LO = 0x0050
REG_SHASH_HI = 0x0054
REG_G_SAT = 0x0058
REG_V_SAT = 0x005C
REG_STEP_DONE = 0x0060
REG_K_DEP = 0x0074
REG_LAM = 0x0078
REG_LEARN_FLAGS = 0x007C
REG_CSR_PTR_ADDR = 0x0080
REG_CSR_PTR_DATA = 0x0084
REG_STIM_ROW_ADDR = 0x0088
REG_STIM_ROW_LO = 0x008C
REG_STIM_ROW_HI = 0x0090
REG_STIM_ROW_HI2 = 0x00A4
REG_STIM_MODE = 0x00A8
REG_STIM_PROB_8 = 0x0100
REG_STIM_PROB_0 = 0x0160
REG_N_PLASTIC = 0x00B4
REG_WHASH_LO = 0x00B8
REG_WHASH_HI = 0x00BC
REG_PPTR_ADDR = 0x00C0
REG_PPTR_DATA = 0x00C4
REG_PMETA_ADDR = 0x00C8
REG_PMETA_LO = 0x00CC
REG_PMETA_HI = 0x00D0
REG_PW0_ADDR = 0x00D4
REG_PW0_DATA = 0x00D8
REG_DAN_ADDR = 0x00DC
REG_DAN_DATA = 0x00E0
REG_DAN_SUM = 0x00E4
REG_CNT_RD_ADDR = 0x0094
REG_CNT_RD_DATA = 0x0098
REG_DDR_PTR = 0x00A0
REG_DDR_WBUF = 0x3800


def build_synthetic_network(seed: int = 42) -> dict:
    """256-neuron synthetic net: ORNs -> KCs -> MBONs (plastic subset)."""
    rng = np.random.default_rng(seed)
    n = 256
    dc2 = list(range(0, 20))
    d = list(range(20, 51))
    da1 = list(range(51, 177))
    dan_punish = list(range(177, 189))
    dan_reward = list(range(189, 199))
    kcs = list(range(199, 229))
    mbons = list(range(229, 239))
    approach = mbons[:6]
    avoid = mbons[6:]

    pre: list[int] = []
    post: list[int] = []
    wts: list[int] = []

    def add(pre_nids, post_nids, w_lo, w_hi, prob=1.0):
        for a in pre_nids:
            for b in post_nids:
                if rng.random() < prob:
                    pre.append(a)
                    post.append(b)
                    wts.append(int(rng.integers(w_lo, w_hi + 1)))

    # Sensory drive: ORNs -> KCs (strong), DANs -> MBONs (weak, plastic is the KC->MBON)
    add(dc2 + d + da1, kcs, 20, 60, prob=0.5)
    add(dan_punish + dan_reward, mbons, 1, 8, prob=0.3)
    # Recurrent background among KCs and MBONs
    add(kcs, kcs, -20, 20, prob=0.1)
    add(kcs, mbons, -20, 20, prob=0.1)
    add(mbons, kcs, -10, 10, prob=0.1)
    # Plastic KC->MBON edges: a random subset with positive weights 5..96
    plastic_pairs = [(a, b) for a in kcs for b in mbons if rng.random() < 0.15]
    for a, b in plastic_pairs:
        pre.append(a)
        post.append(b)
        wts.append(int(rng.integers(5, 97)))

    pre_arr = np.array(pre, dtype=np.int64)
    post_arr = np.array(post, dtype=np.int64)
    w_arr = np.array(wts, dtype=np.int64)
    order = np.lexsort((post_arr, pre_arr))
    pre_arr, post_arr, w_arr = pre_arr[order], post_arr[order], w_arr[order]
    counts = np.bincount(pre_arr, minlength=n)
    indptr = np.zeros(n + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(counts)

    plastic_set = set(plastic_pairs)
    plastic_offs = np.array(
        [i for i, (a, b) in enumerate(zip(pre_arr, post_arr)) if (a, b) in plastic_set],
        dtype=np.int64,
    )
    is_plastic = np.zeros(len(w_arr), dtype=bool)
    is_plastic[plastic_offs] = True

    edges = []
    for off in plastic_offs:
        a, b = int(pre_arr[off]), int(post_arr[off])
        edges.append({
            "kc": a, "dst": b,
            "is_appr": b in approach,
            "sign_neg": bool(w_arr[off] < 0),
            "w0_q": int(abs(int(w_arr[off])) << 8),
        })
    # Group by KC (ascending dst) and add the fixed shuffle permutation
    edges.sort(key=lambda e: (e["kc"], e["dst"]))
    perm = np.random.default_rng(12345).permutation(len(edges))
    kc_list = [e["kc"] for e in edges]
    for i, e in enumerate(edges):
        e["kc_shuf"] = kc_list[int(perm[i])]

    return {
        "n": n,
        "full_indptr": indptr,
        "full_indices": post_arr.astype(np.int32),
        "full_weights": w_arr.astype(np.int64),
        "plastic_offs": plastic_offs,
        "plastic_edges": edges,
        "dan_nids": dan_punish,
        "dan_reward": dan_reward,
        "odour_idx": {"dc2": dc2, "d": d, "da1": da1},
        "approach_mbons": approach,
        "avoid_mbons": avoid,
    }


def pack_pmeta(edges: list[dict]) -> np.ndarray:
    out = np.zeros(len(edges), dtype=np.uint64)
    for i, e in enumerate(edges):
        out[i] = (
            (np.uint64(1 if e["is_appr"] else 0) << 55)
            | (np.uint64(1 if e["sign_neg"] else 0) << 54)
            | (np.uint64(e["kc_shuf"]) << 36)
            | (np.uint64(e["kc"]) << 18)
            | np.uint64(e["dst"])
        )
    return out


def golden_weight_hash(w_q: np.ndarray, edges: list[dict]) -> int:
    h = HASH_INIT
    for i, e in enumerate(edges):
        word = ((i & 0x7FFF) << 22) | (int(w_q[i]) & 0x3FFFFF)
        h = arx_hash_step(h, word)
    return h


def emit_phase4_cmd(
    out_path: Path,
    n: int,
    csr_ptr: np.ndarray,
    ddr_words: np.ndarray,
    stim_rows: np.ndarray,
    edges: list[dict],
    pptr: np.ndarray,
    dan_nids: list[int],
    runs: list[dict],
    *,
    stim_rows_hi: np.ndarray | None = None,
    stim32: bool = False,
) -> None:
    """Emit a command file for tb_fly_brain.sv incl. Phase 4 plastic table loads."""

    def w(addr: int, val: int) -> None:
        lines.append(f"W {addr:05x} {val & 0xFFFFFFFF:08x}")

    def e(addr: int, val: int) -> None:
        lines.append(f"E {addr:05x} {val & 0xFFFFFFFF:08x}")

    lines: list[str] = []
    w(0x0000, 0xFB030001)
    w(0x000C, n)

    total_beats = len(ddr_words) // 16
    w(REG_DDR_PTR, 0)
    for b in range(total_beats):
        for k in range(16):
            w(REG_DDR_WBUF + 4 * k, int(ddr_words[b * 16 + k]))
    lines.append("POLL")

    w(REG_CSR_PTR_ADDR, 0)
    for val in csr_ptr:
        w(REG_CSR_PTR_DATA, int(val))

    if stim32:
        if stim_rows_hi is None:
            raise ValueError("stim_rows_hi is required in 32-group mode")
        if len(stim_rows_hi) != len(stim_rows):
            raise ValueError("stim_rows_hi must have one word per stimulus row")
        w(REG_STIM_MODE, 1)
    w(REG_STIM_ROW_ADDR, 0)
    for row_idx, (lo, hi) in enumerate(stim_rows):
        w(REG_STIM_ROW_LO, int(lo))
        w(REG_STIM_ROW_HI, int(hi))
        if stim32:
            w(REG_STIM_ROW_HI2, int(stim_rows_hi[row_idx]))

    # Phase 4 plastic tables
    w(REG_PPTR_ADDR, 0)
    for val in pptr:
        w(REG_PPTR_DATA, int(val))
    w(REG_PMETA_ADDR, 0)
    for val in pack_pmeta(edges):
        w(REG_PMETA_LO, int(val) & 0xFFFFFFFF)
        w(REG_PMETA_HI, int(val) >> 32)
    w(REG_PW0_ADDR, 0)
    for e_ in edges:
        w(REG_PW0_DATA, e_["w0_q"])
    w(REG_DAN_ADDR, 0)
    for nid in dan_nids:
        w(REG_DAN_DATA, nid)

    for r in runs:
        w(REG_N_STEPS, r["n_steps"])
        w(REG_SEED, r["seed"])
        w(REG_UNIFORM_PROB, r["uniform_prob"])
        if stim32:
            for gid in range(32):
                if gid == 0:
                    addr = REG_STIM_PROB_0
                elif gid <= 7:
                    addr = REG_STIM_PROB_1 + 4 * (gid - 1)
                else:
                    addr = REG_STIM_PROB_8 + 4 * (gid - 8)
                w(addr, int(r.get("stim_probs", {}).get(gid, 0)))
        else:
            for gid in range(1, 6):
                w(REG_STIM_PROB_1 + 4 * (gid - 1), int(r.get("stim_probs", {}).get(gid, 0)))
        w(REG_FLAGS, r.get("flags", 0x3))
        if r["kind"] == "run":
            w(REG_CTRL, 0x1)
        elif r["kind"] == "clear_counts":
            w(REG_CTRL, 0x4)  # cmd_clear_counts; preserve the living brain
        elif r["kind"] == "learn":
            w(REG_K_DEP, K_DEP_Q)
            w(REG_LAM, LAM_Q)
            w(REG_LEARN_FLAGS, r.get("learn_flags", 0))
            w(REG_N_PLASTIC, len(edges))
            w(REG_CTRL, 0x80)  # cmd_learn
        elif r["kind"] == "forget":
            w(REG_N_PLASTIC, len(edges))
            w(REG_CTRL, 0x100)  # cmd_forget
        lines.append("POLL")
        if r["kind"] == "run":
            e(REG_STEP_DONE, r["n_steps"])
            e(REG_SPIKES_LO, r["total_spikes"] & 0xFFFFFFFF)
            e(REG_SPIKES_HI, (r["total_spikes"] >> 32) & 0xFFFFFFFF)
            e(REG_SHASH_LO, r["spike_hash"] & 0xFFFFFFFF)
            e(REG_SHASH_HI, (r["spike_hash"] >> 32) & 0xFFFFFFFF)
            e(REG_G_SAT, r["g_sat"])
            e(REG_V_SAT, r["v_sat"])
            for addr, val in r.get("count_pairs", []):
                w(REG_CNT_RD_ADDR, addr)
                e(REG_CNT_RD_DATA, val)
        elif r["kind"] == "learn":
            e(REG_DAN_SUM, r["dan_sum"])
            e(REG_WHASH_LO, r["weight_hash"] & 0xFFFFFFFF)
            e(REG_WHASH_HI, (r["weight_hash"] >> 32) & 0xFFFFFFFF)
        elif r["kind"] == "forget":
            e(REG_WHASH_LO, r["weight_hash"] & 0xFFFFFFFF)
            e(REG_WHASH_HI, (r["weight_hash"] >> 32) & 0xFFFFFFFF)
        elif r["kind"] == "clear_counts":
            for addr, val in r.get("count_pairs", []):
                w(REG_CNT_RD_ADDR, addr)
                e(REG_CNT_RD_DATA, val)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def build_stim(net: dict, odour: str, us: str | None) -> tuple[np.ndarray, np.ndarray]:
    idx = list(net["odour_idx"][odour])
    prob = np.full(len(idx), rate_hz_to_prob_u24(80.0), dtype=np.uint32)
    if us is not None:
        dan_idx = net["dan_nids"] if us == "punish" else net["dan_reward"]
        idx = idx + list(dan_idx)
        prob = np.concatenate([prob, np.full(len(dan_idx), rate_hz_to_prob_u24(100.0), dtype=np.uint32)])
    return np.asarray(idx, dtype=np.int64), prob


class TestPhase4RTL(unittest.TestCase):
    def test_plastic_delivery_and_learn_bit_exact(self) -> None:
        net = build_synthetic_network()
        n = net["n"]
        edges = net["plastic_edges"]
        self.assertGreater(len(edges), 20)

        # Static CSR = full CSR minus plastic edges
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

        # pptr grouped by KC
        pptr = np.zeros(n, dtype=np.uint32)
        base = 0
        for nid in range(n):
            cnt = sum(1 for e in edges if e["kc"] == nid)
            if cnt:
                pptr[nid] = np.uint32((cnt << 15) | base)
                base += cnt
        self.assertEqual(base, len(edges))

        # Golden: trial 1 -> LEARN -> trial 2 (same seed/stim, weights changed)
        brain = FixedPointBrainCPU(
            n, net["full_indptr"], net["full_indices"], net["full_weights"],
            cfg=FixedPointConfig(),
        )
        w_q = np.array([e["w0_q"] for e in edges], dtype=np.int32)

        def golden_trial(odour: str, us: str | None, seed: int) -> dict:
            idx, prob = build_stim(net, odour, us)
            counts, ovf, trace = brain.run_trial(idx, prob, seed=seed, n_steps=3000, record_spikes=True)
            assert trace is not None
            return {
                "kind": "run", "n_steps": 3000, "seed": seed, "uniform_prob": 0,
                "stim_probs": {
                    STIM_GROUPS[odour]: rate_hz_to_prob_u24(80.0),
                    **({STIM_GROUPS[us]: rate_hz_to_prob_u24(100.0)} if us else {}),
                },
                "total_spikes": int(ovf.total_spikes),
                "spike_hash": hash_from_trace(trace),
                "g_sat": int(ovf.g_add_sat),
                "v_sat": int(ovf.v_update_sat),
                "counts": np.minimum(counts.astype(np.int64), 0xFFFF).astype(np.uint16),
            }

        runs: list[dict] = []
        r1 = golden_trial("dc2", "punish", 7)
        runs.append(r1)
        # LEARN after trial 1 (lesion none, shuffle off)
        dan_sum = int(r1["counts"][net["dan_nids"]].astype(np.int64).sum())
        w_q = plastic_update_punish(edges, w_q, r1["counts"].astype(np.int64),
                                    net["dan_nids"], "none", K_DEP_Q, LAM_Q)
        brain.set_plastic_weights(
            net["plastic_offs"],
            np.array([int(w_q[i]) * (-1 if e["sign_neg"] else 1) for i, e in enumerate(edges)],
                     dtype=np.int64),
        )
        runs.append({
            "kind": "learn", "n_steps": 0, "seed": 0, "uniform_prob": 0,
            "stim_probs": {}, "learn_flags": 0,
            "dan_sum": dan_sum, "weight_hash": golden_weight_hash(w_q, edges),
        })
        r2 = golden_trial("dc2", "punish", 7)
        runs.append(r2)
        # FORGET restores w0 -> trial 3 matches trial 1 exactly
        brain.set_plastic_weights(
            net["plastic_offs"],
            np.array([e["w0_q"] * (-1 if e["sign_neg"] else 1) for e in edges], dtype=np.int64),
        )
        w0_q = np.array([e["w0_q"] for e in edges], dtype=np.int32)
        runs.append({
            "kind": "forget", "n_steps": 0, "seed": 0, "uniform_prob": 0,
            "stim_probs": {}, "weight_hash": golden_weight_hash(w0_q, edges),
        })
        r3 = golden_trial("dc2", "punish", 7)
        runs.append(r3)
        self.assertEqual(r1["spike_hash"], r3["spike_hash"], "FORGET must restore trial 1 hash")
        self.assertNotEqual(r1["spike_hash"], r2["spike_hash"], "LEARN must change trial hash")

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            cmd_path = tmpdir / "cmd.txt"
            emit_phase4_cmd(cmd_path, n, csr_ptr, ddr_words, stim_rows, edges, pptr,
                            net["dan_nids"], runs)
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
            if shutil.which("iverilog") is None:
                self.skipTest("iverilog not found")
            subprocess.run(compile_cmd, check=True, capture_output=True, text=True)
            res = subprocess.run(
                ["vvp", str(sim), f"+CMD={cmd_path}"], check=True, capture_output=True, text=True,
                timeout=600,
            )
            print(res.stdout)
            self.assertIn("PASS:", res.stdout, msg=res.stdout)


if __name__ == "__main__":
    unittest.main()
