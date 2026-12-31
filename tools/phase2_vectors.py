#!/usr/bin/env python3
"""Golden software mirror and vector generator for Phase 2 RTL & Stratix V hardware.

Mirrors hw/rtl/fly_slice_engine.sv bit-for-bit (including the 64-bit ARX
spike-stream hash and plastic weight hash), emits Avalon-MM command files for
both `iverilog` (`hw/sim/tb_fly_slice.sv`) and Stratix V System Console
(`hw/board/fly_slice_card.tcl`), and verifies card readbacks with zero tolerance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "tools"))

from fixed_point_model import (  # noqa: E402
    FixedPointBrainCPU,
    FixedPointConfig,
    FixedPointPlastic,
    rate_hz_to_prob_u24,
)
from extract_slice import (  # noqa: E402
    SLICE_CFG,
    make_synthetic_slice,
    slice_to_combined_csr,
)

HASH_INIT = 0xCBF29CE484222325
HASH_K = 0x9E3779B97F4A7C15
MASK64 = 0xFFFFFFFFFFFFFFFF

# Avalon-MM byte address map (matching hw/rtl/fly_slice_host.sv)
ADDR_SYSID = 0x00000
ADDR_STATUS = 0x00004
ADDR_CTRL = 0x00008
ADDR_CFG = 0x0000C
ADDR_N_NEURONS = 0x00010
ADDR_N_PLASTIC = 0x00014
ADDR_N_STEPS = 0x00018
ADDR_SEED = 0x0001C
ADDR_K_DEP_Q = 0x00020
ADDR_LAM_Q = 0x00024
ADDR_CYCLES_LO = 0x00028
ADDR_CYCLES_HI = 0x0002C
ADDR_SPIKES_LO = 0x00030
ADDR_SPIKES_HI = 0x00034
ADDR_SHASH_LO = 0x00038
ADDR_SHASH_HI = 0x0003C
ADDR_GSAT = 0x00040
ADDR_VSAT = 0x00044
ADDR_WHASH_LO = 0x00048
ADDR_WHASH_HI = 0x0004C
ADDR_STEP_DONE = 0x00050
ADDR_DAN_SUM = 0x00054

BASE_STIM = 0x01000
BASE_SPTR = 0x02000
BASE_PPTR = 0x03000
BASE_DAN = 0x04000
BASE_CNT = 0x05000
BASE_V = 0x06000
BASE_SEDGE = 0x08000
BASE_PMETA = 0x10000
BASE_PW0 = 0x14000
BASE_PW = 0x18000


def arx_hash_step(h: int, word64: int) -> int:
    t = (h + ((word64 & MASK64) ^ HASH_K)) & MASK64
    return ((((t << 13) | (t >> 51)) & MASK64) ^ (t >> 17)) & MASK64


def compute_spike_hash(trace: list[np.ndarray]) -> int:
    h = HASH_INIT
    for step, spks in enumerate(trace):
        s_hi = (step & 0xFFFFFFFF) << 32
        for nid in spks:
            h = arx_hash_step(h, s_hi | (int(nid) & 0x3FF))
    return h


def compute_weight_hash(w_q: np.ndarray) -> int:
    h = HASH_INIT
    for idx, w in enumerate(w_q):
        word = ((idx & 0xFFF) << 22) | (int(w) & 0x3FFFFF)
        h = arx_hash_step(h, word)
    return h


def k_dep_q_for_slice(n_dan: int, t_run_ms: float = 300.0, eta: float = 5e-6, p_shift: int = 30) -> int:
    t_sec = t_run_ms / 1000.0
    k_dep = eta / (t_sec * t_sec * max(n_dan, 1))
    return int(round(k_dep * (1 << p_shift)))


def pack_slice_load_ops(sl: dict[str, Any]) -> list[tuple[int, int]]:
    """Return list of (byte_addr, u32_word) writes to load a slice into fly_slice_host."""
    ops: list[tuple[int, int]] = []
    n = int(sl["n_neurons"])
    s_ip = sl["static_indptr"]
    s_ix = sl["static_indices"]
    s_w = sl["static_weights"]
    p_ip = sl["plastic_indptr"]
    p_kc = sl["plastic_kc"]
    p_shuf = sl["plastic_kc_shuf"]
    p_mb = sl["plastic_mbon"]
    p_w0 = sl["plastic_w0"]
    p_sgn = sl["plastic_sign"]
    p_appr = sl["plastic_is_approach"]

    dan_set = set(int(x) for x in sl["punish_dan"])

    ops.append((ADDR_N_NEURONS, n))
    ops.append((ADDR_N_PLASTIC, len(p_w0)))

    for i in range(n):
        s_base = int(s_ip[i])
        s_len = int(s_ip[i + 1] - s_ip[i])
        ops.append((BASE_SPTR + 4 * i, ((s_len & 0x1FFF) << 13) | (s_base & 0x1FFF)))

        p_base = int(p_ip[i])
        p_len = int(p_ip[i + 1] - p_ip[i])
        ops.append((BASE_PPTR + 4 * i, ((p_len & 0xFFF) << 12) | (p_base & 0xFFF)))

        ops.append((BASE_DAN + 4 * i, 1 if i in dan_set else 0))
        ops.append((BASE_STIM + 4 * i, 0))

    for e in range(len(s_w)):
        w13 = int(s_w[e]) & 0x1FFF
        tgt = int(s_ix[e]) & 0x3FF
        ops.append((BASE_SEDGE + 4 * e, (w13 << 18) | tgt))

    for e in range(len(p_w0)):
        is_ap = 1 if bool(p_appr[e]) else 0
        sgn_neg = 1 if int(p_sgn[e]) < 0 else 0
        meta = (
            (is_ap << 31)
            | (sgn_neg << 30)
            | ((int(p_shuf[e]) & 0x3FF) << 20)
            | ((int(p_kc[e]) & 0x3FF) << 10)
            | (int(p_mb[e]) & 0x3FF)
        )
        ops.append((BASE_PMETA + 4 * e, meta))
        ops.append((BASE_PW0 + 4 * e, (int(p_w0[e]) << SLICE_CFG.w_frac) & 0x3FFFFF))

    return ops


def stim_write_ops(n_neurons: int, stim_idx: np.ndarray, stim_prob_u24: np.ndarray) -> list[tuple[int, int]]:
    arr = np.zeros(n_neurons, dtype=np.uint32)
    if len(stim_idx):
        arr[stim_idx] = stim_prob_u24
    return [(BASE_STIM + 4 * i, int(arr[i])) for i in range(n_neurons)]


def build_verification_suite(
    sl: dict[str, Any],
    *,
    n_steps_trial: int = 300,
    n_train_trials: int = 3,
    eta: float = 5e-5,
    lam: float = 0.01,
    long_steps: int = 0,
    full_count_check: bool = True,
) -> tuple[list[str], dict[str, Any]]:
    """Build Avalon-MM verification script and golden expectations from FixedPointBrainCPU.

    Exercises:
      1. SYSID check
      2. Baseline DC2 probe (exact spike_hash, total_spikes, g_sat, v_sat, per-neuron counts)
      3. Paired DC2 + PPL1 training trials + on-chip integer LEARN (verifies dan_sum & weight_hash)
      4. Post-learning DC2 probe (verifies plastic weights actually took effect bit-for-bit!)
      5. Hardware LESION mode + SHUFFLE mode + FORGET reset (verifies weight_hash matches w0)
      6. Optional long-run stress test (e.g. 1,000,000 steps on the Stratix V card!)
    """
    n = int(sl["n_neurons"])
    indptr, indices, weights, p_offs = slice_to_combined_csr(sl)
    sim = FixedPointBrainCPU(n, indptr, indices, weights, cfg=SLICE_CFG)
    plastic = FixedPointPlastic.from_arrays(
        cfg=SLICE_CFG,
        offsets=p_offs,
        kc_of_edge=sl["plastic_kc"],
        mbon_of_edge=sl["plastic_mbon"],
        is_approach_edge=sl["plastic_is_approach"],
        is_avoid_edge=sl["plastic_is_avoid"],
        raw_weights=sl["plastic_w0"] * sl["plastic_sign"],
        punish_dan_idx=sl["punish_dan"],
        reward_dan_idx=np.empty(0, dtype=np.int64),
    )

    k_dep_q = k_dep_q_for_slice(len(sl["punish_dan"]), t_run_ms=n_steps_trial * 0.1, eta=eta)
    lam_q = int(round(lam * 65536))
    lines: list[str] = []
    summary: dict[str, Any] = {
        "n_neurons": n,
        "n_static": int(len(sl["static_weights"])),
        "n_plastic": int(len(sl["plastic_w0"])),
        "k_dep_q": k_dep_q,
        "lam_q": lam_q,
        "stages": [],
    }

    lines.append(f"E {ADDR_SYSID:05x} fb020001")
    for addr, val in pack_slice_load_ops(sl):
        lines.append(f"W {addr:05x} {val:08x}")
    lines.append(f"W {ADDR_K_DEP_Q:05x} {k_dep_q:08x}")
    lines.append(f"W {ADDR_LAM_Q:05x} {lam_q:08x}")

    def emit_run(
        label: str,
        stim_idx: np.ndarray,
        stim_prob: np.ndarray,
        seed: int,
        n_steps: int,
        *,
        lesion: bool = False,
        shuffle: bool = False,
        check_counts: bool = False,
        do_learn: bool = False,
    ) -> np.ndarray:
        for addr, val in stim_write_ops(n, stim_idx, stim_prob):
            lines.append(f"W {addr:05x} {val:08x}")
        cfg_word = (1 << 3) | (1 << 2) | ((1 if shuffle else 0) << 1) | (1 if lesion else 0)
        lines.append(f"W {ADDR_CFG:05x} {cfg_word:08x}")
        lines.append(f"W {ADDR_N_STEPS:05x} {n_steps:08x}")
        lines.append(f"W {ADDR_SEED:05x} {seed & 0xFFFFFFFF:08x}")
        lines.append(f"W {ADDR_CTRL:05x} 00000001")
        poll_budget = max(500000, n_steps * (n + 500) * 4)
        lines.append(f"POLL {poll_budget}")

        cnt, ovf, trace = sim.run_trial(stim_idx, stim_prob, seed=seed, n_steps=n_steps, record_spikes=True)
        assert trace is not None
        shash = compute_spike_hash(trace)

        lines.append(f"E {ADDR_STEP_DONE:05x} {n_steps:08x}")
        lines.append(f"E {ADDR_SPIKES_LO:05x} {ovf.total_spikes & 0xFFFFFFFF:08x}")
        lines.append(f"E {ADDR_SPIKES_HI:05x} {(ovf.total_spikes >> 32) & 0xFFFFFFFF:08x}")
        lines.append(f"E {ADDR_SHASH_LO:05x} {shash & 0xFFFFFFFF:08x}")
        lines.append(f"E {ADDR_SHASH_HI:05x} {(shash >> 32) & 0xFFFFFFFF:08x}")
        lines.append(f"E {ADDR_GSAT:05x} {ovf.g_add_sat & 0xFFFFFFFF:08x}")
        lines.append(f"E {ADDR_VSAT:05x} {ovf.v_update_sat & 0xFFFFFFFF:08x}")
        lines.append(f"P {label}_cycles_lo {ADDR_CYCLES_LO:05x}")
        lines.append(f"P {label}_cycles_hi {ADDR_CYCLES_HI:05x}")

        if check_counts:
            for i in range(n):
                lines.append(f"E {BASE_CNT + 4 * i:05x} {int(cnt[i]):08x}")

        stage_info: dict[str, Any] = {
            "label": label,
            "n_steps": n_steps,
            "seed": seed,
            "total_spikes": ovf.total_spikes,
            "spike_hash": f"0x{shash:016x}",
            "g_sat": ovf.g_add_sat,
            "v_sat": ovf.v_update_sat,
            "approach_mbon_hz": round(float(cnt[sl["approach_mbon"]].mean()) / (n_steps * 0.0001), 3),
        }

        if do_learn:
            lines.append(f"W {ADDR_CTRL:05x} 00000004")  # CMD_LEARN
            lines.append(f"POLL {max(200000, len(sl['plastic_w0']) * 30 + n * 10)}")
            dan_sum = int(cnt[sl["punish_dan"]].sum())
            saved_kc = plastic.kc_of_edge.copy()
            if shuffle:
                plastic.kc_of_edge = sl["plastic_kc_shuf"].astype(np.int64)
            plastic.update_from_counts(
                cnt,
                t_run_ms=n_steps * 0.1,
                eta=eta,
                lam=lam,
                lesion="all" if lesion else "none",
            )
            plastic.kc_of_edge = saved_kc
            sim.set_plastic_weights(plastic.offsets, plastic.signed_g_weights())
            whash = compute_weight_hash(plastic.w_q)
            lines.append(f"E {ADDR_DAN_SUM:05x} {dan_sum & 0xFFFFFFFF:08x}")
            lines.append(f"E {ADDR_WHASH_LO:05x} {whash & 0xFFFFFFFF:08x}")
            lines.append(f"E {ADDR_WHASH_HI:05x} {(whash >> 32) & 0xFFFFFFFF:08x}")
            stage_info["dan_sum"] = dan_sum
            stage_info["weight_hash"] = f"0x{whash:016x}"

        summary["stages"].append(stage_info)
        return cnt

    dc2_idx = sl["orn_dc2"]
    dc2_prob = np.full(len(dc2_idx), rate_hz_to_prob_u24(80.0), dtype=np.uint32)
    pair_idx = np.concatenate([sl["orn_dc2"], sl["punish_dan"]])
    pair_prob = np.concatenate([
        np.full(len(sl["orn_dc2"]), rate_hz_to_prob_u24(80.0), dtype=np.uint32),
        np.full(len(sl["punish_dan"]), rate_hz_to_prob_u24(100.0), dtype=np.uint32),
    ])

    # 1. Baseline DC2 probe
    emit_run("baseline_dc2", dc2_idx, dc2_prob, seed=0, n_steps=n_steps_trial, check_counts=full_count_check)

    # 2. Paired training + on-chip plasticity
    for k in range(1, n_train_trials + 1):
        emit_run(
            f"train_{k}",
            pair_idx,
            pair_prob,
            seed=7 * k,
            n_steps=n_steps_trial,
            do_learn=True,
        )

    # 3. Post-learning DC2 probe (must reflect depressed on-chip plastic weights bit-for-bit!)
    emit_run("post_learn_dc2", dc2_idx, dc2_prob, seed=100, n_steps=n_steps_trial, check_counts=full_count_check)

    # 4. Hardware LESION and SHUFFLE checks
    emit_run("lesion_check", pair_idx, pair_prob, seed=201, n_steps=n_steps_trial, lesion=True, do_learn=True)
    emit_run("shuffle_check", pair_idx, pair_prob, seed=202, n_steps=n_steps_trial, shuffle=True, do_learn=True)

    # 5. Hardware FORGET (restores w0 -> w_q) + verify weight_hash == w0 hash
    lines.append(f"W {ADDR_CTRL:05x} 00000008")  # CMD_FORGET
    lines.append(f"POLL {max(100000, len(sl['plastic_w0']) * 10)}")
    plastic.reset()
    sim.set_plastic_weights(plastic.offsets, plastic.signed_g_weights())
    w0_hash = compute_weight_hash(plastic.w_q)
    lines.append(f"E {ADDR_WHASH_LO:05x} {w0_hash & 0xFFFFFFFF:08x}")
    lines.append(f"E {ADDR_WHASH_HI:05x} {(w0_hash >> 32) & 0xFFFFFFFF:08x}")
    summary["forget_weight_hash"] = f"0x{w0_hash:016x}"

    # 6. Optional long-run bit-exact stress test (e.g. 1,000,000 steps on hardware!)
    if long_steps > 0:
        emit_run(
            f"long_{long_steps}steps",
            pair_idx,
            pair_prob,
            seed=999,
            n_steps=long_steps,
            check_counts=full_count_check,
        )

    return lines, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slice-npz", type=Path, default=None, help="Path to slice_1000.npz (omit for synthetic 64N slice)")
    ap.add_argument("--n-steps", type=int, default=300, help="Steps per conditioning trial")
    ap.add_argument("--n-train", type=int, default=3, help="Number of paired training trials")
    ap.add_argument("--eta", type=float, default=5e-5, help="Plasticity rate eta")
    ap.add_argument("--long-steps", type=int, default=0, help="Optional extra long continuous run (e.g. 1000000)")
    ap.add_argument("--cmd-out", type=Path, required=True, help="Output Avalon-MM vector file")
    ap.add_argument("--summary-out", type=Path, default=None, help="Optional JSON summary output")
    args = ap.parse_args(argv)

    if args.slice_npz is not None:
        z = np.load(args.slice_npz, allow_pickle=False)
        sl = {k: z[k] for k in z.files}
        sl["n_neurons"] = int(sl["n_neurons"])
    else:
        sl = make_synthetic_slice(n_neurons=64, seed=42)

    lines, summary = build_verification_suite(
        sl,
        n_steps_trial=args.n_steps,
        n_train_trials=args.n_train,
        eta=args.eta,
        long_steps=args.long_steps,
    )
    args.cmd_out.parent.mkdir(parents=True, exist_ok=True)
    args.cmd_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"[vectors] N={summary['n_neurons']} static={summary['n_static']} plastic={summary['n_plastic']} "
        f"stages={len(summary['stages'])} lines={len(lines)} -> {args.cmd_out}"
    )
    for st in summary["stages"]:
        extra = f" whash={st['weight_hash']}" if "weight_hash" in st else ""
        print(
            f"  {st['label']:18s} | steps={st['n_steps']:7d} spikes={st['total_spikes']:7d} "
            f"appr={st['approach_mbon_hz']:6.2f}Hz shash={st['spike_hash']}{extra}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
