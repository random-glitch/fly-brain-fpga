#!/usr/bin/env python3
"""Exact Stratix V (5SGSMD5K2F40I3L) M20K block-RAM & DSP budget calculator.

Accounts for real M20K aspect-ratio packing (512x40, 1024x20, 2048x10, 4096x5,
8192x2, 16384x1) rather than raw bit sums, so Phase 1 Go/No-Go verifies that
the chosen fixed-point bit widths fit comfortably inside the Storey Peak card's
2,014 M20K blocks and 1,590 variable-precision DSP blocks.
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

# Stratix V 5SGSMD5K2F40I3L (Catapult v2 / Storey Peak) device capacities
STRATIX_V_M20K_TOTAL = 2014
STRATIX_V_DSP_TOTAL = 1590

# Native Stratix V M20K (depth, width) configurations
M20K_MODES: tuple[tuple[int, int], ...] = (
    (512, 40),
    (1024, 20),
    (2048, 10),
    (4096, 5),
    (8192, 2),
    (16384, 1),
)


def min_m20k_blocks(depth: int, width: int) -> int:
    """Minimum number of Stratix V M20K blocks to implement a (depth x width) RAM.

    Uses dynamic programming over width slices so mixed-width decompositions
    (e.g. 22 bits = 20-bit + 2-bit) find the exact optimal M20K count.
    """
    if depth <= 0 or width <= 0:
        return 0
    # DP[w] = min M20K blocks to cover `w` bits at `depth`
    inf = 10**9
    dp = [inf] * (width + 1)
    dp[0] = 0
    for w in range(1, width + 1):
        for m_depth, m_width in M20K_MODES:
            depth_blocks = math.ceil(depth / m_depth)
            prev = max(0, w - m_width)
            cand = dp[prev] + depth_blocks
            if cand < dp[w]:
                dp[w] = cand
    return dp[width]


def compute_budget(
    *,
    n_neurons: int = 139248,
    n_plastic: int = 18674,
    n_lanes: int = 16,
    v_bits: int = 22,
    g_bits: int = 22,
    r_bits: int = 5,
    delay_steps: int = 18,
    acc_bits: int = 22,
    double_buffer_acc: bool = True,
    overhead_m20k: int = 120,
) -> dict[str, Any]:
    """Compute exact M20K and DSP utilization for the Stratix V whole-brain design."""
    per_lane = math.ceil(n_neurons / n_lanes)

    # 1. Neuron membrane + refractory + stim flag (v_bits + r_bits + 1) per lane
    vr_width = v_bits + r_bits + 1
    vr_blocks = n_lanes * min_m20k_blocks(per_lane, vr_width)

    # 2. Synaptic conductance state g per lane
    g_blocks = n_lanes * min_m20k_blocks(per_lane, g_bits)

    # 3. Banked postsynaptic accumulators (double-buffered for LIF/delivery overlap)
    acc_copies = 2 if double_buffer_acc else 1
    acc_blocks = n_lanes * acc_copies * min_m20k_blocks(per_lane, acc_bits)

    # 4. 18-step binary spike history ring buffer (18 bits/neuron) per lane
    delay_blocks = n_lanes * min_m20k_blocks(per_lane, delay_steps)

    # 5. Shared CSR row pointer table: 24-bit DDR3 word addr + 14-bit length + 2 flags = 40 bits
    csr_blocks = min_m20k_blocks(n_neurons, 40)

    # 6. On-chip plastic KC->MBON SRAM:
    #    - weights: w_q (20b) + w0_q (20b) = 40 bits
    #    - topology: kc_id (18b) + mbon_id (18b) + sign/valence (2b) = 38 bits
    plastic_w_blocks = min_m20k_blocks(n_plastic, 40)
    plastic_meta_blocks = min_m20k_blocks(n_plastic, 38)
    plastic_blocks = plastic_w_blocks + plastic_meta_blocks

    # 7. Per-neuron 10-bit trial spike counters (for KC eligibility & readout)
    cnt_blocks = n_lanes * min_m20k_blocks(per_lane, 10)

    subtotal = vr_blocks + g_blocks + acc_blocks + delay_blocks + csr_blocks + plastic_blocks + cnt_blocks
    total_m20k = subtotal + overhead_m20k

    # DSPs: 2 x 18x18 multipliers per LIF lane (gain + decay_s) + 2 for RNG/plasticity FSM
    # (note: 22x16 fits in 1 Stratix V 27x27 DSP block per multiply -> 2 DSPs/lane)
    dsp_used = 2 * n_lanes + 8

    return {
        "device": "5SGSMD5K2F40I3L (Catapult v2 / Storey Peak)",
        "params": {
            "n_neurons": n_neurons,
            "n_plastic": n_plastic,
            "n_lanes": n_lanes,
            "per_lane_depth": per_lane,
            "v_bits": v_bits,
            "g_bits": g_bits,
            "r_bits": r_bits,
            "acc_bits": acc_bits,
            "delay_steps": delay_steps,
            "double_buffer_acc": double_buffer_acc,
        },
        "m20k_breakdown": {
            "neuron_v_r_flags": vr_blocks,
            "neuron_g_state": g_blocks,
            "bank_accumulators": acc_blocks,
            "spike_delay_ring": delay_blocks,
            "csr_row_pointers": csr_blocks,
            "plastic_table": plastic_blocks,
            "trial_spike_counters": cnt_blocks,
            "pcie_ddr3_fifos_overhead": overhead_m20k,
        },
        "m20k_total": total_m20k,
        "m20k_capacity": STRATIX_V_M20K_TOTAL,
        "m20k_pct": round(100.0 * total_m20k / STRATIX_V_M20K_TOTAL, 1),
        "m20k_spare": STRATIX_V_M20K_TOTAL - total_m20k,
        "dsp_total": dsp_used,
        "dsp_capacity": STRATIX_V_DSP_TOTAL,
        "dsp_pct": round(100.0 * dsp_used / STRATIX_V_DSP_TOTAL, 1),
        "fits": total_m20k < int(0.85 * STRATIX_V_M20K_TOTAL) and dsp_used < STRATIX_V_DSP_TOTAL,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lanes", type=int, default=16)
    ap.add_argument("--v-bits", type=int, default=22)
    ap.add_argument("--g-bits", type=int, default=22)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    res = compute_budget(n_lanes=args.lanes, v_bits=args.v_bits, g_bits=args.g_bits, acc_bits=args.g_bits)
    if args.json:
        print(json.dumps(res, indent=2))
        return 0

    print(f"Stratix V M20K & DSP Budget ({args.lanes} lanes, v={args.v_bits}b, g={args.g_bits}b):")
    for k, v in res["m20k_breakdown"].items():
        print(f"  {k:26s}: {v:4d} M20K")
    print(f"  {'TOTAL M20K':26s}: {res['m20k_total']:4d} / {res['m20k_capacity']} ({res['m20k_pct']}%, spare {res['m20k_spare']})")
    print(f"  {'TOTAL DSPs':26s}: {res['dsp_total']:4d} / {res['dsp_capacity']} ({res['dsp_pct']}%)")
    print(f"  FITS (<85% M20K)          : {res['fits']}")
    return 0 if res["fits"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
