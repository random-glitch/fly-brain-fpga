#!/usr/bin/env python3
"""Whole-brain DDR3 connectome packer & Phase 3 bit-exact golden reference.

Packs a full FlyWire v783 connectome (138,639 neurons, 15.1M synapses) or a
smaller synthetic/sliced network into the exact Phase 3 Stratix V hardware format:
  - csr_ptr.bin  : N_neurons x uint32 = (n_beats << 22) | base_beat
  - ddr_edges.bin: total_beats x 64 bytes (16 x uint32 edges/beat, beat-aligned rows)
                   each edge: [31]=valid, [30:18]=int13 weight, [17:4]=dst_row, [3:0]=dst_lane
  - stim_rows.bin: ceil(N/16) x 2 uint32 words ({lo24, hi24} = 16 lanes x 3-bit group ID)
  - meta.json    : dimensions, stimulus group definitions, and optional golden digests

Also provides `run_golden_16lane(...)` computing the exact 16-lane row-mask 64-bit ARX
spike_hash bit-identical to `hw/rtl/fly_brain_engine.sv`, and emits `iverilog` command files.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.fixed_point_model import (  # noqa: E402
    FixedPointBrainCPU,
    FixedPointConfig,
    rate_hz_to_prob_u24,
)
from tools.phase2_vectors import HASH_INIT, arx_hash_step  # noqa: E402

# fly_brain_host register byte offsets
REG_SYSID         = 0x0000
REG_STATUS        = 0x0004
REG_CTRL          = 0x0008
REG_N_NEURONS     = 0x000C
REG_N_STEPS       = 0x0010
REG_SEED          = 0x0014
REG_UNIFORM_PROB  = 0x0018
REG_FLAGS         = 0x001C
REG_STIM_PROB_1   = 0x0020
REG_CYCLES_LO     = 0x0040
REG_CYCLES_HI     = 0x0044
REG_SPIKES_LO     = 0x0048
REG_SPIKES_HI     = 0x004C
REG_SHASH_LO      = 0x0050
REG_SHASH_HI      = 0x0054
REG_G_SAT         = 0x0058
REG_V_SAT         = 0x005C
REG_STEP_DONE     = 0x0060
REG_DDR_BEATS_LO  = 0x0064
REG_DDR_BEATS_HI  = 0x0068
REG_LIF_WAIT      = 0x006C
REG_DELIV_WAIT    = 0x0070
REG_CSR_PTR_ADDR  = 0x0080
REG_CSR_PTR_DATA  = 0x0084
REG_STIM_ROW_ADDR = 0x0088
REG_STIM_ROW_LO   = 0x008C
REG_STIM_ROW_HI   = 0x0090
REG_CNT_RD_ADDR   = 0x0094
REG_CNT_RD_DATA   = 0x0098
REG_DDR_PTR       = 0x00A0
REG_DDR_WBUF      = 0x3800


def pack_csr_to_ddr_beats(
    n_neurons: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack CSR rows into 64-byte-aligned 512-bit DDR3 beats (16 uint32 edges/beat).

    Returns:
        csr_ptr: uint32[n_neurons] = (n_beats << 22) | base_beat
        ddr_words: uint32[total_beats * 16] (little-endian 32-bit edge words)
    """
    indptr = np.asarray(indptr, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.int64)
    if len(indptr) != n_neurons + 1:
        raise ValueError(f"indptr length {len(indptr)} != n_neurons+1 ({n_neurons + 1})")
    if len(weights) > 0:
        wmin, wmax = int(weights.min()), int(weights.max())
        if wmin < -4096 or wmax > 4095:
            raise ValueError(f"Weights [{wmin}, {wmax}] exceed signed int13 [-4096, 4095]")

    deg = np.diff(indptr)
    n_beats = ((deg + 15) // 16).astype(np.int64)
    if int(n_beats.max(initial=0)) > 1023:
        raise ValueError(f"Max row beats {int(n_beats.max())} exceeds 10-bit limit 1023")

    base_beat = np.zeros(n_neurons, dtype=np.int64)
    if n_neurons > 1:
        base_beat[1:] = np.cumsum(n_beats[:-1])
    total_beats = int(base_beat[-1] + n_beats[-1]) if n_neurons > 0 else 0
    if total_beats >= (1 << 22):
        raise ValueError(f"Total beats {total_beats} exceeds 22-bit limit ({1 << 22})")

    csr_ptr = ((n_beats.astype(np.uint32) << 22) | base_beat.astype(np.uint32)).astype(np.uint32)

    # Vectorized edge word packing: [31]=1, [30:18]=int13 weight, [17:0]=dst_nid (={dst_row, dst_lane})
    edge_words = (
        np.uint32(1 << 31)
        | ((weights.astype(np.int32) & 0x1FFF).astype(np.uint32) << 18)
        | (indices.astype(np.uint32) & 0x3FFFF)
    )

    ddr_words = np.zeros(total_beats * 16, dtype=np.uint32)
    nz_rows = np.flatnonzero(deg > 0)
    if len(nz_rows) > 0:
        # Compute destination offset in ddr_words for every edge vectorized
        row_ids = np.repeat(nz_rows, deg[nz_rows])
        intra = np.arange(len(edge_words), dtype=np.int64) - indptr[row_ids]
        dst_pos = base_beat[row_ids] * 16 + intra
        ddr_words[dst_pos] = edge_words

    return csr_ptr, ddr_words


def pack_stim_groups(n_neurons: int, stim_grp: np.ndarray) -> np.ndarray:
    """Pack uint8[n_neurons] group IDs (0..7) into uint32[n_rows, 2] ({lo24, hi24})."""
    n_rows = max(1, (n_neurons + 15) // 16)
    padded = np.zeros(n_rows * 16, dtype=np.uint32)
    padded[:n_neurons] = np.asarray(stim_grp, dtype=np.uint32) & 7
    grid = padded.reshape(n_rows, 16)
    shifts = (np.arange(8, dtype=np.uint32) * 3)[None, :]
    lo = np.bitwise_or.reduce(grid[:, 0:8] << shifts, axis=1).astype(np.uint32)
    hi = np.bitwise_or.reduce(grid[:, 8:16] << shifts, axis=1).astype(np.uint32)
    return np.stack([lo, hi], axis=1)


def pack_stim_groups32(
    n_neurons: int, stim_grp: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pack 32 group IDs into the legacy low words plus a high-two-bit row.

    The first return value has exactly the old ``uint32[n_rows, 2]`` layout.
    The second is ``uint32[n_rows]``: two bits per lane, in lane order.  Thus
    old bundles and old group IDs 1..7 remain byte-for-byte unchanged, while
    IDs 8..31 are carried by ``stim_rows_hi.bin``.
    """
    grp = np.asarray(stim_grp, dtype=np.uint32)
    if grp.shape != (n_neurons,):
        raise ValueError(f"stim_grp shape {grp.shape} != ({n_neurons},)")
    if np.any(grp > 31):
        raise ValueError("32-group stimulus IDs must be in 0..31")
    low = pack_stim_groups(n_neurons, grp & 7)
    n_rows = low.shape[0]
    padded = np.zeros(n_rows * 16, dtype=np.uint32)
    padded[:n_neurons] = grp
    grid = padded.reshape(n_rows, 16)
    shifts = (np.arange(16, dtype=np.uint32) * 2)[None, :]
    high = np.bitwise_or.reduce(((grid >> 3) & 3) << shifts, axis=1).astype(np.uint32)
    return low, high


def compute_16lane_spike_hash(
    spike_steps: np.ndarray,
    spike_nids: np.ndarray,
    h: int = HASH_INIT,
) -> int:
    """Exact 16-lane row-mask 64-bit ARX hash matching fly_brain_engine.sv."""
    if len(spike_steps) == 0:
        return h
    # Group spikes by (step, row) in strictly ascending (step, row) order
    steps = np.asarray(spike_steps, dtype=np.int64)
    nids = np.asarray(spike_nids, dtype=np.int64)
    rows = nids >> 4
    lanes = nids & 15
    keys = (steps << 16) | rows
    # Input from FixedPointBrainCPU is already sorted by step then nid (hence by step then row)
    if len(keys) > 1 and np.any(keys[1:] < keys[:-1]):
        order = np.argsort(keys, kind="mergesort")
        steps, rows, lanes, keys = steps[order], rows[order], lanes[order], keys[order]

    change = np.empty(len(keys), dtype=bool)
    change[0] = True
    change[1:] = keys[1:] != keys[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], len(keys))
    bits = (1 << lanes).astype(np.int64)
    for s_idx, e_idx in zip(starts, ends):
        mask = int(np.bitwise_or.reduce(bits[s_idx:e_idx]))
        word64 = ((int(steps[s_idx]) & 0xFFFFFFFF) << 32) | ((int(rows[s_idx]) & 0x3FFF) << 16) | (mask & 0xFFFF)
        h = arx_hash_step(h, word64)
    return h


def run_golden_16lane(
    n_neurons: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    stim_grp: np.ndarray,
    stim_probs: dict[int, int],
    n_steps: int,
    seed: int,
    uniform_prob: int = 0,
    cfg: FixedPointConfig = FixedPointConfig(),
    use_gpu: bool = False,
) -> dict[str, Any]:
    """Run bit-exact integer reference and compute Phase 3 16-lane row-mask spike_hash."""
    if uniform_prob > 0:
        stim_idx = np.arange(n_neurons, dtype=np.int64)
        stim_prob_u24 = np.full(n_neurons, uniform_prob, dtype=np.uint32)
    else:
        prob_vec = np.zeros(n_neurons, dtype=np.uint32)
        for gid, pval in stim_probs.items():
            if gid > 0 and pval > 0:
                prob_vec[stim_grp == gid] = np.uint32(pval)
        stim_idx = np.flatnonzero(prob_vec > 0).astype(np.int64)
        stim_prob_u24 = prob_vec[stim_idx]

    if use_gpu:
        from sim.fixed_point_model import FixedPointBrainGPU

        brain = FixedPointBrainGPU(n_neurons, indptr, indices, weights, cfg=cfg)
        counts, ovf, trace = brain.run_trial(
            stim_idx, stim_prob_u24, seed=seed, n_steps=n_steps, record_spikes=True
        )
    else:
        brain = FixedPointBrainCPU(n_neurons, indptr, indices, weights, cfg=cfg)
        counts, ovf, trace = brain.run_trial(
            stim_idx, stim_prob_u24, seed=seed, n_steps=n_steps, record_spikes=True
        )

    assert trace is not None
    h = HASH_INIT
    for step, fired in enumerate(trace):
        if fired.size:
            nids = fired.astype(np.int64)
            rows = nids >> 4
            lanes = nids & 15
            # fired is strictly ascending -> rows are non-decreasing
            change = np.empty(len(rows), dtype=bool)
            change[0] = True
            change[1:] = rows[1:] != rows[:-1]
            starts = np.flatnonzero(change)
            ends = np.append(starts[1:], len(rows))
            bits = (1 << lanes).astype(np.int64)
            s_hi = (step & 0xFFFFFFFF) << 32
            for s_i, e_i in zip(starts, ends):
                mask = int(np.bitwise_or.reduce(bits[s_i:e_i]))
                word64 = s_hi | ((int(rows[s_i]) & 0x3FFF) << 16) | (mask & 0xFFFF)
                h = arx_hash_step(h, word64)

    return {
        "n_neurons": n_neurons,
        "n_steps": n_steps,
        "seed": seed,
        "uniform_prob": uniform_prob,
        "total_spikes": int(ovf.total_spikes),
        "spike_hash": h,
        "g_sat": int(ovf.g_add_sat),
        "v_sat": int(ovf.v_update_sat),
        "counts": np.minimum(counts.astype(np.int64), 0xFFFF).astype(np.uint16),
    }


def load_flywire_v783_csr(
    data_dir: Path,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, list[int]]]:
    """Load full FlyWire v783 static connectome (138,639 neurons, 15.1M synapses) + Shiu sugar GRNs."""
    import pandas as pd

    repo = data_dir / "Drosophila_brain_model"
    comp_csv = repo / "Completeness_783.csv"
    conn_pq = repo / "Connectivity_783.parquet"
    if not comp_csv.exists() or not conn_pq.exists():
        raise FileNotFoundError(f"Missing FlyWire v783 files in {repo}")

    comp = pd.read_csv(comp_csv, index_col=0)
    flyids = comp.index.to_numpy(dtype=np.int64)
    n_neurons = len(flyids)
    id2idx = pd.Series(np.arange(n_neurons, dtype=np.int32), index=flyids)

    df = pd.read_parquet(conn_pq)
    pre_col = "Presynaptic_Index" if "Presynaptic_Index" in df.columns else "Presynaptic_ID"
    post_col = "Postsynaptic_Index" if "Postsynaptic_Index" in df.columns else "Postsynaptic_ID"
    w_col = "Excitatory x Connectivity"

    if pre_col == "Presynaptic_Index":
        pre = df[pre_col].to_numpy(dtype=np.int64)
        post = df[post_col].to_numpy(dtype=np.int64)
    else:
        pre = id2idx.loc[df[pre_col].to_numpy()].to_numpy(dtype=np.int64)
        post = id2idx.loc[df[post_col].to_numpy()].to_numpy(dtype=np.int64)
    w = np.rint(df[w_col].to_numpy(dtype=np.float64)).astype(np.int64)

    # Sort by (pre, post) and merge any duplicate edges
    order = np.lexsort((post, pre))
    pre, post, w = pre[order], post[order], w[order]
    counts = np.bincount(pre, minlength=n_neurons)
    indptr = np.zeros(n_neurons + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(counts)

    # Standard Shiu et al. (2024) v783 right-hemisphere sugar GRNs (21 neurons) & MN9
    sugar_flyids = [
        720575940624963786, 720575940630233916, 720575940637568838,
        720575940638202345, 720575940617000768, 720575940630797113,
        720575940632889389, 720575940621754367, 720575940621502051,
        720575940640649691, 720575940639332736, 720575940616885538,
        720575940639198653, 720575940620900446, 720575940617937547,
        720575940632425919, 720575940633143833, 720575940612670570,
        720575940628853239, 720575940629176663, 720575940611875570,
    ]
    mn9_flyids = [720575940660219265]
    sugar_idx = [int(id2idx.loc[fid]) for fid in sugar_flyids if fid in id2idx.index]
    mn9_idx = [int(id2idx.loc[fid]) for fid in mn9_flyids if fid in id2idx.index]

    stim_grp = np.zeros(n_neurons, dtype=np.uint8)
    stim_grp[sugar_idx] = 1
    groups = {"sugar_grn": sugar_idx, "mn9": mn9_idx}
    return n_neurons, indptr, post.astype(np.int32), w.astype(np.int32), stim_grp, groups


def emit_sim_cmd(
    out_path: Path,
    n_neurons: int,
    csr_ptr: np.ndarray,
    ddr_words: np.ndarray,
    stim_rows: np.ndarray,
    runs: list[dict[str, Any]],
) -> None:
    """Emit Avalon-MM command file for tb_fly_brain.sv verification."""
    lines: list[str] = []

    def w(addr: int, val: int) -> None:
        lines.append(f"W {addr:05x} {val & 0xFFFFFFFF:08x}")

    def e(addr: int, val: int) -> None:
        lines.append(f"E {addr:05x} {val & 0xFFFFFFFF:08x}")

    def p(label: str, addr: int) -> None:
        lines.append(f"P {label} {addr:05x}")

    e(REG_SYSID, 0xFB030001)
    w(REG_N_NEURONS, n_neurons)

    # Load DDR3 edge beats via 512-bit PIO stream
    total_beats = len(ddr_words) // 16
    w(REG_DDR_PTR, 0)
    for b in range(total_beats):
        base = b * 16
        for k in range(16):
            w(REG_DDR_WBUF + 4 * k, int(ddr_words[base + k]))
    lines.append("POLL")

    # Load CSR pointers
    w(REG_CSR_PTR_ADDR, 0)
    for val in csr_ptr:
        w(REG_CSR_PTR_DATA, int(val))

    # Load stimulus groups
    w(REG_STIM_ROW_ADDR, 0)
    for lo, hi in stim_rows:
        w(REG_STIM_ROW_LO, int(lo))
        w(REG_STIM_ROW_HI, int(hi))

    for r in runs:
        lbl = r["label"]
        w(REG_N_STEPS, r["n_steps"])
        w(REG_SEED, r["seed"])
        w(REG_UNIFORM_PROB, r["uniform_prob"])
        for gid in range(1, 8):
            w(REG_STIM_PROB_1 + 4 * (gid - 1), int(r.get("stim_probs", {}).get(gid, 0)))
        w(REG_FLAGS, 0x3)  # reset state + clear counts before run
        w(REG_CTRL, 0x1)   # cmd_run
        lines.append("POLL")

        e(REG_STEP_DONE, r["n_steps"])
        e(REG_SPIKES_LO, r["total_spikes"] & 0xFFFFFFFF)
        e(REG_SPIKES_HI, (r["total_spikes"] >> 32) & 0xFFFFFFFF)
        e(REG_SHASH_LO, r["spike_hash"] & 0xFFFFFFFF)
        e(REG_SHASH_HI, (r["spike_hash"] >> 32) & 0xFFFFFFFF)
        e(REG_G_SAT, r["g_sat"])
        e(REG_V_SAT, r["v_sat"])
        p(f"{lbl}_cycles", REG_CYCLES_LO)
        p(f"{lbl}_ddr_beats", REG_DDR_BEATS_LO)
        p(f"{lbl}_lif_wait", REG_LIF_WAIT)
        p(f"{lbl}_deliv_wait", REG_DELIV_WAIT)

        if r.get("check_counts", False):
            counts = r["counts"]
            n_pairs = (n_neurons + 1) // 2
            w(REG_CNT_RD_ADDR, 0)
            for k in range(n_pairs):
                c0 = int(counts[2 * k])
                c1 = int(counts[2 * k + 1]) if (2 * k + 1) < n_neurons else 0
                e(REG_CNT_RD_DATA, (c1 << 16) | c0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory holding Drosophila_brain_model/")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for packed binaries + golden JSON")
    ap.add_argument("--sugar-steps", type=int, default=100000, help="Steps for bit-exact 200 Hz sugar golden (100000 = 10 s)")
    ap.add_argument("--sugar-rate-hz", type=float, default=200.0)
    ap.add_argument("--sugar-seed", type=int, default=42)
    ap.add_argument("--uniform-steps", type=int, default=10000, help="Steps for bit-exact 10 Hz uniform golden (10000 = 1 s)")
    ap.add_argument("--uniform-hz", type=float, default=10.0)
    ap.add_argument("--skip-golden", action="store_true", help="Only pack binaries without running CPU golden")
    ap.add_argument("--gpu", action="store_true", help="Use bit-identical PyTorch int64 GPU backend for golden runs")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_neurons, indptr, indices, weights, stim_grp, groups = load_flywire_v783_csr(args.data_dir)
    csr_ptr, ddr_words = pack_csr_to_ddr_beats(n_neurons, indptr, indices, weights)
    stim_rows = pack_stim_groups(n_neurons, stim_grp)

    total_beats = len(ddr_words) // 16
    (args.out_dir / "csr_ptr.bin").write_bytes(csr_ptr.tobytes())
    (args.out_dir / "ddr_edges.bin").write_bytes(ddr_words.tobytes())
    (args.out_dir / "stim_rows.bin").write_bytes(stim_rows.tobytes())

    meta: dict[str, Any] = {
        "n_neurons": n_neurons,
        "n_edges": int(len(indices)),
        "total_beats": total_beats,
        "ddr_bytes": int(ddr_words.nbytes),
        "n_stim_rows": int(len(stim_rows)),
        "groups": groups,
        "golden": {},
    }
    print(
        f"Packed FlyWire v783: N={n_neurons:,}, edges={len(indices):,}, "
        f"beats={total_beats:,} ({ddr_words.nbytes / 1e6:.2f} MB)"
    )

    if not args.skip_golden:
        p_sugar = rate_hz_to_prob_u24(args.sugar_rate_hz)
        print(f"Running golden ({'GPU' if args.gpu else 'CPU'}): sugar {args.sugar_rate_hz:.0f} Hz, {args.sugar_steps:,} steps ({args.sugar_steps*1e-4:.1f} s)...")
        g_sugar = run_golden_16lane(
            n_neurons, indptr, indices, weights, stim_grp,
            {1: p_sugar}, args.sugar_steps, args.sugar_seed, use_gpu=args.gpu,
        )
        mn9_cnt = int(sum(g_sugar["counts"][i] for i in groups["mn9"]))
        mn9_hz = mn9_cnt / (args.sugar_steps * 1e-4 * max(1, len(groups["mn9"])))
        (args.out_dir / "golden_sugar_counts.bin").write_bytes(g_sugar["counts"].tobytes())
        meta["golden"]["sugar_200hz"] = {
            "n_steps": args.sugar_steps,
            "seed": args.sugar_seed,
            "stim_prob_1": p_sugar,
            "total_spikes": g_sugar["total_spikes"],
            "spike_hash": f"0x{g_sugar['spike_hash']:016x}",
            "g_sat": g_sugar["g_sat"],
            "v_sat": g_sugar["v_sat"],
            "mn9_hz": round(mn9_hz, 3),
        }
        print(
            f"  sugar golden: spikes={g_sugar['total_spikes']:,}, "
            f"shash=0x{g_sugar['spike_hash']:016x}, MN9={mn9_hz:.2f} Hz, "
            f"sat={g_sugar['g_sat']}/{g_sugar['v_sat']}"
        )

        p_unif = rate_hz_to_prob_u24(args.uniform_hz)
        print(f"Running golden ({'GPU' if args.gpu else 'CPU'}): uniform {args.uniform_hz:.1f} Hz, {args.uniform_steps:,} steps...")
        g_unif = run_golden_16lane(
            n_neurons, indptr, indices, weights, stim_grp,
            {}, args.uniform_steps, 7, uniform_prob=p_unif, use_gpu=args.gpu,
        )
        (args.out_dir / "golden_unif10_counts.bin").write_bytes(g_unif["counts"].tobytes())
        meta["golden"]["uniform_10hz"] = {
            "n_steps": args.uniform_steps,
            "seed": 7,
            "uniform_prob": p_unif,
            "total_spikes": g_unif["total_spikes"],
            "spike_hash": f"0x{g_unif['spike_hash']:016x}",
            "g_sat": g_unif["g_sat"],
            "v_sat": g_unif["v_sat"],
        }
        print(
            f"  unif10 golden: spikes={g_unif['total_spikes']:,}, "
            f"shash=0x{g_unif['spike_hash']:016x}, sat={g_unif['g_sat']}/{g_unif['v_sat']}"
        )

    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
