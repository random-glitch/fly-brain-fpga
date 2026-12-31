#!/usr/bin/env python3
"""Cycle-level bank-clash and DDR3-1600 ECC go/no-go simulator for Stratix V.

Replays REAL biological spike traces (Shiu 2024 v783 sugar-taste parquet and
Phase 1 odour-conditioning traces) plus uniform firing benchmarks (0.5–40 Hz,
matching the Loihi 2 benchmark sweep) through a cycle-level model of:
  1. Presynaptic CSR row fetches over the Storey Peak 512-bit Avalon-MM DDR3
     EMIF port @ 200 MHz AFI clock (parameterized directly from measured
     `storey-ddr3` random-burst silicon benchmarks, including refresh overhead
     and pipeline fill latency).
  2. Banked postsynaptic accumulator scatter (B = 16, 32, 64 banks), comparing
     raw FlyWire neuron index banking (`post % B`) against hardware-friendly
     hashed banking (`hash(post) % B`) to test whether biological correlations
     cause bank hotspots.
  3. Pipelined neuron LIF state-update sweep across B parallel lanes
     (`ceil(N / B)` cycles + pipeline depth).

Evaluates the Phase 1 Done gate: every real trace and the 10 Hz uniform load
must beat real time (`100 us / 0.1 ms step`) with >= 30% headroom (`<= 70 us`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Measured Storey Peak DDR3-1600 ECC random-read burst table (storey-ddr3 [M]).
# 512-bit (64 B/beat) Avalon-MM EMIF at 200 MHz AFI clock (12,800 MB/s peak),
# 256 bursts in flight over 4 GiB ECC DRAM:
#   beats -> measured random reads/sec (millions/sec)
STOREY_DDR3_MEASURED_MRPS: dict[int, float] = {
    1: 45.5,   #   64 B ->  2,914 MB/s (4.40 AFI cycles/burst)
    2: 34.1,   #  128 B ->  4,359 MB/s (5.87 AFI cycles/burst)
    3: 26.6,   #  192 B ->  5,108 MB/s (7.52 AFI cycles/burst)
    4: 23.9,   #  256 B ->  6,121 MB/s (8.37 AFI cycles/burst)
    8: 15.6,   #  512 B ->  7,998 MB/s (12.82 AFI cycles/burst)
    16: 9.2,   # 1024 B ->  9,402 MB/s (21.74 AFI cycles/burst)
    64: 2.6,   # 4096 B -> 10,827 MB/s (76.92 AFI cycles/burst)
}

DDR3_AFI_MHZ = 200.0
DDR3_SINGLE_BURST_LAT_NS = 182.0   # Measured storey-ddr3 single-burst round trip [M]
DDR3_REFRESH_OVERHEAD = 0.04       # ~300 ns tRFC per 7.8 us tREFI (~3.85%)
BYTES_PER_EDGE = 4                 # 18-bit target + 13-bit signed weight + 1 flag = 32 bits
BYTES_PER_BEAT = 64                # 512-bit Avalon-MM bus
EDGES_PER_BEAT = BYTES_PER_BEAT // BYTES_PER_EDGE  # 16 edges/beat


def ddr3_burst_afi_cycles(n_beats: int) -> float:
    """Amortized 200 MHz AFI cycles for a random DDR3 burst of `n_beats` x 64 B.

    Interpolated piecewise-linearly from measured `storey-ddr3` silicon data [M];
    bursts > 64 beats are split into 64-beat Avalon bursts (maximum burstcount).
    """
    if n_beats <= 0:
        return 0.0
    if n_beats > 64:
        full, rem = divmod(n_beats, 64)
        return full * (DDR3_AFI_MHZ / STOREY_DDR3_MEASURED_MRPS[64]) + ddr3_burst_afi_cycles(rem)
    keys = sorted(STOREY_DDR3_MEASURED_MRPS.keys())
    if n_beats in STOREY_DDR3_MEASURED_MRPS:
        return DDR3_AFI_MHZ / STOREY_DDR3_MEASURED_MRPS[n_beats]
    # Piecewise linear interpolation in cycles (cycles increase monotonically with beats)
    for lo, hi in zip(keys[:-1], keys[1:]):
        if lo < n_beats < hi:
            c_lo = DDR3_AFI_MHZ / STOREY_DDR3_MEASURED_MRPS[lo]
            c_hi = DDR3_AFI_MHZ / STOREY_DDR3_MEASURED_MRPS[hi]
            t = (n_beats - lo) / (hi - lo)
            return c_lo + t * (c_hi - c_lo)
    return DDR3_AFI_MHZ / STOREY_DDR3_MEASURED_MRPS[64]


def bank_of_neuron(post_idx: np.ndarray, n_banks: int, mode: str = "mod") -> np.ndarray:
    """Map postsynaptic neuron index -> accumulator bank in [0, n_banks)."""
    p = np.asarray(post_idx, dtype=np.uint32)
    if mode == "mod":
        return (p & np.uint32(n_banks - 1)).astype(np.int32)
    if mode == "hash":
        # Lightweight 1-cycle RTL-friendly Fibonacci/XOR mix (zero DSPs: shifts + XOR)
        h = p ^ (p >> np.uint32(7)) ^ (p >> np.uint32(13))
        h = h ^ (h >> np.uint32(4))
        return (h & np.uint32(n_banks - 1)).astype(np.int32)
    raise ValueError(f"Unsupported bank mapping mode: {mode!r}")


@dataclass(frozen=True)
class ArchConfig:
    """Candidate Stratix V datapath architecture."""

    n_lanes: int = 16          # Parallel neuron-update lanes & accumulator banks (power of 2)
    core_mhz: float = 200.0    # Core logic clock (200 MHz target, 150 MHz fallback)
    bank_mode: str = "mod"     # "mod" (low bits) or "hash" (XOR fold)
    pipe_depth: int = 16       # Neuron pipeline fill/drain cycles
    overlapped: bool = True    # Double-buffered accumulators: overlap DDR3/scatter of step t with LIF update of step t

    @property
    def label(self) -> str:
        return f"{self.n_lanes}L_{int(self.core_mhz)}MHz_{self.bank_mode}"


class CycleModel:
    """Precomputed CSR bank-histogram and DDR3 beat table for fast trace replay."""

    def __init__(
        self,
        n_neurons: int,
        indptr: np.ndarray,
        indices: np.ndarray,
        *,
        n_banks: int,
        bank_mode: str = "mod",
    ) -> None:
        self.n_neurons = int(n_neurons)
        self.n_banks = int(n_banks)
        self.bank_mode = bank_mode

        indptr = np.asarray(indptr, dtype=np.int64)
        indices = np.asarray(indices, dtype=np.int64)
        self.fanout = np.diff(indptr).astype(np.int32)

        # Number of 64-byte DDR3 beats per presynaptic neuron row (64 B aligned)
        self.row_beats = ((self.fanout + EDGES_PER_BEAT - 1) // EDGES_PER_BEAT).astype(np.int32)
        # Precompute measured AFI cycles per neuron row fetch
        max_b = int(self.row_beats.max()) if self.row_beats.size else 0
        lut = np.array([ddr3_burst_afi_cycles(b) for b in range(max_b + 1)], dtype=np.float64)
        self.row_ddr3_afi_cycles = lut[self.row_beats]

        # Per-source bank hit counts: bank_counts[pre, bank] = number of edges landing in `bank`
        pre_of_edge = np.repeat(np.arange(self.n_neurons, dtype=np.int64), self.fanout)
        banks = bank_of_neuron(indices, n_banks, mode=bank_mode).astype(np.int64)
        self.bank_counts = np.bincount(
            pre_of_edge * n_banks + banks, minlength=self.n_neurons * n_banks
        ).reshape(self.n_neurons, n_banks).astype(np.int32)

    def replay_steps(
        self,
        spike_steps: list[np.ndarray],
        arch: ArchConfig,
    ) -> dict[str, Any]:
        """Replay a sequence of 0.1 ms steps and return per-step timing distributions."""
        assert arch.n_lanes == self.n_banks
        n_steps = len(spike_steps)
        if n_steps == 0:
            raise ValueError("spike_steps must be non-empty")

        # Stage 1: Neuron LIF sweep time (fixed per 0.1 ms step, independent of spike count)
        lif_cycles = math.ceil(self.n_neurons / arch.n_lanes) + arch.pipe_depth
        lif_us = lif_cycles / arch.core_mhz

        # DDR3 pipeline fill overhead per non-empty step (182 ns round trip)
        ddr_fill_us = DDR3_SINGLE_BURST_LAT_NS / 1000.0
        # Refresh overhead factor applied to DDR3 busy time
        ddr_refresh_mult = 1.0 + DDR3_REFRESH_OVERHEAD

        ddr_us = np.zeros(n_steps, dtype=np.float64)
        bank_us = np.zeros(n_steps, dtype=np.float64)
        bank_imbalance = np.ones(n_steps, dtype=np.float64)
        step_spikes = np.zeros(n_steps, dtype=np.int32)
        step_edges = np.zeros(n_steps, dtype=np.int32)

        # Bank scatter throughput: each bank can accumulate 1 edge per core cycle.
        # Unpacking from 512-bit DDR3 bus delivers up to 16 edges/AFI cycle; bank
        # arbiter / per-bank FIFO absorbs bursts so scatter time = max(bank_loads) cycles
        # (plus 16-cycle drain) at core_mhz.
        for t, spk in enumerate(spike_steps):
            k = len(spk)
            step_spikes[t] = k
            if k == 0:
                continue
            step_edges[t] = int(self.fanout[spk].sum())
            # DDR3 fetch time (200 MHz AFI clock domain, independent of core_mhz)
            afi_cyc = float(self.row_ddr3_afi_cycles[spk].sum())
            ddr_us[t] = ddr_fill_us + (afi_cyc / DDR3_AFI_MHZ) * ddr_refresh_mult

            # Bank accumulation load: busiest of B banks
            loads = self.bank_counts[spk].sum(axis=0)
            max_load = int(loads.max())
            mean_load = float(loads.mean())
            if mean_load > 0:
                bank_imbalance[t] = max_load / mean_load
            bank_us[t] = (max_load + arch.pipe_depth) / arch.core_mhz

        # Synapse delivery stage is bounded by max(DDR3 fetch, busiest accumulator bank)
        deliver_us = np.maximum(ddr_us, bank_us)
        if arch.overlapped:
            # Double-buffered accumulators: step t's neuron update overlaps step t+1's spike delivery
            step_us = np.maximum(lif_us, deliver_us)
        else:
            step_us = lif_us + deliver_us

        mean_us = float(step_us.mean())
        p95_us = float(np.percentile(step_us, 95))
        p99_us = float(np.percentile(step_us, 99))
        max_us = float(step_us.max())
        mean_hz = float(step_spikes.sum()) / (self.n_neurons * (n_steps * 0.0001))

        # Bottleneck attribution across steps
        lif_bound_frac = float((lif_us >= deliver_us).mean())
        ddr_bound_frac = float(((ddr_us > lif_us) & (ddr_us >= bank_us)).mean())
        bank_bound_frac = float(((bank_us > lif_us) & (bank_us > ddr_us)).mean())

        return {
            "arch": arch.label,
            "n_lanes": arch.n_lanes,
            "core_mhz": arch.core_mhz,
            "bank_mode": arch.bank_mode,
            "n_steps": n_steps,
            "mean_rate_hz": round(mean_hz, 4),
            "mean_spikes_per_step": round(float(step_spikes.mean()), 2),
            "max_spikes_per_step": int(step_spikes.max()),
            "mean_edges_per_step": round(float(step_edges.mean()), 1),
            "max_edges_per_step": int(step_edges.max()),
            "lif_us": round(lif_us, 2),
            "ddr_mean_us": round(float(ddr_us.mean()), 2),
            "ddr_p99_us": round(float(np.percentile(ddr_us, 99)), 2),
            "bank_mean_us": round(float(bank_us.mean()), 2),
            "bank_p99_us": round(float(np.percentile(bank_us, 99)), 2),
            "bank_imbalance_p95": round(float(np.percentile(bank_imbalance[step_spikes > 0], 95)), 3)
            if (step_spikes > 0).any()
            else 1.0,
            "step_mean_us": round(mean_us, 2),
            "step_p95_us": round(p95_us, 2),
            "step_p99_us": round(p99_us, 2),
            "step_max_us": round(max_us, 2),
            "realtime_x": round(100.0 / mean_us, 3),
            "headroom_pct": round((100.0 - mean_us) / 100.0 * 100.0, 1),
            "beats_rt_30pct_headroom": mean_us <= 70.0,
            "bottleneck_frac": {
                "lif": round(lif_bound_frac, 3),
                "ddr3": round(ddr_bound_frac, 3),
                "bank": round(bank_bound_frac, 3),
            },
        }


def load_shiu_parquet_trace(parquet_path: Path, comp_csv: Path, trial: int = 0, n_steps: int = 10000) -> list[np.ndarray]:
    """Convert one trial of a Shiu et al. (2024) Brian2 spike parquet into per-0.1ms-step arrays."""
    import pandas as pd

    df_comp = pd.read_csv(comp_csv, index_col=0)
    flyid2i = {int(fid): idx for idx, fid in enumerate(df_comp.index)}
    df = pd.read_parquet(parquet_path)
    sub = df[df["trial"] == trial]
    steps = np.clip(np.rint(sub["t"].to_numpy(dtype=np.float64) * 10000.0).astype(np.int64), 0, n_steps - 1)
    nids = np.array([flyid2i[int(fid)] for fid in sub["flywire_id"].to_numpy()], dtype=np.int32)
    order = np.argsort(steps, kind="stable")
    steps = steps[order]
    nids = nids[order]
    counts = np.bincount(steps, minlength=n_steps)
    splits = np.cumsum(counts[:-1])
    return [arr for arr in np.split(nids, splits)]


def load_odour_npz_traces(npz_path: Path) -> dict[str, list[np.ndarray]]:
    """Load saved per-step spike traces exported by run_phase1_sweep.py."""
    z = np.load(npz_path, allow_pickle=False)
    labels = sorted({k[: -len("_lengths")] for k in z.files if k.endswith("_lengths")})
    out: dict[str, list[np.ndarray]] = {}
    for lbl in labels:
        lengths = z[f"{lbl}_lengths"]
        flat = z[f"{lbl}_spikes"]
        splits = np.cumsum(lengths[:-1]) if len(lengths) > 1 else np.empty(0, dtype=np.int64)
        out[lbl] = [arr for arr in np.split(flat, splits)] if len(lengths) else []
    return out


def make_uniform_trace(n_neurons: int, rate_hz: float, n_steps: int = 1000, seed: int = 0) -> list[np.ndarray]:
    """Generate Poisson uniform-firing spike steps at `rate_hz` across `n_neurons`."""
    rng = np.random.default_rng(seed)
    p = rate_hz * 0.0001
    lam = n_neurons * p
    steps: list[np.ndarray] = []
    for _ in range(n_steps):
        k = int(rng.poisson(lam))
        k = min(k, n_neurons)
        steps.append(rng.choice(n_neurons, size=k, replace=False).astype(np.int32) if k > 0 else np.empty(0, dtype=np.int32))
    return steps


def load_full_v783_csr(parquet_path: Path) -> tuple[int, np.ndarray, np.ndarray]:
    """Load full 138,639-neuron / 15.1M-edge FlyWire v783 CSR graph."""
    import pyarrow.parquet as pq

    t = pq.read_table(parquet_path)
    names = t.schema.names
    pre = t[[c for c in names if "Presyn" in c and "Index" in c][0]].to_numpy().astype(np.int64)
    post = t[[c for c in names if "Postsyn" in c and "Index" in c][0]].to_numpy().astype(np.int32)
    n = int(max(int(pre.max()), int(post.max())) + 1)
    order = np.argsort(pre, kind="mergesort")
    pre = pre[order]
    post = post[order]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr[1:], pre, 1)
    np.cumsum(indptr, out=indptr)
    return n, indptr, post


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("FLYWIRE_DATA_DIR", "data")),
    )
    ap.add_argument(
        "--odour-traces",
        type=Path,
        default=None,
        help="Optional NPZ of real odour traces from run_phase1_sweep.py",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Path for JSON report (default: <data-dir>/ref/phase1_cycle_model.json)",
    )
    args = ap.parse_args(argv)

    data_dir = args.data_dir.expanduser().resolve()
    out_json = (args.out_json or (data_dir / "ref" / "phase1_cycle_model.json")).expanduser().resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)

    # 1. Full 15.1M-edge v783 graph (hardest DDR3/bank stress test: Loihi loads + Shiu sugar)
    shiu_dir = data_dir / "Drosophila_brain_model"
    n_full, ip_full, ix_full = load_full_v783_csr(shiu_dir / "Connectivity_783.parquet")
    print(f"[full v783] N={n_full} edges={len(ix_full)}", flush=True)

    full_traces: dict[str, list[np.ndarray]] = {}
    sugar_200 = data_dir / "ref" / "shiu_sugar" / "sugar_v783_200Hz.parquet"
    if sugar_200.is_file():
        full_traces["real_shiu_sugar_200Hz"] = load_shiu_parquet_trace(
            sugar_200, shiu_dir / "Completeness_783.csv", trial=0, n_steps=10000
        )
    for hz in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0):
        full_traces[f"uniform_{hz:g}Hz"] = make_uniform_trace(n_full, hz, n_steps=1000, seed=int(hz * 10))

    archs = [
        ArchConfig(n_lanes=16, core_mhz=200.0, bank_mode="mod"),
        ArchConfig(n_lanes=16, core_mhz=200.0, bank_mode="hash"),
        ArchConfig(n_lanes=16, core_mhz=150.0, bank_mode="hash"),
        ArchConfig(n_lanes=32, core_mhz=200.0, bank_mode="hash"),
        ArchConfig(n_lanes=32, core_mhz=150.0, bank_mode="hash"),
    ]

    full_results: dict[str, list[dict[str, Any]]] = {}
    for arch in archs:
        cm = CycleModel(n_full, ip_full, ix_full, n_banks=arch.n_lanes, bank_mode=arch.bank_mode)
        rows = []
        for tname, steps in full_traces.items():
            r = cm.replay_steps(steps, arch)
            r["trace"] = tname
            rows.append(r)
        full_results[arch.label] = rows

    # 2. Conditioning min_syn>=5 graph (2.7M edges) with real odour-learning traces
    cond_results: dict[str, list[dict[str, Any]]] = {}
    odour_npz = args.odour_traces or (data_dir / "ref" / "odour_traces_seed0.npz")
    brain_npz = data_dir / "neuroplasticfly" / "data" / "brain_gpu.npz"
    if brain_npz.is_file() and odour_npz.is_file():
        b = np.load(brain_npz, allow_pickle=False)
        n_cond = int(b["n_neurons"])
        ip_cond = b["W_indptr"].astype(np.int64)
        ix_cond = b["W_indices"].astype(np.int32)
        od_traces = load_odour_npz_traces(odour_npz)
        print(f"[cond min5] N={n_cond} edges={len(ix_cond)} traces={list(od_traces.keys())}", flush=True)
        for arch in archs:
            cm = CycleModel(n_cond, ip_cond, ix_cond, n_banks=arch.n_lanes, bank_mode=arch.bank_mode)
            rows = []
            for tname, steps in od_traces.items():
                r = cm.replay_steps(steps, arch)
                r["trace"] = tname
                rows.append(r)
            cond_results[arch.label] = rows

    # Print concise comparison table
    print("\n=== Full v783 (15.1M edges) Cycle-Level Results ===")
    for arch_lbl in ("16L_200MHz_mod", "16L_200MHz_hash", "16L_150MHz_hash", "32L_200MHz_hash"):
        print(f"\n--- {arch_lbl} ---")
        for r in full_results[arch_lbl]:
            print(
                f"  {r['trace']:22s} | mean={r['step_mean_us']:6.2f}us p99={r['step_p99_us']:6.2f}us "
                f"({r['realtime_x']:5.2f}x RT, headroom={r['headroom_pct']:+5.1f}%) | "
                f"LIF={r['lif_us']:5.2f} DDR={r['ddr_mean_us']:5.2f} Bank={r['bank_mean_us']:5.2f} "
                f"imb95={r['bank_imbalance_p95']:.2f}"
            )

    if cond_results:
        print("\n=== Conditioning Graph (2.7M edges, real odour traces) ===")
        for arch_lbl in ("16L_200MHz_mod", "16L_200MHz_hash", "32L_200MHz_hash"):
            print(f"\n--- {arch_lbl} ---")
            for r in cond_results[arch_lbl]:
                print(
                    f"  {r['trace']:22s} | rate={r['mean_rate_hz']:5.2f}Hz | "
                    f"mean={r['step_mean_us']:6.2f}us p99={r['step_p99_us']:6.2f}us "
                    f"({r['realtime_x']:5.2f}x RT, headroom={r['headroom_pct']:+5.1f}%) | "
                    f"LIF={r['lif_us']:5.2f} DDR={r['ddr_mean_us']:5.2f} Bank={r['bank_mean_us']:5.2f} "
                    f"imb95={r['bank_imbalance_p95']:.2f}"
                )

    # Evaluate Phase 1 cycle-model Done gate on primary target (16L @ 200 MHz hash)
    primary_full = {r["trace"]: r for r in full_results["16L_200MHz_hash"]}
    primary_cond = {r["trace"]: r for r in cond_results.get("16L_200MHz_hash", [])}
    gate_checks = {
        "full_v783_10Hz_beats_rt_30pct": primary_full["uniform_10Hz"]["beats_rt_30pct_headroom"],
        "full_v783_20Hz_beats_rt": primary_full["uniform_20Hz"]["step_mean_us"] < 100.0,
    }
    if "real_shiu_sugar_200Hz" in primary_full:
        gate_checks["real_shiu_sugar_beats_rt_30pct"] = primary_full["real_shiu_sugar_200Hz"]["beats_rt_30pct_headroom"]
    for tname, r in primary_cond.items():
        gate_checks[f"real_{tname}_beats_rt_30pct"] = r["beats_rt_30pct_headroom"]

    report = {
        "ddr3_measured_mrps": STOREY_DDR3_MEASURED_MRPS,
        "full_v783": full_results,
        "conditioning_min5": cond_results,
        "phase1_cycle_gate": {
            "primary_arch": "16L_200MHz_hash",
            "checks": gate_checks,
            "pass": all(gate_checks.values()),
        },
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nCycle-model gate ({report['phase1_cycle_gate']['primary_arch']}): "
          f"{'PASS' if report['phase1_cycle_gate']['pass'] else 'FAIL'} {gate_checks}")
    print(f"Wrote {out_json}")
    return 0 if report["phase1_cycle_gate"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
