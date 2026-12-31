#!/usr/bin/env python3
"""Compute FlyWire connectome table statistics and random-spike bank-clash estimates.

Usage:
  python3 tools/connectome_stats.py <Connectivity_783.parquet> [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def analyze_arrays(
    pre: np.ndarray,
    post: np.ndarray,
    w: np.ndarray,
    *,
    bank_counts: tuple[int, ...] = (16, 32, 64),
    spike_counts: tuple[int, ...] = (14, 139, 1390),
    trials: int = 50,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute connectome summary statistics and random-firing bank balance."""
    pre = np.asarray(pre, dtype=np.int64)
    post = np.asarray(post, dtype=np.int64)
    w = np.asarray(w, dtype=np.int64)

    n_neurons = int(max(int(pre.max()), int(post.max())) + 1) if len(pre) else 0
    fo = np.bincount(pre, minlength=n_neurons)
    fi = np.bincount(post, minlength=n_neurons)
    abs_w = np.abs(w)

    banks_summary: dict[int, dict[str, Any]] = {}
    for b in bank_counts:
        c = np.bincount(pre * b + (post % b), minlength=n_neurons * b).reshape(n_neurons, b)
        ideal = fo.sum() / b if b > 0 else 1.0
        per_src_ratio = float(c.max(1).sum() / ideal) if ideal > 0 else 0.0
        loads: dict[int, dict[str, float]] = {}
        for k in spike_counts:
            if k > n_neurons or k <= 0:
                continue
            rng = np.random.default_rng(seed)
            ratios = []
            max_cycles = []
            for _ in range(trials):
                s = c[rng.choice(n_neurons, k, replace=False)].sum(0)
                mean_s = float(s.mean())
                ratios.append(float(s.max() / mean_s) if mean_s > 0 else 0.0)
                max_cycles.append(float(s.max()))
            loads[k] = {
                "worst_over_mean": round(float(np.mean(ratios)), 2),
                "cycles_in_worst_bank": round(float(np.mean(max_cycles)), 1),
            }
        banks_summary[b] = {
            "sum_worst_over_ideal": round(per_src_ratio, 4),
            "random_spike_loads": loads,
        }

    return {
        "n_neurons": n_neurons,
        "edges": int(len(w)),
        "synapses": int(abs_w.sum()),
        "w_min": int(w.min()) if len(w) else 0,
        "w_max": int(w.max()) if len(w) else 0,
        "abs_w_lt_5_frac": float((abs_w < 5).mean()) if len(w) else 0.0,
        "edges_ge_5": int((abs_w >= 5).sum()),
        "fits_9bit_signed_frac": float((abs_w < 256).mean()) if len(w) else 0.0,
        "over_9bit_signed": int((abs_w >= 256).sum()),
        "fits_13bit_signed_frac": float((abs_w < 4096).mean()) if len(w) else 0.0,
        "over_13bit_signed": int((abs_w >= 4096).sum()),
        "fanout_mean": float(fo.mean()) if n_neurons else 0.0,
        "fanout_median": float(np.median(fo)) if n_neurons else 0.0,
        "fanout_p99": float(np.percentile(fo, 99)) if n_neurons else 0.0,
        "fanout_max": int(fo.max()) if n_neurons else 0,
        "fanin_max": int(fi.max()) if n_neurons else 0,
        "banks": banks_summary,
    }


def analyze_parquet(path: Path) -> tuple[list[str], int, dict[str, Any]]:
    import pyarrow.parquet as pq

    t = pq.read_table(path)
    names = t.schema.names
    pre_col = [c for c in names if "Presyn" in c and "Index" in c][0]
    post_col = [c for c in names if "Postsyn" in c and "Index" in c][0]
    w_col = [c for c in names if "Excitatory x" in c][0]
    pre = t[pre_col].to_numpy()
    post = t[post_col].to_numpy()
    w = t[w_col].to_numpy()
    return names, t.num_rows, analyze_arrays(pre, post, w)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("parquet", type=Path, help="Path to Connectivity_783.parquet")
    ap.add_argument("--json", action="store_true", help="Print JSON summary instead of text")
    args = ap.parse_args(argv)

    names, num_rows, stats = analyze_parquet(args.parquet)
    if args.json:
        print(json.dumps(stats, indent=2))
        return 0

    print(names, num_rows)
    print(
        "N", stats["n_neurons"],
        "edges", stats["edges"],
        "synapses", stats["synapses"],
        "w", stats["w_min"], stats["w_max"],
        "|w|<5 frac", round(stats["abs_w_lt_5_frac"], 6),
        "edges>=5", stats["edges_ge_5"],
    )
    print(
        "fits 9-bit signed", round(stats["fits_9bit_signed_frac"], 6),
        "over", stats["over_9bit_signed"],
        "| fits 13-bit signed", round(stats["fits_13bit_signed_frac"], 6),
        "over", stats["over_13bit_signed"],
    )
    print(
        "fanout mean/median/p99/max",
        round(stats["fanout_mean"], 2),
        stats["fanout_median"],
        stats["fanout_p99"],
        stats["fanout_max"],
        "fanin max", stats["fanin_max"],
    )
    for b, binfo in stats["banks"].items():
        print("banks", b, "sum(worst bank)/sum(ideal)", binfo["sum_worst_over_ideal"])
        for k, kinfo in binfo["random_spike_loads"].items():
            print(
                "   spikes/step", k,
                "worst/mean bank", kinfo["worst_over_mean"],
                "cycles in worst bank", kinfo["cycles_in_worst_bank"],
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
