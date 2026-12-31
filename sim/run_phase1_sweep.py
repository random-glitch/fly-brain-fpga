#!/usr/bin/env python3
"""Phase 1 fixed-point bit-width sweep and 5-seed odour-learning verification.

Runs the pure-integer whole-brain LIF + KC->MBON plasticity model against the
checksum-verified FlyWire v783 conditioning connectome (`brain_gpu.npz`),
verifies CPU-vs-GPU bit-exactness on the full 139,248-neuron graph, sweeps
candidate hardware bit widths while logging every saturation/overflow event,
and validates the chosen bit width across 5 seeds x 4 arms (learn, lesion,
shuffle, reversed). Optionally exports real per-step spike traces for the
cycle-level bank and DDR3 replay simulator (`sim/cycle_model.py`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))

from fixed_point_model import (  # noqa: E402
    FixedPointBrainCPU,
    FixedPointBrainGPU,
    FixedPointConfig,
    FixedPointPlastic,
    OverflowCounters,
    rate_hz_to_prob_u24,
)

ODOURS = {"dc2": "ORN_DC2", "d": "ORN_D", "da1": "ORN_DA1"}
ORN_HZ = 80.0
DAN_HZ = 100.0
T_RUN_MS = 300.0
N_STEPS = 3000

ODOUR_ARMS: dict[str, dict[str, Any]] = {
    "learn": {"lesion": "none", "pair": {"dc2": "punish", "d": None}},
    "lesion": {"lesion": "all", "pair": {"dc2": "punish", "d": None}},
    "shuffle": {"lesion": "none", "pair": {"dc2": "punish", "d": None}, "shuffle": True},
    "reversed": {"lesion": "none", "pair": {"dc2": None, "d": "punish"}},
}

SWEEP_CANDIDATES: list[tuple[str, FixedPointConfig]] = [
    ("v18f8_g18f6_trunc", FixedPointConfig(v_bits=18, v_frac=8, g_bits=18, g_frac=6, w_frac=6, c_bits=14, round_nearest=False)),
    ("v20f10_g20f8_trunc", FixedPointConfig(v_bits=20, v_frac=10, g_bits=20, g_frac=8, w_frac=8, c_bits=16, round_nearest=False)),
    ("v20f10_g20f8_rnd", FixedPointConfig(v_bits=20, v_frac=10, g_bits=20, g_frac=8, w_frac=8, c_bits=16, round_nearest=True)),
    ("v22f10_g22f8_rnd", FixedPointConfig(v_bits=22, v_frac=10, g_bits=22, g_frac=8, w_frac=8, c_bits=16, round_nearest=True)),
    ("v24f12_g22f8_rnd", FixedPointConfig(v_bits=24, v_frac=12, g_bits=22, g_frac=8, w_frac=8, c_bits=16, round_nearest=True)),
    ("v24f12_g24f10_rnd", FixedPointConfig(v_bits=24, v_frac=12, g_bits=24, g_frac=10, w_frac=8, c_bits=18, round_nearest=True)),
]


def load_conditioning_connectome(npf_dir: Path) -> dict[str, Any]:
    """Load brain_gpu.npz, neuron_meta.npz, nt_conf.npz, and compartments.json.

    Applies the exact disclosed eln8 edits (ELN_NEGATE on the 44 cholinergic
    ALLNs and PN_KC_GAIN = 8 on ALPN->KC edges) in exact integers and asserts
    every edge weight fits signed 13-bit ([-4096, +4095]) with zero clipping.
    """
    b = np.load(npf_dir / "data" / "brain_gpu.npz", allow_pickle=False)
    meta = np.load(npf_dir / "data" / "neuron_meta.npz", allow_pickle=False)
    nt = np.load(npf_dir / "data" / "nt_conf.npz", allow_pickle=False)
    table = json.loads((npf_dir / "learn" / "compartments.json").read_text(encoding="utf-8"))

    n = int(b["n_neurons"])
    ip = b["W_indptr"].astype(np.int64)
    ix = b["W_indices"].astype(np.int32)
    w_raw = b["W_data"]
    w_int = np.rint(w_raw).astype(np.int64)
    if not np.allclose(w_raw, w_int, atol=1e-6):
        raise ValueError("brain_gpu.npz W_data contains non-integer synapse counts")

    cc = meta["cell_class"].astype(str)
    ct = meta["cell_type"].astype(str)
    known_nt = nt["known_nt"].astype(str)

    # Disclosed edit 1: ELN_NEGATE (44 immuno-confirmed cholinergic ALLNs)
    eln_idx = np.flatnonzero((cc == "ALLN") & (known_nt == "acetylcholine")).astype(np.int64)
    assert len(eln_idx) == 44, f"expected 44 eLNs, got {len(eln_idx)}"
    eln_offs = np.concatenate([np.arange(ip[i], ip[i + 1], dtype=np.int64) for i in eln_idx])
    w_int[eln_offs] *= -1

    # Disclosed edit 2: PN_KC_GAIN = 8 (ALPN -> Kenyon_Cell edges)
    pn_rows = np.flatnonzero(cc == "ALPN").astype(np.int64)
    is_kc = cc == "Kenyon_Cell"
    pn_offs = np.concatenate([np.arange(ip[i], ip[i + 1], dtype=np.int64) for i in pn_rows])
    pn_kc_offs = pn_offs[is_kc[ix[pn_offs]]]
    w_int[pn_kc_offs] *= 8

    # Verify signed 13-bit fit with zero clipping
    w_min, w_max = int(w_int.min()), int(w_int.max())
    assert w_min >= -4096 and w_max <= 4095, f"weights [{w_min}, {w_max}] exceed signed 13-bit!"

    # Plastic KC -> MBON edges
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(ip))
    is_mbon = np.isin(ct, list(table["mbon"].keys()))
    plastic_offs = np.flatnonzero(is_kc[rows] & is_mbon[ix]).astype(np.int64)
    kc_e = rows[plastic_offs]
    mb_e = ix[plastic_offs].astype(np.int64)
    val_e = np.array([table["mbon"][ct[i]]["valence"] for i in mb_e])
    is_appr_e = val_e == "approach"
    is_avoid_e = val_e == "avoid"

    dan_idx: dict[str, np.ndarray] = {}
    for v in ("punish", "reward"):
        types = [k for k, r in table["dan"].items() if r["valence"] == v]
        dan_idx[v] = np.flatnonzero(np.isin(ct, types)).astype(np.int64)

    odour_idx = {name: np.flatnonzero(ct == ctype).astype(np.int64) for name, ctype in ODOURS.items()}
    appr_mbons = np.unique(mb_e[is_appr_e])
    avoid_mbons = np.unique(mb_e[is_avoid_e])

    return {
        "n_neurons": n,
        "indptr": ip,
        "indices": ix,
        "weights_int": w_int,
        "w_min": w_min,
        "w_max": w_max,
        "plastic_offsets": plastic_offs,
        "kc_of_edge": kc_e,
        "mbon_of_edge": mb_e,
        "is_approach_edge": is_appr_e,
        "is_avoid_edge": is_avoid_e,
        "punish_dan_idx": dan_idx["punish"],
        "reward_dan_idx": dan_idx["reward"],
        "odour_idx": odour_idx,
        "approach_mbons": appr_mbons,
        "avoid_mbons": avoid_mbons,
    }


def make_plastic(net: dict[str, Any], cfg: FixedPointConfig) -> FixedPointPlastic:
    return FixedPointPlastic.from_arrays(
        cfg=cfg,
        offsets=net["plastic_offsets"],
        kc_of_edge=net["kc_of_edge"],
        mbon_of_edge=net["mbon_of_edge"],
        is_approach_edge=net["is_approach_edge"],
        is_avoid_edge=net["is_avoid_edge"],
        raw_weights=net["weights_int"][net["plastic_offsets"]],
        punish_dan_idx=net["punish_dan_idx"],
        reward_dan_idx=net["reward_dan_idx"],
    )


def build_stim(net: dict[str, Any], odour: str, us: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    cs_idx = net["odour_idx"][odour]
    cs_prob = np.full(len(cs_idx), rate_hz_to_prob_u24(ORN_HZ), dtype=np.uint32)
    if us is None:
        return cs_idx, cs_prob
    dan_idx = net["punish_dan_idx"] if us == "punish" else net["reward_dan_idx"]
    dan_prob = np.full(len(dan_idx), rate_hz_to_prob_u24(DAN_HZ), dtype=np.uint32)
    return np.concatenate([cs_idx, dan_idx]), np.concatenate([cs_prob, dan_prob])


def readout_rates(counts: np.ndarray, net: dict[str, Any]) -> dict[str, float]:
    rates = counts.astype(np.float64) / (T_RUN_MS / 1000.0)
    appr = float(rates[net["approach_mbons"]].mean())
    avoid = float(rates[net["avoid_mbons"]].mean())
    return {
        "approach_hz": appr,
        "avoid_hz": avoid,
        "avoid_index": avoid - appr,
    }


def run_conditioning_arms(
    net: dict[str, Any],
    cfg: FixedPointConfig,
    *,
    arms: list[str],
    seed0: int,
    n_train: int = 30,
    n_probe: int = 5,
    eta: float = 5e-6,
    lam: float = 0.01,
    device: str = "cuda",
    trace_out: Path | None = None,
) -> dict[str, Any]:
    """Run requested conditioning arms on FixedPointBrainGPU and return summary."""
    sim = FixedPointBrainGPU(
        net["n_neurons"], net["indptr"], net["indices"], net["weights_int"], cfg=cfg, device=device
    )
    probes = ("dc2", "d", "da1")
    arm_results: dict[str, Any] = {}
    total_ovf = OverflowCounters()
    saved_traces: dict[str, list[np.ndarray]] = {}

    for arm_name in arms:
        arm = ODOUR_ARMS[arm_name]
        plastic = make_plastic(net, cfg)
        if arm.get("shuffle"):
            plastic.kc_of_edge = np.random.default_rng(seed0 + 12345).permutation(plastic.kc_of_edge)
        sim.set_plastic_weights(plastic.offsets, plastic.signed_g_weights())

        def do_probe(trial_k: int, capture_label: str | None = None) -> dict[str, dict[str, float]]:
            out: dict[str, dict[str, float]] = {}
            for od in probes:
                idx, prob = build_stim(net, od, us=None)
                vals = []
                for j in range(n_probe):
                    rec = bool(trace_out and capture_label and od == "dc2" and j == 0)
                    cnt, ovf, tr = sim.run_trial(
                        idx, prob, seed=seed0 + 1000 * trial_k + j, n_steps=N_STEPS, record_spikes=rec
                    )
                    total_ovf.merge(ovf)
                    if tr is not None:
                        saved_traces[f"{capture_label}_{od}"] = tr
                    vals.append(readout_rates(cnt, net))
                out[od] = {
                    "approach_hz": round(float(np.mean([x["approach_hz"] for x in vals])), 4),
                    "avoid_hz": round(float(np.mean([x["avoid_hz"] for x in vals])), 4),
                    "avoid_index": round(float(np.mean([x["avoid_index"] for x in vals])), 4),
                    "avoid_index_sd": round(float(np.std([x["avoid_index"] for x in vals])), 4),
                }
            return out

        base = do_probe(0, capture_label="baseline" if arm_name == "learn" else None)

        for k in range(1, n_train + 1):
            for od, us in arm["pair"].items():
                idx, prob = build_stim(net, od, us=us)
                rec = bool(trace_out and arm_name == "learn" and od == "dc2" and k == 1)
                cnt, ovf, tr = sim.run_trial(
                    idx, prob, seed=seed0 + 7 * k, n_steps=N_STEPS, record_spikes=rec
                )
                total_ovf.merge(ovf)
                if tr is not None:
                    saved_traces["train_t1_dc2_us"] = tr
                if us is not None:
                    plastic.update_from_counts(
                        cnt, t_run_ms=T_RUN_MS, eta=eta, lam=lam, lesion=arm["lesion"]
                    )
                    sim.set_plastic_weights(plastic.offsets, plastic.signed_g_weights())

        final = do_probe(n_train, capture_label="post" if arm_name == "learn" else None)

        arm_results[arm_name] = {
            od: {
                "baseline_approach_hz": base[od]["approach_hz"],
                "final_approach_hz": final[od]["approach_hz"],
                "baseline_avoid_index": base[od]["avoid_index"],
                "final_avoid_index": final[od]["avoid_index"],
                "delta_hz": round(final[od]["avoid_index"] - base[od]["avoid_index"], 4),
            }
            for od in probes
        }

    if trace_out is not None and saved_traces:
        trace_out.parent.mkdir(parents=True, exist_ok=True)
        packed: dict[str, np.ndarray] = {}
        for label, steps in saved_traces.items():
            lengths = np.array([len(s) for s in steps], dtype=np.int32)
            flat = np.concatenate(steps) if any(len(s) for s in steps) else np.empty(0, dtype=np.int32)
            packed[f"{label}_lengths"] = lengths
            packed[f"{label}_spikes"] = flat
        np.savez_compressed(trace_out, **packed)

    return {
        "seed0": seed0,
        "arms": arm_results,
        "overflows": total_ovf.to_dict(),
    }


def verify_cpu_gpu_bit_exact(net: dict[str, Any], cfg: FixedPointConfig, device: str = "cuda") -> dict[str, Any]:
    """Verify FixedPointBrainCPU and FixedPointBrainGPU are bit-for-bit identical on the full brain."""
    idx, prob = build_stim(net, "dc2", us="punish")
    t0 = time.perf_counter()
    cpu_sim = FixedPointBrainCPU(net["n_neurons"], net["indptr"], net["indices"], net["weights_int"], cfg=cfg)
    cnt_cpu, ovf_cpu, _ = cpu_sim.run_trial(idx, prob, seed=0, n_steps=N_STEPS)
    t_cpu = time.perf_counter() - t0

    t1 = time.perf_counter()
    gpu_sim = FixedPointBrainGPU(
        net["n_neurons"], net["indptr"], net["indices"], net["weights_int"], cfg=cfg, device=device
    )
    cnt_gpu, ovf_gpu, _ = gpu_sim.run_trial(idx, prob, seed=0, n_steps=N_STEPS)
    t_gpu = time.perf_counter() - t1

    mismatches = int(np.count_nonzero(cnt_cpu != cnt_gpu))
    ovf_match = ovf_cpu.to_dict() == ovf_gpu.to_dict()
    assert mismatches == 0 and ovf_match, (
        f"CPU/GPU mismatch: {mismatches} neurons differ; cpu_ovf={ovf_cpu} gpu_ovf={ovf_gpu}"
    )
    return {
        "n_steps": N_STEPS,
        "total_spikes": int(cnt_cpu.sum()),
        "mismatches": mismatches,
        "overflow_counters_match": ovf_match,
        "cpu_s": round(t_cpu, 2),
        "gpu_s": round(t_gpu, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("FLYWIRE_DATA_DIR", "data")),
        help="Root directory containing neuroplasticfly/ (default: $FLYWIRE_DATA_DIR or ./data)",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-sweep", action="store_true", help="Skip bit-width sweep and run 5-seed check only")
    ap.add_argument("--seeds", default="0,1,2,3,4", help="Comma-separated seeds for final multi-seed check")
    ap.add_argument(
        "--chosen",
        default="v22f10_g22f8_rnd",
        choices=[name for name, _ in SWEEP_CANDIDATES],
        help="Candidate bit-width configuration to validate across 5 seeds",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Path for Phase 1 fixed-point summary JSON (default: <data-dir>/ref/phase1_fixed_point.json)",
    )
    ap.add_argument(
        "--trace-out",
        type=Path,
        default=None,
        help="Path to save real odour-trial spike traces NPZ (default: <data-dir>/ref/odour_traces_seed0.npz)",
    )
    args = ap.parse_args(argv)

    data_dir = args.data_dir.expanduser().resolve()
    npf_dir = data_dir / "neuroplasticfly"
    out_json = (args.out_json or (data_dir / "ref" / "phase1_fixed_point.json")).expanduser().resolve()
    trace_out = (args.trace_out or (data_dir / "ref" / "odour_traces_seed0.npz")).expanduser().resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)

    net = load_conditioning_connectome(npf_dir)
    print(
        f"[load] N={net['n_neurons']} edges={len(net['weights_int'])} "
        f"plastic={len(net['plastic_offsets'])} w=[{net['w_min']}, {net['w_max']}] (signed 13-bit OK)",
        flush=True,
    )

    cfg_map = dict(SWEEP_CANDIDATES)
    chosen_cfg = cfg_map[args.chosen]

    print(f"\n=== 1. CPU vs GPU bit-exact check ({args.chosen}, 3000 steps) ===", flush=True)
    exact = verify_cpu_gpu_bit_exact(net, chosen_cfg, device=args.device)
    print(
        f"  PASS: {exact['total_spikes']} spikes, 0/{net['n_neurons']} mismatches "
        f"(CPU {exact['cpu_s']}s, GPU {exact['gpu_s']}s)",
        flush=True,
    )

    sweep_results: list[dict[str, Any]] = []
    if not args.skip_sweep:
        print("\n=== 2. Bit-width sweep (seed 0, learn + lesion) ===", flush=True)
        for name, cfg in SWEEP_CANDIDATES:
            t0 = time.perf_counter()
            res = run_conditioning_arms(
                net, cfg, arms=["learn", "lesion"], seed0=0, device=args.device
            )
            dt = time.perf_counter() - t0
            dc2 = res["arms"]["learn"]["dc2"]["delta_hz"]
            d_unp = res["arms"]["learn"]["d"]["delta_hz"]
            les = res["arms"]["lesion"]["dc2"]["delta_hz"]
            ovf = res["overflows"]
            entry = {
                "name": name,
                "config": cfg.to_dict(),
                "wall_s": round(dt, 1),
                "learn_dc2_delta_hz": dc2,
                "learn_d_delta_hz": d_unp,
                "lesion_dc2_delta_hz": les,
                "overflows": ovf,
            }
            sweep_results.append(entry)
            print(
                f"  {name:20s} | dc2={dc2:+6.2f} d={d_unp:+5.2f} les={les:+5.2f} Hz | "
                f"g_sat={ovf['g_add_sat']} v_sat={ovf['v_update_sat']} "
                f"max|g|={ovf['max_abs_g']/(1<<cfg.g_frac):.1f} "
                f"v=[{ovf['min_v']/(1<<cfg.v_frac):.1f},{ovf['max_v']/(1<<cfg.v_frac):.1f}] ({dt:.1f}s)",
                flush=True,
            )

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    print(f"\n=== 3. Multi-seed 4-arm validation ({args.chosen}, seeds={seeds}) ===", flush=True)
    seed_runs: list[dict[str, Any]] = []
    for s in seeds:
        t0 = time.perf_counter()
        res = run_conditioning_arms(
            net,
            chosen_cfg,
            arms=["learn", "lesion", "shuffle", "reversed"],
            seed0=s,
            device=args.device,
            trace_out=trace_out if s == seeds[0] else None,
        )
        dt = time.perf_counter() - t0
        res["wall_s"] = round(dt, 1)
        seed_runs.append(res)
        a = res["arms"]
        ovf = res["overflows"]
        print(
            f"  seed {s} ({dt:5.1f}s) | learn dc2={a['learn']['dc2']['delta_hz']:+6.2f} "
            f"(d={a['learn']['d']['delta_hz']:+5.2f}) | "
            f"lesion={a['lesion']['dc2']['delta_hz']:+5.2f} | "
            f"shuffle={a['shuffle']['dc2']['delta_hz']:+5.2f} | "
            f"rev d={a['reversed']['d']['delta_hz']:+6.2f} (dc2={a['reversed']['dc2']['delta_hz']:+5.2f}) | "
            f"sat(g/v)={ovf['g_add_sat']}/{ovf['v_update_sat']}",
            flush=True,
        )

    def _stats(arm: str, od: str) -> dict[str, float]:
        vals = [r["arms"][arm][od]["delta_hz"] for r in seed_runs]
        return {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
        }

    aggregate = {
        arm: {od: _stats(arm, od) for od in ("dc2", "d", "da1")}
        for arm in ("learn", "lesion", "shuffle", "reversed")
    }
    total_g_sat = sum(r["overflows"]["g_add_sat"] for r in seed_runs)
    total_v_sat = sum(r["overflows"]["v_update_sat"] for r in seed_runs)
    gate_checks = {
        "cpu_gpu_bit_exact": exact["mismatches"] == 0,
        "zero_g_overflows": total_g_sat == 0,
        "zero_v_overflows": total_v_sat == 0,
        "all_seeds_learn_dc2_ge_8hz": all(r["arms"]["learn"]["dc2"]["delta_hz"] >= 8.0 for r in seed_runs),
        "all_seeds_specificity_ge_4x": all(
            r["arms"]["learn"]["dc2"]["delta_hz"] >= 4.0 * max(abs(r["arms"]["learn"]["d"]["delta_hz"]), 0.1)
            for r in seed_runs
        ),
        "all_seeds_lesion_small": all(abs(r["arms"]["lesion"]["dc2"]["delta_hz"]) <= 2.5 for r in seed_runs),
        "all_seeds_shuffle_small": all(abs(r["arms"]["shuffle"]["dc2"]["delta_hz"]) <= 2.5 for r in seed_runs),
        "all_seeds_reversed_flips": all(
            r["arms"]["reversed"]["d"]["delta_hz"] >= 8.0 and abs(r["arms"]["reversed"]["dc2"]["delta_hz"]) <= 3.0
            for r in seed_runs
        ),
    }

    report = {
        "chosen_name": args.chosen,
        "chosen_config": chosen_cfg.to_dict(),
        "connectome": {
            "n_neurons": net["n_neurons"],
            "n_edges": int(len(net["weights_int"])),
            "n_plastic": int(len(net["plastic_offsets"])),
            "w_min": net["w_min"],
            "w_max": net["w_max"],
        },
        "cpu_gpu_exact": exact,
        "sweep": sweep_results,
        "seeds": seed_runs,
        "aggregate": aggregate,
        "total_g_sat": total_g_sat,
        "total_v_sat": total_v_sat,
        "phase1_integer_gate": {
            "checks": gate_checks,
            "pass": all(gate_checks.values()),
        },
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== Phase 1 Integer Model Aggregate (5 seeds) ===")
    print(f"  learn    dc2: {aggregate['learn']['dc2']['mean']:+.2f} +/- {aggregate['learn']['dc2']['std']:.2f} Hz | d: {aggregate['learn']['d']['mean']:+.2f} +/- {aggregate['learn']['d']['std']:.2f} Hz")
    print(f"  lesion   dc2: {aggregate['lesion']['dc2']['mean']:+.2f} +/- {aggregate['lesion']['dc2']['std']:.2f} Hz")
    print(f"  shuffle  dc2: {aggregate['shuffle']['dc2']['mean']:+.2f} +/- {aggregate['shuffle']['dc2']['std']:.2f} Hz")
    print(f"  reversed d  : {aggregate['reversed']['d']['mean']:+.2f} +/- {aggregate['reversed']['d']['std']:.2f} Hz | dc2: {aggregate['reversed']['dc2']['mean']:+.2f} +/- {aggregate['reversed']['dc2']['std']:.2f} Hz")
    print(f"  overflows   : g_sat={total_g_sat}, v_sat={total_v_sat}")
    print(f"  GATE        : {'PASS' if report['phase1_integer_gate']['pass'] else 'FAIL'} {gate_checks}")
    print(f"Wrote {out_json}")
    return 0 if report["phase1_integer_gate"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
