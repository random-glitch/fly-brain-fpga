#!/usr/bin/env python3
"""Generate sequential conditioning arms without changing the 1,800-trial bundle.

Each stage trains one odour+punish pair 30 times, with LEARN after every
pairing.  The three odours are probed five times at baseline, after stage 1,
and after stage 2.  Plastic weights are retained between stages; FORGET is
only issued by the card driver at an independent arm/seed boundary.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from sim.fixed_point_model import FixedPointBrainCPU, FixedPointConfig
from tools.phase4_pack import (
    DAN_HZ,
    N_STEPS,
    ORN_HZ,
    T_RUN_MS,
    build_stim,
    load_phase4_tables,
    plastic_update_punish,
    readout,
    run_trial,
)

SEQUENTIAL_ARMS = {
    "dc2_then_d": (("dc2", "punish"), ("d", "punish")),
    "d_then_dc2": (("d", "punish"), ("dc2", "punish")),
}


def run_sequential_arm(
    t: dict[str, Any],
    brain: FixedPointBrainCPU,
    arm_name: str,
    seed0: int,
    n_probe: int,
    n_train: int = 30,
) -> dict[str, Any]:
    """Run baseline, stage-1, and stage-2 probes with no inter-stage FORGET."""
    if n_train < 1 or n_probe < 1:
        raise ValueError("n_train and n_probe must both be positive")
    edges = t["plastic_edges"]
    w_q = np.array([e["w0_q"] for e in edges], dtype=np.int32)
    brain.set_plastic_weights(
        t["plastic_offs"],
        np.array(
            [e["w0_q"] * (-1 if e["sign_neg"] else 1) for e in edges], dtype=np.int64
        ),
    )
    trials: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, float]] = {}

    def do_trial(odour: str, us: str | None, seed: int, tag: str) -> dict[str, Any]:
        idx, prob = build_stim(t, odour, us)
        r = run_trial(brain, idx, prob, seed)
        r.update({"arm": arm_name, "tag": tag, "odour": odour, "us": us,
                  "lesion": "none", "shuffle": False})
        return r

    def do_probe(phase: str, trial_k: int) -> None:
        for od in ("dc2", "d", "da1"):
            vals = []
            for j in range(n_probe):
                tag = f"{phase}_{od}_j{j}"
                r = do_trial(od, None, seed0 + 1000 * trial_k + j, tag)
                trials.append(r)
                vals.append(readout(r["counts"], t))
            summaries[f"{phase}_{od}"] = {
                "approach_hz": float(np.mean([x["approach_hz"] for x in vals])),
                "avoid_hz": float(np.mean([x["avoid_hz"] for x in vals])),
                "avoid_index": float(np.mean([x["avoid_index"] for x in vals])),
            }

    do_probe("baseline", 0)
    pair_k = 0
    for stage, (od, us) in enumerate(SEQUENTIAL_ARMS[arm_name], start=1):
        for _ in range(n_train):
            pair_k += 1
            r = do_trial(od, us, seed0 + 7 * pair_k, f"train{pair_k}_{od}")
            trials.append(r)
            # This is the only weight update between stages.  In particular, do
            # not call set_plastic_weights(w0) here: that would be a FORGET.
            w_q = plastic_update_punish(
                edges, w_q, r["counts"].astype(np.int64), t["dan_nids"],
                "none", t["k_dep_q"], t["lam_q"], shuffle=False,
            )
            brain.set_plastic_weights(
                t["plastic_offs"],
                np.array(
                    [int(w_q[i]) * (-1 if e["sign_neg"] else 1) for i, e in enumerate(edges)],
                    dtype=np.int64,
                ),
            )
        do_probe(f"stage{stage}", stage)
    return {"trials": trials, "probes": summaries, "final_w_q": w_q}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("FLYWIRE_DATA_DIR", "data")))
    ap.add_argument("--bundle", type=Path, default=Path("data/phase4_bundle"))
    ap.add_argument("--seeds", default="0,1,2,3,4", help="Comma-separated seed0 values")
    ap.add_argument("--n-train", type=int, default=30, help="Pairings per smell per stage")
    ap.add_argument("--n-probe", type=int, default=5, help="Probes per odour per stage")
    args = ap.parse_args(argv)

    args.bundle.mkdir(parents=True, exist_ok=True)
    print(f"Loading Phase 4 tables from {args.data_dir} ...")
    t = load_phase4_tables(args.data_dir)
    brain = FixedPointBrainCPU(
        t["n_neurons"], t["full_indptr"], t["full_indices"], t["full_weights"],
        cfg=FixedPointConfig(),
    )
    seeds = [int(s) for s in args.seeds.split(",")]
    golden: dict[str, Any] = {}
    lines: list[str] = []

    # Seed-specific card arm labels make each seed a FORGET boundary.  The two
    # stages within one label share the arm name, so there is no inter-stage
    # FORGET; the next seed or order gets a fresh arm.
    for seed0 in seeds:
        for arm_name in SEQUENTIAL_ARMS:
            print(f"  sequential golden: arm={arm_name} seed0={seed0} "
                  f"(n_train={args.n_train}, n_probe={args.n_probe}) ...")
            res = run_sequential_arm(
                t, brain, arm_name, seed0, args.n_probe, args.n_train
            )
            key = f"{arm_name}_s{seed0}"
            golden[key] = {
                "probes": res["probes"],
                "trials": [
                    {
                        "arm": r["arm"], "tag": r["tag"], "odour": r["odour"],
                        "us": r["us"], "lesion": r["lesion"], "shuffle": r["shuffle"],
                        "seed": r["seed"], "n_steps": N_STEPS,
                        "total_spikes": r["total_spikes"],
                        "spike_hash": f"0x{r['spike_hash']:016x}",
                        "g_sat": r["g_sat"], "v_sat": r["v_sat"],
                    }
                    for r in res["trials"]
                ],
            }
            for r in res["trials"]:
                counts_name = f"counts_seq_{arm_name}_s{seed0}_{r['tag']}.bin"
                (args.bundle / counts_name).write_bytes(r["counts"].tobytes())
                card_arm = f"{r['arm']}_s{seed0}"
                lines.append(
                    f"{card_arm} {r['tag']} {r['odour']} {r['us'] or '-'} "
                    f"{r['lesion']} {1 if r['shuffle'] else 0} {r['seed']} "
                    f"{r['total_spikes']} 0x{r['spike_hash']:016x} "
                    f"{r['g_sat']} {r['v_sat']} {counts_name}"
                )
            d = res["probes"]
            for phase in ("baseline", "stage1", "stage2"):
                print(
                    f"    {arm_name} {phase}: "
                    + " | ".join(
                        f"{od} avoid_idx={d[f'{phase}_{od}']['avoid_index']:.3f}"
                        for od in ("dc2", "d", "da1")
                    )
                )

    meta = {
        "protocol": f"baseline probes; {args.n_train} pairings per smell with LEARN after each; probes after each stage; no FORGET between stages",
        "arms": SEQUENTIAL_ARMS,
        "seeds": seeds,
        "n_train_per_stage": args.n_train,
        "n_probe_per_odour_per_stage": args.n_probe,
        "n_steps": N_STEPS,
        "t_run_ms": T_RUN_MS,
        "orn_hz": ORN_HZ,
        "dan_hz": DAN_HZ,
        "golden": golden,
    }
    (args.bundle / "seq_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (args.bundle / "seq_trials.txt").write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} sequential trials -> {args.bundle}/seq_trials.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
