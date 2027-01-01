"""Phase 4 golden on GPU (bit-identical to CPU): 4 arms x seeds, Phase 1 protocol.

Mirrors tools/phase4_pack.py but runs trials on FixedPointBrainGPU (cuda:1)
with n_train=30 / n_probe=5. Writes the same bundle layout (tables + counts_*.bin
+ meta.json with hashes) so the card verify can consume it unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.fixed_point_model import FixedPointBrainGPU, FixedPointConfig  # noqa: E402
from tools.pack_brain import pack_csr_to_ddr_beats, pack_stim_groups  # noqa: E402
from tools.phase4_pack import (  # noqa: E402
    DAN_HZ, ETA, LAM, N_STEPS, ORN_HZ, ODOUR_ARMS, STIM_GROUPS, T_RUN_MS,
    build_stim, hash_from_trace, load_phase4_tables, pack_dan, pack_pmeta,
    pack_pptr, pack_pw0, plastic_update_punish, readout, run_trial,
    REG_K_DEP, REG_LAM, REG_LEARN_FLAGS, REG_N_PLASTIC, REG_WHASH_LO,
    REG_WHASH_HI, REG_PPTR_ADDR, REG_PPTR_DATA, REG_PMETA_ADDR, REG_PMETA_LO,
    REG_PMETA_HI, REG_PW0_ADDR, REG_PW0_DATA, REG_DAN_ADDR, REG_DAN_DATA,
    REG_DAN_SUM,
)


def run_arm_gpu(t, brain, arm_name, seed0, n_train, n_probe, cfg):
    arm = ODOUR_ARMS[arm_name]
    edges = t["plastic_edges"]
    w_q = np.array([e["w0_q"] for e in edges], dtype=np.int32)
    brain.set_plastic_weights(
        t["plastic_offs"],
        np.array([e["w0_q"] * (-1 if e["sign_neg"] else 1) for e in edges], dtype=np.int64),
    )
    shuffle = bool(arm.get("shuffle"))

    def do_trial(odour, us, seed, tag):
        idx, prob = build_stim(t, odour, us)
        counts, ovf, trace = brain.run_trial(idx, prob, seed=seed, n_steps=N_STEPS,
                                              record_spikes=True)
        assert trace is not None
        return {
            "arm": arm_name, "tag": tag, "odour": odour, "us": us,
            "lesion": arm["lesion"], "shuffle": shuffle, "seed": seed,
            "n_steps": N_STEPS, "total_spikes": int(ovf.total_spikes),
            "spike_hash": hash_from_trace(trace), "g_sat": int(ovf.g_add_sat),
            "v_sat": int(ovf.v_update_sat),
            "counts": np.minimum(np.asarray(counts).astype(np.int64), 0xFFFF).astype(np.uint16),
        }

    trials, summaries = [], {}

    def do_probe(trial_k, phase):
        for od in ("dc2", "d", "da1"):
            vals = []
            for j in range(n_probe):
                r = do_trial(od, None, seed0 + 1000 * trial_k + j, f"{phase}_{od}")
                trials.append(r)
                vals.append(readout(r["counts"], t))
            summaries[f"{phase}_{od}"] = {
                "approach_hz": float(np.mean([x["approach_hz"] for x in vals])),
                "avoid_hz": float(np.mean([x["avoid_hz"] for x in vals])),
                "avoid_index": float(np.mean([x["avoid_index"] for x in vals])),
            }

    do_probe(0, "baseline")
    for k in range(1, n_train + 1):
        for od, us in arm["pair"].items():
            r = do_trial(od, us, seed0 + 7 * k, f"train{k}_{od}")
            trials.append(r)
            if us is not None:
                w_q = plastic_update_punish(
                    edges, w_q, r["counts"].astype(np.int64),
                    t["dan_nids"], arm["lesion"], t["k_dep_q"], t["lam_q"],
                    shuffle=shuffle,
                )
                brain.set_plastic_weights(
                    t["plastic_offs"],
                    np.array([int(w_q[i]) * (-1 if e["sign_neg"] else 1)
                              for i, e in enumerate(edges)], dtype=np.int64),
                )
    do_probe(n_train, "final")
    return {"trials": trials, "probes": summaries}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("FLYWIRE_DATA_DIR", "data")))
    ap.add_argument("--out-dir", type=Path, default=Path("data/phase4_bundle"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n-train", type=int, default=30)
    ap.add_argument("--n-probe", type=int, default=5)
    ap.add_argument("--arms", default="learn,lesion,shuffle,reversed")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading Phase 4 tables from {args.data_dir} ...")
    t = load_phase4_tables(args.data_dir)
    edges = t["plastic_edges"]
    print(f"  N={t['n_neurons']:,}, static={len(t['static_indices']):,}, "
          f"plastic={len(edges):,}, k_dep_q={t['k_dep_q']}, lam_q={t['lam_q']}")

    csr_ptr, ddr_words = pack_csr_to_ddr_beats(
        t["n_neurons"], t["static_indptr"], t["static_indices"], t["static_weights"])
    (args.out_dir / "csr_ptr.bin").write_bytes(csr_ptr.tobytes())
    (args.out_dir / "ddr_edges.bin").write_bytes(ddr_words.tobytes())
    (args.out_dir / "stim_rows.bin").write_bytes(pack_stim_groups(t["n_neurons"], t["stim_grp"]).tobytes())
    (args.out_dir / "pptr.bin").write_bytes(pack_pptr(t["pptr"]).tobytes())
    (args.out_dir / "pmeta.bin").write_bytes(pack_pmeta(edges).tobytes())
    (args.out_dir / "pw0.bin").write_bytes(pack_pw0(edges).tobytes())
    (args.out_dir / "dan.bin").write_bytes(pack_dan(t["dan_nids"]).tobytes())
    print(f"  packed: {len(ddr_words) // 16:,} beats ({ddr_words.nbytes / 1e6:.2f} MB)")

    meta = {
        "n_neurons": t["n_neurons"], "n_static_edges": int(len(t["static_indices"])),
        "n_plastic_edges": len(edges), "total_beats": len(ddr_words) // 16,
        "ddr_bytes": int(ddr_words.nbytes), "k_dep_q": t["k_dep_q"], "lam_q": t["lam_q"],
        "eta": ETA, "lam": LAM, "t_run_ms": T_RUN_MS, "orn_hz": ORN_HZ, "dan_hz": DAN_HZ,
        "n_steps": N_STEPS, "dan_nids": t["dan_nids"], "dan_reward_nids": t["dan_reward"],
        "odour_idx": t["odour_idx"], "approach_mbons": t["approach_mbons"],
        "avoid_mbons": t["avoid_mbons"], "stim_groups": STIM_GROUPS,
        "registers": {
            "K_DEP": REG_K_DEP, "LAM": REG_LAM, "LEARN_FLAGS": REG_LEARN_FLAGS,
            "N_PLASTIC": REG_N_PLASTIC, "WHASH_LO": REG_WHASH_LO, "WHASH_HI": REG_WHASH_HI,
            "PPTR_ADDR": REG_PPTR_ADDR, "PPTR_DATA": REG_PPTR_DATA,
            "PMETA_ADDR": REG_PMETA_ADDR, "PMETA_LO": REG_PMETA_LO, "PMETA_HI": REG_PMETA_HI,
            "PW0_ADDR": REG_PW0_ADDR, "PW0_DATA": REG_PW0_DATA,
            "DAN_ADDR": REG_DAN_ADDR, "DAN_DATA": REG_DAN_DATA, "DAN_SUM": REG_DAN_SUM,
        },
    }
    brain = FixedPointBrainGPU(t["n_neurons"], t["full_indptr"], t["full_indices"],
                               t["full_weights"], cfg=FixedPointConfig(), device=args.device)
    golden = {}
    for seed0 in [int(s) for s in args.seeds.split(",")]:
        for arm_name in [a.strip() for a in args.arms.split(",") if a.strip()]:
            print(f"  golden: arm={arm_name} seed0={seed0} ...")
            res = run_arm_gpu(t, brain, arm_name, seed0, args.n_train, args.n_probe, FixedPointConfig())
            golden[f"{arm_name}_s{seed0}"] = {
                "probes": res["probes"],
                "trials": [{k: v for k, v in r.items() if k != "counts"} |
                           {"spike_hash": f"0x{r['spike_hash']:016x}"} for r in res["trials"]],
            }
            for r in res["trials"]:
                (args.out_dir / f"counts_{arm_name}_s{seed0}_{r['tag']}.bin").write_bytes(r["counts"].tobytes())
            d = res["probes"]
            print(f"    {arm_name}: dc2 {d['baseline_dc2']['avoid_index']:+.3f} -> "
                  f"{d['final_dc2']['avoid_index']:+.3f} | d {d['baseline_d']['avoid_index']:+.3f} -> "
                  f"{d['final_d']['avoid_index']:+.3f} | da1 {d['baseline_da1']['avoid_index']:+.3f} -> "
                  f"{d['final_da1']['avoid_index']:+.3f}")
    meta["golden"] = golden
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {args.out_dir}/meta.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
