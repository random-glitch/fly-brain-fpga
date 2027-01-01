#!/usr/bin/env python3
"""Phase 4 packer: split the FlyWire v783 connectome into a static DDR3 CSR plus the
on-chip KC->MBON plastic table, and compute bit-exact golden trial vectors for the
4-arm conditioning protocol (learn / lesion / shuffle / reversed).

Static CSR = full parquet CSR with the disclosed eln8 edits (ELN_NEGATE on the 44
cholinergic ALLNs, PN_KC_GAIN = 8 on ALPN->KC edges) minus the 18,674 plastic KC->MBON
edges (identified in the thresholded flypoke connectome, mapped into parquet index
space). Weak KC->MBON edges of 1-4 synapses stay static.

Plastic table (M20K in fly_brain_engine.sv):
  pptr[nid] = (count << 15) | base          (per presynaptic KC neuron)
  pmeta[i]  = {is_appr[55], sign_neg[54], kc_shuf_nid[53:36], kc_nid[35:18], dst_nid[17:0]}
  pw0[i]    = |w| << 8                        (Q.8 baseline magnitude)
  dan[i]    = 12 PPL1 punish DAN neuron ids (parquet space)

LEARN rule (punish-only, mirrors the Phase 2 slice engine verified on silicon):
  dan_sum over the 12 punish DANs; approach edges depress by
  dep = round_shift(kc_cnt * dan_sum * w0_q * k_dep_q, 30), clipped to
  [0.1*w0, w0]; all edges then recover rec = round_shift((w0 - w)*lam_q, 16).
  eta = 5e-6, lam = 0.01, t_run = 300 ms -> k_dep_q = 4971, lam_q = 655.

Stimulus groups (host CFG_STIM_PROB[1..5]):
  1 = ORN_DC2 (80 Hz), 2 = ORN_D (80 Hz), 3 = ORN_DA1 (80 Hz),
  4 = punish DANs (100 Hz), 5 = reward DANs (100 Hz).
"""

from __future__ import annotations

import argparse
import json
import os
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
from tools.pack_brain import (  # noqa: E402
    load_flywire_v783_csr,
    pack_csr_to_ddr_beats,
    pack_stim_groups,
)
from tools.phase2_vectors import HASH_INIT, arx_hash_step  # noqa: E402

# fly_brain_host Phase 4 register byte offsets
REG_K_DEP         = 0x0074
REG_LAM           = 0x0078
REG_LEARN_FLAGS   = 0x007C
REG_N_PLASTIC     = 0x00B4
REG_WHASH_LO      = 0x00B8
REG_WHASH_HI      = 0x00BC
REG_PPTR_ADDR     = 0x00C0
REG_PPTR_DATA     = 0x00C4
REG_PMETA_ADDR    = 0x00C8
REG_PMETA_LO      = 0x00CC
REG_PMETA_HI      = 0x00D0
REG_PW0_ADDR      = 0x00D4
REG_PW0_DATA      = 0x00D8
REG_DAN_ADDR      = 0x00DC
REG_DAN_DATA      = 0x00E0
REG_DAN_SUM       = 0x00E4

ORN_HZ = 80.0
DAN_HZ = 100.0
T_RUN_MS = 300.0
N_STEPS = 3000
ETA = 5e-6
LAM = 0.01
N_DAN = 12
K_DEP_Q = int(round(ETA / (0.3 * 0.3 * N_DAN) * (1 << 30)))  # 4971
LAM_Q = int(round(LAM * 65536))  # 655

ODOURS = {"dc2": "ORN_DC2", "d": "ORN_D", "da1": "ORN_DA1"}
ODOUR_ARMS = {
    "learn":    {"lesion": "none", "pair": {"dc2": "punish", "d": None}},
    "lesion":   {"lesion": "all",  "pair": {"dc2": "punish", "d": None}},
    "shuffle":  {"lesion": "none", "pair": {"dc2": "punish", "d": None}, "shuffle": True},
    "reversed": {"lesion": "none", "pair": {"dc2": None, "d": "punish"}},
}
STIM_GROUPS = {"dc2": 1, "d": 2, "da1": 3, "punish": 4, "reward": 5}


def load_phase4_tables(data_dir: Path) -> dict[str, Any]:
    """Load the parquet CSR + flypoke metadata; return static CSR and plastic table."""
    import pandas as pd

    # --- Parquet CSR (138,639 neurons, 15,091,983 edges) ---
    n, indptr, indices, weights, _, _ = load_flywire_v783_csr(data_dir)
    weights = weights.astype(np.int64)

    # --- flypoke index -> parquet index mapping (sorted root_id order) ---
    comp = pd.read_csv(data_dir / "Drosophila_brain_model" / "Completeness_783.csv", index_col=0)
    flyids = comp.index.to_numpy(dtype=np.int64)
    flyid_to_parquet = {int(fid): i for i, fid in enumerate(flyids)}
    root_ids = np.load(data_dir / "neuroplasticfly" / "data" / "root_ids_sorted.npy")
    flypoke_to_parquet = np.array(
        [flyid_to_parquet.get(int(r), -1) for r in root_ids], dtype=np.int64
    )

    b = np.load(data_dir / "neuroplasticfly" / "data" / "brain_gpu.npz", allow_pickle=False)
    meta = np.load(data_dir / "neuroplasticfly" / "data" / "neuron_meta.npz", allow_pickle=False)
    nt = np.load(data_dir / "neuroplasticfly" / "data" / "nt_conf.npz", allow_pickle=False)
    table = json.loads((data_dir / "neuroplasticfly" / "learn" / "compartments.json").read_text())

    cc = meta["cell_class"].astype(str)
    ct = meta["cell_type"].astype(str)
    known_nt = nt["known_nt"].astype(str)

    # Per-neuron classes in parquet space (via flypoke mapping)
    cc_p = np.array(["" for _ in range(n)], dtype=object)
    ct_p = np.array(["" for _ in range(n)], dtype=object)
    mapped = flypoke_to_parquet >= 0
    cc_p[flypoke_to_parquet[mapped]] = cc[mapped]
    ct_p[flypoke_to_parquet[mapped]] = ct[mapped]

    # --- eln8 edits (applied to the parquet CSR) ---
    eln_idx = np.flatnonzero((cc == "ALLN") & (known_nt == "acetylcholine"))
    assert len(eln_idx) == 44, f"expected 44 eLNs, got {len(eln_idx)}"
    eln_parquet = np.sort(flypoke_to_parquet[eln_idx])
    assert np.all(eln_parquet >= 0)
    eln_offs = np.concatenate([np.arange(indptr[i], indptr[i + 1]) for i in eln_parquet])
    weights[eln_offs] *= -1

    pn_rows = np.flatnonzero(cc_p == "ALPN")
    is_kc_p = cc_p == "Kenyon_Cell"
    pn_offs = np.concatenate([np.arange(indptr[i], indptr[i + 1]) for i in pn_rows])
    pn_kc_offs = pn_offs[is_kc_p[indices[pn_offs]]]
    weights[pn_kc_offs] *= 8

    wmin, wmax = int(weights.min()), int(weights.max())
    assert wmin >= -4096 and wmax <= 4095, f"weights [{wmin}, {wmax}] exceed signed int13"

    # --- Plastic KC->MBON edges (identified in flypoke space, mapped to parquet) ---
    ipf = b["W_indptr"].astype(np.int64)
    ixf = b["W_indices"].astype(np.int64)
    rows_f = np.repeat(np.arange(len(ipf) - 1), np.diff(ipf))
    is_mbon = np.isin(ct, list(table["mbon"].keys()))
    plastic_offs_f = np.flatnonzero((cc[rows_f] == "Kenyon_Cell") & is_mbon[ixf])
    kc_f, mb_f = rows_f[plastic_offs_f], ixf[plastic_offs_f]
    kc_p = flypoke_to_parquet[kc_f]
    mb_p = flypoke_to_parquet[mb_f]
    assert np.all(kc_p >= 0) and np.all(mb_p >= 0), "plastic endpoint outside parquet set"
    val_e = np.array([table["mbon"][ct[i]]["valence"] for i in mb_f])
    is_appr = val_e == "approach"

    # Parquet CSR offset for each (pre, post) pair (no duplicates in the parquet CSR)
    pair_to_off = {}
    pre_all = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    for off, (pre, post) in enumerate(zip(pre_all, indices)):
        pair_to_off[(int(pre), int(post))] = off
    plastic_offs = np.array([pair_to_off[(int(k), int(m))] for k, m in zip(kc_p, mb_p)], dtype=np.int64)

    # --- DAN / odour neuron sets (parquet space) ---
    dan_types = {v: [k for k, r in table["dan"].items() if r["valence"] == v] for v in ("punish", "reward")}
    dan_parquet = {
        v: np.sort(flypoke_to_parquet[np.flatnonzero(np.isin(ct, types))])
        for v, types in dan_types.items()
    }
    assert len(dan_parquet["punish"]) == 12, f"punish DANs: {len(dan_parquet['punish'])}"
    odour_parquet = {
        name: np.sort(flypoke_to_parquet[np.flatnonzero(ct == ctype)])
        for name, ctype in ODOURS.items()
    }

    # --- Static CSR: full CSR minus plastic edges ---
    is_plastic = np.zeros(len(weights), dtype=bool)
    is_plastic[plastic_offs] = True
    keep = ~is_plastic
    static_indices = indices[keep]
    static_weights = weights[keep].astype(np.int32)
    static_counts = np.bincount(pre_all[keep], minlength=n)
    static_indptr = np.zeros(n + 1, dtype=np.int64)
    static_indptr[1:] = np.cumsum(static_counts)

    # --- Plastic table, grouped by presynaptic KC (ascending dst) ---
    order = np.lexsort((mb_p, kc_p))
    kc_s, mb_s, appr_s, offs_s = kc_p[order], mb_p[order], is_appr[order], plastic_offs[order]
    w_plastic = weights[offs_s]
    sign_neg = w_plastic < 0
    w0_q = (np.abs(w_plastic) << 8).astype(np.int64)

    # Fixed shuffle permutation of KC nids (rng 12345, mirrors Phase 2 slice)
    perm = np.random.default_rng(12345).permutation(len(kc_s))
    kc_shuf = kc_s[perm]

    edges: list[dict[str, Any]] = []
    for i in range(len(kc_s)):
        edges.append({
            "kc": int(kc_s[i]),
            "dst": int(mb_s[i]),
            "is_appr": bool(appr_s[i]),
            "sign_neg": bool(sign_neg[i]),
            "kc_shuf": int(kc_shuf[i]),
            "w0_q": int(w0_q[i]),
        })

    # pptr per neuron: (count << 15) | base
    pptr = np.zeros(n, dtype=np.uint32)
    base = 0
    for nid in range(n):
        cnt = int((kc_s == nid).sum())
        if cnt:
            pptr[nid] = np.uint32((cnt << 15) | base)
            base += cnt
    assert base == len(edges), f"pptr base {base} != n_plastic {len(edges)}"

    # Stimulus groups (uint8 per neuron)
    stim_grp = np.zeros(n, dtype=np.uint8)
    for name, gid in STIM_GROUPS.items():
        if name in odour_parquet:
            stim_grp[odour_parquet[name]] = gid
        else:
            stim_grp[dan_parquet[name]] = gid

    mbon_types = list(table["mbon"].keys())
    approach_mbons = np.sort(flypoke_to_parquet[np.flatnonzero(np.isin(ct, [k for k in mbon_types if table["mbon"][k]["valence"] == "approach"]))])
    avoid_mbons = np.sort(flypoke_to_parquet[np.flatnonzero(np.isin(ct, [k for k in mbon_types if table["mbon"][k]["valence"] == "avoid"]))])

    return {
        "n_neurons": n,
        "static_indptr": static_indptr,
        "static_indices": static_indices,
        "static_weights": static_weights,
        # Full CSR (with plastic edges at their original offsets) for the golden model
        "full_indptr": indptr,
        "full_indices": indices,
        "full_weights": weights,
        "plastic_offs": plastic_offs,
        "plastic_edges": edges,
        "pptr": pptr,
        "dan_nids": [int(x) for x in dan_parquet["punish"]],
        "dan_reward": [int(x) for x in dan_parquet["reward"]],
        "odour_idx": {k: [int(x) for x in v] for k, v in odour_parquet.items()},
        "stim_grp": stim_grp,
        "approach_mbons": [int(x) for x in approach_mbons],
        "avoid_mbons": [int(x) for x in avoid_mbons],
        "k_dep_q": K_DEP_Q,
        "lam_q": LAM_Q,
    }


def pack_pptr(pptr: np.ndarray) -> np.ndarray:
    return pptr.astype(np.uint32)


def pack_pmeta(edges: list[dict[str, Any]]) -> np.ndarray:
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


def pack_pw0(edges: list[dict[str, Any]]) -> np.ndarray:
    return np.array([e["w0_q"] for e in edges], dtype=np.uint32)


def pack_dan(dan_nids: list[int]) -> np.ndarray:
    return np.array(dan_nids, dtype=np.uint32)


def plastic_update_punish(
    edges: list[dict[str, Any]],
    w_q: np.ndarray,
    counts: np.ndarray,
    dan_nids: list[int],
    lesion: str,
    k_dep_q: int,
    lam_q: int,
    shuffle: bool = False,
) -> np.ndarray:
    """Punish-only LEARN update mirroring the RTL LEARN FSM exactly (int64)."""
    dan_sum = int(counts[np.asarray(dan_nids, dtype=np.int64)].sum())
    w0 = np.array([e["w0_q"] for e in edges], dtype=np.int64)
    kc_key = "kc_shuf" if shuffle else "kc"
    kc_cnt = counts[np.array([e[kc_key] for e in edges], dtype=np.int64)].astype(np.int64)
    w_new = w_q.astype(np.int64).copy()
    if lesion not in ("punish", "all") and dan_sum > 0:
        sel = np.array([e["is_appr"] for e in edges], dtype=bool)
        dep = (kc_cnt[sel] * dan_sum * w0[sel] * k_dep_q + (1 << 29)) >> 30
        w_new[sel] = np.clip(w_q[sel].astype(np.int64) - dep, (w0[sel] * 6554 + 32768) >> 16, w0[sel])
    w_min_q = (w0 * 6554 + 32768) >> 16
    w_new = np.clip(w_new, w_min_q, w0)
    rec = ((w0 - w_new) * lam_q + 32768) >> 16
    return (w_new + rec).astype(np.int32)


def hash_from_trace(trace: list[np.ndarray]) -> int:
    h = HASH_INIT
    for step, fired in enumerate(trace):
        if fired.size:
            nids = fired.astype(np.int64)
            rows = nids >> 4
            lanes = nids & 15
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
    return h


def run_trial(brain: FixedPointBrainCPU, stim_idx: np.ndarray, stim_prob: np.ndarray, seed: int) -> dict[str, Any]:
    counts, ovf, trace = brain.run_trial(stim_idx, stim_prob, seed=seed, n_steps=N_STEPS, record_spikes=True)
    assert trace is not None
    return {
        "seed": seed,
        "total_spikes": int(ovf.total_spikes),
        "spike_hash": hash_from_trace(trace),
        "g_sat": int(ovf.g_add_sat),
        "v_sat": int(ovf.v_update_sat),
        "counts": np.minimum(counts.astype(np.int64), 0xFFFF).astype(np.uint16),
    }


def build_stim(t: dict[str, Any], odour: str, us: str | None) -> tuple[np.ndarray, np.ndarray]:
    idx = list(t["odour_idx"][odour])
    prob = np.full(len(idx), rate_hz_to_prob_u24(ORN_HZ), dtype=np.uint32)
    if us is not None:
        dan_idx = t["dan_nids"] if us == "punish" else t["dan_reward"]
        idx = idx + list(dan_idx)
        prob = np.concatenate([prob, np.full(len(dan_idx), rate_hz_to_prob_u24(DAN_HZ), dtype=np.uint32)])
    return np.asarray(idx, dtype=np.int64), prob


def readout(counts: np.ndarray, t: dict[str, Any]) -> dict[str, float]:
    rates = counts.astype(np.float64) / (T_RUN_MS / 1000.0)
    appr = float(rates[t["approach_mbons"]].mean())
    avoid = float(rates[t["avoid_mbons"]].mean())
    return {"approach_hz": appr, "avoid_hz": avoid, "avoid_index": avoid - appr}


def run_phase4_arm(
    t: dict[str, Any],
    brain: FixedPointBrainCPU,
    arm_name: str,
    seed0: int,
    n_train: int,
    n_probe: int,
    cfg: FixedPointConfig,
) -> dict[str, Any]:
    """Run one conditioning arm; returns the trial list + probe summaries."""
    arm = ODOUR_ARMS[arm_name]
    edges = t["plastic_edges"]
    w_q = np.array([e["w0_q"] for e in edges], dtype=np.int32)
    brain.set_plastic_weights(
        t["plastic_offs"],
        np.array([e["w0_q"] * (-1 if e["sign_neg"] else 1) for e in edges], dtype=np.int64),
    )
    shuffle = bool(arm.get("shuffle"))

    def do_trial(odour: str, us: str | None, seed: int, tag: str) -> dict[str, Any]:
        idx, prob = build_stim(t, odour, us)
        r = run_trial(brain, idx, prob, seed)
        r["arm"] = arm_name
        r["tag"] = tag
        r["odour"] = odour
        r["us"] = us
        r["lesion"] = arm["lesion"]
        r["shuffle"] = shuffle
        return r

    trials: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, float]] = {}

    def do_probe(trial_k: int, phase: str) -> None:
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
                    np.array(
                        [int(w_q[i]) * (-1 if e["sign_neg"] else 1) for i, e in enumerate(edges)],
                        dtype=np.int64,
                    ),
                )
    do_probe(n_train, "final")
    return {"trials": trials, "probes": summaries}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("FLYWIRE_DATA_DIR", "data")))
    ap.add_argument("--out-dir", type=Path, default=Path("data/phase4_bundle"))
    ap.add_argument("--seeds", default="0", help="Comma-separated seed0 values")
    ap.add_argument("--n-train", type=int, default=10)
    ap.add_argument("--n-probe", type=int, default=1)
    ap.add_argument("--arms", default="learn,lesion,shuffle,reversed")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading Phase 4 tables from {args.data_dir} ...")
    t = load_phase4_tables(args.data_dir)
    edges = t["plastic_edges"]
    print(
        f"  N={t['n_neurons']:,}, static edges={len(t['static_indices']):,}, "
        f"plastic edges={len(edges):,}, punish DANs={len(t['dan_nids'])}, "
        f"k_dep_q={t['k_dep_q']}, lam_q={t['lam_q']}"
    )

    csr_ptr, ddr_words = pack_csr_to_ddr_beats(
        t["n_neurons"], t["static_indptr"], t["static_indices"], t["static_weights"]
    )
    stim_rows = pack_stim_groups(t["n_neurons"], t["stim_grp"])
    pptr = pack_pptr(t["pptr"])
    pmeta = pack_pmeta(edges)
    pw0 = pack_pw0(edges)
    dan = pack_dan(t["dan_nids"])
    (args.out_dir / "csr_ptr.bin").write_bytes(csr_ptr.tobytes())
    (args.out_dir / "ddr_edges.bin").write_bytes(ddr_words.tobytes())
    (args.out_dir / "stim_rows.bin").write_bytes(stim_rows.tobytes())
    (args.out_dir / "pptr.bin").write_bytes(pptr.tobytes())
    (args.out_dir / "pmeta.bin").write_bytes(pmeta.tobytes())
    (args.out_dir / "pw0.bin").write_bytes(pw0.tobytes())
    (args.out_dir / "dan.bin").write_bytes(dan.tobytes())
    print(
        f"  packed: {len(ddr_words) // 16:,} DDR3 beats ({ddr_words.nbytes / 1e6:.2f} MB), "
        f"pptr={len(pptr):,}, pmeta={len(pmeta):,}, pw0={len(pw0):,}, dan={len(dan)}"
    )

    meta: dict[str, Any] = {
        "n_neurons": t["n_neurons"],
        "n_static_edges": int(len(t["static_indices"])),
        "n_plastic_edges": len(edges),
        "total_beats": len(ddr_words) // 16,
        "ddr_bytes": int(ddr_words.nbytes),
        "n_stim_rows": int(len(stim_rows)),
        "k_dep_q": t["k_dep_q"],
        "lam_q": t["lam_q"],
        "eta": ETA,
        "lam": LAM,
        "t_run_ms": T_RUN_MS,
        "orn_hz": ORN_HZ,
        "dan_hz": DAN_HZ,
        "n_steps": N_STEPS,
        "dan_nids": t["dan_nids"],
        "dan_reward_nids": t["dan_reward"],
        "odour_idx": t["odour_idx"],
        "approach_mbons": t["approach_mbons"],
        "avoid_mbons": t["avoid_mbons"],
        "stim_groups": STIM_GROUPS,
        "registers": {
            "K_DEP": REG_K_DEP, "LAM": REG_LAM, "LEARN_FLAGS": REG_LEARN_FLAGS,
            "N_PLASTIC": REG_N_PLASTIC, "WHASH_LO": REG_WHASH_LO, "WHASH_HI": REG_WHASH_HI,
            "PPTR_ADDR": REG_PPTR_ADDR, "PPTR_DATA": REG_PPTR_DATA,
            "PMETA_ADDR": REG_PMETA_ADDR, "PMETA_LO": REG_PMETA_LO, "PMETA_HI": REG_PMETA_HI,
            "PW0_ADDR": REG_PW0_ADDR, "PW0_DATA": REG_PW0_DATA,
            "DAN_ADDR": REG_DAN_ADDR, "DAN_DATA": REG_DAN_DATA, "DAN_SUM": REG_DAN_SUM,
        },
    }

    seeds = [int(s) for s in args.seeds.split(",")]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    cfg = FixedPointConfig()
    brain = FixedPointBrainCPU(
        t["n_neurons"], t["full_indptr"], t["full_indices"], t["full_weights"], cfg=cfg
    )
    golden: dict[str, Any] = {}
    for seed0 in seeds:
        for arm_name in arms:
            print(f"  golden: arm={arm_name} seed0={seed0} (n_train={args.n_train}, n_probe={args.n_probe}) ...")
            res = run_phase4_arm(t, brain, arm_name, seed0, args.n_train, args.n_probe, cfg)
            golden[f"{arm_name}_s{seed0}"] = {
                "probes": res["probes"],
                "trials": [
                    {
                        "arm": r["arm"], "tag": r["tag"], "odour": r["odour"], "us": r["us"],
                        "lesion": r["lesion"], "shuffle": r["shuffle"], "seed": r["seed"],
                        "n_steps": N_STEPS,
                        "total_spikes": r["total_spikes"],
                        "spike_hash": f"0x{r['spike_hash']:016x}",
                        "g_sat": r["g_sat"], "v_sat": r["v_sat"],
                    }
                    for r in res["trials"]
                ],
            }
            for r in res["trials"]:
                (args.out_dir / f"counts_{arm_name}_s{seed0}_{r['tag']}.bin").write_bytes(r["counts"].tobytes())
            d = res["probes"]
            print(
                f"    {arm_name}: baseline dc2 avoid_idx={d['baseline_dc2']['avoid_index']:.3f} "
                f"-> final {d['final_dc2']['avoid_index']:.3f} | "
                f"d: {d['baseline_d']['avoid_index']:.3f} -> {d['final_d']['avoid_index']:.3f}"
            )
    meta["golden"] = golden
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {args.out_dir}/meta.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
