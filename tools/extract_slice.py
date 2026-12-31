#!/usr/bin/env python3
"""Extract a real 1,000-neuron FlyWire v783 olfactory-learning microcircuit for Phase 2.

Selects 1,000 real neurons from the checksum-verified FlyWire v783 conditioning
connectome (`ORN_DC2`, `ORN_D`, `PPL1` punish DANs, approach/avoid `MBON`s,
active `ALPN`s, `APL`, and the highest-connectivity `Kenyon_Cell`s bridging
`ALPN -> KC -> MBON`), separates static CSR edges from on-chip plastic
`KC -> MBON` edges, and verifies that the 1,000-neuron slice fits on-chip M20K
and demonstrates live associative conditioning in `FixedPointBrainCPU`.

Also provides `make_synthetic_slice()` for offline RTL verification without
external FlyWire CC BY-NC data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))

from fixed_point_model import (  # noqa: E402
    FixedPointBrainCPU,
    FixedPointConfig,
    FixedPointPlastic,
    rate_hz_to_prob_u24,
)
from run_phase1_sweep import load_conditioning_connectome  # noqa: E402

MAX_STATIC_EDGES = 32768
MAX_PLASTIC_EDGES = 4096
SLICE_CFG = FixedPointConfig(
    v_bits=22, v_frac=10, g_bits=22, g_frac=8, w_frac=8, c_bits=16, p_shift=30, round_nearest=True
)


def extract_flywire_slice(npf_dir: Path, n_target: int = 1000) -> dict[str, Any]:
    """Extract a real `n_target`-neuron olfactory conditioning circuit from FlyWire v783."""
    net = load_conditioning_connectome(npf_dir)
    meta = np.load(npf_dir / "data" / "neuron_meta.npz", allow_pickle=False)
    ct = meta["cell_type"].astype(str)
    cc = meta["cell_class"].astype(str)

    ip = net["indptr"]
    ix = net["indices"]
    w_int = net["weights_int"]

    orn_dc2 = net["odour_idx"]["dc2"]
    orn_d = net["odour_idx"]["d"]
    ppl1 = net["punish_dan_idx"]
    appr_mbons = net["approach_mbons"]
    avoid_mbons = net["avoid_mbons"]
    apl = np.flatnonzero(ct == "APL").astype(np.int64)

    # ALPNs driven by ORN_DC2 or ORN_D (highest incoming synapse count from those ORNs)
    is_alpn = cc == "ALPN"
    pn_score = np.zeros(net["n_neurons"], dtype=np.int64)
    for src in np.concatenate([orn_dc2, orn_d]):
        s, e = int(ip[src]), int(ip[src + 1])
        tgts = ix[s:e]
        wts = np.abs(w_int[s:e])
        m = is_alpn[tgts]
        np.add.at(pn_score, tgts[m], wts[m])
    active_pns = np.flatnonzero(pn_score > 0)
    active_pns = active_pns[np.argsort(-pn_score[active_pns])][:120]

    # Required core set before filling with Kenyon cells
    core_list = [orn_dc2, orn_d, ppl1, appr_mbons, avoid_mbons, apl, active_pns]
    core = np.unique(np.concatenate(core_list))
    n_kc_need = n_target - len(core)
    assert n_kc_need > 100, f"core too large ({len(core)}) for n_target={n_target}"

    # Score Kenyon cells by product of ALPN input strength and plastic MBON output strength
    is_kc = cc == "Kenyon_Cell"
    kc_in = np.zeros(net["n_neurons"], dtype=np.int64)
    for src in active_pns:
        s, e = int(ip[src]), int(ip[src + 1])
        tgts = ix[s:e]
        wts = np.maximum(w_int[s:e], 0)
        m = is_kc[tgts]
        np.add.at(kc_in, tgts[m], wts[m])

    kc_out_mbon = np.zeros(net["n_neurons"], dtype=np.int64)
    np.add.at(kc_out_mbon, net["kc_of_edge"], 1)

    kc_candidates = np.flatnonzero(is_kc)
    # Remove any already in core
    kc_candidates = np.setdiff1d(kc_candidates, core, assume_unique=False)
    kc_score = kc_in[kc_candidates] * (1 + 4 * kc_out_mbon[kc_candidates])
    kc_order = np.argsort(-kc_score, kind="stable")
    chosen_kcs = kc_candidates[kc_order[:n_kc_need]]

    # Final ordered slice neuron list (global FlyWire indices)
    selected = np.unique(np.concatenate([core, chosen_kcs]))
    assert len(selected) == n_target, f"expected {n_target}, got {len(selected)}"
    g2l = np.full(net["n_neurons"], -1, dtype=np.int32)
    g2l[selected] = np.arange(n_target, dtype=np.int32)

    # Identify which global CSR offsets are plastic KC->MBON edges
    plastic_lookup: dict[int, tuple[bool, bool]] = {}
    for off, is_ap, is_av in zip(net["plastic_offsets"], net["is_approach_edge"], net["is_avoid_edge"]):
        plastic_lookup[int(off)] = (bool(is_ap), bool(is_av))

    # Build separate static CSR and plastic CSR inside the 1,000-neuron slice
    static_rows: list[int] = []
    static_cols: list[int] = []
    static_wts: list[int] = []

    p_kc: list[int] = []
    p_mbon: list[int] = []
    p_w0: list[int] = []
    p_sign: list[int] = []
    p_is_appr: list[bool] = []
    p_is_avoid: list[bool] = []

    for l_pre, g_pre in enumerate(selected):
        s, e = int(ip[g_pre]), int(ip[g_pre + 1])
        for off in range(s, e):
            g_post = int(ix[off])
            l_post = int(g2l[g_post])
            if l_post < 0:
                continue
            w = int(w_int[off])
            if w == 0:
                continue
            if off in plastic_lookup:
                is_ap, is_av = plastic_lookup[off]
                p_kc.append(l_pre)
                p_mbon.append(l_post)
                p_w0.append(abs(w))
                p_sign.append(1 if w >= 0 else -1)
                p_is_appr.append(is_ap)
                p_is_avoid.append(is_av)
            else:
                static_rows.append(l_pre)
                static_cols.append(l_post)
                static_wts.append(w)

    assert len(static_wts) <= MAX_STATIC_EDGES, (
        f"slice static edges {len(static_wts)} > {MAX_STATIC_EDGES}"
    )
    assert len(p_w0) <= MAX_PLASTIC_EDGES, (
        f"slice plastic edges {len(p_w0)} > {MAX_PLASTIC_EDGES}"
    )

    static_indptr = np.zeros(n_target + 1, dtype=np.int32)
    if static_rows:
        np.add.at(static_indptr[1:], static_rows, 1)
        np.cumsum(static_indptr, out=static_indptr)

    plastic_indptr = np.zeros(n_target + 1, dtype=np.int32)
    if p_kc:
        np.add.at(plastic_indptr[1:], p_kc, 1)
        np.cumsum(plastic_indptr, out=plastic_indptr)

    # Shuffle permutation for hardware shuffle-control test
    rng_shuf = np.random.default_rng(12345)
    p_kc_arr = np.array(p_kc, dtype=np.int32)
    p_kc_shuf = rng_shuf.permutation(p_kc_arr).astype(np.int32) if len(p_kc_arr) else p_kc_arr.copy()

    return {
        "n_neurons": n_target,
        "static_indptr": static_indptr,
        "static_indices": np.array(static_cols, dtype=np.int32),
        "static_weights": np.array(static_wts, dtype=np.int32),
        "plastic_indptr": plastic_indptr,
        "plastic_kc": p_kc_arr,
        "plastic_kc_shuf": p_kc_shuf,
        "plastic_mbon": np.array(p_mbon, dtype=np.int32),
        "plastic_w0": np.array(p_w0, dtype=np.int32),
        "plastic_sign": np.array(p_sign, dtype=np.int8),
        "plastic_is_approach": np.array(p_is_appr, dtype=bool),
        "plastic_is_avoid": np.array(p_is_avoid, dtype=bool),
        "orn_dc2": g2l[orn_dc2].astype(np.int32),
        "orn_d": g2l[orn_d].astype(np.int32),
        "punish_dan": g2l[ppl1].astype(np.int32),
        "approach_mbon": g2l[appr_mbons].astype(np.int32),
        "avoid_mbon": g2l[avoid_mbons].astype(np.int32),
    }


def make_synthetic_slice(n_neurons: int = 64, seed: int = 42) -> dict[str, Any]:
    """Deterministic synthetic microcircuit with static + plastic edges for offline RTL tests."""
    rng = np.random.default_rng(seed)
    n_orn = max(4, n_neurons // 16)
    n_pn = max(6, n_neurons // 8)
    n_mbon = 4
    n_dan = 4
    n_kc = n_neurons - (n_orn + n_pn + n_mbon + n_dan)

    orn_dc2 = np.arange(0, n_orn // 2, dtype=np.int32)
    orn_d = np.arange(n_orn // 2, n_orn, dtype=np.int32)
    pns = np.arange(n_orn, n_orn + n_pn, dtype=np.int32)
    kcs = np.arange(n_orn + n_pn, n_orn + n_pn + n_kc, dtype=np.int32)
    appr_mbon = np.arange(n_neurons - n_mbon - n_dan, n_neurons - n_dan - n_mbon // 2, dtype=np.int32)
    avoid_mbon = np.arange(n_neurons - n_dan - n_mbon // 2, n_neurons - n_dan, dtype=np.int32)
    punish_dan = np.arange(n_neurons - n_dan, n_neurons, dtype=np.int32)

    s_rows: list[int] = []
    s_cols: list[int] = []
    s_wts: list[int] = []

    # ORN -> PN (excitatory), PN -> KC (8x scaled excitatory), KC -> KC sparse lateral inhibition
    for o in orn_dc2:
        for p in pns[: len(pns) // 2]:
            s_rows.append(int(o)); s_cols.append(int(p)); s_wts.append(int(rng.integers(30, 60)))
    for o in orn_d:
        for p in pns[len(pns) // 2 :]:
            s_rows.append(int(o)); s_cols.append(int(p)); s_wts.append(int(rng.integers(30, 60)))
    for p in pns:
        targets = rng.choice(kcs, size=min(8, len(kcs)), replace=False)
        for k in sorted(targets):
            s_rows.append(int(p)); s_cols.append(int(k)); s_wts.append(int(rng.integers(40, 120)))
    # Mild inhibition from last 2 PNs to keep firing bounded
    for k in kcs[::4]:
        tgt = int(rng.choice(kcs))
        if tgt != int(k):
            s_rows.append(int(k)); s_cols.append(tgt); s_wts.append(-int(rng.integers(10, 30)))

    # Sort static edges by presynaptic neuron
    order = np.argsort(s_rows, kind="stable")
    s_rows_a = np.array(s_rows, dtype=np.int32)[order]
    s_cols_a = np.array(s_cols, dtype=np.int32)[order]
    s_wts_a = np.array(s_wts, dtype=np.int32)[order]
    static_indptr = np.zeros(n_neurons + 1, dtype=np.int32)
    np.add.at(static_indptr[1:], s_rows_a, 1)
    np.cumsum(static_indptr, out=static_indptr)

    # Plastic KC -> MBON edges
    p_kc: list[int] = []
    p_mbon: list[int] = []
    p_w0: list[int] = []
    p_sign: list[int] = []
    p_appr: list[bool] = []
    p_avoid: list[bool] = []
    for k in kcs:
        for m in appr_mbon:
            p_kc.append(int(k)); p_mbon.append(int(m)); p_w0.append(int(rng.integers(15, 35)))
            p_sign.append(1); p_appr.append(True); p_avoid.append(False)
        for m in avoid_mbon:
            p_kc.append(int(k)); p_mbon.append(int(m)); p_w0.append(int(rng.integers(8, 18)))
            p_sign.append(1); p_appr.append(False); p_avoid.append(True)

    plastic_indptr = np.zeros(n_neurons + 1, dtype=np.int32)
    np.add.at(plastic_indptr[1:], p_kc, 1)
    np.cumsum(plastic_indptr, out=plastic_indptr)
    p_kc_arr = np.array(p_kc, dtype=np.int32)

    return {
        "n_neurons": n_neurons,
        "static_indptr": static_indptr,
        "static_indices": s_cols_a,
        "static_weights": s_wts_a,
        "plastic_indptr": plastic_indptr,
        "plastic_kc": p_kc_arr,
        "plastic_kc_shuf": rng.permutation(p_kc_arr).astype(np.int32),
        "plastic_mbon": np.array(p_mbon, dtype=np.int32),
        "plastic_w0": np.array(p_w0, dtype=np.int32),
        "plastic_sign": np.array(p_sign, dtype=np.int8),
        "plastic_is_approach": np.array(p_appr, dtype=bool),
        "plastic_is_avoid": np.array(p_avoid, dtype=bool),
        "orn_dc2": orn_dc2,
        "orn_d": orn_d,
        "punish_dan": punish_dan,
        "approach_mbon": appr_mbon,
        "avoid_mbon": avoid_mbon,
    }


def slice_to_combined_csr(sl: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Merge static + plastic slice edges into one CSR for FixedPointBrainCPU verification."""
    n = int(sl["n_neurons"])
    s_ip, s_ix, s_w = sl["static_indptr"], sl["static_indices"], sl["static_weights"]
    p_ip, p_mb, p_w0, p_sgn = sl["plastic_indptr"], sl["plastic_mbon"], sl["plastic_w0"], sl["plastic_sign"]

    indptr = np.zeros(n + 1, dtype=np.int64)
    cols: list[int] = []
    wts: list[int] = []
    plastic_offsets = np.empty(len(p_w0), dtype=np.int64)
    p_cursor = 0
    for i in range(n):
        for off in range(int(s_ip[i]), int(s_ip[i + 1])):
            cols.append(int(s_ix[off]))
            wts.append(int(s_w[off]))
        for off in range(int(p_ip[i]), int(p_ip[i + 1])):
            plastic_offsets[p_cursor] = len(cols)
            cols.append(int(p_mb[off]))
            wts.append(int(p_w0[off]) * int(p_sgn[off]))
            p_cursor += 1
        indptr[i + 1] = len(cols)
    return indptr, np.array(cols, dtype=np.int32), np.array(wts, dtype=np.int64), plastic_offsets


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("FLYWIRE_DATA_DIR", "data")))
    ap.add_argument("--n-neurons", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    data_dir = args.data_dir.expanduser().resolve()
    npf_dir = data_dir / "neuroplasticfly"
    out = (args.out or (data_dir / "ref" / "slice_1000.npz")).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    sl = extract_flywire_slice(npf_dir, n_target=args.n_neurons)
    print(
        f"[slice] N={sl['n_neurons']} static_edges={len(sl['static_weights'])} "
        f"plastic_edges={len(sl['plastic_w0'])} "
        f"(ORN_DC2={len(sl['orn_dc2'])}, ORN_D={len(sl['orn_d'])}, "
        f"PPL1={len(sl['punish_dan'])}, appr_MBON={len(sl['approach_mbon'])}, "
        f"avoid_MBON={len(sl['avoid_mbon'])})"
    )

    # Sanity-check live associative learning on the 1,000-neuron slice in FixedPointBrainCPU
    indptr, indices, weights, p_offs = slice_to_combined_csr(sl)
    sim = FixedPointBrainCPU(sl["n_neurons"], indptr, indices, weights, cfg=SLICE_CFG)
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

    def probe_rate(od_idx: np.ndarray, seed: int) -> tuple[float, int]:
        prob = np.full(len(od_idx), rate_hz_to_prob_u24(80.0), dtype=np.uint32)
        cnt, ovf, _ = sim.run_trial(od_idx, prob, seed=seed, n_steps=3000)
        appr_hz = float(cnt[sl["approach_mbon"]].mean()) / 0.3
        return appr_hz, ovf.total_spikes

    b_dc2, spk0 = probe_rate(sl["orn_dc2"], seed=0)
    b_d, _ = probe_rate(sl["orn_d"], seed=1)

    # Train 15 trials pairing DC2 + PPL1
    pair_idx = np.concatenate([sl["orn_dc2"], sl["punish_dan"]])
    pair_prob = np.concatenate([
        np.full(len(sl["orn_dc2"]), rate_hz_to_prob_u24(80.0), dtype=np.uint32),
        np.full(len(sl["punish_dan"]), rate_hz_to_prob_u24(100.0), dtype=np.uint32),
    ])
    for k in range(1, 16):
        cnt, _, _ = sim.run_trial(pair_idx, pair_prob, seed=7 * k, n_steps=3000)
        plastic.update_from_counts(cnt, t_run_ms=300.0, eta=5e-6, lam=0.01, lesion="none")
        sim.set_plastic_weights(plastic.offsets, plastic.signed_g_weights())

    p_dc2, _ = probe_rate(sl["orn_dc2"], seed=100)
    p_d, _ = probe_rate(sl["orn_d"], seed=101)
    print(
        f"[slice learning check] 15 paired trials: "
        f"dc2 approach {b_dc2:.2f} -> {p_dc2:.2f} Hz | "
        f"unpaired d approach {b_d:.2f} -> {p_d:.2f} Hz | baseline spikes={spk0}"
    )

    np.savez_compressed(out, **sl)
    print(f"[slice] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
