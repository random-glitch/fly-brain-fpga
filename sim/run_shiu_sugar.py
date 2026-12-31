#!/usr/bin/env python3
"""Reproduce the Shiu et al. (2024, Nature) sugar-taste stimulation baseline on CPU.

Uses the upstream MIT-licensed Brian2 model from philshiu/Drosophila_brain_model
against the FlyWire v783 (or v630) connectome downloaded via tools/fetch_data.py.
Saves full spike trains to --out-dir (outside the git repo) and writes a compact
JSON summary (MN9 firing rate, active neuron counts, spike totals, wall time).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Sugar-sensing gustatory receptor neurons (GRNs) from Shiu et al. 2024 example.ipynb.
# 20 of these 21 root IDs are present verbatim in FlyWire v783 (720575940620900446
# was re-segmented between v630 and v783).
SHIU_SUGAR_GRN_IDS: list[int] = [
    720575940624963786,
    720575940630233916,
    720575940637568838,
    720575940638202345,
    720575940617000768,
    720575940630797113,
    720575940632889389,
    720575940621754367,
    720575940621502051,
    720575940640649691,
    720575940639332736,
    720575940616885538,
    720575940639198653,
    720575940620900446,
    720575940617937543,
    720575940632425919,
    720575940633143833,
    720575940612670570,
    720575940628853239,
    720575940629176663,
    720575940611875570,
]

MN9_FLYWIRE_ID: int = 720575940660219265


def resolve_connectome_files(model_dir: Path, version: str) -> tuple[Path, Path]:
    if version == "783":
        return model_dir / "Completeness_783.csv", model_dir / "Connectivity_783.parquet"
    if version == "630":
        return (
            model_dir / "2023_03_23_completeness_630_final.csv",
            model_dir / "2023_03_23_connectivity_630_final.parquet",
        )
    raise ValueError(f"Unsupported FlyWire version: {version!r} (expected '783' or '630')")


def filter_present_ids(requested: list[int], available: set[int]) -> tuple[list[int], list[int]]:
    present = [nid for nid in requested if nid in available]
    missing = [nid for nid in requested if nid not in available]
    return present, missing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("FLYWIRE_DATA_DIR", "data")),
        help="Root directory containing Drosophila_brain_model/ (default: $FLYWIRE_DATA_DIR or ./data)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for spike parquet and summary JSON (default: <data-dir>/ref/shiu_sugar)",
    )
    ap.add_argument("--version", choices=("783", "630"), default="783")
    ap.add_argument("--rate-hz", type=float, default=200.0, help="Poisson drive rate on sugar GRNs (Hz)")
    ap.add_argument("--t-run-ms", type=float, default=1000.0, help="Duration per trial (ms)")
    ap.add_argument("--n-run", type=int, default=30, help="Number of independent trials")
    ap.add_argument("--n-proc", type=int, default=8, help="Parallel CPU worker count for Brian2 trials")
    ap.add_argument("--exp-name", default=None, help="Experiment filename stem")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output parquet")
    args = ap.parse_args(argv)

    data_dir = args.data_dir.expanduser().resolve()
    model_dir = data_dir / "Drosophila_brain_model"
    if not (model_dir / "model.py").is_file():
        raise SystemExit(
            f"Missing {model_dir / 'model.py'}. Run: python3 tools/fetch_data.py --dest {data_dir}"
        )

    path_comp, path_con = resolve_connectome_files(model_dir, args.version)
    out_dir = (args.out_dir or (data_dir / "ref" / "shiu_sugar")).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_name = args.exp_name or f"sugar_v{args.version}_{int(round(args.rate_hz))}Hz"

    sys.path.insert(0, str(model_dir))
    import pandas as pd
    from brian2 import Hz, ms
    import model as shiu_model
    import utils as shiu_utils

    df_comp = pd.read_csv(path_comp, index_col=0)
    available = set(int(x) for x in df_comp.index)
    neu_exc, missing = filter_present_ids(SHIU_SUGAR_GRN_IDS, available)
    if not neu_exc:
        raise SystemExit("None of the requested sugar GRN IDs are present in completeness table.")

    params = dict(shiu_model.default_params)
    params["r_poi"] = args.rate_hz * Hz
    params["t_run"] = args.t_run_ms * ms
    params["n_run"] = args.n_run

    print(
        f"[shiu] version=v{args.version} N={len(available)} "
        f"stimulated={len(neu_exc)}/{len(SHIU_SUGAR_GRN_IDS)} "
        f"rate={args.rate_hz} Hz t_run={args.t_run_ms} ms n_run={args.n_run} n_proc={args.n_proc}"
    )
    if missing:
        print(f"[shiu] note: skipped {len(missing)} v630 ID(s) absent from v{args.version}: {missing}")

    t0 = time.perf_counter()
    shiu_model.run_exp(
        exp_name=exp_name,
        neu_exc=neu_exc,
        path_res=str(out_dir),
        path_comp=str(path_comp),
        path_con=str(path_con),
        params=params,
        n_proc=args.n_proc,
        force_overwrite=args.force,
    )
    wall_s = time.perf_counter() - t0

    parquet_path = out_dir / f"{exp_name}.parquet"
    df_spike = shiu_utils.load_exps([str(parquet_path)])
    df_rate, df_std = shiu_utils.get_rate(
        df_spike,
        t_run=args.t_run_ms / 1000.0,
        n_run=args.n_run,
    )
    rates = df_rate[exp_name].sort_values(ascending=False)
    stds = df_std[exp_name]

    mn9_rate = float(rates.loc[MN9_FLYWIRE_ID]) if MN9_FLYWIRE_ID in rates.index else 0.0
    mn9_std = float(stds.loc[MN9_FLYWIRE_ID]) if MN9_FLYWIRE_ID in stds.index else 0.0
    total_brain_s = (args.t_run_ms / 1000.0) * args.n_run
    active_neurons = int((rates > 0).sum())
    active_gt1hz = int((rates > 1.0).sum())
    mean_network_hz = float(len(df_spike)) / (len(available) * total_brain_s)

    top15 = [
        {
            "flywire_id": int(fid),
            "rate_hz": round(float(val), 3),
            "std_hz": round(float(stds.loc[fid]), 3),
            "is_stimulated_grn": int(fid) in neu_exc,
            "is_mn9": int(fid) == MN9_FLYWIRE_ID,
        }
        for fid, val in rates.head(15).items()
    ]

    summary = {
        "exp_name": exp_name,
        "connectome_version": f"v{args.version}",
        "n_neurons": len(available),
        "stimulated_grns": len(neu_exc),
        "missing_v630_grns": missing,
        "rate_hz": args.rate_hz,
        "t_run_ms": args.t_run_ms,
        "n_run": args.n_run,
        "n_proc": args.n_proc,
        "wall_s": round(wall_s, 2),
        "total_brain_s": round(total_brain_s, 3),
        "effective_realtime_x": round(total_brain_s / max(wall_s, 1e-9), 4),
        "total_spikes": int(len(df_spike)),
        "spikes_per_trial": round(len(df_spike) / args.n_run, 1),
        "active_neurons": active_neurons,
        "active_neurons_gt_1hz": active_gt1hz,
        "mean_network_rate_hz": round(mean_network_hz, 5),
        "mn9_flywire_id": MN9_FLYWIRE_ID,
        "mn9_rate_hz": round(mn9_rate, 3),
        "mn9_std_hz": round(mn9_std, 3),
        "top15_neurons": top15,
    }

    summary_path = out_dir / f"{exp_name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"[shiu] done in {wall_s:.1f}s | spikes={len(df_spike)} ({len(df_spike)/args.n_run:.0f}/trial) | "
        f"active={active_neurons} (>1Hz: {active_gt1hz}) | MN9={mn9_rate:.2f} +/- {mn9_std:.2f} Hz"
    )
    print(f"[shiu] wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
