#!/usr/bin/env python3
"""Run and verify the Asis (2026) neuroplasticfly odour-aversion conditioning baseline.

Wraps the MIT-licensed upstream scripts from AllMites/neuroplasticfly (fetched via
tools/fetch_data.py) without modifying upstream files, verifies the CS excitability
gate, runs the four Phase 0 arms (learn, lesion, shuffle, reversed), and evaluates
the Phase 0 Done gate against the published targets.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def parse_condition_curves(
    curves: dict[str, dict[str, dict[str, list[float]]]],
) -> dict[str, dict[str, dict[str, float]]]:
    """Extract baseline (trial 0), final trial, and delta avoid-index per arm/odour."""
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for arm, odours in curves.items():
        summary[arm] = {}
        for odour, trials in odours.items():
            t_keys = sorted(int(k) for k in trials.keys())
            t0, t_last = t_keys[0], t_keys[-1]
            v0, sd0 = trials[str(t0)]
            v1, sd1 = trials[str(t_last)]
            summary[arm][odour] = {
                "trial_start": t0,
                "trial_end": t_last,
                "baseline_hz": round(float(v0), 4),
                "baseline_sd_hz": round(float(sd0), 4),
                "final_hz": round(float(v1), 4),
                "final_sd_hz": round(float(sd1), 4),
                "delta_hz": round(float(v1 - v0), 4),
            }
    return summary


def evaluate_phase0_gate(
    summary: dict[str, dict[str, dict[str, float]]],
    *,
    min_paired_delta_hz: float = 8.0,
    max_control_delta_hz: float = 2.5,
    min_specificity_ratio: float = 4.0,
) -> dict[str, Any]:
    """Check Phase 0 Done gate across learn, lesion, shuffle, and reversed arms."""
    checks: dict[str, bool] = {}

    learn = summary.get("learn", {})
    dc2_learn = learn.get("dc2", {}).get("delta_hz")
    d_learn = learn.get("d", {}).get("delta_hz")
    if dc2_learn is not None and d_learn is not None:
        checks["learn_dc2_strong"] = dc2_learn >= min_paired_delta_hz
        checks["learn_specificity"] = dc2_learn >= min_specificity_ratio * max(abs(d_learn), 0.1)

    if "lesion" in summary and "dc2" in summary["lesion"]:
        checks["lesion_small"] = abs(summary["lesion"]["dc2"]["delta_hz"]) <= max_control_delta_hz

    if "shuffle" in summary and "dc2" in summary["shuffle"]:
        checks["shuffle_small"] = abs(summary["shuffle"]["dc2"]["delta_hz"]) <= max_control_delta_hz

    if "reversed" in summary and "d" in summary["reversed"] and "dc2" in summary["reversed"]:
        rev_d = summary["reversed"]["d"]["delta_hz"]
        rev_dc2 = summary["reversed"]["dc2"]["delta_hz"]
        checks["reversed_flips_to_d"] = rev_d >= min_paired_delta_hz and abs(rev_dc2) <= max_control_delta_hz

    return {
        "checks": checks,
        "pass": bool(checks) and all(checks.values()),
    }


def _run_step(cmd: list[str], cwd: Path, env: dict[str, str]) -> float:
    print(f"[run] {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)
    return time.perf_counter() - t0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("FLYWIRE_DATA_DIR", "data")),
        help="Root directory containing neuroplasticfly/ (default: $FLYWIRE_DATA_DIR or ./data)",
    )
    ap.add_argument("--state", default="odour_eln8_seed0", help="State/output label for condition.py")
    ap.add_argument("--arms", default="learn,lesion,shuffle,reversed")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--train", type=int, default=30)
    ap.add_argument("--probe", type=int, default=5)
    ap.add_argument("--eta", type=float, default=5e-6)
    ap.add_argument("--gpu", default=None, help="Optional CUDA_VISIBLE_DEVICES value (e.g. 1)")
    ap.add_argument("--skip-build", action="store_true", help="Skip fetch_data.py and build_data.py")
    ap.add_argument("--skip-gate", action="store_true", help="Skip gate_cs_channels.py")
    ap.add_argument("--dump-rates", action="store_true", help="Save full probe rate vectors for Phase 1")
    ap.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Path to write compact JSON summary (default: <data-dir>/ref/neuroplasticfly_<state>.json)",
    )
    args = ap.parse_args(argv)

    data_dir = args.data_dir.expanduser().resolve()
    npf_dir = data_dir / "neuroplasticfly"
    if not (npf_dir / "reproduce.py").is_file():
        raise SystemExit(
            f"Missing {npf_dir / 'reproduce.py'}. Run: python3 tools/fetch_data.py --dest {data_dir}"
        )

    env = dict(os.environ)
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    py = sys.executable
    timings: dict[str, float] = {}

    if not args.skip_build:
        brain_npz = npf_dir / "data" / "brain_gpu.npz"
        if not brain_npz.is_file():
            timings["fetch_s"] = round(_run_step([py, "scripts/fetch_data.py"], npf_dir, env), 2)
            timings["build_s"] = round(_run_step([py, "scripts/build_data.py"], npf_dir, env), 2)
        else:
            print(f"[ok] {brain_npz} already built; verifying checksums", flush=True)
            timings["checksum_s"] = round(
                _run_step([py, "scripts/checksum_data.py", "--verify"], npf_dir, env), 2
            )

    gate_data: dict[str, Any] | None = None
    if not args.skip_gate:
        timings["gate_s"] = round(
            _run_step([py, "learn/gate_cs_channels.py", "--gain", "8"], npf_dir, env), 2
        )
        gate_json = npf_dir / "results" / "gate_cs_channels_g8.json"
        gate_data = json.loads(gate_json.read_text(encoding="utf-8"))
        if not gate_data.get("pass"):
            raise SystemExit("CS channel gate FAILED; stopping per Phase 0 protocol.")

    cond_cmd = [
        py,
        "learn/condition.py",
        "--state", args.state,
        "--cs", "odour",
        "--regime", "eln8",
        "--arms", args.arms,
        "--us-path", "dan",
        "--eta", str(args.eta),
        "--train", str(args.train),
        "--probe", str(args.probe),
        "--seed0", str(args.seed0),
    ]
    if args.dump_rates:
        cond_cmd.append("--dump")
    timings["condition_s"] = round(_run_step(cond_cmd, npf_dir, env), 2)

    cond_json = npf_dir / "results" / f"condition_{args.state}.json"
    cond_data = json.loads(cond_json.read_text(encoding="utf-8"))
    parsed = parse_condition_curves(cond_data["curves"])
    gate_eval = evaluate_phase0_gate(parsed)

    out_summary = {
        "state": args.state,
        "seed0": args.seed0,
        "arms": args.arms.split(","),
        "train_trials": args.train,
        "probe_trials": args.probe,
        "eta": args.eta,
        "regime": cond_data.get("regime"),
        "w_syn": cond_data.get("w_syn"),
        "min_syn": cond_data.get("min_syn"),
        "n_edges": cond_data.get("n_edges"),
        "timings_s": timings,
        "cs_gate": gate_data,
        "arm_deltas": parsed,
        "phase0_gate": gate_eval,
    }

    summary_out = (
        args.summary_out or (data_dir / "ref" / f"neuroplasticfly_{args.state}_summary.json")
    ).expanduser().resolve()
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(out_summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Phase 0 Odour Conditioning Summary ===")
    for arm, odours in parsed.items():
        parts = [f"{od}: {d['baseline_hz']:+.2f} -> {d['final_hz']:+.2f} (delta {d['delta_hz']:+.2f} Hz)" for od, d in odours.items()]
        print(f"  {arm:10s} | " + " | ".join(parts))
    print(f"Phase 0 gate: {'PASS' if gate_eval['pass'] else 'FAIL'} {gate_eval['checks']}")
    print(f"Wrote {summary_out}")
    return 0 if gate_eval["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
