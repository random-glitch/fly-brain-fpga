#!/usr/bin/env python3
"""Flatten meta.json golden into trials.txt for hw/board_brain/fly_pcie4.c.

Columns: arm tag odour us lesion shuffle seed total_spikes spike_hash g_sat v_sat counts_file
counts_file is '-' unless a counts_*.bin exists for that trial (probe replicates
share a filename; the saved file is the last replicate j=4).
"""

import json
import sys
from pathlib import Path


def main() -> int:
    bundle = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/phase4_bundle")
    meta = json.loads((bundle / "meta.json").read_text())
    out = []
    for key in sorted(meta["golden"], key=lambda k: (int(k.rsplit("_s", 1)[1]), k)):
        arm, seed0 = key.rsplit("_s", 1)
        for r in meta["golden"][key]["trials"]:
            cf = bundle / f"counts_{arm}_s{seed0}_{r['tag']}.bin"
            # probe replicates overwrite each other; only j=4's file is valid
            if r["tag"].startswith(("baseline_", "final_")) and r["seed"] != int(seed0) + 1000 * (
                    0 if r["tag"].startswith("baseline_") else 30) + 4:
                cf = bundle / "__none__"
            out.append(
                f"{arm} {r['tag']} {r['odour']} {r['us'] or '-'} {r['lesion']} "
                f"{1 if r['shuffle'] else 0} {r['seed']} {r['total_spikes']} "
                f"{r['spike_hash']} {r['g_sat']} {r['v_sat']} "
                f"{cf.name if cf.exists() else '-'}"
            )
    (bundle / "trials.txt").write_text("\n".join(out) + "\n")
    print(f"wrote {len(out)} trials -> {bundle}/trials.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
