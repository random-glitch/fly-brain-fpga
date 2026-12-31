#!/usr/bin/env python3
"""Download upstream reference code and FlyWire v783 connectome tables.

FlyWire v783 connectome data is licensed under CC BY-NC 4.0
(https://flywire.ai/guidelines) and is never committed to this repository.
Upstream reference implementations are MIT-licensed:
  - philshiu/Drosophila_brain_model (Shiu et al., Nature 2024)
  - AllMites/neuroplasticfly (Asis, 2026)

Usage:
  python3 tools/fetch_data.py [--dest ./data]
  FLYWIRE_DATA_DIR=/path/to/dir python3 tools/fetch_data.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPOS = {
    "Drosophila_brain_model": "https://github.com/philshiu/Drosophila_brain_model.git",
    "neuroplasticfly": "https://github.com/AllMites/neuroplasticfly.git",
}


def clone_or_update(name: str, url: str, dest: Path) -> Path:
    target = dest / name
    if (target / ".git").is_dir():
        print(f"[ok] {name} already present at {target}")
        return target
    print(f"[clone] {url} -> {target}")
    subprocess.run(
        ["git", "clone", "--depth", "1", url, str(target)],
        check=True,
    )
    return target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--dest",
        type=Path,
        default=Path(os.environ.get("FLYWIRE_DATA_DIR", "data")),
        help="Destination directory for upstream repos and connectome files (default: $FLYWIRE_DATA_DIR or ./data)",
    )
    args = ap.parse_args(argv)
    dest = args.dest.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    for name, url in REPOS.items():
        clone_or_update(name, url, dest)

    conn = dest / "Drosophila_brain_model" / "Connectivity_783.parquet"
    comp = dest / "Drosophila_brain_model" / "Completeness_783.csv"
    print("\nConnectome files:")
    for p in (conn, comp):
        if p.is_file():
            print(f"  [ok] {p} ({p.stat().st_size / 1e6:.2f} MB)")
        else:
            print(f"  [MISSING] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
