#!/usr/bin/env python3
"""Card-side checks for the live-brain task (run on the build server).

The driver and bundles are prepared separately; this script only uses the
standard library so it can run on the shared build server.  It never changes
the golden files: a mismatch is a failure, not a reason to relax a comparison.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

RES_DEFAULT = "/sys/bus/pci/devices/0000:00:10.0/resource0"
DRIVER_DEFAULT = str(Path.home() / "fly_pcie4_live")


def command(driver: str, res: str, *args: object) -> str:
    cmd = ["sudo", "-n", driver, *map(str, args)]
    p = subprocess.run(cmd, text=True, capture_output=True)
    if p.returncode:
        raise RuntimeError(
            f"command failed ({p.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{p.stdout}\nstderr:\n{p.stderr}"
        )
    return p.stdout


def life_values(text: str) -> dict[str, object]:
    line = next((x for x in text.splitlines() if x.startswith("LIFE:")), None)
    if line is None:
        raise RuntimeError(f"no LIFE result in:\n{text}")
    fields = dict(re.findall(r"([A-Za-z_][A-Za-z0-9_/]*)=([^\s]+)", line))
    sat = fields["sat"].split("/")
    return {
        "cycles": int(fields["cycles"]),
        "wall_s": float(fields["wall"].rstrip("s")),
        "spikes": int(fields["spikes"]),
        "shash": fields["shash"].lower(),
        "gsat": int(sat[0]),
        "vsat": int(sat[1]),
        "step_done": int(fields["step_done"]),
        "beats": int(fields["beats"]),
        "lif_w": int(fields["lif_w"]),
        "deliv_w": int(fields["deliv_w"]),
    }


def weight_hash(driver: str, res: str) -> str:
    text = command(driver, res, "whash", res)
    m = re.search(r"WEIGHT_HASH:\s*(0x[0-9a-fA-F]+)", text)
    if not m:
        raise RuntimeError(f"no weight hash in:\n{text}")
    return m.group(1).lower()


def read_all(driver: str, res: str, path: Path) -> bytes:
    command(driver, res, "readout-all", res, path)
    return path.read_bytes()


def first_count_difference(a: bytes, b: bytes) -> str:
    if len(a) != len(b):
        return f"length {len(a)} != {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            nid = i // 2
            return f"first differing byte at nid={nid}: {a[max(0, i-1):i+2].hex()} != {b[max(0, i-1):i+2].hex()}"
    return "counts differ"


def check_groups(driver: str, res: str, bundle: Path, out: Path) -> None:
    # Each golden group starts from the baseline plastic weights.  Do not let
    # a preceding verification arm leave learned weights on the card.
    command(driver, res, "forget", res)
    golden = json.loads((bundle / "golden.json").read_text())
    groups = [int(line.split()[1]) for line in (bundle / "groups.txt").read_text().splitlines()]
    log: list[str] = []
    for gid in range(32):
        seed = 1000 + gid
        text = command(driver, res, "life", res, 16, seed, f"g{gid}", "-", 1)
        log.append(text)
        got = life_values(text)
        want = golden[str(gid)]
        assert got["spikes"] == want["total_spikes"], (gid, got, want)
        assert got["shash"] == want["spike_hash"].lower(), (gid, got, want)
        assert got["gsat"] == want["g_sat"] and got["vsat"] == want["v_sat"], (gid, got, want)
        counts_path = out / f"card_g{gid}.bin"
        counts = read_all(driver, res, counts_path)
        expected = (bundle / want["counts"]).read_bytes()
        assert counts == expected, f"group {gid}: {first_count_difference(counts, expected)}"
        # Independently check the isolation property, rather than relying only
        # on the golden file having been generated correctly.
        for nid, count in enumerate(_counts16(counts)):
            if groups[nid] != gid:
                assert count == 0, f"group {gid} drove nid={nid} (group {groups[nid]}) count={count}"
        print(f"group {gid:2d}: PASS spikes={got['spikes']} hash={got['shash']}")
    (out / "groups.log").write_text("\n".join(log))
    print("32-GROUP CHECK PASS: all 32 groups, full count readback, legacy low rows packed separately")


def _counts16(data: bytes):
    # The card and golden files are little-endian uint16_t arrays.
    import struct
    return struct.unpack(f"<{len(data) // 2}H", data)


def check_readout(driver: str, res: str, bundle: Path, out: Path) -> None:
    """Check 64 arbitrary selected counts against the software golden array."""
    command(driver, res, "forget", res)
    golden = json.loads((bundle / "golden.json").read_text())
    expected_path = bundle / golden["0"]["counts"]
    expected = _counts16(expected_path.read_bytes())
    # Spread the requests across the whole brain rather than testing only a
    # contiguous pair block.  The run is the same group-0 golden case above.
    nids = [(i * len(expected)) // 64 for i in range(64)]
    text = command(driver, res, "life", res, 16, 1000, "g0", "-", 1)
    text += command(driver, res, "readout", res, ",".join(map(str, nids)))
    got = {int(nid): int(count) for nid, count in re.findall(r"nid=(\d+) count=(\d+)", text)}
    assert len(got) == 64, f"expected 64 selected readouts, got {len(got)}"
    for nid in nids:
        assert got[nid] == expected[nid], (
            f"nid={nid}: selected count {got[nid]} != software {expected[nid]}"
        )
    (out / "readout.log").write_text(text)
    print("SELECTED READOUT PASS: 64 distributed cells match software golden counts")


def _sequence(
    driver: str, res: str, out: Path, name: str, segments: list[tuple[int, int]],
    learn_after: int | None,
) -> dict[str, object]:
    command(driver, res, "forget", res)
    initial_whash = weight_hash(driver, res)
    records: list[dict[str, object]] = []
    log: list[str] = []
    for i, (steps, reset) in enumerate(segments):
        text = command(driver, res, "life", res, steps, 77, "dc2", "punish", reset)
        log.append(text)
        records.append(life_values(text))
        if learn_after is not None and i + 1 == learn_after:
            log.append(command(driver, res, "learn", res))
            log.append(command(driver, res, "clear-counts", res))
    final_whash = weight_hash(driver, res)
    counts = read_all(driver, res, out / f"{name}_counts.bin")
    (out / f"{name}.log").write_text("\n".join(log))
    return {
        "records": records, "initial_whash": initial_whash,
        "final_whash": final_whash, "counts": counts,
    }


def _compare_life_pair(a: dict[str, object], b: dict[str, object], label: str) -> None:
    ra, rb = a["records"][-1], b["records"][-1]
    for key in ("spikes", "shash", "gsat", "vsat"):
        assert ra[key] == rb[key], f"{label}: final {key}: {ra[key]} != {rb[key]}"
    assert a["final_whash"] == b["final_whash"], f"{label}: weight hash differs"
    assert a["counts"] == b["counts"], f"{label}: {first_count_difference(a['counts'], b['counts'])}"
    print(f"{label}: PASS spikes={ra['spikes']} hash={ra['shash']} whash={a['final_whash']}")


def check_life_reference(seq: dict[str, object], reference: Path, label: str) -> None:
    """Compare a card sequence with the software model's exact golden files."""
    golden = json.loads((reference / "golden.json").read_text())
    record = seq["records"][-1]
    assert record["spikes"] == golden["total_spikes"], (
        f"{label}: spikes {record['spikes']} != software {golden['total_spikes']}"
    )
    assert record["shash"] == golden["spike_hash"].lower(), (
        f"{label}: hash {record['shash']} != software {golden['spike_hash']}"
    )
    assert record["gsat"] == golden["g_sat"] and record["vsat"] == golden["v_sat"], (
        f"{label}: saturation mismatch"
    )
    expected_counts = (reference / "counts.bin").read_bytes()
    assert seq["counts"] == expected_counts, (
        f"{label}: {first_count_difference(seq['counts'], expected_counts)}"
    )
    if "weight_hash" in golden:
        assert seq["final_whash"] == golden["weight_hash"].lower(), (
            f"{label}: weight hash {seq['final_whash']} != software {golden['weight_hash']}"
        )
    print(f"{label}: SOFTWARE REFERENCE PASS")


def check_life(driver: str, res: str, out: Path, reference: Path | None = None) -> None:
    split100 = [(500, 1)] + [(500, 0)] * 99
    whole50k = [(50_000, 1)]
    plain_split = _sequence(driver, res, out, "plain_split100", split100, None)
    plain_whole = _sequence(driver, res, out, "plain_whole50k", whole50k, None)
    _compare_life_pair(plain_split, plain_whole, "100x500 vs 50000")
    assert plain_split["final_whash"] == plain_split["initial_whash"]
    assert plain_whole["final_whash"] == plain_whole["initial_whash"]
    if reference is not None:
        check_life_reference(plain_split, reference / "plain", "plain 100x500")
        check_life_reference(plain_whole, reference / "plain", "plain 50000")

    # Put LEARN at absolute step 25,000 in both sequences.  The two 25,000-step
    # segments are the one-life reference with an in-life LEARN; the 100-segment
    # sequence has the same LEARN boundary after its 50th segment.
    learned_split = _sequence(driver, res, out, "learned_split100", split100, 50)
    learned_whole = _sequence(driver, res, out, "learned_whole2x25k", [(25_000, 1), (25_000, 0)], 1)
    _compare_life_pair(learned_split, learned_whole, "LEARN at 25000: 100x500 vs 2x25000")
    assert learned_split["final_whash"] != learned_split["initial_whash"], "LEARN did not change weights"
    assert learned_whole["final_whash"] != learned_whole["initial_whash"], "LEARN did not change weights"
    if reference is not None:
        check_life_reference(learned_split, reference / "learned", "LEARN 100x500")
        check_life_reference(learned_whole, reference / "learned", "LEARN 2x25000")
    print("CONTINUOUS-LIFE CHECK PASS (including noise, counts, and weights)")


def check_speed(driver: str, res: str, out: Path, min_xrt: float = 2.0) -> None:
    """Run the uniform sweep and require the selected real-time target."""
    text = command(driver, res, "sweep", res, 10000)
    (out / "speed.log").write_text(text)
    match = re.search(
        r"^uniform_10\.0Hz\s+\d+\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)x",
        text,
        re.MULTILINE,
    )
    assert match, f"no uniform_10hz result in:\n{text}"
    wall_ms, clk_mhz, us_step, xrt = map(float, match.groups())
    assert wall_ms > 0.0 and clk_mhz > 0.0, "sweep did not report measured wall time/clock"
    assert xrt >= min_xrt, f"10 Hz learning sweep is only {xrt:.2f}x real time"
    assert "SWEEP: learning=on" in text, "sweep did not enable plastic learning"
    assert "learn=normal" in text, "sweep did not use the normal (unlesioned) LEARN path"
    hashes = re.search(
        r"SWEEP:.*initial_whash=(0x[0-9a-fA-F]+) final_whash=(0x[0-9a-fA-F]+)",
        text,
    )
    assert hashes, f"sweep did not report weight hashes:\n{text}"
    assert hashes.group(1).lower() != hashes.group(2).lower(), (
        "LEARN left the plastic weights unchanged"
    )
    print(f"SPEED PASS: 10 Hz with LEARN={xrt:.2f}x real time "
          f"({us_step:.3f} us/step, {wall_ms:.3f} ms, inferred {clk_mhz:.3f} MHz)")


def check_tick(driver: str, res: str, out: Path, limit_ms: float = 25.0) -> None:
    nids = ",".join(str(i) for i in range(64))
    inputs = [("dc2", "punish"), ("d", "-"), ("da1", "punish"), ("dc2", "-"), ("d", "punish")]
    walls: list[float] = []
    log: list[str] = []
    for i, (odour, us) in enumerate(inputs):
        text = command(driver, res, "tick", res, odour, us, nids, 123, int(i == 0))
        log.append(text)
        m = re.search(r"TICK:.*?wall=([0-9.]+) ms", text)
        clock = re.search(r"clk_MHz=([0-9.]+)", text)
        if not m or not clock:
            raise RuntimeError(f"no TICK wall time/inferred clock in:\n{text}")
        wall = float(m.group(1))
        assert float(clock.group(1)) > 0.0, "TICK reported a zero inferred clock"
        walls.append(wall)
        print(f"tick {i + 1}: {wall:.3f} ms ({odour}+{us})")
        assert wall <= limit_ms, f"tick {i + 1} exceeded {limit_ms:g} ms: {wall:.3f} ms"
    (out / "tick.log").write_text("\n".join(log))
    print(f"TICK CHECK PASS: max={max(walls):.3f} ms over {len(walls)} ticks")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("groups", "life", "readout", "speed", "tick"))
    ap.add_argument("--driver", default=DRIVER_DEFAULT)
    ap.add_argument("--resource", default=RES_DEFAULT)
    ap.add_argument("--bundle", type=Path, default=Path.home() / "phase4_bundle32all")
    ap.add_argument("--life-reference", type=Path, default=None,
                    help="directory containing plain/ and learned/ software golden files")
    ap.add_argument("--min-xrt", type=float, default=2.0,
                    help="minimum 10 Hz learning speed (1.8 for DDR3-1333)")
    ap.add_argument("--tick-limit-ms", type=float, default=25.0,
                    help="complete 500-step tick limit (30 for DDR3-1333)")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/fly-card-check"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "groups":
        check_groups(args.driver, args.resource, args.bundle, args.out_dir)
    elif args.mode == "life":
        check_life(args.driver, args.resource, args.out_dir, args.life_reference)
    elif args.mode == "readout":
        check_readout(args.driver, args.resource, args.bundle, args.out_dir)
    elif args.mode == "speed":
        check_speed(args.driver, args.resource, args.out_dir, args.min_xrt)
    else:
        check_tick(args.driver, args.resource, args.out_dir, args.tick_limit_ms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
