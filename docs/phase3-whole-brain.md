# Phase 3 Build Log: Whole 138,639-Neuron FlyWire v783 Brain in DDR3 on Stratix V

Date: 2026-12-31.
Labels: **[M]** measured by us, **[P]** published upstream, **[E]** our estimate.

Phase 3 puts the *entire* FlyWire v783 connectome — `138,639` neurons and
`15,091,983` synapses — into the 4 GiB DDR3 of a single retired Stratix V
Catapult v2 ("Storey Peak") card, runs it bit-exact against the Phase 1
fixed-point integer model, and beats real time at 10 Hz uniform firing.

**Verdict: Phase 3 Done Gate PASSED — `sugar_200hz` (100,000 steps, 10.0 s of
brain time) and `uniform_10hz` (10,000 steps, 1.0 s) both bit-exact on real
Stratix V silicon: all `138,639` per-neuron spike counts, totals, hashes and
saturation counters match, 0 mismatches.**

## 1. What was built

The static connectome is packed once by [`tools/pack_brain.py`](../tools/pack_brain.py)
into 512-bit DDR3 beats: each 64-byte beat holds 16 edges, one per lane,
as `[31]=valid, [30:18]=int13 weight, [17:4]=dst_row, [3:0]=dst_lane`.
CSR rows are padded to 16-edge beats. The whole brain packs to
**1,011,255 beats (64.72 MB)**.

The engine ([`hw/rtl/fly_brain_engine.sv`](../hw/rtl/fly_brain_engine.sv) +
[`hw/rtl/fly_brain_lane.sv`](../hw/rtl/fly_brain_lane.sv)) sweeps 16 lanes
per step over rows `0..ceil(N/16)-1`, overlapped with DDR3 CSR fetch into
the other accumulator bank. Key features:

- **16-lane LIF pipeline** (8 stages), `v24f12_g24f8_rnd` fixed point
  (`v_th_q = 104262`, `gain_q = 327`, `decay_s_q = 64238`), 18-step spike
  delay ring (1 bit per neuron per lane), double-buffered 25-bit signed
  accumulators with write-to-read forwarding for consecutive same-row
  deliveries.
- **Credit-controlled beat FIFO** (depth 256) feeding an 8-edge half-beat
  distributor (`hb_valid`/`slot_fire`) that issues one edge per bank per
  cycle, so LIF and delivery overlap without bank clashes.
- **64-bit ARX `spike_hash`** folding `{step, 2'b00, row14, mask16}` per
  (step, row) group — the catch-all bit-exact check.
- Host ([`hw/rtl/fly_brain_host.sv`](../hw/rtl/fly_brain_host.sv)): Avalon-MM
  BAR0 register file (`SYSID = 0xFB030001`) plus a 512-bit DDR3 PIO stream
  muxed with the engine while idle, used to load the bundle at 28.6 MB/s.
- Board ([`hw/board_brain/fly_brain_board.sv`](../hw/board_brain/fly_brain_board.sv)):
  Stratix V `5SGSMD5K2F40I3L`, 72-bit ECC 4 GiB DDR3-1600 EMIF, PCIe Gen2 x8
  Hard IP, JTAG fallback, on-chip die-temperature sensor.

The datapath was widened from 22-bit to **24-bit `v`/`g`** to match the
golden exactly (see §5, bug 1). All 18 offline unit + RTL tests pass
(`.venv/bin/python -m unittest discover -s tests -v`), including a
collision-heavy synthetic network and a 1,000-neuron FlyWire slice run
through `tb_fly_brain.sv` over 300 steps.

## 2. Stratix V Resource Utilization & Timing (Quartus 25.1) **[M]**

| Metric | Measured (`fly_brain_board`) | Device capacity (`5SGSMD5K2F40I3L`) | Utilization |
|---|---:|---:|---:|
| Logic (ALMs) | **`30,322`** | `172,600` | `18%` |
| Registers | **`48,695`** | — | — |
| Block RAM (M20K blocks) | **`1,476`** (`24,476,104` bits) | `2,014` (`41,246,720` bits) | `73%` |
| DSP blocks | **`160`** | `1,590` | `10%` |
| PLLs | **`10`** | `72` | `14%` |
| `afi_clk` setup slack (Slow 850 mV, 100 °C) | **`-1.075 ns`** (`TNS = -6335.855`) | `5.000 ns` period | Fmax `164.61 MHz` |

Timing note: `afi_clk` (the 200 MHz DDR3 AFI clock) is the only negative
domain; **all of the worst 400 detailed paths are inside the vendor
`alt_mem_ddrx_controller` IP — no `u_host`/`u_eng` path appears in the worst
400**. The engine RTL itself closes cleanly. `164.61 MHz` sits inside the
documented `150–166.7 MHz` (DDR3-1333) fallback band, and the design is
functionally bit-exact at the programmed clock on silicon (§3). The next
worst domain has `+0.146 ns` slack.

## 3. Real Stratix V Hardware Verification (Done Gate) **[M]**

Card programmed volatile SRAM only over JTAG (flash untouched), PCIe link
restored, `SYSID=0xfb030001`, `cal_ok=1 cal_fail=0`, Gen2 x8.

Bundle load:

```
Loaded N=138639, beats=1011255 (64.72 MB) into DDR3 in 2.265 s
(28.6 MB/s, 64-beat spot-check OK); CSR+stim SRAM in 0.022 s
```

Done Gate verify (both trials bit-exact against the packed golden):

```
[PASS] sugar_200hz:   steps=100000 (10.0s) spikes=189131 (exp 189131)
       shash=0x2c87be424a8147ac (exp 0x2c87be424a8147ac) sat=0/0
       count_mismatches=0/138639 | 4.339s hw (2.30x RT, 43.39 us/step,
       beats=1911453, lif_w=263733, deliv_w=945751)
[PASS] uniform_10hz:  steps=10000 (1.0s) spikes=1385533 (exp 1385533)
       shash=0xd8986189a0f4a8cd (exp 0xd8986189a0f4a8cd) sat=0/35570
       count_mismatches=0/138639 | 0.443s hw (2.26x RT, 44.33 us/step,
       beats=10086060, lif_w=1879775, deliv_w=16714)
VERIFY ALL PASS (0 mismatches across all 138639 neurons)
```

The 10 s `sugar_200hz` run matches the Phase 0 MN9 behaviour (`107.40 Hz`
proboscis drive) with **0 saturation** on either counter.

## 4. Speed & Power Sweep on Real Silicon **[M]**

10,000 steps per load, `fly_pcie sweep` on the programmed card:

| Load | Spikes | µs/step | xRT | beats/step | DDR3 MB/s | `lif_wait` % | `deliv_wait` % | sat (g/v) | Die temp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform_0.5Hz` | 68,838 | 43.41 | 2.30x | 49.8 | 73.4 | 0.0% | 0.1% | 0/0 | 43 °C |
| `uniform_1.0Hz` | 138,494 | 43.43 | 2.30x | 100.9 | 148.7 | 0.1% | 0.1% | 0/0 | 43 °C |
| `uniform_2.0Hz` | 277,040 | 43.48 | 2.30x | 202.1 | 297.5 | 0.2% | 0.1% | 0/0 | 43 °C |
| `uniform_5.0Hz` | 693,705 | 43.66 | 2.29x | 506.7 | 742.7 | 0.6% | 0.1% | 0/0 | 43 °C |
| `uniform_10.0Hz` | 1,385,859 | 44.33 | 2.26x | 1009.9 | 1458.2 | 2.1% | 0.0% | 0/34,422 | 43 °C |
| `uniform_20.0Hz` | 2,774,191 | 61.12 | 1.64x | 2021.0 | 2116.4 | 29.0% | 0.0% | 0/63,020 | 43 °C |
| `uniform_40.0Hz` | 5,543,794 | 120.69 | 0.83x | 4037.3 | 2140.9 | 64.0% | 0.0% | 0/132,736 | 43 °C |
| `sugar_100Hz` | 10,379 | 43.40 | 2.30x | 10.3 | 15.2 | 0.0% | 0.1% | 0/0 | 43 °C |
| `sugar_200Hz` | 18,886 | 43.40 | 2.30x | 19.1 | 28.1 | 0.0% | 0.1% | 0/0 | 43 °C |

The LIF sweep floor is ~43.4 µs/step regardless of load (the 138,639-neuron
sweep dominates until delivery pressure grows). The card **beats real time
at 10 Hz (2.26x)** and stays above real time at 20 Hz (1.64x); at 40 Hz the
LIF stage waits on delivery 64% of cycles (the busiest-bank bound predicted
in Phase 1). Die temperature stayed at 43–44 °C through every run.

Wall power (server BMC Redfish `PowerConsumedWatts`, whole-chassis draw
including host CPU and PCIe passthrough VM):

| Condition | Whole-host wall power |
|---|---:|
| Idle (card programmed, not running) | **236 W** |
| Running, 10 Hz uniform soak (60 s) | **261–280 W** |
| Running, 40 Hz uniform soak (60 s) | **242–267 W** |

So the card's incremental draw is **tens of watts** (whole-host delta
+10 to +44 W, iLO reading is coarse/smoothed, so this is a bound, not a
card-only figure). Soak stability: 10 Hz held 44.31 µs/step for 1,400,000
steps (140 s of brain time) and 40 Hz held 120.8 µs/step for 500,000 steps,
both at 43–44 °C.

## 5. Bugs Hit & Fixed (Build Log Notes)

1. **`spike_hash` mismatch at ≥200 steps on the 1,000-neuron slice (RTL
   arithmetic).** Totals, saturation counters and all per-neuron counts
   matched; only the hash diverged. Per-step (step, row, mask) tracing
   isolated exactly three neurons firing one step off (nids 537, 483, 472),
   each with ~470–480 inputs and a single output — slow integrators whose
   threshold crossings were borderline. Delivery schedules into them were
   proven identical to golden, and a Python replica of the lane's exact
   22-bit arithmetic reproduced the shifts exactly while a 24-bit replica
   matched golden exactly. Root cause: the lane's 22-bit `v`/`g` vs the
   golden's 24-bit introduced ±1-unit `dv` rounding drift. **Fix: widened
   `fly_brain_lane.sv` to 24-bit `v`/`g`** (`V_TH_Q` 26065 → 104262,
   saturation ±2^23, `g << 4`). Slice 200 and 300 steps pass with 0
   mismatches including the hash; all 18 tests pass.
2. **M20K overflow on first fit (RAM inference).** `quartus_fit` failed:
   the design needed more than the device's 2,014 M20Ks (~3,102 inferred).
   Each `sdp_ram` inferred as one M20K per data bit (e.g. the 256×512 beat
   FIFO → 512 blocks) because the fitter cannot merge unmerged bit-slices
   before its block-count pre-check. **Fix: chunked `sdp_ram` into ≤2048-deep
   sub-RAMs** (`sdp_ram_chunk`); at depth ≤ 2048 Quartus packs W bits into
   `ceil(W/9)` M20Ks. Fit then succeeded: 1,476/2,014 RAM blocks (73%).
3. **`sugar_200hz` "failure" on first silicon verify (host-tool parse
   bleed).** `uniform_10hz` passed perfectly, but sugar reported 13.86 M
   spikes (expected 189,131) — exactly the 10 Hz Poisson signature, i.e.
   the run had `uniform_prob=16777`, not 0. `cmd_verify`'s `parse_json_u64`
   did an unbounded `strstr` from `"sugar_200hz"`; the sugar section has no
   `uniform_prob` field, so it bled into the `uniform_10hz` section and
   picked up 16777. Hardware was correct all along. **Fix: bounded
   `parse_json_u64_in` (search within the section's closing `}`); both
   trials then pass, 0 mismatches.**

## 6. Comparison with Prior Art **[M] vs [P]**

| System | Hardware | Connectome | Speed | On-chip learning? |
|---|---|---|---|---|
| Loihi 2 [P] | 12× Loihi 2 | FlyWire v783 (static, 9-bit weights) | 18.6x RT (quiet sugar) / 0.57x RT (10 Hz) | No |
| FPGAFly [P] | 1× Gowin GW5AST-LV138 @ 80 MHz | Male CNS 166.7k / 25.6M (static) | ~1.15x RT | No |
| **`fly-brain-fpga` Phase 3 [M]** | 1× Stratix V Catapult v2 | FlyWire v783 (13-bit weights, 0 clipping) | **2.30x RT (quiet sugar) / 2.26x RT (10 Hz)** | Phase 4 |

Phase 3 loses to Loihi 2 on quiet brains (18.6x vs 2.30x) and wins at
10 Hz (2.26x vs 0.57x) — as predicted in Phase 1. Learning, wall-power
precision and the interactive demo are Phase 4–5 work.

## 7. Next

Phase 4: enable the on-chip 18,674-edge KC→MBON learning table, verify all
four arms (`learn`, `lesion`, `shuffle`, `reversed`) across 5 seeds on the
Stratix V card, and test sequential A-then-B odour memory retention.
