# Phase 2 Build Log: 1,000-Neuron Hardware Slice & On-Chip Learning on Stratix V

Date: 2026-12-31.
Labels: **[M]** measured by us, **[P]** published upstream, **[E]** our estimate.

Phase 2 puts the exact Phase 1 fixed-point integer datapath (`v22f10_g22f8_rnd`), 32-bit Murmur3 counter RNG, 18-step spike delay ring, and on-chip integer KC→MBON plasticity engine into SystemVerilog RTL, verifies it in `iverilog`, closes timing in Quartus Prime 25.1 for the Stratix V Catapult v2 (`5SGSMD5K2F40I3L`), and proves **1,000,000 continuous steps bit-for-bit identical to the CPU reference model on real Stratix V silicon**.

**Verdict: Phase 2 Done Gate PASSED — 3,194 / 3,194 Avalon-MM checks, 0 mismatches on real Stratix V hardware.**

## 1. Real 1,000-Neuron FlyWire v783 Olfactory Microcircuit

Extracted deterministically with [`tools/extract_slice.py`](../tools/extract_slice.py) from the FlyWire v783 connectome (`min_syn >= 5`, `8x` `ALPN->KC` gain, `ELN_NEGATE` applied):

| Population | Count | Role in slice |
|---|---:|---|
| `ORN_DC2` / `ORN_D` | `20` / `31` | Odour A / Odour B sensory inputs |
| `PPL1` DANs | `12` | Direct punishment dopamine drive (`dan_mask`) |
| `approach` / `avoid` MBONs | `29` / `18` | Behavioural readout populations |
| Olfactory relay + KCs (`ALPN`, `KC`, `APL`, `LH`, etc.) | `890` | Top-ranked olfactory relay & mushroom-body Kenyon cells |
| **Total neurons (`N`)** | **`1,000`** | Fits in 10-bit local IDs (`1,024`-entry M20K tables) |
| **Static synapses** | **`3,613`** | Packed 32-bit CSR rows (`int13` signed weight + `10-bit` target) |
| **Plastic KC→MBON synapses** | **`3,023`** | On-chip SRAM (`w0_q` baseline + `w_q` live weight in Q13.8) |

Even on this 1,000-neuron microcircuit, 15 paired CS+US trials (`300 ms` each, `eta = 5e-6`, `lam = 0.01`, `k_dep_q = 4,971`, `lam_q = 655`) collapse the `ORN_DC2` approach MBON rate from **`14.02 Hz → 1.38 Hz`** (`-90.2%`) while leaving unpaired `ORN_D` approach high (`11.72 → 9.54 Hz`) **[M]**.

## 2. RTL Architecture & Hardware Verification Harness

All Phase 2 RTL is plain, portable SystemVerilog under [`hw/rtl/`](../hw/rtl/):

- [`hw/rtl/sdp_ram.sv`](../hw/rtl/sdp_ram.sv): Inferred Stratix V M20K simple dual-port RAM (`ramstyle = "M20K"`).
- [`hw/rtl/fly_rng.sv`](../hw/rtl/fly_rng.sv): 8-stage pipelined 32-bit Murmur3 counter RNG (`mix32(mix32(seed + step*S1 + nid*S2)) >> 8`), splitting every `32×32` constant multiply into three `16×16` partial products so every DSP stage closes well above `200 MHz` with zero DSP cascading.
- [`hw/rtl/fly_slice_engine.sv`](../hw/rtl/fly_slice_engine.sv): Single-lane 1,024-neuron engine implementing the exact Phase 1 step-order contract:
  - Phase A (`ST_DELIV_*`): Pops delayed spikes from the 18-slot M20K ring buffer (`18 × 1,024 × 10b`) and accumulates static (`w << 8`) and plastic (`±w_q`) deltas into `acc_ram`.
  - Phase B (`ST_LIF_SCAN` / `ST_LIF_DRAIN`): 8-stage pipelined LIF update aligned with `fly_rng`, tracking `total_spikes`, `g_sat_cnt`, `v_sat_cnt`, per-neuron `cnt_ram`, and a 64-bit ARX stream hash `spike_hash` over every `{step, nid}` spike event.
  - Phase C (`ST_LEARN_*` / `ST_FORGET_*`): Full on-chip integer plasticity FSM (`dan_sum`, `dep`, `0.1*w0` floor, `lam` recovery, `LESION` and `SHUFFLE` control bits, `FORGET` baseline restore, and `weight_hash`). All wide multiplies are decomposed into single-DSP `22×22` / `22×16` partial products.
- [`hw/rtl/fly_slice_host.sv`](../hw/rtl/fly_slice_host.sv): 32-bit Avalon-MM slave (`SYSID = 0xFB020001`) exposing control/status/telemetry registers and all on-chip tables.
- [`hw/board/fly_slice_board.sv`](../hw/board/fly_slice_board.sv): Top-level Catapult v2 harness (`125 MHz` onboard oscillator → fractional PLL → `200 MHz` core clock + Qsys JTAG-to-Avalon-MM master bridge + LED status indicators).
- [`hw/sim/tb_fly_slice.sv`](../hw/sim/tb_fly_slice.sv) & [`tools/phase2_vectors.py`](../tools/phase2_vectors.py): Unified command-stream vector format (`W`, `POLL`, `E`, `P`) executed identically by `iverilog` simulation and by Quartus System Console (`hw/board/fly_slice_card.tcl`, coalescing contiguous writes/reads into 256-word Avalon bursts over JTAG).

## 3. Simulation & Hardware Results **[M]**

### 3.1 `iverilog` RTL Verification **[M]**

| Testbench suite | Neurons / Edges | Checks | Mismatches |
|---|---|---:|---:|
| Synthetic 64N full control suite (`baseline`, 3× `train+LEARN`, `post_learn`, `LESION`, `SHUFFLE`, `FORGET`) | `64` / `256` + `32` plastic | `195` | **`0`** |
| Real 1,000N FlyWire olfactory slice (`300` steps × 6 stages, full per-neuron count checks) | `1,000` / `3,613` + `3,023` plastic | `2,057` | **`0`** |

### 3.2 Stratix V (`5SGSMD5K2F40I3L`) Resource Utilization & Timing (Quartus 25.1) **[M]**

| Metric | Measured (`fly_slice_board`) | Device capacity (`5SGSMD5K2F40I3L`) | Utilization |
|---|---:|---:|---:|
| Logic (ALMs) | **`2,469`** | `172,600` | `1.4%` |
| Registers | **`3,270`** | — | — |
| Block RAM (M20K blocks) | **`60`** (`894,752` bits) | `2,014` (`41.25 Mb`) | `3.0%` |
| DSP blocks | **`25`** | `1,590` | `1.6%` |
| PLLs | **`1`** (`125 → 200 MHz`) | `72` | `1.4%` |
| Setup slack (`200 MHz`, Slow 850 mV `100 °C`) | **`+0.011 ns`** (`TNS = 0.000`) | `5.000 ns` period | **Closed @ 200 MHz** |
| Setup slack (`200 MHz`, Fast 850 mV `100 °C` / `-40 °C`) | **`+2.168 ns`** / **`+2.395 ns`** | `5.000 ns` period | **Closed @ 200 MHz** |
| Setup slack (`200 MHz`, Slow 850 mV `-40 °C` extreme cold) | `-0.181 ns` (`Fmax = 193.0 MHz`) | `5.000 ns` period | Bench runs `+45–65 °C` |
| Hold / Recovery / Removal / Min Pulse Width (all 4 corners) | All positive (`TNS = 0.000`) | — | **Pass** |

### 3.3 Real Stratix V Hardware Verification (15-Trial Conditioning + 1,000,000 Steps) **[M]**

Programmed volatile SRAM over JTAG (`SYSID = 0xFB020001`, flash untouched) and executed `card_1m_and_learn.cmd` (`33,761` Avalon-MM writes, `3,194` bit-exact register/SRAM checks across 20 stages):

| Stage | Steps (brain time) | Total spikes | `spike_hash` (64-bit ARX) | `dan_sum` / `weight_hash` | Approach MBONs | Overflows (`g/v`) | Measured cycles @ 200 MHz | Silicon time / Speedup |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `baseline_dc2` | `3,000` (`0.3 s`) | `6,791` | `0xed8c6e5357bdabca` | — | **`14.02 Hz`** | `0 / 0` | `3,415,079` | `17.08 ms` (`17.6×` RT) |
| `train_1 .. train_15` (`15×` CS+US + on-chip `LEARN`) | `15 × 3,000` (`4.5 s`) | `6,757–7,472` / trial | Exact (`15/15`) | `333–426` / `0xc34511c1c88d931a` (final) | `35.52 → 22.76 Hz` | `0 / 0` | `3.42–3.44 M` / trial | `17.2 ms` / trial |
| `post_learn_dc2` (1,000 per-neuron counts checked) | `3,000` (`0.3 s`) | `6,487` | `0x8de1d31da3828a7c` | `0xc34511c1c88d931a` | **`1.38 Hz`** (`-90.2%`) | `0 / 0` | `3,410,915` | `17.05 ms` (`17.6×` RT) |
| `lesion_check` (`LESION=1`) | `3,000` (`0.3 s`) | `6,917` | `0x94fd4fd85e8c7a6c` | `368` / `0xdd120a361b555102` | `20.69 Hz` | `0 / 0` | `3,429,680` | `17.15 ms` (`17.5×` RT) |
| `shuffle_check` (`SHUFFLE=1`) | `3,000` (`0.3 s`) | `6,916` | `0x0fc8e2d5ec15a628` | `374` / `0x54ac5ab0e9643c29` | `21.26 Hz` | `0 / 0` | `3,438,383` | `17.19 ms` (`17.5×` RT) |
| `FORGET` (baseline weight restore) | — | — | — | `0xd52e0ccdc7fdf355` | — | — | — | Exact |
| **`long_1000000steps` (all 1,000 counts checked)** | **`1,000,000` (`100.0 s`)** | **`2,470,891`** | **`0xe9b9328fa0c0a480`** | — | `34.76 Hz` | **`0 / 0`** | **`1,147,608,486`** | **`5.738 s` (`17.43×` RT)** |

**Result:** `PASS: 3194 checks, 0 mismatches (33761 writes, 226.74 s)` — every spike hash, total spike count, overflow counter, plastic weight hash, DAN sum, and all `1,000` per-neuron spike counts after `post_learn_dc2` and after `1,000,000` continuous steps matched the CPU software model **bit for bit on real Stratix V silicon**.

## 4. Bugs Hit & Fixed (Build Log Notes)

1. **SystemVerilog unsigned concatenation trap (`fly_slice_engine.sv`):** Writing `{{7{G_MAX[21]}}, G_MAX}` produces an *unsigned* vector in SystemVerilog regardless of `G_MAX`'s signedness, causing `(g_sum_raw < g_min_ext)` to treat negative conductances as huge positive numbers and trip `g_sat_cnt` on every neuron. Caught immediately in the first `iverilog` run; fixed by wrapping every sign-extended concatenation in `$signed(...)`.
2. **Quartus `initial` loop limit (`sdp_ram.sv`):** Quartus Standard does not define `SYNTHESIS`, so an `ifndef SYNTHESIS` simulation zero-init loop on the `20,480`-entry delay-ring RAM hit `Error (10106): loop must terminate within 5000 iterations`. Guarded with `` `ifdef __ICARUS__ `` (hardware relies on `CMD_RESET_STATE`).
3. **Signed constant literal overflow (`fly_slice_engine.sv`):** `-22'sd2097152` triggers `Warning (10259)` in Quartus because `+2097152` overflows a 22-bit signed literal before unary negation; replaced with exact two's-complement `22'sh200000`.
4. **200 MHz timing closure progression (Stratix V speed-grade 3):**
   - Build 1 (`-5.316 ns`): back-to-back DSP multipliers (`w_min` and `rec_val`) in `ST_LEARN_CALC` → split `w_min` into `ST_LEARN_MUL1` and recovery into `ST_LEARN_REC`.
   - Build 2 (`-2.268 ns`): `64×32` multiply in `ST_LEARN_MUL3` cascaded multiple DSPs → decomposed `MUL1/2/3` into single-DSP `16×16` / `22×22` / `22×16` partial products.
   - Build 3 (`-1.021 ns`): `nid * RNG_S2` in `fly_rng` Stage 0 → replaced with a running `+ RNG_S2` accumulator during `ST_LIF_SCAN`.
   - Build 4 (`-0.383 ns`): unregistered `u_cnt_ram` M20K output feeding DSP input + single-cycle `32×32` constant multiplies in `fly_rng` → added `ST_LEARN_KC_LATCH` and pipelined `fly_rng` to 8 stages (`16×16` partial products).
   - Build 5 (`-0.674 ns` → **`+0.011 ns` Slow `100 °C`**): registered M20K `g_rd`/`acc_rd` into the spare LIF pipeline slot before saturation and folded disjoint bit ranges in `ST_LEARN_MUL3B` (`m3_a0b0 [37:0]` and `m3_a2b0<<44 [63:44]` do not overlap).

## 5. Next: Phase 3 (Whole 138,639-Neuron Brain in DDR3)

Phase 2 proved the exact LIF, counter RNG, delay ring, and on-chip plasticity arithmetic bit-for-bit on Stratix V silicon at `200 MHz`. Phase 3 scales this verified core to **16 parallel lanes** covering all `138,639` neurons with the `15.1M`-edge FlyWire v783 CSR connectome in the card's `4 GiB` DDR3-1600 ECC memory over PCIe Gen3 x8, measuring speed across `0.5–40 Hz` and wall power idle vs running.
