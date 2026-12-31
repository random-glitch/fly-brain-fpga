# Phase 1 Build Log: Fixed-Point Integer Model & Cycle-Level Go/No-Go

Date: 2026-12-31.
Labels: **[M]** measured by us, **[P]** published upstream, **[E]** our estimate.

Phase 1 removes the two remaining pre-RTL risks before committing Stratix V bench time:
1. Does whole-brain associative odour-aversion learning survive pure fixed-point integer arithmetic (LIF dynamics, counter RNG, and on-chip KC→MBON plasticity) with zero silent overflows across 5 seeds?
2. Do real biological spike traces and high-rate uniform loads beat real time (`100 µs` per `0.1 ms` step) with `>= 30%` headroom (`<= 70 µs/step`) on our measured Storey Peak DDR3-1600 ECC memory subsystem and banked accumulators?

**Verdict: GO for Phase 2 RTL & hardware bring-up.**

## 1. Exact Integer Datapath & Step-Order Contract (RTL Spec)

Implemented in [`sim/fixed_point_model.py`](../sim/fixed_point_model.py) with two bit-identical backends (`FixedPointBrainCPU` in NumPy and `FixedPointBrainGPU` in PyTorch `int64`). Because `int64` scatter-add is associative, CPU and GPU match **0 / 139,248 neuron mismatches across 15,009 spikes over 3,000 whole-brain steps** (`2.71 s` CPU / `2.55 s` GPU) **[M]**.

- **Shifted synapse-unit coordinates:** `v_rel = (v - V_REST) / W_SYN` so rest = `0`, threshold = `7.0 / 0.275 = 25.4545...` synapse units (`v_th_q = round(25.454545 * 2^v_frac)`). Static DDR3 edge weights (`int13`, `-2,405..+1,897`, including `8x` `ALPN->KC` in `-384..+552`) shift directly into `g` with zero per-synapse multiply.
- **Exact per-step order (`dt = 0.1 ms`, `DELAY = 18` steps, `REFR = 22` steps -> `REFR_INIT = 21`):**
  1. Deliver spikes from `t - 18` into `g` (static `w << g_frac`, plastic `w_q << (g_frac - w_frac)`); saturate to `[g_min, g_max]` and increment `g_add_sat` on every clamp.
  2. For active neurons (`r == 0`): `dv = (( (g << (v_frac - g_frac)) - v ) * GAIN_Q + HALF) >>> c_bits`, `vn = sat(v + dv, v_min, v_max)` (incrementing `v_update_sat` on clamp). Uses **1 multiplier** (`v + (g - v)*gain = v*decay_m + g*gain`).
  3. Synaptic decay: `g_next = (g * DECAY_S_Q + HALF) >>> c_bits` (**1 multiplier**).
  4. Threshold & stimulus RNG: `fired = (vn > v_th_q) & (r == 0) & ~is_stim`; `poisson = (mix32(mix32(seed + step*S1 + nid*S2)) >> 8) < prob_u24`; `spk = fired | poisson`.
  5. Reset & refractory: if `spk`, `v = 0`, `g = 0`, `r = 21`; else `v = vn`, `g = g_next`, `r = max(r - 1, 0)`.
- **Per-trial integer plasticity (`18,674` KC→MBON edges in on-chip SRAM):**
  - Hardware counts per-KC spikes (`kc_cnt`) and summed punish-DAN spikes (`dan_sum`) over each `300 ms` trial.
  - `step = -((kc_cnt * dan_sum * w0_q * K_DEP_Q + HALF_P) >> 30)` with `K_DEP_Q = round((eta / (0.3^2 * 12)) * 2^30) = 4,971` at `eta = 5e-6`.
  - Clamp to `[0.1 * w0_q, w0_q]` and apply integer recovery `((w0_q - w_clip) * 655 + 32768) >> 16` (`lam = 0.01`).

## 2. Bit-Width Sweep & Overflow Audit (Seed 0, `learn` + `lesion`) **[M]**

Run with `sim/run_phase1_sweep.py` across 6 candidate widths:

| Config (`v` / `g` / `w_p` / `c` / rounding) | `learn dc2` Δ (Hz) | `learn d` Δ (Hz) | `lesion dc2` Δ (Hz) | `g_sat` | `v_sat` | Peak `\|g\|` (syn) | `v` range (syn) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v18f8_g18f6_trunc` (18b/18b, trunc) | `+10.74` | `+1.80` | `-0.66` | `658` | `808,070` | `2,048.0` *(sat)* | `[-512.0, +58.2]` *(sat)* |
| `v20f10_g20f8_trunc` (20b/20b, trunc) | `+10.90` | `+1.98` | `-0.87` | `580` | `804,403` | `2,048.0` *(sat)* | `[-512.0, +56.1]` *(sat)* |
| `v20f10_g20f8_rnd` (20b/20b, round) | `+11.00` | `+1.63` | `-0.74` | `606` | `815,101` | `2,048.0` *(sat)* | `[-512.0, +56.2]` *(sat)* |
| **`v22f10_g22f8_rnd` (22b/22b, round)** | **`+11.00`** | **`+1.63`** | **`-0.74`** | **`0`** | **`0`** | **`2,578.5`** | **`[-1,272.9, +56.2]`** |
| `v24f12_g22f8_rnd` (24b/22b, round) | `+11.03` | `+1.98` | `-0.84` | `0` | `0` | `2,578.5` | `[-1,279.3, +53.5]` |
| `v24f12_g24f10_rnd` (24b/24b, round) | `+10.72` | `+1.79` | `-1.28` | `0` | `0` | `2,578.6` | `[-1,265.4, +54.3]` |

**Key finding:** 20-bit `v`/`g` (`±512` / `±2048` syn) clips strongly inhibited hubs (`~800k` negative-voltage saturations and `~600` conductance saturations). Widening by just **2 bits** to **`v22f10_g22f8_rnd`** (`v`: signed Q12.10 = 22b, `g`: signed Q14.8 = 22b, `w_plastic`: Q13.8 = 21b, `c`: Q0.16 = 16b, round-half-up) eliminates **100% of overflows** with `3.18x` headroom on `g` and `1.60x` headroom on negative `v`.

## 3. Five-Seed × Four-Arm Integer Validation (`v22f10_g22f8_rnd`) **[M]**

Total simulated across 5 seeds (`seed0 = 0..4`) × 4 arms: **`19,944,382` spikes**, **`0` conductance overflows**, **`0` voltage overflows** (global peaks: `max|g| = 2,578.53 syn`, `v ∈ [-1,280.94, +60.32] syn`).

| Seed | `learn dc2` Δ (Hz) | `learn d` Δ (Hz) | `lesion dc2` Δ (Hz) | `shuffle dc2` Δ (Hz) | `reversed d` Δ (Hz) | `reversed dc2` Δ (Hz) | Overflows (`g/v`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `+11.00` | `+1.63` | `-0.74` | `+0.70` | `+11.30` | `+1.72` | `0 / 0` |
| `1` | `+10.90` | `+1.14` | `-0.92` | `-0.09` | `+11.40` | `+1.52` | `0 / 0` |
| `2` | `+11.29` | `+1.72` | `-0.45` | `+0.23` | `+11.52` | `+1.82` | `0 / 0` |
| `3` | `+11.26` | `+1.96` | `-0.16` | `+1.35` | `+11.65` | `+2.13` | `0 / 0` |
| `4` | `+11.56` | `+1.90` | `+0.36` | `+1.19` | `+11.71` | `+2.32` | `0 / 0` |
| **Mean ± SD [M]** | **`+11.20 ± 0.23`** | **`+1.67 ± 0.29`** | **`-0.38 ± 0.45`** | **`+0.68 ± 0.55`** | **`+11.52 ± 0.15`** | **`+1.90 ± 0.29`** | **`0 / 0`** |
| **Published float32 [P]** | `+11.05 ± 0.6` | `+1.43` | small | small | flips to `d` | small | — |

Mean approach-MBON firing rates across the 5 integer seeds:
- `learn`: `dc2` collapses **`11.46 → 0.33 Hz`** (published `[P]`: `11.3 → 0.3 Hz`); unpaired `d` stays at `12.53 → 10.94 Hz`; never-paired `da1` stays at `2.18 → 1.68 Hz` (`+0.50 ± 0.06 Hz`).
- `reversed`: `d` collapses **`12.53 → 0.75 Hz`** while `dc2` stays at `11.46 → 9.63 Hz`.
- **5/5 seeds PASS** every Phase 1 integer gate criterion.

## 4. Cycle-Level Bank & DDR3 Replay (`sim/cycle_model.py`) **[M/E]**

Parameterized directly from our measured Storey Peak DDR3-1600 ECC random-burst silicon curve in [`storey-ddr3`](https://github.com/random-glitch/storey-ddr3) (`512-bit` / `64 B` Avalon-MM EMIF @ `200 MHz` AFI, `2,914 MB/s` @ 64 B up to `10,827 MB/s` @ 4 KB, `182 ns` single-burst round-trip fill, `+4%` refresh overhead).

### 4.1 Real Conditioning Traces (2.7M-edge `min_syn >= 5` graph, `seed0 = 0`)

| Architecture | Trace | Mean rate | Step mean / p99 (`µs`) | Speed | Headroom | LIF / DDR3 / Bank (`µs`) |
|---|---|---:|---:|---:|---:|---:|
| `16L @ 200 MHz` (hash) | `baseline_dc2` | `0.18 Hz` | `43.60 / 43.59` | **`2.29x` RT** | **`+56.4%`** | `43.59 / 0.27 / 0.15` |
| `16L @ 200 MHz` (hash) | `post_dc2` | `0.16 Hz` | `43.60 / 43.59` | **`2.29x` RT** | **`+56.4%`** | `43.59 / 0.26 / 0.14` |
| `16L @ 200 MHz` (hash) | `train_t1_dc2_us` | `0.36 Hz` | `43.60 / 43.59` | **`2.29x` RT** | **`+56.4%`** | `43.59 / 0.43 / 0.24` |
| `32L @ 200 MHz` (hash) | `train_t1_dc2_us` | `0.36 Hz` | `21.84 / 21.84` | **`4.58x` RT** | **`+78.2%`** | `21.84 / 0.43 / 0.17` |

### 4.2 Full FlyWire v783 Graph (15.1M edges — Shiu Sugar Taste & Loihi Load Sweep)

| Load | `16L @ 200 MHz` (hash) | `16L @ 150 MHz` (hash) | `32L @ 200 MHz` (hash) | DDR3 / Bank @ 16L-200 (`µs`) |
|---|---:|---:|---:|---:|
| Real Shiu sugar (`200 Hz`) | `43.41 µs` (**`2.30x` RT**, `+56.6%`) | `57.87 µs` (**`1.73x` RT**, `+42.1%`) | `21.75 µs` (**`4.60x` RT**, `+78.3%`) | `0.26 / 0.16` |
| Uniform `1 Hz` | `43.40 µs` (`2.30x` RT) | `57.87 µs` (`1.73x` RT) | `21.75 µs` (`4.60x` RT) | `1.04 / 0.63` |
| Uniform `10 Hz` *(Loihi: `0.57x` [P])* | **`43.40 µs` (`2.30x` RT, `+56.6%`)** | **`57.87 µs` (`1.73x` RT, `+42.1%`)** | **`21.75 µs` (`4.60x` RT, `+78.3%`)** | `8.84 / 5.09` *(imb95 `1.09`)* |
| Uniform `20 Hz` | `43.40 µs` (`2.30x` RT) | `57.87 µs` (`1.73x` RT) | `21.75 µs` (`4.60x` RT) | `17.46 / 9.93` |
| Uniform `40 Hz` | `43.41 µs` (`2.30x` RT) | `57.87 µs` (`1.73x` RT) | `34.91 µs` (`2.87x` RT, DDR3-bound) | `34.91 / 19.70` |

## 5. Exact Stratix V (`5SGSMD5K2F40I3L`) M20K & DSP Packing Budget

Computed with [`tools/sram_budget.py`](../tools/sram_budget.py) using native M20K aspect ratios (`512×40`, `1024×20`, `2048×10`, `4096×5`, `8192×2`, `16384×1`) including double-buffered bank accumulators, per-neuron trial spike counters, and `120` M20Ks reserved for PCIe/DDR3 FIFOs:

| Structure | `16 lanes` (`v=22b, g=22b`) | `32 lanes` (`v=22b, g=22b`) |
|---|---:|---:|
| Neuron `v` (22b) + `r` (5b) + `is_stim` (1b) | `224` M20K | `256` M20K |
| Synaptic conductance `g` (22b) | `176` M20K | `192` M20K |
| Double-buffered bank accumulators (`2 × 22b`) | `352` M20K | `384` M20K |
| 18-step binary spike delay ring | `144` M20K | `160` M20K |
| Shared CSR row pointer table (`139,248 × 40b`) | `272` M20K | `272` M20K |
| On-chip plastic table (`18,674` KC→MBON edges) | `74` M20K | `74` M20K |
| Per-neuron 10-bit trial spike counters | `80` M20K | `96` M20K |
| PCIe Gen3 x8 + DDR3 EMIF + spike FIFOs overhead | `120` M20K | `120` M20K |
| **Total M20K (of `2,014`)** | **`1,442` (`71.6%`, `572` spare)** | **`1,554` (`77.2%`, `460` spare)** |
| **Total DSPs (of `1,590`)** | **`40` (`2.5%`)** | **`72` (`4.5%`)** |

## 6. Phase 1 Go/No-Go Decision

- **Integer learning across 5 seeds:** **PASS** (`+11.20 ± 0.23 Hz` on `dc2` vs `+1.67 ± 0.29 Hz` on `d`, controls flat, `reversed` flips cleanly to `d` at `+11.52 ± 0.15 Hz`, `0 / 0` overflows across `19.94M` spikes, CPU==GPU bit-exact).
- **Cycle-level real-time headroom (`>= 30%` required):** **PASS** (`+56.4%` headroom at `16L @ 200 MHz`, `+42.1%` even at `150 MHz` fallback; `+78.2%` at `32L @ 200 MHz`).
- **On-chip SRAM & DSP fit:** **PASS** (`71.6%` M20K and `2.5%` DSPs for `16L`; `77.2%` M20K for `32L`).

**Decision: GO — proceed to Phase 2 (1,000-neuron RTL slice + plastic patch verified bit-for-bit over 1M steps on Stratix V).**
