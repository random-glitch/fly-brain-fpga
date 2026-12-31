# Phase 0 Build Log: Reproducing the Science

Date: 2026-12-31.
Labels: **[M]** measured by us, **[P]** published upstream, **[E]** our estimate.

Before touching RTL or an FPGA, Phase 0 reproduces both upstream models on CPU and GPU, verifies every connectome count and weight bound needed for fixed-point hardware, and audits prior FPGA work so our claims stay accurate.

## 1. Prior-Art Audit

- **Loihi 2** ([arXiv:2508.16792](https://arxiv.org/abs/2508.16792), 12 chips, 0.1 ms steps, static connectome): reaches `18.6x` real time on a quiet brain (sugar taste) and `0.57x` real time at `10 Hz` uniform activity; had to clip `1,091` weights to signed 9-bit **[P]**.
- **FPGAFly** (Ziyang Ye, [arXiv:2610.38118](https://arxiv.org/abs/2610.38118), Oct 2026): simulates the 166.7k-neuron / 25.6M-synapse male *Drosophila* CNS connectome on a single Gowin GW5AST-LV138 FPGA at 80 MHz (~`1.15x` real time, 100 ms in 86.83 ms) using Order-Preserving Deferred Spike Expansion and 24-bit Shared-Codeword State Encoding. **Static connectome only — no on-chip plasticity [P].**
- **`goldengrape/FPGA-FlyBrain`**: open-source educational curriculum for connectome-constrained *Drosophila* LIF neurons on Vivado/KV260 **[P]**.

**Positioning:** We do not claim the first whole-fly-brain FPGA. We build on static FPGA work by adding **live on-chip dopamine-gated associative learning** (18,674 plastic KC→MBON synapses in on-chip SRAM) on a single retired Stratix V datacentre card, with wall-power measurements and an interactive hardware demo.

## 2. FlyWire v783 Connectome & Weight-Width Verification **[M]**

Measured directly with `tools/connectome_stats.py` on `Connectivity_783.parquet` (full connectome) and verified on the `min_syn >= 5` conditioning matrix (`brain_gpu.npz`):

| Metric | Value **[M]** | Hardware implication |
|---|---|---|
| Neurons (full v783 table) | `138,639` | State (~41 bits/neuron) fits in ~5.7 Mb of 41 Mb M20K SRAM |
| Total directed edges | `15,091,983` | ~60.4 MB at 4 bytes/edge in 4 GiB DDR3 |
| Total synapses (`sum(|w|)`) | `54,492,922` | Mean fan-out `108.86`, median `79`, p99 `600`, max `9,783` |
| Raw weight range | `-2,405` to `+1,897` | Fits signed **13-bit** (`[-4096, +4095]`) with **0 clipped edges** (9-bit clips `1,095`) |
| Conditioning subset (`|w| >= 5`) | `2,700,513` (full) / `2,700,429` (`brain_gpu.npz`, checksum OK 4/4) | 17.9% of full table |
| `ALPN -> KC` edges under `8x` gain | `21,509` edges: raw `-48..+69` → scaled **`-384..+552`** | Still fits signed **13-bit** with **0 clipped edges** |

## 3. Base Model Reproduction: Shiu et al. (2024, Nature) **[M]**

Executed upstream MIT Brian2 model (`philshiu/Drosophila_brain_model`) via `sim/run_shiu_sugar.py` on FlyWire v783 (`138,639` neurons, 20 of 21 v630 sugar-sensing GRN root IDs present verbatim in v783; 30 independent 1000 ms trials across 10 CPU cores):

| Sugar GRN Poisson drive | Total spikes (30 trials) | Spikes / trial | Active neurons (`>1 Hz`) | MN9 rate (mean ± std) **[M]** | CPU wall time (10 cores) |
|---|---:|---:|---:|---:|---:|
| `100 Hz` | `270,831` | `9,028` | `406` (`345`) | **`61.67 ± 4.76 Hz`** | `93.8 s` (`0.32x` RT) |
| `200 Hz` | `486,184` | `16,206` | `450` (`390`) | **`89.60 ± 4.31 Hz`** | `78.7 s` (`0.38x` RT) |

Reference spike trains are stored outside git for Phase 1 fixed-point comparison and real-spike DDR3/bank replay.

## 4. Associative Learning Reproduction: Asis (2026) / `neuroplasticfly` **[M]**

Executed via `sim/run_neuroplasticfly.py` on an RTX 3060 (12 GB) against the checksum-verified `brain_gpu.npz` (`N = 139,248`, `nnz = 2,700,429`, `W_SYN = 0.275 mV`, `ELN_NEGATE = True`, `PN_KC_GAIN = 8.0`).

### 4.1 CS Excitability Gate (`learn/gate_cs_channels.py --gain 8`) **[M]**

| Channel | Role | ORNs | KC active frac | KC count | PN frac | Active MBONs | APL Hz |
|---|---|---:|---:|---:|---:|---:|---:|
| `ORN_DC2` | CS | 20 | `0.0603` | 312 | `0.0087` | 12 | `250.0` |
| `ORN_D` | CS | 31 | `0.0551` | 285 | `0.0160` | 23 | `256.7` |
| `ORN_DA1` | Probe-only | 126 | `0.0894` | 463 | `0.0437` | 8 | `158.3` |

- `Jaccard(ORN_DC2, ORN_D)`: KC = `0.0566` (`< 0.30` limit), PN = `0.0000`
- Zero-drive KC active fraction: `0.0000`
- **Gate verdict: PASS (4/4 checks)**

### 4.2 Four-Arm Odour Conditioning (`seed0 = 0`, 30 train × 5 probe, `eta = 5e-6`, `us-path = dan`) **[M]**

Total runtime for all 4 arms: `642 s` (`~160 s/arm`) on RTX 3060.

| Arm | Paired odour | `dc2` approach (Hz) | `dc2` avoid index (Δ Hz) | `d` approach (Hz) | `d` avoid index (Δ Hz) | `da1` avoid index (Δ Hz) |
|---|---|---:|---:|---:|---:|---:|
| **`learn`** | `dc2` + PPL1 | `11.13 → 0.30` | **`-10.83 → +0.07` (`+10.90`)** | `12.60 → 11.01` | `-11.97 → -10.46` (`+1.51`) | `-2.14 → -1.61` (`+0.53`) |
| **`lesion`** | `dc2` (DA off) | `11.13 → 12.30` | `-10.83 → -11.93` (`-1.10`) | `12.60 → 12.23` | `-11.97 → -11.71` (`+0.26`) | `-2.14 → -1.86` (`+0.28`) |
| **`shuffle`** | `dc2` (KC perm) | `11.13 → 10.62` | `-10.83 → -10.25` (`+0.58`) | `12.60 → 11.82` | `-11.97 → -11.37` (`+0.60`) | `-2.14 → -1.63` (`+0.51`) |
| **`reversed`** | `d` + PPL1 | `11.13 → 9.49` | `-10.83 → -9.12` (`+1.71`) | `12.60 → 1.33` | **`-11.97 → -0.93` (`+11.04`)** | `-2.14 → -1.52` (`+0.62`) |

### 4.3 Phase 0 Done Gate Verdict

- `learn` paired `dc2` shift = **`+10.90 Hz`** (matches published seed-0 target `+10.90 Hz` and published 5-seed mean `+11.05 ± 0.6 Hz` **[P]**; `7.2x` larger than unpaired `d` at `+1.51 Hz`).
- `lesion` (`-1.10 Hz`) and `shuffle` (`+0.58 Hz`) controls stay small, confirming learning requires both dopamine gating and true KC→MBON pairing specificity.
- `reversed` cleanly flips conditioning to odour `d` (`+11.04 Hz`, approach drops `12.60 → 1.33 Hz`) while `dc2` stays small (`+1.71 Hz`).
- **Phase 0 Done Gate: PASS.** Proceeding to Phase 1 (fixed-point integer model + cycle-level DDR3/bank simulator).
