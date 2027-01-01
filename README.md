# fly-brain-fpga

Whole-brain *Drosophila* connectome simulation (`138,639` spiking neurons, `15.1M` FlyWire v783 synapses) with **live on-chip dopamine-gated associative odour learning** (`18,674` plastic KC→MBON synapses), targeting a single retired Stratix V Catapult v2 ("Storey Peak") datacentre FPGA card.

> **Status: the whole brain lives and learns on one card.** **[M]**
> - One continuous life, `1.88×` real time at 10 Hz with learning on. All eight timing corners are met.
> - Checked against the software model on the card: 1,800 learning trials and 1,050 two-smell trials, `0` mismatches.
> - It learns, but only partly smell by smell: training `dc2` mostly changes `dc2`, while training `d` changes `da1` just as much.
>
> Next: using it as the live brain of a Minecraft player in [`flycraft`](https://github.com/random-glitch/flycraft).

Labels used throughout: **[M]** measured by us, **[P]** published upstream, **[E]** our estimate.

## The Claim (and Its Limits)

This project builds a **simulation of a whole adult fruit-fly brain's mapped wiring with live on-chip associative learning** on one retired FPGA card:

- Stimulate Odour A (`ORN_DC2`) → approach MBONs fire (`11.46 Hz`).
- Pair Odour A with punishment dopamine (`PPL1` DANs) over 30 trials (9 s of brain time) → active Kenyon cell → approach MBON synapses depress on-chip in pure integer arithmetic.
- Stimulate Odour A again → approach response collapses (`11.46 → 0.33 Hz`), while unpaired Odour B (`ORN_D`) still drives approach (`10.94 Hz`).
- Switch learning off (`lesion`) or scramble eligibility (`shuffle`) → conditioning disappears.

**Disclosed authored components (not raw connectome biology):** dopamine-gated depression rule (`eta`, `lam`, `W_MIN`), direct `PPL1` punishment drive, sign-negation of 44 antennal-lobe excitatory local neurons (`ELN_NEGATE`), `8x` `ALPN -> KC` gain (`PN_KC_GAIN = 8.0`), and `< 5` synapse edge filtering for the conditioning regime. Reward conditioning is out of scope (upstream showed sugar does not recruit `PAM` reward DANs).

## Measured Hardware & Software Results **[M]**

Build logs: [`docs/phase0-reproduction.md`](docs/phase0-reproduction.md) | [`docs/phase1-go-no-go.md`](docs/phase1-go-no-go.md) | [`docs/phase2-hardware-slice.md`](docs/phase2-hardware-slice.md) | [`docs/phase3-whole-brain.md`](docs/phase3-whole-brain.md) | [`docs/phase4-learning.md`](docs/phase4-learning.md) | [`docs/live-brain-results.md`](docs/live-brain-results.md).

### Live Brain: Continuous Life and Learning on the Whole Connectome **[M]**

Measured on the DDR3-1333 build (`36,286` ALMs [21%], `1,893 / 2,014` M20Ks [94%], `173` DSPs [11%]; engine clock `166.5 MHz`). Details: [`docs/live-brain-results.md`](docs/live-brain-results.md).

| Check on the card | Result |
|---|---|
| Learning protocol, 4 arms × 5 seeds | `1,800 / 1,800` trials bit-exact |
| Teach one smell, then another, both orders × 5 seeds | `1,050 / 1,050` trials bit-exact |
| One continuous life: 100 runs of 500 steps vs one run of 50,000 | Identical spikes, counts and weights, noise and learning included |
| 32 separate input groups, 64-cell fast readout | Pass |
| Speed at 10 Hz with learning on | `1.88×` real time (`53.19 µs/step`) |
| 50 ms of brain time: set inputs, run, read 64 cells | `26.8 ms` worst of five |

**What it learns.** Change in avoidance after 30 pairings with punishment (5-seed mean, Hz):

| Trained first | `dc2` | `d` | `da1` (never trained) |
|---|---:|---:|---:|
| `dc2` | **`+15.7`** | `+4.9` | `+2.7` |
| `d` | `+10.3` | **`+39.0`** | `+39.1` |

- `dc2` is learned mostly on its own, and the memory survives training `d` afterwards.
- `d` and `da1` can't be told apart by training: both move together.
- Training `dc2` second undoes part of what was learned about `d` (`-16.6`).
- The first targets, `2×` real time and `25 ms` per 50 ms tick, were missed. The 200 MHz build didn't meet timing.

### Phase 2 Real Stratix V Silicon Verification (1,000-Neuron FlyWire v783 Slice @ 200 MHz) **[M]**

Measured on Stratix V `5SGSMD5K2F40I3L` (`2,469` ALMs [1.4%], `60` M20Ks [3.0%], `25` DSPs [1.6%]; `200 MHz` timing closed at Slow 100 °C `+0.011 ns` slack):

| Hardware test stage (real FlyWire v783 slice: `3,613` static + `3,023` plastic edges) | Steps (brain time) | Spikes | Approach MBONs | Overflows (`g/v`) | Measured silicon speed | Bit-exact vs CPU |
|---|---:|---:|---:|---:|---:|---|
| `baseline_dc2` (Odour A pre-training) | `3,000` (`0.3 s`) | `6,791` | **`14.02 Hz`** | `0 / 0` | `17.08 ms` (`17.6×` RT) | Exact |
| `train_1 .. train_15` (`15×` CS+US + on-chip integer `LEARN`) | `45,000` (`4.5 s`) | `107,323` | `35.52 → 22.76 Hz` | `0 / 0` | `17.2 ms` / trial | Exact (`15/15`) |
| `post_learn_dc2` (Odour A post-training, all 1,000 counts) | `3,000` (`0.3 s`) | `6,487` | **`1.38 Hz`** (`-90.2%`) | `0 / 0` | `17.05 ms` (`17.6×` RT) | Exact (`1,000/1,000`) |
| Controls: `LESION=1`, `SHUFFLE=1`, `FORGET` | `6,000` (`0.6 s`) | `13,833` | `20.69` / `21.26 Hz` | `0 / 0` | `17.2 ms` / trial | Exact (`weight_hash`) |
| **`long_1000000steps` (all 1,000 per-neuron counts)** | **`1,000,000` (`100.0 s`)** | **`2,470,891`** | `34.76 Hz` | **`0 / 0`** | **`5.738 s` (`17.43×` RT)** | **Exact (`3,194 / 3,194`, `0` mismatches)** |

### Phase 3 Whole-Brain DDR3 Verification (138,639 neurons / 15,091,983 edges, `v24f12_g24f8_rnd`) **[M]**

Measured on Stratix V `5SGSMD5K2F40I3L` (`30,322` ALMs [18%], `1,476` M20Ks [73%], `160` DSPs [10%]; `afi_clk` Fmax `164.61 MHz`, all worst paths in the vendor DDR3 controller IP):

| Hardware test (real FlyWire v783, whole brain in DDR3) | Steps (brain time) | Spikes | `spike_hash` | Per-neuron counts | Measured silicon speed |
|---|---:|---:|---|---|---:|
| `sugar_200hz` | `100,000` (`10.0 s`) | `189,131` | `0x2c87be424a8147ac` (exact) | **`0 / 138,639` mismatches** | **`4.339 s` (`2.30×` RT, `43.39 µs/step`)** |
| `uniform_10hz` | `10,000` (`1.0 s`) | `1,385,533` | `0xd8986189a0f4a8cd` (exact) | **`0 / 138,639` mismatches** | **`0.443 s` (`2.26×` RT, `44.33 µs/step`)** |
| Speed sweep | `10,000` each | — | — | — | `0.5–10 Hz`: **`43.4–44.3 µs/step` (`2.26–2.30×` RT)**; `20 Hz`: `61.12 µs/step` (`1.64×`); `40 Hz`: `120.69 µs/step` (`0.83×`) |
| Wall power (DL380 iLO Redfish) | soak 60 s | — | — | — | Idle **`236 W`**; running **`242–280 W`** whole host (tens of W incremental); die temp `43–44 °C` |

### Phase 1 Fixed-Point Integer Conditioning (`v22f10_g22f8_rnd`, 5 seeds × 4 arms, 0 overflows over 19.94M spikes) **[M]**

| Arm | Paired CS + US | `dc2` approach (Hz) | `dc2` Δ avoid index (5-seed mean ± SD) | `d` approach (Hz) | `d` Δ avoid index (5-seed mean ± SD) | Overflows (`g/v`) |
|---|---|---:|---:|---:|---:|---:|
| **`learn`** | `dc2` + PPL1 | `11.46 → 0.33` | **`+11.20 ± 0.23 Hz`** *(pub `[P]`: `+11.05 ± 0.6`)* | `12.53 → 10.94` | `+1.67 ± 0.29 Hz` | `0 / 0` |
| **`lesion`** | `dc2` (DA off) | `11.46 → 11.91` | `-0.38 ± 0.45 Hz` | `12.53 → 12.43` | `+0.06 ± 0.16 Hz` | `0 / 0` |
| **`shuffle`** | `dc2` (KC permuted) | `11.46 → 10.85` | `+0.68 ± 0.55 Hz` | `12.53 → 11.76` | `+0.75 ± 0.35 Hz` | `0 / 0` |
| **`reversed`** | `d` + PPL1 | `11.46 → 9.63` | `+1.90 ± 0.29 Hz` | `12.53 → 0.75` | **`+11.52 ± 0.15 Hz`** | `0 / 0` |

### Phase 0 Shiu et al. (2024) Base Model (FlyWire v783, 30 × 1 s trials, CPU Brian2) **[M]**

| Sugar GRN drive | Total spikes | Active neurons (`>1 Hz`) | MN9 proboscis motor neuron **[M]** | CPU runtime (10 cores) |
|---|---:|---:|---:|---:|
| `100 Hz` | `270,831` | `406` (`345`) | **`61.67 ± 4.76 Hz`** | `93.8 s` (`0.32x` RT) |
| `200 Hz` | `486,184` | `450` (`390`) | **`89.60 ± 4.31 Hz`** | `78.7 s` (`0.38x` RT) |

## Target FPGA Architecture & Exact Resource Budget

```
  host / buttons / web UI
         |
      PCIe Gen3 x8  ──>  stimulus + deterministic 32-bit counter RNG
         ^                        |
         |                        v
   spikes & rates    +──> neuron lanes (x16, 24b v / 24b g / 5b r) ──> 18-step spike history
         |           |            |                                           |
         +───────────|────────────+                                           v
                     |                                           presynaptic CSR row fetch (DDR3)
               16-bank double-buffered acc  <──────────────────  32-bit packed edges (0 clipping)
                     ^
                     +──── on-chip plastic SRAM (18,674 KC->MBON, Q13.8) <── DAN + KC counts
```

- **Connectome table in 4 GiB DDR3 [M]:** `15,091,983` edges (`60.4 MB` at 32 bits/edge: 18-bit target + 13-bit signed weight + 1 flag). Raw weights (`-2,405..+1,897`) and `8x` `ALPN->KC` weights (`-384..+552`) fit signed 13-bit with **0 clipped edges** (vs `1,091` clipped edges at 9-bit on Loihi 2 **[P]**).
- **Exact Stratix V M20K & DSP packing (`tools/sram_budget.py`, Phase 1 estimate):**
  - `16 lanes` (`v=22b, g=22b`, double-buffered accumulators + 120 M20K PCIe/DDR3 overhead): **`1,442 / 2,014 M20Ks` (`71.6%`, `572` spare)**, **`40 / 1,590 DSPs` (`2.5%`)**.
  - `32 lanes` (`v=22b, g=22b`): **`1,554 / 2,014 M20Ks` (`77.2%`, `460` spare)**, **`72 / 1,590 DSPs` (`4.5%`)**.
- **Phase 3 measured fit (24-bit lanes, Quartus 25.1, `fly_brain_board`):** **`30,322` ALMs (`18%`), `1,476 / 2,014 M20Ks` (`73%`), `160 / 1,590 DSPs` (`10%`)`** — see [`docs/phase3-whole-brain.md`](docs/phase3-whole-brain.md).
- **Cycle-level replay (`sim/cycle_model.py`, parameterized from measured `storey-ddr3` DDR3-1600 ECC silicon):**
  - `16L @ 200 MHz`: **`43.4–43.6 µs/step` (`2.30x` RT, `+56.4%` headroom)** on real odour-learning traces, real Shiu sugar-taste traces, and full 15.1M-edge v783 through `40 Hz` uniform firing.
  - `16L @ 150 MHz` timing fallback: **`57.87 µs/step` (`1.73x` RT, `+42.1%` headroom)**.
  - `32L @ 200 MHz`: **`21.75 µs/step` (`4.60x` RT, `+78.3%` headroom)** through `20 Hz` uniform and **`2.87x` RT** at `40 Hz`.

## Prior Art & Honest Comparison

| System | Hardware | Connectome | Speed | On-chip learning? |
|---|---|---|---|---|
| **Loihi 2** ([arXiv:2508.16792](https://arxiv.org/abs/2508.16792)) **[P]** | 12× Loihi 2 | FlyWire v783 (static, 9-bit weights) | `18.6x` RT (quiet sugar) / `0.57x` RT (10 Hz) | No |
| **FPGAFly** ([arXiv:2610.38118](https://arxiv.org/abs/2610.38118)) **[P]** | 1× Gowin GW5AST-LV138 @ 80 MHz | Male CNS 166.7k neurons / 25.6M synapses (static) | `~1.15x` RT (100 ms in 86.83 ms) | No |
| **`fly-brain-fpga`** (this project) **[M]** | 1× Stratix V Catapult v2 | FlyWire v783 (13-bit weights, 0 clipping) | **`2.30x` RT (quiet sugar) / `2.26x` RT (10 Hz)** *(we lose on quiet brain vs Loihi 2; win at 10 Hz)*; **`1.88x` at 10 Hz with learning on** | **Yes (18,674 KC→MBON)** |

See also [`goldengrape/FPGA-FlyBrain`](https://github.com/goldengrape/FPGA-FlyBrain) for an open-source educational Vivado/KV260 curriculum on connectome-constrained LIF neurons.

## Quick Start

FlyWire v783 data is licensed under **CC BY-NC 4.0** and is **never committed** to this repository. Download scripts fetch upstream MIT reference code and FlyWire tables into `$FLYWIRE_DATA_DIR` (or `./data`):

```bash
# 1. Run offline tests (29 tests: connectome stats, fixed-point model, cycle model, RAM budget, and iverilog RTL bit-exactness)
python3 -m unittest discover -s tests -v

# 2. Compute exact Stratix V M20K & DSP packing budget
python3 tools/sram_budget.py --lanes 16 --v-bits 22 --g-bits 22

# 3. Fetch upstream reference repos (MIT) & inspect connectome stats
python3 tools/fetch_data.py --dest ./data
python3 tools/connectome_stats.py ./data/Drosophila_brain_model/Connectivity_783.parquet

# 4. Phase 0: Reproduce Shiu (2024) sugar-taste baseline (CPU) & Asis (2026) odour learning (GPU)
python3 sim/run_shiu_sugar.py --data-dir ./data --version 783 --rate-hz 200 --n-run 30
python3 sim/run_neuroplasticfly.py --data-dir ./data --arms learn,lesion,shuffle,reversed --seed0 0

# 5. Phase 1: Fixed-point bit-width sweep + 5-seed integer check + cycle-level DDR3/bank replay
python3 sim/run_phase1_sweep.py --data-dir ./data --chosen v22f10_g22f8_rnd --seeds 0,1,2,3,4
python3 sim/cycle_model.py --data-dir ./data --odour-traces ./data/ref/odour_traces_seed0.npz

# 6. Phase 2: Extract 1,000-neuron FlyWire slice, generate golden vectors, compile Stratix V bitstream, and run on card
python3 tools/extract_slice.py --data-dir ./data --out ./data/ref/slice_1000.npz
python3 tools/phase2_vectors.py --slice ./data/ref/slice_1000.npz --out ./data/ref/card_1m.cmd --train-trials 15 --long-steps 1000000
hw/board/build_slice.sh
hw/board/run_card.sh hw/board/output_files/fly_slice_board.sof ./data/ref/card_1m.cmd

# 7. Phase 3: Pack the whole 138,639-neuron brain for DDR3, compile the Stratix V bitstream,
#    and run the Done Gate (load + verify + sweep) on the card
python3 tools/pack_brain.py --data-dir ./data --out-dir ./phase3_bundle
FLY_SYS_QIP=/path/to/aa_sys/synthesis/aa_sys.qip \
SV_HIP_PRELOAD=/path/to/sv_hip2_preload.so \
bash hw/board_brain/build_brain.sh
# On the PCIe host after programming the .sof and restoring PCIe config:
gcc -O2 -Wall -o fly_pcie hw/board_brain/fly_pcie.c -lm
sudo ./fly_pcie load ./phase3_bundle /sys/bus/pci/devices/0000:00:10.0/resource0
sudo ./fly_pcie verify ./phase3_bundle /sys/bus/pci/devices/0000:00:10.0/resource0
sudo ./fly_pcie sweep ./phase3_bundle /sys/bus/pci/devices/0000:00:10.0/resource0 10000

# 8. Learning: pack the learning trials with their expected answers, then check every trial on the card
python3 tools/phase4_pack.py --data-dir ./data --out-dir ./phase4_bundle
gcc -O2 -Wall -o fly_pcie4 hw/board_brain/fly_pcie4.c -lm
sudo ./fly_pcie4 load ./phase4_bundle /sys/bus/pci/devices/0000:00:10.0/resource0
sudo ./fly_pcie4 verify ./phase4_bundle /sys/bus/pci/devices/0000:00:10.0/resource0
```

The live-brain build command is in [`docs/live-brain-results.md`](docs/live-brain-results.md).

## Roadmap & Stop Rules

- **Phase 0 (Done — PASS):** Reproduce Shiu 2024 + Asis 2026 4-arm conditioning + prior-art audit.
- **Phase 1 (Done — GO):** Bit-exact fixed-point integer model (`v22f10_g22f8_rnd`, 0 overflows across 5 seeds), Stratix V M20K budget, and cycle-level DDR3/bank replay (`2.30x` RT @ 16L, `+56%` headroom).
- **Phase 2 (Done — PASS on Stratix V):** 1,000-neuron FlyWire RTL slice + 3,023-edge on-chip plastic patch verified bit-for-bit over `1,000,000` continuous steps (`2,470,891` spikes, `5.738 s`, `17.43×` RT) and 15-trial associative conditioning (`14.02 → 1.38 Hz`, `3,194 / 3,194` checks, `0` mismatches) on real Stratix V silicon at `200 MHz`.
- **Phase 3 (Done — PASS on Stratix V):** Full 138,639-neuron static brain in DDR3, bit-exact over 10 s of brain time (`sugar_200hz`: `189,131` spikes, `0/138,639` mismatches, `2.30×` RT; `uniform_10hz`: `2.26×` RT), benchmarked 0.5–40 Hz, wall power idle `236 W` → running `242–280 W`. See [`docs/phase3-whole-brain.md`](docs/phase3-whole-brain.md).
- **Phase 4 (Done — PASS on Stratix V):** On-chip 18,674-edge KC→MBON plastic table, 4 arms × 5 seeds (1,800 trials) bit-exact. In the single-smell test, `dc2` shifts 5.2× more than the untrained `d`. See [`docs/phase4-learning.md`](docs/phase4-learning.md).
- **Live brain (Done):** One continuous life at `1.88×` real time with learning on, 32 inputs and a fast readout. See [`docs/live-brain-results.md`](docs/live-brain-results.md).
- **Phase 5:** Interactive web + button-box demo and standalone browser replay.

## Credits & Licences

- Original code and documentation in this repository: **MIT License** ([`LICENSE`](LICENSE)).
- Third-party licences and citations (FlyWire CC BY-NC 4.0, `philshiu/Drosophila_brain_model` MIT, `AllMites/neuroplasticfly` MIT): [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
- Hardware DDR3 and PCIe infrastructure builds on [`storey-ddr3`](https://github.com/random-glitch/storey-ddr3) and [`awake-asleep`](https://github.com/random-glitch/awake-asleep).
