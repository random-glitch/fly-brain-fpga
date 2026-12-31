# fly-brain-fpga

Whole-brain *Drosophila* connectome simulation (`138,639` spiking neurons, `15.1M` FlyWire v783 synapses) with **live on-chip dopamine-gated associative odour learning** (`18,674` plastic KC→MBON synapses), targeting a single retired Stratix V Catapult v2 ("Storey Peak") datacentre FPGA card.

> **Status:** **Phase 0 complete (PASS)** — upstream base brain (Shiu et al. 2024) and 4-arm associative odour-aversion learning (Asis 2026 / `neuroplasticfly`) reproduced and verified; connectome weight bounds confirmed for 13-bit signed FPGA storage with zero clipping. Next: Phase 1 fixed-point integer model and cycle-level DDR3/bank go/no-go simulator.

Labels used throughout: **[M]** measured by us, **[P]** published upstream, **[E]** our estimate.

## The Claim (and Its Limits)

This project builds a **simulation of a whole adult fruit-fly brain's mapped wiring with live on-chip associative learning** on one retired FPGA card:

- Stimulate Odour A (`ORN_DC2`) → approach MBONs fire (~`11 Hz`).
- Pair Odour A with punishment dopamine (`PPL1` DANs) over 30 trials (9 s of brain time) → active Kenyon cell → approach MBON synapses depress on-chip.
- Stimulate Odour A again → approach response collapses (`11.13 → 0.30 Hz`), while unpaired Odour B (`ORN_D`) still drives approach (~`11 Hz`).
- Switch learning off (`lesion`) or scramble eligibility (`shuffle`) → conditioning disappears.

**Disclosed authored components (not raw connectome biology):** dopamine-gated depression rule (`eta`, `lam`, `W_MIN`), direct `PPL1` punishment drive, sign-negation of 44 antennal-lobe excitatory local neurons (`ELN_NEGATE`), `8x` `ALPN -> KC` gain (`PN_KC_GAIN = 8.0`), and `< 5` synapse edge filtering for the conditioning regime. Reward conditioning is out of scope (upstream showed sugar does not recruit `PAM` reward DANs).

## Phase 0 Measured Results **[M]**

Full build log: [`docs/phase0-reproduction.md`](docs/phase0-reproduction.md).

### Associative Odour-Aversion Conditioning (`seed0 = 0`, 30 train × 5 probe, RTX 3060)

| Arm | Paired CS + US | `dc2` approach (Hz) | `dc2` Δ avoid index | `d` approach (Hz) | `d` Δ avoid index | `da1` Δ avoid index |
|---|---|---:|---:|---:|---:|---:|
| **`learn`** | `dc2` + PPL1 | `11.13 → 0.30` | **`+10.90 Hz`** | `12.60 → 11.01` | `+1.51 Hz` | `+0.53 Hz` |
| **`lesion`** | `dc2` (DA off) | `11.13 → 12.30` | `-1.10 Hz` | `12.60 → 12.23` | `+0.26 Hz` | `+0.28 Hz` |
| **`shuffle`** | `dc2` (KC permuted) | `11.13 → 10.62` | `+0.58 Hz` | `12.60 → 11.82` | `+0.60 Hz` | `+0.51 Hz` |
| **`reversed`** | `d` + PPL1 | `11.13 → 9.49` | `+1.71 Hz` | `12.60 → 1.33` | **`+11.04 Hz`** | `+0.62 Hz` |

### Shiu et al. (2024) Sugar-Taste Base Model (FlyWire v783, 30 × 1 s trials, CPU Brian2)

| Sugar GRN drive | Total spikes | Active neurons (`>1 Hz`) | MN9 proboscis motor neuron **[M]** | CPU runtime (10 cores) |
|---|---:|---:|---:|---:|
| `100 Hz` | `270,831` | `406` (`345`) | **`61.67 ± 4.76 Hz`** | `93.8 s` (`0.32x` RT) |
| `200 Hz` | `486,184` | `450` (`390`) | **`89.60 ± 4.31 Hz`** | `78.7 s` (`0.38x` RT) |

## Target FPGA Architecture & Resource Budget

```
  host / buttons / web UI
         |
      PCIe Gen3 x8  ──>  stimulus + deterministic counter RNG
         ^                        |
         |                        v
   spikes & rates    +──> neuron lanes (x16, 0.1 ms LIF) ──> 18-step spike history
         |           |            |                                  |
         +───────────|────────────+                                  v
                     |                                  presynaptic CSR row fetch (DDR3)
               16-bank accumulators  <────────────────  32-bit packed edges (no clipping)
                     ^
                     +──── on-chip plastic SRAM (18,674 KC->MBON edges) <── DAN + KC rates
```

- **Connectome table in 4 GiB DDR3 [M]:** `15,091,983` edges (`60.4 MB` at 32 bits/edge: 18-bit target + 13-bit signed weight + 1 flag). Raw weights span `-2,405..+1,897` and `8x`-scaled `ALPN->KC` weights span `-384..+552` — **0 clipped edges** (compared to 1,091 clipped edges at 9-bit on Loihi 2 **[P]**).
- **On-chip M20K SRAM budget [E]:** ~`21 Mb` of `41 Mb` (neuron state ~5.7 Mb, dual 20-bit accumulators ~5.5 Mb, 18-step binary spike delay ~2.5 Mb, CSR row pointers ~6.7 Mb, 18,674-edge learning table `< 1 Mb`).
- **Throughput estimate [E]:** 16 lanes @ 200 MHz targets ~`2.3x` real time at `10 Hz` average firing (`0.1 ms` step in `< 45 µs`); validated against real spike traces in Phase 1 before RTL starts.

## Prior Art & Honest Comparison

| System | Hardware | Connectome | Speed | On-chip learning? |
|---|---|---|---|---|
| **Loihi 2** ([arXiv:2508.16792](https://arxiv.org/abs/2508.16792)) **[P]** | 12× Loihi 2 | FlyWire v783 (static, 9-bit weights) | `18.6x` RT (quiet sugar) / `0.57x` RT (10 Hz) | No |
| **FPGAFly** ([arXiv:2610.38118](https://arxiv.org/abs/2610.38118)) **[P]** | 1× Gowin GW5AST-LV138 @ 80 MHz | Male CNS 166.7k neurons / 25.6M synapses (static) | `~1.15x` RT (100 ms in 86.83 ms) | No |
| **`fly-brain-fpga`** (this project) **[E]** | 1× Stratix V Catapult v2 @ 200 MHz | FlyWire v783 (13-bit weights, 0 clipping) | `~2.3x` RT @ 10 Hz *(we lose on quiet brain vs Loihi 2; target win at 10 Hz)* | **Yes (18,674 KC→MBON)** |

See also [`goldengrape/FPGA-FlyBrain`](https://github.com/goldengrape/FPGA-FlyBrain) for an open-source educational Vivado/KV260 curriculum on connectome-constrained LIF neurons.

## Quick Start (Phase 0 Software Verification)

FlyWire v783 data is licensed under **CC BY-NC 4.0** and is **never committed** to this repository. Download scripts fetch upstream MIT reference code and FlyWire tables into `$FLYWIRE_DATA_DIR` (or `./data`):

```bash
# 1. Run offline unit tests (no FlyWire data required)
python3 -m unittest discover -s tests -v

# 2. Fetch upstream reference repos (MIT) & inspect connectome stats
python3 tools/fetch_data.py --dest ./data
python3 tools/connectome_stats.py ./data/Drosophila_brain_model/Connectivity_783.parquet

# 3. Reproduce Shiu et al. (2024) sugar-taste baseline on CPU (requires brian2, pandas, pyarrow)
python3 sim/run_shiu_sugar.py --data-dir ./data --version 783 --rate-hz 200 --n-run 30

# 4. Reproduce Asis (2026) 4-arm odour-aversion conditioning on CUDA GPU (requires PyTorch + flypoke)
python3 sim/run_neuroplasticfly.py --data-dir ./data --arms learn,lesion,shuffle,reversed --seed0 0
```

## Roadmap & Stop Rules

- **Phase 0 (Done — PASS):** Reproduce Shiu 2024 + Asis 2026 4-arm conditioning + prior-art audit.
- **Phase 1 (Next — Go/No-Go):** Bit-exact fixed-point integer model (including plasticity & counter RNG) + cycle-level DDR3/bank simulator replaying real Phase 0 spike traces. *Done gate:* learning survives in integers across 5 seeds and cycle model beats real time with 30% headroom.
- **Phase 2:** 1,000-neuron RTL slice + plastic patch verified bit-for-bit over 1M steps on Stratix V hardware.
- **Phase 3:** Full 138,639-neuron static brain in DDR3 @ 150–200 MHz, benchmarked at 0.5–40 Hz + wall power.
- **Phase 4:** Enable on-chip 18,674-edge learning table; verify all 4 arms across 5 seeds on FPGA.
- **Phase 5:** Interactive web + button-box demo and standalone browser replay.

## Credits & Licences

- Original code and documentation in this repository: **MIT License** ([`LICENSE`](LICENSE)).
- Third-party licences and citations (FlyWire CC BY-NC 4.0, `philshiu/Drosophila_brain_model` MIT, `AllMites/neuroplasticfly` MIT): [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
- Hardware DDR3 and PCIe infrastructure builds on [`storey-ddr3`](https://github.com/random-glitch/storey-ddr3) and [`awake-asleep`](https://github.com/random-glitch/awake-asleep).
