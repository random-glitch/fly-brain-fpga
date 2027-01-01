# Live-brain task results

Date: 2027-01-02. Status: **done and checked on the card.** The first targets of 2x real time and 25 ms per tick were missed.

**In short**
- One brain now lives continuously on the card, takes 32 inputs, learns while it lives, and answers for up to 64 chosen cells.
- It runs at **1.88x real time** with learning on. A Minecraft tick of 50 ms takes about 27 ms.
- All eight timing corners are met. 1,800 older trials and 1,050 new ones match the software model exactly.
- **Learning is only partly smell-specific.** Training dc2 mostly changes dc2 (+15.7, against +4.9 for d and +2.7 for da1),
  and that memory survives learning d. Training d changes da1 just as much (+39.0 and +39.1), so those two smells can't be
  told apart after training. Training dc2 second also undoes part of d (-16.6).

The software fixed-point model is the reference. No software/golden comparison has
been loosened to make a check pass. The original request was at least 2x real time
with learning on, every clock corner met, and a complete 500-step game tick within
25 ms. After the 200 MHz candidates did not close timing, the agreed DDR3-1333
fallback targets were at least 1.8x real time and 30 ms per tick. Both target sets
are reported separately below.

## 1. Speed and timing

### Repeatable DDR3-1333 build

The selected fallback uses DDR3-1333, an approximately 166.7 MHz AFI/engine clock,
and `clk_r=125 MHz` from the dedicated `CLK_125M` input.

The Platform Designer system isn't in the public repository, because it derives from a board reference design
that has no licence. Generate `aa_sys` from your own checkout with
[`make_aa_qsys.tcl`](https://github.com/random-glitch/awake-asleep/blob/main/hw/board/make_aa_qsys.tcl), then save
it as `hw/board_brain/aa_sys1333.qsys`. This build differs from that script's DDR3-1600 default in these settings:

| Setting | DDR3-1600 | This build |
|---|---:|---:|
| `MEM_CLK_FREQ` | 800.0 | 666.667 |
| `MEM_TCL` / `MEM_WTCL` | 11 / 8 | 10 / 7 |
| `clk_r` frequency | 100 MHz | 125 MHz |
| `qsys_mm.maxAdditionalLatency` | 4 | 1 |
| `qsys_mm.burstAdapterImplementation` | `PER_BURST_TYPE_CONVERTER` | default |

The repeatable build is then:

```bash
cd fly-brain-fpga
QUARTUS_ROOTDIR=/path/to/quartus/25.1/quartus \
SV_HIP_PRELOAD=/path/to/sv_hip2_preload.so \
FLY_PCIE_IP_SHADOW=/path/to/pcie_ip_shadow \
FLY_SYS_QSYS="$PWD/hw/board_brain/aa_sys1333.qsys" \
FLY_GEN_DIR="$PWD/hw/board_brain/gen1333" \
BUILD_DIR="$PWD/hw/board_brain/build1333" \
FLY_CLK_R_125=1 \
FLY_REGEN_QSYS=1 \
bash hw/board_brain/build_brain.sh
```

`SV_HIP_PRELOAD` must be exported as `LD_PRELOAD` for **both** `quartus_map` and
`quartus_fit`; `build_brain.sh` does this. A manual clean map with only
`SV_HIP_PRELOAD` set contained no `stratixv_hssi_gen3_pcie_hip` references and
failed to place `PCIE1_SERIAL_RX[0]` at `PIN_AV2`. This was a build-environment
failure, not a reason to add a PCIe false path.

The eight-corner check is:

```bash
QUARTUS_ROOTDIR=/path/to/quartus/25.1/quartus \
SV_HIP_PRELOAD=/path/to/sv_hip2_preload.so \
hw/board_brain/check_timing_corners.sh \
    hw/board_brain/build1333 1333
```

The valid corners are slow/fast at 850 mV and -40, 0, 85, and 100 C. The 900 mV
scripts are invalid for this device and are not counted as coverage. A zero exit
status from the build script alone is not treated as timing closure.

### 200 MHz investigation

The original 200 MHz DDR3-1600 attempts did not close the slow corners. The
failing paths were measured as Avalon clock-crossing/host table-write address
paths, CSR/RAM address routes, pop-count/FIFO paths, RAM-output hash/delivery
paths, and half-beat distributor paths. Pipelining the host table-write bundle,
pop events, plastic metadata, and half-beat slots, plus QSF `MAX_FANOUT`
constraints for high-fanout RAM addresses, improved the paths but did not close
200 MHz. The destination-fanout candidate had worst slow/100 C setup slack
-0.652 ns; the `max_depth=2048` candidate had -0.695 ns. Those candidates were
not accepted as timing-closed images.

### DDR3-1333 candidate before the live-life replay fix

The original DDR3-1333 candidate closed all eight valid corners, but it predates
the continuous-life boundary fix and is not the final image. Its SOF was
`/tmp/fly_brain_p4_1333_before_live_final.sof` (preserved before the final
rebuild), SHA-256
`a4e3baca74905e962ea3cfe67b37ce4594a15eac42141de88546978fd5302d4f`.

| Corner | Worst setup (ns) | Worst hold (ns) |
|---|---:|---:|
| slow / 100 C | +0.028 | +0.077 |
| slow / 0 C | +0.172 | +0.119 |
| slow / 85 C | +0.079 | +0.097 |
| slow / -40 C | +0.003 | +0.097 |
| fast / 100 C | +0.274 | +0.063 |
| fast / 0 C | +0.436 | +0.058 |
| fast / 85 C | +0.354 | +0.065 |
| fast / -40 C | +0.313 | +0.058 |

Its resources were 36,692/172,600 ALMs (21%), 57,244 registers, 172/864 pins,
29,712,084/41,246,720 block-memory bits (72%), 1,854/2,014 RAM blocks (92%), and
173/1,590 DSP blocks (11%).

### Replay-fixed debug image and current timing issue

The continuous-life RTL fix is in `hw/rtl/fly_brain_engine.sv`. At the final step
of a continuous run, plastic pop rows for the next step are held and replayed in
`ST_PLASTIC_DRAIN` before the next LIF scan. This makes post-LEARN arrivals use
the current weight table, as the software reference does. Replay reverses and
then restores `bank_sel`; the enlarged plastic pop FIFO holds a complete final
row sweep. The focused regression and the full 18,674-edge chunk test pass.

The first replay-fixed default-fit debug image passed the complete card matrix
described in section 4, but had four slow/-40 C setup paths at -0.094, -0.082,
-0.070, and -0.044 ns. They were PCIe HIP quasi-static configuration paths from
`stratixv_hssi_gen3_pcie_hip~SYNC_DATA_REG124` to
`avalon_bridge|cfgctl_data_reg` bits 18, 21, 22, and 23, not brain-replay paths.
A subsequent fit with the HIP preload environment correctly exported succeeded
with 0 errors. Its assembled SOF is preserved as
`/tmp/fly_brain_p4_1333_dbg_defer_preload.sof`, SHA-256
`30458ef42ba33a36103754dd5e02b31a38f6754a6a0f126d7193682a0a352b7a`.
All eight valid corners pass on that image:

| Corner | Worst setup (ns) | Worst hold (ns) |
|---|---:|---:|
| slow / 100 C | +0.135 | +0.059 |
| slow / 0 C | +0.270 | +0.104 |
| slow / 85 C | +0.187 | +0.107 |
| slow / -40 C | +0.077 | +0.095 |
| fast / 100 C | +0.274 | +0.052 |
| fast / 0 C | +0.436 | +0.068 |
| fast / 85 C | +0.354 | +0.051 |
| fast / -40 C | +0.313 | +0.067 |

A focused two-cycle setup/one-cycle hold test for the HIP configuration path also
passed, but the same slow/-40 C corner passed without that added relationship
(+0.077 ns setup, +0.095 ns hold). No PCIe multicycle or false-path constraint was
therefore added to that debug image.

### Final timing-closed image

The first clean final `build1333` rebuild still failed slow/-40 C at -0.094 ns.
Its four violating paths were the same PCIe HIP configuration relationship:
`stratixv_hssi_gen3_pcie_hip~SYNC_DATA_REG124` to
`avalon_bridge|cfgctl_data_reg[18,21,22,23]`. A focused test on that fitted
netlist passed with the board's setup-2/hold-1 relationship (+0.114 ns setup and
+0.112 ns hold). The relationship was added to `fly_brain_post.sdc`; it was not
replaced by a false path.

The repeatable rebuild then passed all eight valid corners:

| Corner | Worst setup (ns) | Worst hold (ns) |
|---|---:|---:|
| slow / 100 C | +0.145 | +0.084 |
| slow / 0 C | +0.394 | +0.112 |
| slow / 85 C | +0.194 | +0.099 |
| slow / -40 C | +0.212 | +0.079 |
| fast / 100 C | +0.274 | +0.054 |
| fast / 0 C | +0.436 | +0.064 |
| fast / 85 C | +0.354 | +0.056 |
| fast / -40 C | +0.313 | +0.063 |

The final SOF is `/tmp/fly_brain_p4_1333_final_pcie_mc.sof`, SHA-256
`39be8d6360fa83676d75ec92b1f39835570d3f71181a837d7b4417c371dc040f`.
Its fitter resources are 36,286/172,600 ALMs (21%), 57,756 registers,
172/864 pins, 30,403,600/41,246,720 block-memory bits (74%), 1,893/2,014 RAM
blocks (94%), and 173/1,590 DSP blocks (11%). The SOF was programmed over JTAG;
PCI recovery and `SYSID=0xfb030001` were verified before validation.

### Speed and tick measurements on the final image

The driver measures wall time around each run and prints `cycles / wall` as the
inferred clock. The learning sweep uses the normal punish-DAN path (`learn=none`
in the driver), not the golden-protocol lesion. Initial and final weight hashes
differ, proving that learning occurred.

On the final image, the 10 Hz learning sweep measured **1.88x real time**,
53.190 us/step, 531.890 ms wall time for 10,000 steps, and an inferred 166.535 MHz
clock. The initial/final weight hashes were `0xa7db7f224cb100d5` and
`0x49280f0e14c7e557`, proving that learning occurred. Thus the original 2.0x check
fails, while the 1.8x fallback check passes. The full sweep also records lower-load
rates and the expected high-rate slowdown; it is not being presented as a uniform
2x result at every load.

Five complete 500-step ticks (input, run, and selected readout) on the final image
were 26.634, 26.595, 26.621, 26.636, and 26.806 ms (maximum **26.806 ms**). A
separate original-target run failed its first tick at **27.194 ms** against 25 ms;
the 30 ms fallback check passed all five ticks. These are final-image measurements,
not the earlier debug-image values.

## 2. Teach A, then B

The expanded protocol uses 30 pairings per smell with LEARN after every pairing,
five probes for each of `dc2`, `d`, and `da1` at baseline and after each stage,
five seeds, and both orders. There is no FORGET between stages within an
order/seed arm. The merged bundle is
`data/phase4_seq_30x5_merged` (1,050 trials and 1,050 count files), deployed on
the card's host as `~/phase4_seq_30x5`.

Mean `avoid_index` values (positive means more avoidance relative to approach
MBONs) were:

| order | phase | dc2 | d | da1 |
|---|---|---:|---:|---:|
| dc2 then d | baseline | -26.076 | 55.430 | 84.654 |
| dc2 then d | stage 1 | -10.358 | 60.339 | 87.312 |
| dc2 then d | stage 2 | -11.238 | 88.235 | 124.138 |
| d then dc2 | baseline | -26.076 | 55.430 | 84.654 |
| d then dc2 | stage 1 | -15.777 | 94.420 | 123.769 |
| d then dc2 | stage 2 | -9.603 | 77.853 | 112.028 |

In `dc2_then_d`, `dc2` retains a net +14.838 change after `d`; its change during
the later `d` stage averages -0.880. `d` has a net +32.806 change, and `da1` has
a net +39.484 change, including +36.826 during the second stage. In
`d_then_dc2`, `d` retains a net +22.423 change but is substantially overwritten
by the later `dc2` stage (later-stage change -16.567); `dc2` has a net +16.472
change. `da1` moves by +27.374 overall, including -11.741 during the later stage.
Thus A mostly retains its change in the first order, while `d` is substantially
overwritten when `dc2` is taught second. `da1` movement is spill-over, not a
claim of independent direct conditioning.

The final image's card `verify-seq` check passed all **1,050 trials with 0
failures** in 250.8 s.

## 3. Live-fly features

The implementation and software/RTL tests cover all four requested features:

- **Continuous life:** state, delay ring, absolute step, telemetry, and counts
  survive run boundaries. The counter RNG uses the absolute life step.
- **32 input groups:** groups 0..7 retain the old packed rows; groups 8..31 use
  the high two-bit row file. Each group drives only its own cells.
- **Selected readout:** up to 64 distributed neuron IDs are read without reading
  all 138,639 cells for the request itself.
- **Learning while alive:** LEARN uses counts since the previous LEARN; the
  separate clear-counts command preserves the living brain and absolute step.

The RTL/software suite passed **29 tests** in 148.183 s using `.venv/bin/python`
on the final worktree, with no skips. The system Python lacks optional `pyarrow`
and CUDA support and skips two tests, so it is not the reference test interpreter.
The RTL smoke test passed 26 checks with 0 mismatches. The focused boundary
regression passed 202 checks with 0 mismatches, and the full 18,674-edge
high-chunk RTL test passed 66 checks with 0 mismatches.

On the final timing-closed image, the card passed:

```text
100x500 vs 50000: PASS spikes=2327589 hash=0x8afb9773179ec624 whash=0xa7db7f224cb100d5
plain 100x500: SOFTWARE REFERENCE PASS
plain 50000: SOFTWARE REFERENCE PASS
LEARN at 25000: 100x500 vs 2x25000: PASS spikes=2265701 hash=0x5d300777dd3a0258 whash=0x34f335905d0d26a2
LEARN 100x500: SOFTWARE REFERENCE PASS
LEARN 2x25000: SOFTWARE REFERENCE PASS
CONTINUOUS-LIFE CHECK PASS (including noise, counts, and weights)
```

The comparisons include spikes, spike hash, saturation, full counts, and final
weight hash. The earlier boundary mismatch was localized to next-step plastic
arrivals fetched with old weights before the run barrier; it was not fixed by
changing golden values or by clearing counts.

## 4. Resources and final validation

The complete matrix passed on the final timing-closed image:

- Original legacy verification: **1,800 trials, 0 FAIL** in 383.2 s.
- Expanded sequential verification: **1,050 trials, 0 FAIL** in 250.8 s.
- Legacy 32-group compatibility: **1,800 trials, 0 FAIL** in 383.4 s.
- All 32 input-group spike/hash/full-count/isolation checks passed.
- Selected readout passed for **64 distributed cells** (0.073 ms for the readout).
- Plain and LEARN-at-25,000 continuous-life checks passed exactly against the
  unchanged software reference, as shown above.

The validation driver reported `ALL_STAGES_FINISHED failures=0
expected_original_target_misses=2`. The two expected misses are the original
2.0x speed target (measured 1.88x) and the original 25 ms tick target (first
original-target run 27.194 ms). The fallback 1.8x and 30 ms checks passed. Final
ALM/register/RAM/DSP usage and the final SOF hash are recorded in section 1.
Validation logs are preserved locally in `/tmp/fly-card-validation-final-pcie-mc`
and on the build server in `/tmp/fly-card-validation-final`.

The final STA report still contains warnings and says the design is not fully
constrained. The unconstrained report previously found only JTAG reserved-pin
paths (`altera_reserved_tdi`, `altera_reserved_tms`, and `altera_reserved_tdo`).
Two illegal clocks were PCIe HIP channel-4 RX generated clocks; they had no
reported timing paths and were absent from `get_clocks`. These warnings are not
being described as a fully constrained, warning-free design.

The final image passed all eight valid
850 mV timing corners and the complete card matrix. The original 2.0x real-time
and 25 ms tick targets remain unmet; the agreed 1.8x/30 ms fallback targets pass.
The 900 mV corner scripts are invalid for this device and are not counted as
coverage. No end-to-end Minecraft/flycraft integration run was performed in this
task; the live-fly proofs are the card checks against the software reference.
Programming was volatile JTAG `.sof` loading only; no flash write was performed.
