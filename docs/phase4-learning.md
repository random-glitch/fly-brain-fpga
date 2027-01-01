# Phase 4 Build Log: On-Chip Learning (KC→MBON Plasticity)

Date: 2027-01-01.
Labels: **[M]** measured by us, **[P]** published upstream, **[E]** our estimate.

Phase 4 switches on the on-chip plastic table: `18,674` KC→MBON synapses
live in on-chip M20K (not DDR3), updated by an on-chip LEARN/FORGET FSM
after each paired trial. The whole-brain engine, fixed-point LIF, RNG and
DDR3 CSR path are unchanged from Phase 3.

**Verdict: Phase 4 Done Gate PASSED — all 4 arms × 5 seeds (1,800 trials,
3,000 steps each) bit-exact on real Stratix V silicon: spike totals, spike
hashes, saturation counters and per-neuron counts all match the fixed-point
golden model. `VERIFY ALL PASS` (1800 trials, 0 FAIL in 671.0 s) on the
DDR3-667 build.**

## 1. What was built

The plastic table mirrors the Phase 2 slice engine
([`hw/rtl/fly_slice_engine.sv`](../hw/rtl/fly_slice_engine.sv)) exactly:
punish-only (12 PPL1 DANs depress approach-MBON edges, all edges recover).
For each of the 18,674 KC→MBON edges:

- `w0_q = |w_raw| << 8` (Q.8), `sign = ±1`
- `dep = round(kc_cnt · dan_sum · w0_q · k_dep_q, 30)`, `k_dep_q = 4971`
  (η = 5e-6, t_run = 300 ms, 12 DANs)
- `w_new = clip(w_q − dep, w_min_q, w0_q)`, `w_min_q = 0.1 · w0`
- recovery `rec = round((w0 − w_new) · lam_q, 16)`, `lam_q = 655` (λ = 0.01)

The engine ([`hw/rtl/fly_brain_engine.sv`](../hw/rtl/fly_brain_engine.sv))
fetches plastic edges from on-chip RAM in parallel with static DDR3 fetch
(a second pop FIFO feeds a PL FSM that walks the KC→MBON pointer table and
delivers the signed Q.8 weight). LEARN/FORGET are new host commands
(CTRL bit 7 / bit 8) with new registers for `k_dep_q`, `lam_q`, lesion /
shuffle flags, `n_plastic`, and the weight hash. Plastic deliveries merge
into the same delivery RMW as static deliveries; static wins a cycle, the
plastic delivery waits.

The bundle is packed by [`tools/phase4_pack.py`](../tools/phase4_pack.py)
(static CSR = full connectome minus the 18,674 plastic edges, plus the
18,674-edge pointer table, metadata, `pw0`, and the 12 DAN nids). The
golden model is [`sim/fixed_point_model.py`](../sim/fixed_point_model.py)
with `plastic_update_punish` — bit-identical to the RTL LEARN FSM (verified
by the Phase 4 RTL unit test, 26 checks).

## 2. Protocol

Phase 1 protocol, unchanged: odours at 80 Hz, US (punish DANs) at 100 Hz,
300 ms (3,000 steps) per trial. Four arms × 5 seeds, 30 paired trials per
arm, probes before and after:

| arm | pairing | lesion | shuffle |
|---|---|---|---|
| learn | dc2 + punish, d un-paired | none | no |
| lesion | dc2 + punish | all | no |
| shuffle | dc2 + punish | none | yes |
| reversed | d + punish | none | no |

Readout: approach / avoid MBON Hz means, `avoid_index = avoid − appr`.

## 3. Golden results [M]

Mean Δ avoid_index (final − baseline), from
[`tools/phase4_pack_gpu.py`](../tools/phase4_pack_gpu.py) (GPU golden,
bit-identical to CPU):

| arm | dc2 | d | da1 |
|---|---|---|---|
| learn | **+14.775 ± 0.464** | +2.855 ± 1.223 | +3.696 |
| lesion | −0.313 ± 0.199 | +0.117 | — |
| shuffle | +5.874 ± 3.762 | +2.554 | — |
| reversed | +10.278 | **+36.157 ± 2.482** | +39.813 |

Baselines: dc2 −26.09, d +55.48, da1 +84.56.

**Done criterion: the trained smell (dc2) shifts 14.775 vs the untrained
smell (d) 2.855 — a 5.2× ratio (≥ 5× required).** The lesion arm stays
flat (control ✓). Shuffle is smaller than learn but not small, and varies a lot by seed.

**Limits (the second was tested later, see [live-brain results](live-brain-results.md)):**
- **Learning one smell only works for dc2.** In the reversed arm, training d moved d by +36.157, but moved da1, which was
  never trained, by +39.813. dc2 moved by +10.278.
- **"Teach A, then B, and A is still remembered" was not tested.** Every arm starts with FORGET, so the reversed arm never
  learned dc2. Its dc2 shift is spill-over from training d, not memory.

## 4. Silicon verification [M]

Card: Stratix V Catapult v2 ("Storey Peak"), 4 GiB DDR3, programmed from
`hw/board_brain/build667/output_files/fly_brain_board.sof` (SRAM only).
Host tool: [`hw/board_brain/fly_pcie4.c`](../hw/board_brain/fly_pcie4.c).

```
$ sudo ~/fly_pcie4 verify /tmp/phase4_bundle /sys/bus/pci/devices/0000:00:10.0/resource0
VERIFY: 1800 trials, 0 FAIL in 671.0 s
VERIFY ALL PASS
```

Every trial checks spike total, spike hash, saturation counters, and
per-neuron counts (where a counts file exists). Sample lines:

```
[FAIL] learn train1_d d+- seed=7 spikes=114718 (exp 116107) ...
```

was the signature of the host bug below (LEARN silently dropped); after
the fix, no trial fails. Spot checks on the card (all exact vs golden):

- dc2 seed 0, 3000 steps: 14493 / `0x66c10f1c2a8332b3`
- dc2 seed 1, 3000 steps: 15298 / `0x0aa76a7aef9b3b75`
- dc2+punish seed 7 → LEARN (dan_sum=368, whash=`0x2b11a2eb227e5732`) →
  d-only seed 7: 116107 / `0xcab48186da5b2e16`

Fit (DDR3-667 build): ALMs 30,400 / 172,600 (18%), RAM Blocks 1,796 /
2,014 (89%), DSP 173 / 1,590 (11%). STA: all clocks positive — worst
setup +0.333 ns (PCIe coreclkout), afi +0.439 ns, clk_r +15.084 ns at 100C. **Two paths miss slightly in other corners:**
PCIe coreclkout setup by 0.028 ns (slow, -40C) and JTAG hold by 0.046 ns (fast, 100C).

**Speed: about 0.8× real time** (540 s of brain time in 671 s, including learning and readback), down from 2.30× in Phase 3.
The lower DDR3 speed also slows the engine, which shares the controller's clock.

## 5. Bugs found and fixed

1. **EMIF timing (DDR3-1600 → DDR3-667).** The first Phase 4 build at
   DDR3-1600 had one negative-slack clock: the vendor DDR3 controller
   `afi` clock at −2.353 ns (Fmax 136 MHz < 200 MHz). dc2 seed 1 first
   diverged at step 182 (2 neurons missed); the 183-step iverilog sim was
   bit-exact, so the RTL was right and the silicon path was marginal.
   Regenerating the EMIF at DDR3-667 (afi 83.33 MHz, clk_r 41.67 MHz)
   made every clock positive and fixed it. The DDR3-800 build was
   intermediate (all positive, afi +0.483 ns) but the 667 build has the
   most margin.
2. **`n_plastic_global` = 0 in verify.** The host tool only set it in
   `load`; `verify` is a separate process, so `do_learn`/`do_forget`
   wrote 0 to `CFG_N_PLASTIC`. With `cfg_n_plastic == 0` the engine
   treats LEARN/FORGET as instant no-ops — weights never changed, no
   error. Fixed by deriving `n_plastic_global` from `pmeta.bin` size at
   the start of `cmd_verify` (18,674). This was the cause of the first
   full-verify failure (1,105 / 1,800 trials).
3. **`wait_idle` race.** The first STATUS read after a CTRL write returns
   stale data (2-stage read pipeline), so `wait_idle` could return before
   the engine latched the command. Fixed by flushing the pipeline with a
   dummy read, then waiting for busy HIGH before waiting for busy LOW.

## 6. Next

Phase 5 (demo): web page with 3D brain lighting up, "likes it" gauge for
A and B, brain-time clock, wall power; physical box with SMELL A / SMELL B
/ ZAP / FORGET / LEARNING buttons; recorded replay for browsers.

Since done: speed is back to 1.88× real time with every clock met, and the real A-then-B test has been run
([live-brain results](live-brain-results.md)).
