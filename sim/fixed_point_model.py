#!/usr/bin/env python3
"""Bit-exact fixed-point integer whole-fly-brain LIF + plasticity model.

Designed for 1-to-1 translation to Stratix V SystemVerilog RTL:
- Zero floating-point arithmetic in the per-step LIF integrator, counter RNG,
  or per-trial KC->MBON dopamine-gated plasticity update.
- Voltage and synaptic conductance are represented in integer synapse units
  (shifted by V_REST = -52 mV so rest = 0 and threshold = +7.0 / 0.275 = +25.4545...).
- Static DDR3 edge weights are signed 13-bit integers (0 clipped on FlyWire v783
  including 8x ALPN->KC gain).
- Plastic KC->MBON weights (18,674 edges) live in on-chip SRAM with W_FRAC
  fractional bits alongside their baseline weights w0.
- Supports both a NumPy CPU backend (for RTL testbench gold vectors and unit
  tests) and a bit-identical PyTorch integer GPU backend (for fast 5-seed and
  bit-width sweeps). Integer index_add_ is associative, so CPU and GPU produce
  bit-for-bit identical spike trains and weight updates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Shiu et al. (2024) physical constants (used ONLY at compile/config time to
# derive integer hardware constants, never inside the simulation loop).
DT_MS = 0.1
V_REST_MV = -52.0
V_TH_MV = -45.0
TAU_M_MS = 20.0
TAU_SYN_MS = 5.0
T_REFR_MS = 2.2
DELAY_MS = 1.8
W_SYN_MV = 0.275

DELAY_STEPS = int(round(DELAY_MS / DT_MS))       # 18
REFR_STEPS = int(round(T_REFR_MS / DT_MS))       # 22
REFR_INIT = REFR_STEPS - 1                       # 21

# Murmur3 32-bit counter RNG constants (bit-identical to neuroplasticfly/gpu_sim.py)
RNG_M1 = 0x85EBCA6B
RNG_M2 = 0xC2B2AE35
RNG_S1 = 0x9E3779B1
RNG_S2 = 0x85EBCA77


@dataclass(frozen=True)
class FixedPointConfig:
    """Hardware bit-width and rounding configuration for fixed-point sweeps."""

    v_bits: int = 24       # Signed total width of shifted membrane potential v_rel
    v_frac: int = 12       # Fractional bits in v_rel (synapse units * 2^v_frac)
    g_bits: int = 24       # Signed total width of synaptic conductance g
    g_frac: int = 8        # Fractional bits in g (synapse units * 2^g_frac)
    w_frac: int = 8        # Fractional bits in on-chip plastic KC->MBON weights (<= g_frac)
    c_bits: int = 16       # Fractional bits in decay/gain DSP multipliers (Q0.c_bits)
    p_shift: int = 30      # Fractional shift for per-trial plasticity eta constant
    round_nearest: bool = True  # Round-half-up (True) vs arithmetic floor truncation (False)

    def __post_init__(self) -> None:
        if self.w_frac > self.g_frac:
            raise ValueError(f"w_frac ({self.w_frac}) must be <= g_frac ({self.g_frac})")
        if self.v_frac < self.g_frac:
            raise ValueError(f"v_frac ({self.v_frac}) must be >= g_frac ({self.g_frac})")

    @property
    def v_min(self) -> int:
        return -(1 << (self.v_bits - 1))

    @property
    def v_max(self) -> int:
        return (1 << (self.v_bits - 1)) - 1

    @property
    def g_min(self) -> int:
        return -(1 << (self.g_bits - 1))

    @property
    def g_max(self) -> int:
        return (1 << (self.g_bits - 1)) - 1

    @property
    def v_th_q(self) -> int:
        # (V_TH - V_REST) / W_SYN = 7.0 / 0.275 = 25.454545... synapse units
        return int(round(((V_TH_MV - V_REST_MV) / W_SYN_MV) * (1 << self.v_frac)))

    @property
    def gain_q(self) -> int:
        # 1 - exp(-DT / TAU_M) in Q0.c_bits
        return int(round((1.0 - math.exp(-DT_MS / TAU_M_MS)) * (1 << self.c_bits)))

    @property
    def decay_s_q(self) -> int:
        # exp(-DT / TAU_SYN) in Q0.c_bits
        return int(round(math.exp(-DT_MS / TAU_SYN_MS) * (1 << self.c_bits)))

    @property
    def g_to_v_shift(self) -> int:
        return self.v_frac - self.g_frac

    @property
    def w_to_g_shift(self) -> int:
        return self.g_frac - self.w_frac

    def to_dict(self) -> dict[str, Any]:
        return {
            "v_bits": self.v_bits,
            "v_frac": self.v_frac,
            "g_bits": self.g_bits,
            "g_frac": self.g_frac,
            "w_frac": self.w_frac,
            "c_bits": self.c_bits,
            "p_shift": self.p_shift,
            "round_nearest": self.round_nearest,
            "v_th_q": self.v_th_q,
            "gain_q": self.gain_q,
            "decay_s_q": self.decay_s_q,
        }


@dataclass
class OverflowCounters:
    """Hardware saturation & telemetry counters (never silently dropped)."""

    g_add_sat: int = 0
    v_update_sat: int = 0
    max_abs_g: int = 0
    min_v: int = 0
    max_v: int = 0
    total_spikes: int = 0

    def merge(self, other: "OverflowCounters") -> None:
        self.g_add_sat += other.g_add_sat
        self.v_update_sat += other.v_update_sat
        self.max_abs_g = max(self.max_abs_g, other.max_abs_g)
        self.min_v = min(self.min_v, other.min_v)
        self.max_v = max(self.max_v, other.max_v)
        self.total_spikes += other.total_spikes

    def to_dict(self) -> dict[str, int]:
        return {
            "g_add_sat": int(self.g_add_sat),
            "v_update_sat": int(self.v_update_sat),
            "max_abs_g": int(self.max_abs_g),
            "min_v": int(self.min_v),
            "max_v": int(self.max_v),
            "total_spikes": int(self.total_spikes),
        }


def rate_hz_to_prob_u24(rate_hz: float) -> int:
    """Convert Poisson firing rate (Hz) to 24-bit integer threshold for counter RNG."""
    p = rate_hz * DT_MS / 1000.0
    if p <= 0.0:
        return 0
    return min((1 << 24) - 1, max(1, int(round(p * (1 << 24)))))


def counter_rng_u24_numpy(seed: int, step: int, neuron_ids: np.ndarray) -> np.ndarray:
    """Pure uint32 counter-based hash -> uint32 in [0, 2^24 - 1], bit-exact in RTL."""
    h = (
        np.uint32(seed & 0xFFFFFFFF)
        + np.uint32((step * RNG_S1) & 0xFFFFFFFF)
        + neuron_ids.astype(np.uint32) * np.uint32(RNG_S2)
    )
    for _ in range(2):
        h = h ^ (h >> np.uint32(16))
        h = h * np.uint32(RNG_M1)
        h = h ^ (h >> np.uint32(13))
        h = h * np.uint32(RNG_M2)
        h = h ^ (h >> np.uint32(16))
    return h >> np.uint32(8)


def _rshift_signed_np(x: np.ndarray, shift: int, round_nearest: bool) -> np.ndarray:
    if round_nearest and shift > 0:
        return (x + (1 << (shift - 1))) >> shift
    return x >> shift


@dataclass
class FixedPointPlastic:
    """On-chip integer KC->MBON plasticity table (18,674 edges)."""

    cfg: FixedPointConfig
    offsets: np.ndarray           # flat CSR offsets into W_data
    kc_of_edge: np.ndarray        # presynaptic KC neuron index per plastic edge
    mbon_of_edge: np.ndarray      # postsynaptic MBON neuron index per plastic edge
    is_approach_edge: np.ndarray  # bool[n_plastic]: True for approach MBONs (punish-gated)
    is_avoid_edge: np.ndarray     # bool[n_plastic]: True for avoid MBONs (reward-gated)
    sign: np.ndarray              # int8[n_plastic] (+1 or -1)
    w0_q: np.ndarray              # int32[n_plastic], baseline magnitude in Q.w_frac
    w_q: np.ndarray               # int32[n_plastic], current magnitude in Q.w_frac
    punish_dan_idx: np.ndarray    # int64[12] PPL1 DAN indices
    reward_dan_idx: np.ndarray    # int64[n_pam] PAM DAN indices

    @classmethod
    def from_arrays(
        cls,
        cfg: FixedPointConfig,
        offsets: np.ndarray,
        kc_of_edge: np.ndarray,
        mbon_of_edge: np.ndarray,
        is_approach_edge: np.ndarray,
        is_avoid_edge: np.ndarray,
        raw_weights: np.ndarray,
        punish_dan_idx: np.ndarray,
        reward_dan_idx: np.ndarray,
    ) -> "FixedPointPlastic":
        w_raw = np.asarray(raw_weights, dtype=np.int64)
        sign = np.where(w_raw >= 0, 1, -1).astype(np.int8)
        w0_q = (np.abs(w_raw) << cfg.w_frac).astype(np.int32)
        return cls(
            cfg=cfg,
            offsets=np.asarray(offsets, dtype=np.int64),
            kc_of_edge=np.asarray(kc_of_edge, dtype=np.int64).copy(),
            mbon_of_edge=np.asarray(mbon_of_edge, dtype=np.int64),
            is_approach_edge=np.asarray(is_approach_edge, dtype=bool),
            is_avoid_edge=np.asarray(is_avoid_edge, dtype=bool),
            sign=sign,
            w0_q=w0_q,
            w_q=w0_q.copy(),
            punish_dan_idx=np.asarray(punish_dan_idx, dtype=np.int64),
            reward_dan_idx=np.asarray(reward_dan_idx, dtype=np.int64),
        )

    def reset(self) -> None:
        self.w_q = self.w0_q.copy()

    def signed_g_weights(self) -> np.ndarray:
        """Return signed weights aligned to g's fractional scale (g_frac)."""
        return (self.w_q.astype(np.int64) * self.sign.astype(np.int64)) << self.cfg.w_to_g_shift

    def update_from_counts(
        self,
        spike_counts: np.ndarray,
        *,
        t_run_ms: float = 300.0,
        eta: float = 5e-6,
        lam: float = 0.01,
        w_min_frac: float = 0.1,
        lesion: str = "none",
    ) -> None:
        """Pure integer dopamine-gated depression + recovery update after one trial.

        Exact integer translation of neuroplasticfly/learn/plastic.py update():
            e = kc_count / T_sec
            d = sum(dan_counts) / (n_dan * T_sec)
            dw = -eta * e * d * w0
            w  = clip(w + dw, W_MIN * w0, w0)
            w  = w + lam * (w0 - w)
        """
        counts = np.asarray(spike_counts, dtype=np.int64)
        t_sec = t_run_ms / 1000.0
        p_shift = self.cfg.p_shift

        kc_cnt = counts[self.kc_of_edge]
        n_edges = len(self.w0_q)
        step = np.zeros(n_edges, dtype=np.int64)

        # Punish DANs oppose approach MBONs
        if lesion not in ("punish", "all") and len(self.punish_dan_idx) > 0:
            dan_sum = int(counts[self.punish_dan_idx].sum())
            if dan_sum > 0:
                k_dep = eta / (t_sec * t_sec * len(self.punish_dan_idx))
                k_dep_q = int(round(k_dep * (1 << p_shift)))
                sel = self.is_approach_edge
                prod = kc_cnt[sel] * dan_sum * self.w0_q[sel].astype(np.int64)
                dep = _rshift_signed_np(prod * k_dep_q, p_shift, self.cfg.round_nearest)
                step[sel] = -dep

        # Reward DANs oppose avoid MBONs
        if lesion not in ("reward", "all") and len(self.reward_dan_idx) > 0:
            dan_sum = int(counts[self.reward_dan_idx].sum())
            if dan_sum > 0:
                k_dep = eta / (t_sec * t_sec * len(self.reward_dan_idx))
                k_dep_q = int(round(k_dep * (1 << p_shift)))
                sel = self.is_avoid_edge
                prod = kc_cnt[sel] * dan_sum * self.w0_q[sel].astype(np.int64)
                dep = _rshift_signed_np(prod * k_dep_q, p_shift, self.cfg.round_nearest)
                step[sel] = -dep

        w0_i64 = self.w0_q.astype(np.int64)
        w_min_q = (w0_i64 * int(round(w_min_frac * 65536)) + 32768) >> 16
        w_new = np.clip(self.w_q.astype(np.int64) + step, w_min_q, w0_i64)

        lam_q = int(round(lam * 65536))
        if lam_q > 0:
            rec = _rshift_signed_np((w0_i64 - w_new) * lam_q, 16, self.cfg.round_nearest)
            w_new = w_new + rec

        self.w_q = w_new.astype(np.int32)


class FixedPointBrainCPU:
    """Bit-exact NumPy integer reference engine (golden model for Phase 2 RTL)."""

    def __init__(
        self,
        n_neurons: int,
        indptr: np.ndarray,
        indices: np.ndarray,
        weights_int: np.ndarray,
        cfg: FixedPointConfig = FixedPointConfig(),
    ) -> None:
        self.n = int(n_neurons)
        self.cfg = cfg
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int32)
        self.w_g = (np.asarray(weights_int, dtype=np.int64) << cfg.g_frac).copy()
        self.neuron_ids = np.arange(self.n, dtype=np.uint32)
        self._life_state: dict[str, Any] | None = None

    def set_plastic_weights(self, offsets: np.ndarray, signed_g_weights: np.ndarray) -> None:
        self.w_g[offsets] = np.asarray(signed_g_weights, dtype=np.int64)

    def run_trial(
        self,
        stim_idx: np.ndarray,
        stim_prob_u24: np.ndarray,
        *,
        seed: int = 0,
        n_steps: int = 3000,
        record_spikes: bool = False,
    ) -> tuple[np.ndarray, OverflowCounters, list[np.ndarray] | None]:
        """Run one trial (n_steps * 0.1 ms) in pure integer arithmetic."""
        cfg = self.cfg
        n = self.n
        v = np.zeros(n, dtype=np.int64)
        g = np.zeros(n, dtype=np.int64)
        r = np.zeros(n, dtype=np.int8)
        counts = np.zeros(n, dtype=np.int32)

        prob_u24 = np.zeros(n, dtype=np.uint32)
        stim_idx = np.asarray(stim_idx, dtype=np.int64)
        stim_prob_u24 = np.asarray(stim_prob_u24, dtype=np.uint32)
        if len(stim_idx):
            prob_u24[stim_idx] = stim_prob_u24
        is_stim = prob_u24 > 0

        delay_ring: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(DELAY_STEPS)]
        ring_ptr = 0
        ovf = OverflowCounters()
        trace: list[np.ndarray] | None = [] if record_spikes else None

        gain_q = cfg.gain_q
        decay_s_q = cfg.decay_s_q
        v_th_q = cfg.v_th_q
        v_min, v_max = cfg.v_min, cfg.v_max
        g_min, g_max = cfg.g_min, cfg.g_max
        g_shift = cfg.g_to_v_shift
        c_bits = cfg.c_bits
        rnd = cfg.round_nearest

        for step in range(n_steps):
            # 1. Deliver spikes from DELAY_STEPS (18) steps ago
            arriving = delay_ring[ring_ptr]
            if arriving.size:
                starts = self.indptr[arriving]
                ends = self.indptr[arriving + 1]
                lens = ends - starts
                total_e = int(lens.sum())
                if total_e:
                    offsets = np.concatenate([np.arange(s, e, dtype=np.int64) for s, e in zip(starts, ends)])
                    tgt = self.indices[offsets]
                    wts = self.w_g[offsets]
                    np.add.at(g, tgt, wts)
                    over_g = (g < g_min) | (g > g_max)
                    if over_g.any():
                        ovf.g_add_sat += int(over_g.sum())
                        np.clip(g, g_min, g_max, out=g)

            cur_abs_g = int(np.max(np.abs(g)))
            if cur_abs_g > ovf.max_abs_g:
                ovf.max_abs_g = cur_abs_g

            # 2. Membrane update for non-refractory neurons
            active = r == 0
            g_aligned = g << g_shift
            dv = _rshift_signed_np((g_aligned - v) * gain_q, c_bits, rnd)
            vn_raw = np.where(active, v + dv, v)
            over_v = (vn_raw < v_min) | (vn_raw > v_max)
            if over_v.any():
                ovf.v_update_sat += int(over_v.sum())
                vn = np.clip(vn_raw, v_min, v_max)
            else:
                vn = vn_raw

            # 3. Synaptic exponential decay (after v update, before reset)
            g = _rshift_signed_np(g * decay_s_q, c_bits, rnd)

            # 4. Threshold & counter-RNG Poisson stimulus spikes
            fired = (vn > v_th_q) & active & (~is_stim)
            if stim_idx.size:
                u24 = counter_rng_u24_numpy(seed, step, stim_idx)
                poiss_hits = stim_idx[u24 < stim_prob_u24]
                spk = fired
                if poiss_hits.size:
                    spk = fired.copy()
                    spk[poiss_hits] = True
            else:
                spk = fired

            # 5. Reset spiked neurons and advance refractory countdown
            v = np.where(spk, 0, vn)
            g = np.where(spk, 0, g)
            r = np.where(spk, np.int8(REFR_INIT), np.maximum(r - np.int8(1), np.int8(0)))

            cur_min_v = int(v.min())
            cur_max_v = int(v.max())
            if cur_min_v < ovf.min_v:
                ovf.min_v = cur_min_v
            if cur_max_v > ovf.max_v:
                ovf.max_v = cur_max_v

            spk_idx = np.flatnonzero(spk)
            if spk_idx.size:
                counts[spk_idx] += 1
                ovf.total_spikes += int(spk_idx.size)
            delay_ring[ring_ptr] = spk_idx
            ring_ptr = (ring_ptr + 1) % DELAY_STEPS
            if trace is not None:
                trace.append(spk_idx.astype(np.int32))

        return counts, ovf, trace

    def reset_life(self) -> None:
        """Discard all continuous-life state; the next run_life starts at step zero."""
        self._life_state = None

    def life_counts_since_learn(self) -> np.ndarray:
        """Return the counts accumulated since the last continuous-life LEARN."""
        if self._life_state is None:
            return np.zeros(self.n, dtype=np.int32)
        return self._life_state["counts"].copy()

    @property
    def life_step(self) -> int:
        """Absolute step index of the next continuous-life step."""
        return 0 if self._life_state is None else int(self._life_state["step"])

    def clear_life_counts(self) -> None:
        """Clear only learning/readout counts, preserving the living brain state."""
        if self._life_state is not None:
            self._life_state["counts"].fill(0)

    def run_life(
        self,
        stim_idx: np.ndarray,
        stim_prob_u24: np.ndarray,
        *,
        seed: int = 0,
        n_steps: int = 500,
        record_spikes: bool = False,
        reset: bool = False,
    ) -> tuple[np.ndarray, OverflowCounters, list[np.ndarray] | None]:
        """Run part of one continuous life without resetting v/g/r or the delay ring.

        The returned counts and overflow counters are for this invocation.  Counts
        since the last LEARN remain available through life_counts_since_learn().
        The counter RNG uses the absolute life step, so split runs are identical to
        one long run when the same seed and input schedule are used.
        """
        if reset or self._life_state is None:
            self._life_state = {
                "v": np.zeros(self.n, dtype=np.int64),
                "g": np.zeros(self.n, dtype=np.int64),
                "r": np.zeros(self.n, dtype=np.int8),
                "counts": np.zeros(self.n, dtype=np.int32),
                "delay_ring": [np.empty(0, dtype=np.int64) for _ in range(DELAY_STEPS)],
                "ring_ptr": 0,
                "step": 0,
            }
        state = self._life_state
        cfg = self.cfg
        n = self.n
        v = state["v"]
        g = state["g"]
        r = state["r"]
        counts = state["counts"]
        run_counts = np.zeros(n, dtype=np.int32)
        delay_ring = state["delay_ring"]
        ring_ptr = int(state["ring_ptr"])
        step0 = int(state["step"])

        prob_u24 = np.zeros(n, dtype=np.uint32)
        stim_idx = np.asarray(stim_idx, dtype=np.int64)
        stim_prob_u24 = np.asarray(stim_prob_u24, dtype=np.uint32)
        if len(stim_idx):
            prob_u24[stim_idx] = stim_prob_u24
        is_stim = prob_u24 > 0

        ovf = OverflowCounters()
        trace: list[np.ndarray] | None = [] if record_spikes else None
        gain_q = cfg.gain_q
        decay_s_q = cfg.decay_s_q
        v_th_q = cfg.v_th_q
        v_min, v_max = cfg.v_min, cfg.v_max
        g_min, g_max = cfg.g_min, cfg.g_max
        g_shift = cfg.g_to_v_shift
        c_bits = cfg.c_bits
        rnd = cfg.round_nearest

        for local_step in range(n_steps):
            step = step0 + local_step
            # This is the same integer LIF/delay pipeline as run_trial, with only
            # the state lifetime and absolute step changed.
            arriving = delay_ring[ring_ptr]
            if arriving.size:
                starts = self.indptr[arriving]
                ends = self.indptr[arriving + 1]
                lens = ends - starts
                total_e = int(lens.sum())
                if total_e:
                    offsets = np.concatenate([np.arange(s, e, dtype=np.int64) for s, e in zip(starts, ends)])
                    tgt = self.indices[offsets]
                    wts = self.w_g[offsets]
                    np.add.at(g, tgt, wts)
                    over_g = (g < g_min) | (g > g_max)
                    if over_g.any():
                        ovf.g_add_sat += int(over_g.sum())
                        np.clip(g, g_min, g_max, out=g)

            cur_abs_g = int(np.max(np.abs(g)))
            if cur_abs_g > ovf.max_abs_g:
                ovf.max_abs_g = cur_abs_g

            active = r == 0
            g_aligned = g << g_shift
            dv = _rshift_signed_np((g_aligned - v) * gain_q, c_bits, rnd)
            vn_raw = np.where(active, v + dv, v)
            over_v = (vn_raw < v_min) | (vn_raw > v_max)
            if over_v.any():
                ovf.v_update_sat += int(over_v.sum())
                vn = np.clip(vn_raw, v_min, v_max)
            else:
                vn = vn_raw

            g = _rshift_signed_np(g * decay_s_q, c_bits, rnd)
            fired = (vn > v_th_q) & active & (~is_stim)
            if stim_idx.size:
                u24 = counter_rng_u24_numpy(seed, step, stim_idx)
                poiss_hits = stim_idx[u24 < stim_prob_u24]
                spk = fired
                if poiss_hits.size:
                    spk = fired.copy()
                    spk[poiss_hits] = True
            else:
                spk = fired

            v = np.where(spk, 0, vn)
            g = np.where(spk, 0, g)
            r = np.where(spk, np.int8(REFR_INIT), np.maximum(r - np.int8(1), np.int8(0)))

            cur_min_v = int(v.min())
            cur_max_v = int(v.max())
            if cur_min_v < ovf.min_v:
                ovf.min_v = cur_min_v
            if cur_max_v > ovf.max_v:
                ovf.max_v = cur_max_v

            spk_idx = np.flatnonzero(spk)
            if spk_idx.size:
                counts[spk_idx] += 1
                run_counts[spk_idx] += 1
                ovf.total_spikes += int(spk_idx.size)
            delay_ring[ring_ptr] = spk_idx
            ring_ptr = (ring_ptr + 1) % DELAY_STEPS
            if trace is not None:
                trace.append(spk_idx.astype(np.int32))

        state["v"] = v
        state["g"] = g
        state["r"] = r
        state["delay_ring"] = delay_ring
        state["ring_ptr"] = ring_ptr
        state["step"] = step0 + n_steps
        return run_counts, ovf, trace


class FixedPointBrainGPU:
    """Bit-identical PyTorch integer GPU engine for fast bit-width & 5-seed sweeps."""

    def __init__(
        self,
        n_neurons: int,
        indptr: np.ndarray,
        indices: np.ndarray,
        weights_int: np.ndarray,
        cfg: FixedPointConfig = FixedPointConfig(),
        device: str = "cuda",
    ) -> None:
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.n = int(n_neurons)
        self.cfg = cfg

        self.indptr_np = np.asarray(indptr, dtype=np.int64)
        self.indptr = torch.from_numpy(self.indptr_np).to(self.device)
        self.indices = torch.from_numpy(np.asarray(indices, dtype=np.int64)).to(self.device)
        w_g = (np.asarray(weights_int, dtype=np.int64) << cfg.g_frac).copy()
        self.w_g = torch.from_numpy(w_g).to(self.device)

        # Precompute row lengths for fast CSR spike gathering
        self.row_len = self.indptr[1:] - self.indptr[:-1]

    def set_plastic_weights(self, offsets: np.ndarray, signed_g_weights: np.ndarray) -> None:
        torch = self.torch
        off_t = torch.as_tensor(np.asarray(offsets, dtype=np.int64), device=self.device)
        val_t = torch.as_tensor(np.asarray(signed_g_weights, dtype=np.int64), device=self.device)
        self.w_g[off_t] = val_t

    def _rshift_signed(self, x, shift: int, round_nearest: bool):
        if round_nearest and shift > 0:
            return (x + (1 << (shift - 1))) >> shift
        return x >> shift

    def run_trial(
        self,
        stim_idx: np.ndarray,
        stim_prob_u24: np.ndarray,
        *,
        seed: int = 0,
        n_steps: int = 3000,
        record_spikes: bool = False,
    ) -> tuple[np.ndarray, OverflowCounters, list[np.ndarray] | None]:
        """Run one trial in pure int64 on GPU; bit-identical to FixedPointBrainCPU."""
        torch = self.torch
        dev = self.device
        cfg = self.cfg
        n = self.n

        v = torch.zeros(n, dtype=torch.int64, device=dev)
        g = torch.zeros(n, dtype=torch.int64, device=dev)
        r = torch.zeros(n, dtype=torch.int16, device=dev)
        counts = torch.zeros(n, dtype=torch.int32, device=dev)

        stim_idx_np = np.asarray(stim_idx, dtype=np.int64)
        stim_prob_np = np.asarray(stim_prob_u24, dtype=np.uint32)
        is_stim = torch.zeros(n, dtype=torch.bool, device=dev)
        if stim_idx_np.size:
            is_stim[torch.from_numpy(stim_idx_np).to(dev)] = True
            # Precompute exact counter-RNG Poisson spike schedule for the ~20-130 driven
            # neurons only (tiny: 3000 x 50 uint32 -> <1 ms on CPU, 100% bit-exact!).
            steps_col = np.arange(n_steps, dtype=np.uint32)[:, None]
            ids_row = stim_idx_np.astype(np.uint32)[None, :]
            h = (
                np.uint32(seed & 0xFFFFFFFF)
                + (steps_col * np.uint32(RNG_S1))
                + (ids_row * np.uint32(RNG_S2))
            )
            for _ in range(2):
                h = h ^ (h >> np.uint32(16))
                h = h * np.uint32(RNG_M1)
                h = h ^ (h >> np.uint32(13))
                h = h * np.uint32(RNG_M2)
                h = h ^ (h >> np.uint32(16))
            poiss_mask_t = torch.from_numpy((h >> np.uint32(8)) < stim_prob_np[None, :]).to(dev)
            stim_idx_t = torch.from_numpy(stim_idx_np).to(dev)
        else:
            poiss_mask_t = None
            stim_idx_t = None

        delay_ring = [torch.empty(0, dtype=torch.int64, device=dev) for _ in range(DELAY_STEPS)]
        ring_ptr = 0

        g_add_sat = torch.zeros((), dtype=torch.int64, device=dev)
        v_update_sat = torch.zeros((), dtype=torch.int64, device=dev)
        max_abs_g = torch.zeros((), dtype=torch.int64, device=dev)
        min_v = torch.zeros((), dtype=torch.int64, device=dev)
        max_v = torch.zeros((), dtype=torch.int64, device=dev)

        gain_q = cfg.gain_q
        decay_s_q = cfg.decay_s_q
        v_th_q = cfg.v_th_q
        v_min, v_max = cfg.v_min, cfg.v_max
        g_min, g_max = cfg.g_min, cfg.g_max
        g_shift = cfg.g_to_v_shift
        c_bits = cfg.c_bits
        rnd = cfg.round_nearest
        not_stim = ~is_stim
        zero64 = torch.zeros((), dtype=torch.int64, device=dev)
        refr_init_t = torch.tensor(REFR_INIT, dtype=torch.int16, device=dev)

        trace: list[np.ndarray] | None = [] if record_spikes else None

        for step in range(n_steps):
            # 1. Deliver arriving spikes via exact int64 scatter-add (associative!)
            arriving = delay_ring[ring_ptr]
            if arriving.numel():
                lens = self.row_len.index_select(0, arriving)
                total_e = int(lens.sum().item())
                if total_e:
                    starts = self.indptr.index_select(0, arriving)
                    row_rep = torch.repeat_interleave(starts, lens)
                    cum = torch.cumsum(lens, dim=0) - lens
                    intra = torch.arange(total_e, dtype=torch.int64, device=dev) - torch.repeat_interleave(cum, lens)
                    offsets = row_rep + intra
                    tgt = self.indices.index_select(0, offsets)
                    wts = self.w_g.index_select(0, offsets)
                    g.index_add_(0, tgt, wts)
                    over_g = (g < g_min) | (g > g_max)
                    g_add_sat = g_add_sat + over_g.sum()
                    g.clamp_(g_min, g_max)

            max_abs_g = torch.maximum(max_abs_g, g.abs().max())

            # 2. Membrane update
            active = r == 0
            g_aligned = g << g_shift
            dv = self._rshift_signed((g_aligned - v) * gain_q, c_bits, rnd)
            vn_raw = torch.where(active, v + dv, v)
            over_v = (vn_raw < v_min) | (vn_raw > v_max)
            v_update_sat = v_update_sat + over_v.sum()
            vn = vn_raw.clamp(v_min, v_max)

            # 3. Synaptic decay
            g = self._rshift_signed(g * decay_s_q, c_bits, rnd)

            # 4. Threshold + Poisson
            spk = (vn > v_th_q) & active & not_stim
            if poiss_mask_t is not None:
                hits = stim_idx_t[poiss_mask_t[step]]
                if hits.numel():
                    spk[hits] = True

            # 5. Reset & refractory
            v = torch.where(spk, zero64, vn)
            g = torch.where(spk, zero64, g)
            r = torch.where(spk, refr_init_t, (r - 1).clamp_(min=0))

            min_v = torch.minimum(min_v, v.min())
            max_v = torch.maximum(max_v, v.max())

            spk_idx = torch.nonzero(spk, as_tuple=False).view(-1)
            if spk_idx.numel():
                counts.index_add_(0, spk_idx, torch.ones_like(spk_idx, dtype=torch.int32))
            delay_ring[ring_ptr] = spk_idx
            ring_ptr = (ring_ptr + 1) % DELAY_STEPS
            if trace is not None:
                trace.append(spk_idx.to(torch.int32).cpu().numpy())

        counts_np = counts.cpu().numpy()
        ovf = OverflowCounters(
            g_add_sat=int(g_add_sat.item()),
            v_update_sat=int(v_update_sat.item()),
            max_abs_g=int(max_abs_g.item()),
            min_v=int(min_v.item()),
            max_v=int(max_v.item()),
            total_spikes=int(counts_np.sum()),
        )
        return counts_np, ovf, trace
