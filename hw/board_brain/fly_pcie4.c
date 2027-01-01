/*
 * fly_pcie4.c — Userspace PCIe BAR0 driver for fly-brain-fpga Phase 4 (learning).
 *
 * Build: gcc -O2 -Wall -o fly_pcie4 fly_pcie4.c -lm
 * Usage:
 *   sudo ./fly_pcie4 status <resource0>
 *   sudo ./fly_pcie4 load   <bundle_dir> <resource0>
 *   sudo ./fly_pcie4 verify <bundle_dir> <resource0>   (all 4 arms x 5 seeds)
 *   sudo ./fly_pcie4 verify-seq <bundle_dir> <resource0> (sequential arms)
 *   sudo ./fly_pcie4 readout <resource0> <nid0,nid1,...> (up to 64 cells)
 *   sudo ./fly_pcie4 readout-all <resource0> <output.bin>
 *   sudo ./fly_pcie4 life <resource0> <steps> <seed> <odour> <us> [reset]
 *   sudo ./fly_pcie4 learn <resource0> [lesion] [shuffle]
 *   sudo ./fly_pcie4 forget <resource0>
 *   sudo ./fly_pcie4 clear-counts <resource0>
 *   sudo ./fly_pcie4 whash <resource0>
 *   sudo ./fly_pcie4 pwread <resource0> <index> [count] (live plastic weights)
 *   sudo ./fly_pcie4 tick <resource0> <odour> <us> <nids> [seed] [reset]
 *   sudo ./fly_pcie4 sweep <resource0> [n_steps] (Phase-3 loads, LEARN after each)
 *
 * verify reads <bundle>/trials.txt (tools/phase4_trials.py): one line per
 * golden trial, in order. Runs each trial, checks spikes/hash/sat (and
 * per-neuron counts where a counts_*.bin exists), FORGETs at each arm
 * start, and LEARNs after every paired (us != '-') trial.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define BAR0_SIZE         (256 * 1024)
#define REG_SYSID         0x0000
#define REG_STATUS        0x0004
#define REG_CTRL          0x0008
#define REG_N_NEURONS     0x000C
#define REG_N_STEPS       0x0010
#define REG_SEED          0x0014
#define REG_UNIFORM_PROB  0x0018
#define REG_FLAGS         0x001C
#define REG_STIM_PROB_1   0x0020
#define REG_CYCLES_LO     0x0040
#define REG_CYCLES_HI     0x0044
#define REG_SPIKES_LO     0x0048
#define REG_SPIKES_HI     0x004C
#define REG_SHASH_LO      0x0050
#define REG_SHASH_HI      0x0054
#define REG_G_SAT         0x0058
#define REG_V_SAT         0x005C
#define REG_STEP_DONE     0x0060
#define REG_DDR_BEATS_LO  0x0064
#define REG_DDR_BEATS_HI  0x0068
#define REG_LIF_WAIT      0x006C
#define REG_DELIV_WAIT    0x0070
#define REG_K_DEP         0x0074
#define REG_LAM           0x0078
#define REG_LEARN_FLAGS   0x007C
#define REG_CSR_PTR_ADDR  0x0080
#define REG_CSR_PTR_DATA  0x0084
#define REG_STIM_ROW_ADDR 0x0088
#define REG_STIM_ROW_LO   0x008C
#define REG_STIM_ROW_HI   0x0090
#define REG_STIM_ROW_HI2  0x00A4
#define REG_STIM_MODE     0x00A8
#define REG_STIM_PROB_8   0x0100
#define REG_STIM_PROB_0   0x0160
#define REG_CNT_RD_ADDR   0x0094
#define REG_CNT_RD_DATA   0x0098
#define REG_DDR_PTR       0x00A0
#define REG_EXT_STATUS    0x00B0
#define REG_N_PLASTIC     0x00B4
#define REG_WHASH_LO      0x00B8
#define REG_WHASH_HI      0x00BC
#define REG_PPTR_ADDR     0x00C0
#define REG_PPTR_DATA     0x00C4
#define REG_PMETA_ADDR    0x00C8
#define REG_PMETA_LO      0x00CC
#define REG_PMETA_HI      0x00D0
#define REG_PW0_ADDR      0x00D4
#define REG_PW0_DATA      0x00D8
#define REG_DAN_ADDR      0x00DC
#define REG_DAN_DATA      0x00E0
#define REG_DDR_WBUF      0x3800
#define REG_DDR_RBUF      0x4400

#define N_STEPS           3000u

static volatile uint32_t *bar0 = NULL;
static uint32_t n_neurons_global = 138639;
static uint32_t n_plastic_global = 0;
static uint32_t stim32_global = 0;
static uint32_t k_dep_global = 4971, lam_global = 655;

static inline uint32_t rd32(uint32_t off) { return bar0[off >> 2]; }
static inline void wr32(uint32_t off, uint32_t v) { bar0[off >> 2] = v; }
static inline uint64_t rd64(uint32_t lo_off, uint32_t hi_off) {
    return (uint64_t)rd32(lo_off) | ((uint64_t)rd32(hi_off) << 32);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t rate_hz_to_prob_u24(double rate_hz) {
    double p = rate_hz * 0.0001;
    if (p <= 0.0) return 0;
    long v = lround(p * (double)(1u << 24));
    if (v < 1) v = 1;
    if (v > 0xFFFFFF) v = 0xFFFFFF;
    return (uint32_t)v;
}

static void open_bar0(const char *path) {
    int fd = open(path, O_RDWR | O_SYNC);
    if (fd < 0) { fprintf(stderr, "ERROR: open(%s): %s\n", path, strerror(errno)); exit(1); }
    void *m = mmap(NULL, BAR0_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { fprintf(stderr, "ERROR: mmap(%s)\n", path); exit(1); }
    bar0 = (volatile uint32_t *)m;
    uint32_t hw_n = rd32(REG_N_NEURONS);
    if (hw_n != 0) n_neurons_global = hw_n;
    stim32_global = rd32(REG_STIM_MODE) & 1u;
    n_plastic_global = rd32(REG_N_PLASTIC) & 0x7FFFu;
}

static void *read_file_all(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: fopen(%s): %s\n", path, strerror(errno)); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)sz + 1);
    if (!buf) { fprintf(stderr, "OOM\n"); exit(1); }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "ERROR: short read %s\n", path); exit(1); }
    ((char *)buf)[sz] = '\0';
    fclose(f);
    if (out_sz) *out_sz = (size_t)sz;
    return buf;
}

static void wait_idle(double timeout_s) {
    double t0 = now_sec();
    // Flush the host's 2-stage read pipeline: the first STATUS read after a
    // CTRL write returns stale data (pre-command value). A dummy read first
    // makes every subsequent read fresh.
    (void)rd32(REG_STATUS);
    // A short DDR operation can finish before the first status sample.  Give
    // the command one millisecond to latch, then accept the done indication
    // instead of timing out solely because busy was never observed.
    uint32_t initial_status = rd32(REG_STATUS);
    if (!(initial_status & 0x5u)) {
        usleep(1000);
        initial_status = rd32(REG_STATUS);
        if ((initial_status & 0x7u) == 0x2u) return;
    }
    // Otherwise wait for busy to rise (guards against exiting before the
    // engine latches the command and sets busy).
    int dbg_n = 0;
    while (!(rd32(REG_STATUS) & 0x5u)) {
        if (getenv("P4DBG") && (++dbg_n % 10 == 0))
            fprintf(stderr, "DBG wait_hi STATUS=0x%08x\n", rd32(REG_STATUS));
        if (now_sec() - t0 > timeout_s) {
            fprintf(stderr, "TIMEOUT (no busy): STATUS=0x%08x STEP_DONE=%u\n", rd32(REG_STATUS), rd32(0x0060));
            exit(5);
        }
        usleep(1000);
    }
    while (rd32(REG_STATUS) & 0x5u) {
        if (now_sec() - t0 > timeout_s) {
            fprintf(stderr, "TIMEOUT: STATUS=0x%08x STEP_DONE=%u\n", rd32(REG_STATUS), rd32(0x0060));
            exit(5);
        }
        usleep(1000);
    }
}

/* Host DDR PIO operations do not set the engine's done bit.  Wait on the
 * ddr_host_busy status bit instead; a short operation may finish before the
 * first sample, so allow one millisecond for the request to become visible. */
static void wait_ddr_idle(double timeout_s) {
    double t0 = now_sec();
    (void)rd32(REG_STATUS);
    usleep(1000);
    while (!(rd32(REG_STATUS) & 0x4u)) {
        if (now_sec() - t0 > 0.002) return;
        usleep(100);
    }
    while (rd32(REG_STATUS) & 0x4u) {
        if (now_sec() - t0 > timeout_s) {
            fprintf(stderr, "TIMEOUT (DDR): STATUS=0x%08x\n", rd32(REG_STATUS));
            exit(5);
        }
        usleep(100);
    }
}

static void print_status(void) {
    printf("SYSID=0x%08x STATUS=0x%08x EXT=0x%08x temp=%dC\n",
           rd32(REG_SYSID), rd32(REG_STATUS), rd32(REG_EXT_STATUS),
           (int)((rd32(REG_STATUS) >> 8) & 0xFFu) - 128);
}

static void cmd_load(const char *bundle) {
    char p[512];
    size_t sz_edges = 0, sz_csr = 0, sz_stim = 0, sz_stim_hi = 0, sz_pptr = 0, sz_pmeta = 0, sz_pw0 = 0, sz_dan = 0;

    snprintf(p, sizeof(p), "%s/ddr_edges.bin", bundle);
    uint32_t *edges = (uint32_t *)read_file_all(p, &sz_edges);
    snprintf(p, sizeof(p), "%s/csr_ptr.bin", bundle);
    uint32_t *csr = (uint32_t *)read_file_all(p, &sz_csr);
    snprintf(p, sizeof(p), "%s/stim_rows.bin", bundle);
    uint32_t *stim = (uint32_t *)read_file_all(p, &sz_stim);
    snprintf(p, sizeof(p), "%s/stim_rows_hi.bin", bundle);
    FILE *stim_hi_file = fopen(p, "rb");
    int have_stim_hi = (stim_hi_file != NULL);
    if (stim_hi_file) fclose(stim_hi_file);
    uint32_t *stim_hi = have_stim_hi ? (uint32_t *)read_file_all(p, &sz_stim_hi) : NULL;
    snprintf(p, sizeof(p), "%s/pptr.bin", bundle);
    uint32_t *pptr = (uint32_t *)read_file_all(p, &sz_pptr);
    snprintf(p, sizeof(p), "%s/pmeta.bin", bundle);
    uint64_t *pmeta = (uint64_t *)read_file_all(p, &sz_pmeta);
    snprintf(p, sizeof(p), "%s/pw0.bin", bundle);
    uint32_t *pw0 = (uint32_t *)read_file_all(p, &sz_pw0);
    snprintf(p, sizeof(p), "%s/dan.bin", bundle);
    uint32_t *dan = (uint32_t *)read_file_all(p, &sz_dan);

    n_neurons_global = (uint32_t)(sz_csr / 4);
    n_plastic_global = (uint32_t)(sz_pmeta / 8);
    uint32_t total_beats = (uint32_t)(sz_edges / 64);
    if ((sz_stim % 8u) != 0) {
        fprintf(stderr, "ERROR: stim_rows.bin size %zu is not a whole row pair\n", sz_stim);
        exit(1);
    }
    uint32_t n_stim_rows = (uint32_t)(sz_stim / 8);
    stim32_global = have_stim_hi ? 1u : 0u;
    if (stim32_global && sz_stim_hi != (size_t)n_stim_rows * 4u) {
        fprintf(stderr, "ERROR: stim_rows_hi.bin size %zu != stim_rows.bin rows %u * 4\n",
                sz_stim_hi, n_stim_rows);
        exit(1);
    }
    wr32(REG_STIM_MODE, stim32_global);

    double t0 = now_sec();
    wr32(REG_N_NEURONS, n_neurons_global);
    wr32(REG_DDR_PTR, 0);
    for (uint32_t b = 0; b < total_beats; b++) {
        const uint32_t *w = edges + (size_t)b * 16u;
        for (int k = 0; k < 16; k++) wr32(REG_DDR_WBUF + (uint32_t)(k * 4), w[k]);
    }
    wait_ddr_idle(10.0);
    double t_ddr = now_sec() - t0;

    uint32_t step_b = total_beats > 64 ? total_beats / 64 : 1;
    for (uint32_t b = 0; b < total_beats; b += step_b) {
        wr32(REG_DDR_PTR, b);
        wr32(REG_CTRL, 1u << 4);
        wait_ddr_idle(2.0);
        for (int k = 0; k < 16; k++) {
            uint32_t got = rd32(REG_DDR_RBUF + (uint32_t)(k * 4));
            uint32_t exp = edges[(size_t)b * 16u + (size_t)k];
            if (got != exp) {
                fprintf(stderr, "ERROR: DDR3 readback mismatch beat %u word %d: got 0x%08x exp 0x%08x\n", b, k, got, exp);
                exit(3);
            }
        }
    }

    double t1 = now_sec();
    wr32(REG_CSR_PTR_ADDR, 0);
    for (uint32_t i = 0; i < n_neurons_global; i++) wr32(REG_CSR_PTR_DATA, csr[i]);
    wr32(REG_STIM_ROW_ADDR, 0);
    for (uint32_t r = 0; r < n_stim_rows; r++) {
        wr32(REG_STIM_ROW_LO, stim[2 * r]);
        wr32(REG_STIM_ROW_HI, stim[2 * r + 1]);
        if (stim32_global) wr32(REG_STIM_ROW_HI2, stim_hi[r]);
    }
    wr32(REG_PPTR_ADDR, 0);
    for (uint32_t i = 0; i < sz_pptr / 4; i++) wr32(REG_PPTR_DATA, pptr[i]);
    wr32(REG_PMETA_ADDR, 0);
    for (uint32_t i = 0; i < n_plastic_global; i++) {
        wr32(REG_PMETA_LO, (uint32_t)(pmeta[i] & 0xFFFFFFFFu));
        wr32(REG_PMETA_HI, (uint32_t)(pmeta[i] >> 32));
    }
    wr32(REG_PW0_ADDR, 0);
    for (uint32_t i = 0; i < sz_pw0 / 4; i++) wr32(REG_PW0_DATA, pw0[i]);
    wr32(REG_DAN_ADDR, 0);
    for (uint32_t i = 0; i < sz_dan / 4; i++) wr32(REG_DAN_DATA, dan[i]);
    wr32(REG_N_PLASTIC, n_plastic_global);
    wr32(REG_K_DEP, k_dep_global);
    wr32(REG_LAM, lam_global);
    double t_sram = now_sec() - t1;

    printf("Loaded N=%u, beats=%u (%.2f MB) into DDR3 in %.3f s (%.1f MB/s, 64-beat spot-check OK); "
           "CSR+stim+plastic SRAM in %.3f s (n_plastic=%u)\n",
           n_neurons_global, total_beats, (double)sz_edges / 1e6, t_ddr,
           ((double)sz_edges / 1e6) / t_ddr, t_sram, n_plastic_global);
    free(edges); free(csr); free(stim); free(stim_hi); free(pptr); free(pmeta); free(pw0); free(dan);
}

static int stim_gid(const char *name) {
    if (!strcmp(name, "dc2")) return 1;
    if (!strcmp(name, "d"))   return 2;
    if (!strcmp(name, "da1")) return 3;
    if (!strcmp(name, "punish")) return 4;
    if (!strcmp(name, "reward")) return 5;
    const char *num = name;
    if (!strncmp(name, "group", 5)) num = name + 5;
    else if (name[0] == 'g' && name[1] >= '0' && name[1] <= '9') num = name + 1;
    if (*num == '\0') return -1;
    char *end = NULL;
    long v = strtol(num, &end, 10);
    if (end && *end == '\0' && v >= 0 && v <= 31) return (int)v;
    return -1;
}

static uint32_t stim_prob_addr(int gid) {
    if (gid == 0) return REG_STIM_PROB_0;
    if (gid <= 7) return REG_STIM_PROB_1 + (uint32_t)((gid - 1) * 4);
    return REG_STIM_PROB_8 + (uint32_t)((gid - 8) * 4);
}

static void run_trial(const char *odour, const char *us, uint32_t seed,
                      uint64_t *out_spikes, uint64_t *out_shash, uint32_t *out_gsat, uint32_t *out_vsat) {
    wr32(REG_N_STEPS, N_STEPS);
    wr32(REG_SEED, seed);
    wr32(REG_UNIFORM_PROB, 0);
    int odour_gid = stim_gid(odour);
    int us_gid = strcmp(us, "-") ? stim_gid(us) : -1;
    if (odour_gid < 0 || (strcmp(us, "-") && us_gid < 0)) {
        fprintf(stderr, "ERROR: unknown stimulus group '%s' or '%s'\n", odour, us);
        exit(2);
    }
    int max_gid = stim32_global ? 31 : 7;
    wr32(REG_STIM_PROB_0, 0);
    for (int g = 1; g <= max_gid; g++) wr32(stim_prob_addr(g), 0);
    wr32(stim_prob_addr(odour_gid), rate_hz_to_prob_u24(80.0));
    if (strcmp(us, "-")) wr32(stim_prob_addr(us_gid), rate_hz_to_prob_u24(100.0));
    wr32(REG_FLAGS, 0x3u);
    wr32(REG_CTRL, 0x1u);
    wait_idle(600.0);
    if (out_spikes) *out_spikes = rd64(REG_SPIKES_LO, REG_SPIKES_HI);
    if (out_shash)  *out_shash  = rd64(REG_SHASH_LO, REG_SHASH_HI);
    if (out_gsat)   *out_gsat   = rd32(REG_G_SAT);
    if (out_vsat)   *out_vsat   = rd32(REG_V_SAT);
}

struct life_result {
    uint64_t cycles, spikes, shash, beats;
    uint32_t gsat, vsat, step_done, lif_wait, deliv_wait;
    double wall;
};

/* Report speed from the measured run, not from a compiled-in DDR frequency.
 * The inferred clock also makes a wrong DDR/engine clock visible in the log. */
static double measured_clock_hz(const struct life_result *r) {
    return r->wall > 0.0 ? (double)r->cycles / r->wall : 0.0;
}

static double measured_us_step(const struct life_result *r, uint32_t steps) {
    double hz = measured_clock_hz(r);
    return steps && hz > 0.0 ? ((double)r->cycles / hz * 1e6) / (double)steps : 0.0;
}

/* Run one segment of a living brain.  reset=1 starts a new life (state and
 * counts are cleared); reset=0 continues the absolute step and all state. */
static void run_life(uint32_t n_steps, uint32_t seed, const char *odour,
                     const char *us, int reset, struct life_result *out) {
    int odour_gid = stim_gid(odour);
    int us_gid = strcmp(us, "-") ? stim_gid(us) : -1;
    if (odour_gid < 0 || (strcmp(us, "-") && us_gid < 0)) {
        fprintf(stderr, "ERROR: unknown stimulus group '%s' or '%s'\n", odour, us);
        exit(2);
    }
    wr32(REG_N_STEPS, n_steps);
    wr32(REG_SEED, seed);
    wr32(REG_UNIFORM_PROB, 0);
    wr32(REG_STIM_PROB_0, 0);
    int max_gid = stim32_global ? 31 : 7;
    for (int g = 1; g <= max_gid; g++) wr32(stim_prob_addr(g), 0);
    wr32(stim_prob_addr(odour_gid), rate_hz_to_prob_u24(80.0));
    if (strcmp(us, "-")) wr32(stim_prob_addr(us_gid), rate_hz_to_prob_u24(100.0));
    wr32(REG_FLAGS, 0x10u | (reset ? 0x3u : 0u));
    double t0 = now_sec();
    wr32(REG_CTRL, 0x1u);
    wait_idle(600.0);
    out->wall = now_sec() - t0;
    out->cycles = rd64(REG_CYCLES_LO, REG_CYCLES_HI);
    out->spikes = rd64(REG_SPIKES_LO, REG_SPIKES_HI);
    out->shash = rd64(REG_SHASH_LO, REG_SHASH_HI);
    out->beats = rd64(REG_DDR_BEATS_LO, REG_DDR_BEATS_HI);
    out->gsat = rd32(REG_G_SAT);
    out->vsat = rd32(REG_V_SAT);
    out->step_done = rd32(REG_STEP_DONE);
    out->lif_wait = rd32(REG_LIF_WAIT);
    out->deliv_wait = rd32(REG_DELIV_WAIT);
}

/* Phase-3-compatible uniform-load run.  Unlike run_life(), this uses the
 * legacy per-run reset/clear flags so each sweep point has the same starting
 * state.  The plastic table remains loaded and do_learn() is called after each
 * point by cmd_sweep(), so the measured engine includes learning hardware. */
static void run_uniform(uint32_t n_steps, uint32_t seed, double rate_hz,
                        struct life_result *out) {
    wr32(REG_N_STEPS, n_steps);
    wr32(REG_SEED, seed);
    wr32(REG_UNIFORM_PROB, rate_hz_to_prob_u24(rate_hz));
    wr32(REG_STIM_PROB_0, 0);
    int max_gid = stim32_global ? 31 : 7;
    for (int g = 1; g <= max_gid; g++) wr32(stim_prob_addr(g), 0);
    wr32(REG_FLAGS, 0x3u); /* reset state + clear counts; uniform replaces LIF */
    double t0 = now_sec();
    wr32(REG_CTRL, 0x1u);
    wait_idle(600.0);
    out->wall = now_sec() - t0;
    out->cycles = rd64(REG_CYCLES_LO, REG_CYCLES_HI);
    out->spikes = rd64(REG_SPIKES_LO, REG_SPIKES_HI);
    out->shash = rd64(REG_SHASH_LO, REG_SHASH_HI);
    out->beats = rd64(REG_DDR_BEATS_LO, REG_DDR_BEATS_HI);
    out->gsat = rd32(REG_G_SAT);
    out->vsat = rd32(REG_V_SAT);
    out->step_done = rd32(REG_STEP_DONE);
    out->lif_wait = rd32(REG_LIF_WAIT);
    out->deliv_wait = rd32(REG_DELIV_WAIT);
}

static void ensure_plastic_count(void) {
    if (n_plastic_global == 0) n_plastic_global = rd32(REG_N_PLASTIC) & 0x7FFFu;
}

static void do_learn(const char *lesion, int shuffle) {
    ensure_plastic_count();
    wr32(REG_K_DEP, k_dep_global);
    wr32(REG_LAM, lam_global);
    wr32(REG_LEARN_FLAGS, (uint32_t)(!strcmp(lesion, "all") || !strcmp(lesion, "punish")) | ((uint32_t)shuffle << 1));
    wr32(REG_N_PLASTIC, n_plastic_global);
    wr32(REG_CTRL, 0x80u);
    wait_idle(60.0);
}

static void do_forget(void) {
    ensure_plastic_count();
    wr32(REG_N_PLASTIC, n_plastic_global);
    wr32(REG_CTRL, 0x100u);
    wait_idle(60.0);
}

/* Repeat the Phase-3 uniform-load sweep, with an explicit LEARN after every
 * run.  Speed uses the measured run-command wall time; host LEARN time is not
 * included.  The inferred clock is cycles / wall, not a compiled-in default. */
static void cmd_sweep(uint32_t n_steps) {
    static const double rates[] = { 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0 };
    ensure_plastic_count();
    if (n_plastic_global == 0) {
        fprintf(stderr, "ERROR: sweep requires a loaded plastic table\n");
        exit(2);
    }
    do_forget();
    uint64_t initial_whash = rd64(REG_WHASH_LO, REG_WHASH_HI);
    printf("%-14s %10s %10s %9s %10s %8s %10s %10s %9s %9s %6s %5s\n",
           "load", "spikes", "wall_ms", "clk_MHz", "us/step", "xRT",
           "beats/stp", "DDR_MB/s", "lif_w%", "deliv_w%", "sat", "temp");
    for (size_t i = 0; i < sizeof(rates) / sizeof(rates[0]); i++) {
        struct life_result r;
        run_uniform(n_steps, (uint32_t)(100 + i), rates[i], &r);
        double hz = measured_clock_hz(&r);
        double us_step = measured_us_step(&r, n_steps);
        double rt = us_step > 0.0 ? 100.0 / us_step : 0.0;
        double ddr_mbs = r.wall > 0.0 ? ((double)r.beats * 64.0 / 1e6) / r.wall : 0.0;
        int temp_c = (int)((rd32(REG_STATUS) >> 8) & 0xFFu) - 128;
        printf("uniform_%.1fHz %10llu %10.3f %9.3f %10.2f %7.2fx %10.1f %10.1f %8.1f%% %8.1f%% %2u/%-3u %3dC learning=on\n",
               rates[i], (unsigned long long)r.spikes, r.wall * 1e3, hz / 1e6,
               us_step, rt, n_steps ? (double)r.beats / (double)n_steps : 0.0, ddr_mbs,
               r.cycles ? 100.0 * (double)r.lif_wait / (double)r.cycles : 0.0,
               r.cycles ? 100.0 * (double)r.deliv_wait / (double)r.cycles : 0.0,
               r.gsat, r.vsat, temp_c);
        /* "none" enables the normal punish-DAN depression.  "punish" is a
         * lesion in the golden protocol and would make this sweep a no-op. */
        do_learn("none", 0);
    }
    uint64_t final_whash = rd64(REG_WHASH_LO, REG_WHASH_HI);
    printf("SWEEP: learning=on learn=normal n_plastic=%u steps=%u "
           "initial_whash=0x%016llx final_whash=0x%016llx\n",
           n_plastic_global, n_steps, (unsigned long long)initial_whash,
           (unsigned long long)final_whash);
}

/* Read only the requested neurons.  A pair read returns even/odd counts in
 * the low/high half-words; caching avoids a second PCIe read for both cells. */
static void read_selected_counts(const uint32_t *nids, size_t count, uint16_t *out) {
    uint32_t cached_addr = UINT32_MAX;
    uint32_t cached_word = 0;
    for (size_t i = 0; i < count; i++) {
        uint32_t addr = nids[i] >> 1;
        if (addr != cached_addr) {
            wr32(REG_CNT_RD_ADDR, addr);
            cached_word = rd32(REG_CNT_RD_DATA);
            cached_addr = addr;
        }
        out[i] = (uint16_t)((nids[i] & 1u) ? (cached_word >> 16) : cached_word);
    }
}

static size_t parse_nid_list(const char *text, uint32_t *nids, size_t capacity) {
    char buf[1024];
    if (strlen(text) >= sizeof(buf)) { fprintf(stderr, "ERROR: readout list too long\n"); exit(2); }
    strcpy(buf, text);
    size_t count = 0;
    char *save = NULL;
    for (char *tok = strtok_r(buf, ", \t", &save); tok; tok = strtok_r(NULL, ", \t", &save)) {
        if (count == capacity) { fprintf(stderr, "ERROR: at most %zu cells per readout\n", capacity); exit(2); }
        char *end = NULL;
        long nid = strtol(tok, &end, 10);
        if (!end || *end || nid < 0 || (uint32_t)nid >= n_neurons_global) {
            fprintf(stderr, "ERROR: invalid neuron id '%s'\n", tok);
            exit(2);
        }
        nids[count++] = (uint32_t)nid;
    }
    if (count == 0) { fprintf(stderr, "ERROR: empty readout list\n"); exit(2); }
    return count;
}

static void cmd_readout(const char *text) {
    uint32_t nids[64];
    uint16_t counts[64];
    size_t count = parse_nid_list(text, nids, 64);
    double t0 = now_sec();
    read_selected_counts(nids, count, counts);
    double elapsed_ms = (now_sec() - t0) * 1000.0;
    for (size_t i = 0; i < count; i++) printf("nid=%u count=%u\n", nids[i], counts[i]);
    printf("READOUT: %zu cells in %.3f ms\n", count, elapsed_ms);
}

/* Full count readback is useful for card-side group-isolation checks.  The
 * file is the same little-endian uint16_t[n_neurons] layout as counts_*.bin. */
static void cmd_readout_all(const char *path) {
    size_t n = n_neurons_global;
    uint16_t *counts = malloc(n * sizeof(*counts));
    if (!counts) { fprintf(stderr, "ERROR: OOM for count readout\n"); exit(1); }
    uint32_t n_pairs = (uint32_t)((n + 1u) / 2u);
    wr32(REG_CNT_RD_ADDR, 0);
    for (uint32_t k = 0; k < n_pairs; k++) {
        uint32_t word = rd32(REG_CNT_RD_DATA);
        counts[2 * k] = (uint16_t)word;
        if (2 * k + 1 < n) counts[2 * k + 1] = (uint16_t)(word >> 16);
    }
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "ERROR: fopen(%s): %s\n", path, strerror(errno)); exit(1); }
    if (fwrite(counts, sizeof(*counts), n, f) != n) {
        fprintf(stderr, "ERROR: short write %s\n", path);
        exit(1);
    }
    if (fclose(f) != 0) { fprintf(stderr, "ERROR: fclose(%s)\n", path); exit(1); }
    printf("READOUT_ALL: %zu cells -> %s\n", n, path);
    free(counts);
}

/* One complete 500-step game tick: input register writes, continuous run,
 * and selected count readout are included in the reported wall time. */
static void cmd_tick(const char *odour, const char *us, const char *text,
                     uint32_t seed, int reset) {
    uint32_t nids[64];
    uint16_t counts[64];
    size_t count = parse_nid_list(text, nids, 64);
    struct life_result r;
    double t0 = now_sec();
    run_life(500, seed, odour, us, reset, &r);
    read_selected_counts(nids, count, counts);
    double elapsed_ms = (now_sec() - t0) * 1000.0;
    for (size_t i = 0; i < count; i++) printf("nid=%u count=%u\n", nids[i], counts[i]);
    double hz = measured_clock_hz(&r);
    double us_step = measured_us_step(&r, 500);
    printf("TICK: cells=%zu wall=%.3f ms run=%.3f ms clk_MHz=%.3f us/step=%.3f xRT=%.3f\n",
           count, elapsed_ms, r.wall * 1e3, hz / 1e6, us_step,
           us_step > 0.0 ? 100.0 / us_step : 0.0);
}

static int verify_counts(const char *path) {
    size_t sz = 0;
    uint16_t *exp = (uint16_t *)read_file_all(path, &sz);
    if (sz != (size_t)n_neurons_global * 2u) { fprintf(stderr, "ERROR: %s size %zu != %u*2\n", path, sz, n_neurons_global); exit(1); }
    uint32_t n_pairs = (n_neurons_global + 1u) / 2u;
    int mismatches = 0;
    wr32(REG_CNT_RD_ADDR, 0);
    for (uint32_t k = 0; k < n_pairs; k++) {
        uint32_t word = rd32(REG_CNT_RD_DATA);
        if ((uint16_t)(word & 0xFFFFu) != exp[2 * k]) {
            if (mismatches < 5) fprintf(stderr, "  COUNT MISMATCH nid=%u got=%u exp=%u\n", 2 * k, word & 0xFFFFu, exp[2 * k]);
            mismatches++;
        }
        if ((2 * k + 1) < n_neurons_global && (uint16_t)((word >> 16) & 0xFFFFu) != exp[2 * k + 1]) {
            if (mismatches < 5) fprintf(stderr, "  COUNT MISMATCH nid=%u got=%u exp=%u\n", 2 * k + 1, (word >> 16) & 0xFFFFu, exp[2 * k + 1]);
            mismatches++;
        }
    }
    free(exp);
    return mismatches;
}

static void cmd_verify(const char *bundle, const char *trials_name) {
    char p[512];
    // n_plastic_global is only set in cmd_load; verify is a separate process,
    // so derive it here from pmeta.bin (8 bytes per plastic edge).
    snprintf(p, sizeof(p), "%s/pmeta.bin", bundle);
    FILE *pf = fopen(p, "rb");
    if (!pf) { fprintf(stderr, "ERROR: fopen(%s)\n", p); exit(1); }
    fseek(pf, 0, SEEK_END);
    long psz = ftell(pf);
    fclose(pf);
    if (psz <= 0 || (psz % 8) != 0) { fprintf(stderr, "ERROR: bad pmeta.bin size %ld\n", psz); exit(1); }
    n_plastic_global = (uint32_t)(psz / 8);
    stim32_global = rd32(REG_STIM_MODE) & 1u;
    snprintf(p, sizeof(p), "%s/%s", bundle, trials_name);
    FILE *f = fopen(p, "r");
    if (!f) { fprintf(stderr, "ERROR: fopen(%s)\n", p); exit(1); }

    char arm_prev[32] = "";
    int total_fail = 0, total_trials = 0;
    char line[512];
    double t0 = now_sec();
    while (fgets(line, sizeof(line), f)) {
        char arm[32], tag[64], odour[16], us[16], lesion[16];
        int shuffle;
        uint32_t seed;
        uint64_t exp_spk, exp_hash;
        uint32_t exp_gs, exp_vs;
        char counts_file[128];
        if (sscanf(line, "%31s %63s %15s %15s %15s %d %u %llu %llx %u %u %127s",
                   arm, tag, odour, us, lesion, &shuffle, &seed,
                   (unsigned long long *)&exp_spk, (unsigned long long *)&exp_hash,
                   &exp_gs, &exp_vs, counts_file) != 12) {
            fprintf(stderr, "ERROR: bad trials.txt line: %s", line);
            exit(1);
        }
        /* Legacy bundles change arm at arm boundaries.  The sequential bundle
         * adds the seed to this label, so each independent seed also gets a
         * FORGET while its two stages retain the same label and weights. */
        if (strcmp(arm, arm_prev)) { do_forget(); strcpy(arm_prev, arm); }
        uint64_t spk, sh;
        uint32_t gs, vs;
        run_trial(odour, us, seed, &spk, &sh, &gs, &vs);
        int ok = (spk == exp_spk) && (sh == exp_hash) && (gs == exp_gs) && (vs == exp_vs);
        int cm = 0;
        if (strcmp(counts_file, "-")) {
            snprintf(p, sizeof(p), "%s/%s", bundle, counts_file);
            cm = verify_counts(p);
            ok = ok && (cm == 0);
        }
        total_trials++;
        if (!ok) {
            total_fail++;
            printf("[FAIL] %s %s %s+%s seed=%u spikes=%llu (exp %llu) shash=0x%016llx (exp 0x%016llx) sat=%u/%u counts_mism=%d\n",
                   arm, tag, odour, us, seed, (unsigned long long)spk, (unsigned long long)exp_spk,
                   (unsigned long long)sh, (unsigned long long)exp_hash, gs, vs, cm);
        }
        if (strcmp(us, "-")) do_learn(lesion, shuffle);
    }
    fclose(f);
    printf("VERIFY: %d trials, %d FAIL in %.1f s\n", total_trials, total_fail, now_sec() - t0);
    if (total_fail) exit(4);
    printf("VERIFY ALL PASS\n");
}

static void cmd_pwread(uint32_t first, uint32_t count) {
    for (uint32_t i = first; i < first + count; i++) {
        wr32(REG_PW0_ADDR, i);
        /* PW0_DATA has a registered Avalon response and the RAM has a
         * registered read port.  Drain stale responses before sampling. */
        (void)rd32(REG_PW0_DATA);
        (void)rd32(REG_PW0_DATA);
        uint32_t v = rd32(REG_PW0_DATA);
        printf("PW %u 0x%08x\n", i, v);
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "Usage: %s <status|load|verify|verify-seq|readout|readout-all|tick|life|sweep|learn|forget|clear-counts|whash|pwread> ...\n", argv[0]); return 2; }
    const char *cmd = argv[1];
    if (strcmp(cmd, "status") == 0) {
        open_bar0(argv[2]);
        print_status();
    } else if (strcmp(cmd, "readout") == 0 && argc >= 4) {
        open_bar0(argv[2]);
        cmd_readout(argv[3]);
    } else if (strcmp(cmd, "readout-all") == 0 && argc >= 4) {
        open_bar0(argv[2]);
        cmd_readout_all(argv[3]);
    } else if (strcmp(cmd, "tick") == 0 && argc >= 6) {
        open_bar0(argv[2]);
        uint32_t seed = argc >= 7 ? (uint32_t)strtoul(argv[6], NULL, 0) : 0;
        int reset = argc >= 8 ? atoi(argv[7]) : 0;
        cmd_tick(argv[3], argv[4], argv[5], seed, reset);
    } else if (strcmp(cmd, "life") == 0 && argc >= 7) {
        open_bar0(argv[2]);
        uint32_t steps = (uint32_t)strtoul(argv[3], NULL, 0);
        uint32_t seed = (uint32_t)strtoul(argv[4], NULL, 0);
        int reset = argc >= 8 ? atoi(argv[7]) : 0;
        struct life_result r;
        run_life(steps, seed, argv[5], argv[6], reset, &r);
        double hz = measured_clock_hz(&r);
        double us_step = measured_us_step(&r, steps);
        printf("LIFE: steps=%u reset=%d cycles=%llu wall=%.6fs clk_MHz=%.3f us/step=%.3f xRT=%.3f "
               "spikes=%llu shash=0x%016llx step_done=%u sat=%u/%u beats=%llu lif_w=%u deliv_w=%u\n",
               steps, reset, (unsigned long long)r.cycles, r.wall, hz / 1e6, us_step,
               us_step > 0.0 ? 100.0 / us_step : 0.0,
               (unsigned long long)r.spikes, (unsigned long long)r.shash,
               r.step_done, r.gsat, r.vsat, (unsigned long long)r.beats,
               r.lif_wait, r.deliv_wait);
    } else if (strcmp(cmd, "sweep") == 0 && argc >= 3) {
        open_bar0(argv[2]);
        uint32_t steps = argc >= 4 ? (uint32_t)strtoul(argv[3], NULL, 0) : 10000u;
        cmd_sweep(steps);
    } else if (strcmp(cmd, "learn") == 0 && argc >= 3) {
        open_bar0(argv[2]);
        do_learn(argc >= 4 ? argv[3] : "none", argc >= 5 ? atoi(argv[4]) : 0);
        printf("LEARN done\n");
    } else if (strcmp(cmd, "forget") == 0 && argc >= 3) {
        open_bar0(argv[2]);
        do_forget();
        printf("FORGET done\n");
    } else if (strcmp(cmd, "clear-counts") == 0 && argc >= 3) {
        open_bar0(argv[2]);
        wr32(REG_CTRL, 0x4u);
        wait_idle(60.0);
        printf("COUNTS CLEARED\n");
    } else if (strcmp(cmd, "whash") == 0 && argc >= 3) {
        open_bar0(argv[2]);
        printf("WEIGHT_HASH: 0x%016llx\n", (unsigned long long)rd64(REG_WHASH_LO, REG_WHASH_HI));
    } else if (strcmp(cmd, "pwread") == 0 && argc >= 4) {
        open_bar0(argv[2]);
        uint32_t first = (uint32_t)strtoul(argv[3], NULL, 0);
        uint32_t count = argc >= 5 ? (uint32_t)strtoul(argv[4], NULL, 0) : 1u;
        cmd_pwread(first, count);
    } else if (strcmp(cmd, "load") == 0 && argc >= 4) {
        open_bar0(argv[3]);
        cmd_load(argv[2]);
    } else if (strcmp(cmd, "verify") == 0 && argc >= 4) {
        open_bar0(argv[3]);
        cmd_verify(argv[2], "trials.txt");
    } else if (strcmp(cmd, "verify-seq") == 0 && argc >= 4) {
        open_bar0(argv[3]);
        cmd_verify(argv[2], "seq_trials.txt");
    } else {
        fprintf(stderr, "Unknown command or missing args\n");
        return 2;
    }
    return 0;
}
