/*
 * fly_pcie.c — Userspace PCIe BAR0 driver for fly-brain-fpga Phase 3 on Stratix V.
 *
 * Build: gcc -O2 -Wall -o fly_pcie fly_pcie.c -lm
 * Usage:
 *   sudo ./fly_pcie status <resource0>
 *   sudo ./fly_pcie load   <bundle_dir> <resource0>
 *   sudo ./fly_pcie verify <bundle_dir> <resource0>
 *   sudo ./fly_pcie sweep  <bundle_dir> <resource0> [n_steps]
 *   sudo ./fly_pcie soak   <bundle_dir> <resource0> <seconds> <rate_hz>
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
#include <sys/stat.h>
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
#define REG_CSR_PTR_ADDR  0x0080
#define REG_CSR_PTR_DATA  0x0084
#define REG_STIM_ROW_ADDR 0x0088
#define REG_STIM_ROW_LO   0x008C
#define REG_STIM_ROW_HI   0x0090
#define REG_CNT_RD_ADDR   0x0094
#define REG_CNT_RD_DATA   0x0098
#define REG_DDR_PTR       0x00A0
#define REG_EXT_STATUS    0x00B0
#define REG_DDR_WBUF      0x3800
#define REG_DDR_RBUF      0x4400

#define AFI_CLK_HZ        200000000.0

static volatile uint32_t *bar0 = NULL;

static inline uint32_t rd32(uint32_t off) { return bar0[off >> 2]; }
static inline void wr32(uint32_t off, uint32_t v) { bar0[off >> 2] = v; }
static inline uint64_t rd64(uint32_t lo_off, uint32_t hi_off) {
    uint64_t lo = rd32(lo_off);
    uint64_t hi = rd32(hi_off);
    return lo | (hi << 32);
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
    if (fd < 0) {
        fprintf(stderr, "ERROR: open(%s): %s\n", path, strerror(errno));
        exit(1);
    }
    void *m = mmap(NULL, BAR0_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) {
        fprintf(stderr, "ERROR: mmap(%s): %s\n", path, strerror(errno));
        exit(1);
    }
    bar0 = (volatile uint32_t *)m;
}

static void *read_file_all(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: fopen(%s): %s\n", path, strerror(errno));
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)sz + 1);
    if (!buf) { fprintf(stderr, "OOM\n"); exit(1); }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "ERROR: short read %s\n", path);
        exit(1);
    }
    ((char *)buf)[sz] = '\0';
    fclose(f);
    if (out_sz) *out_sz = (size_t)sz;
    return buf;
}

static int parse_json_u64(const char *js, const char *key, uint64_t *out) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(js, pat);
    if (!p) return 0;
    p = strchr(p + strlen(pat), ':');
    if (!p) return 0;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '"' || *p == '\n') p++;
    *out = strtoull(p, NULL, 0);
    return 1;
}

/* Like parse_json_u64 but only searches within [js, end) so a missing key
 * cannot bleed into the next golden section (e.g. sugar_200hz has no
 * uniform_prob; an unbounded search picked up uniform_10hz's 16777). */
static int parse_json_u64_in(const char *js, const char *end, const char *key, uint64_t *out) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(js, pat);
    if (!p || p >= end) return 0;
    p = strchr(p + strlen(pat), ':');
    if (!p || p >= end) return 0;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '"' || *p == '\n') p++;
    *out = strtoull(p, NULL, 0);
    return 1;
}

static void wait_idle(double timeout_s) {
    double t0 = now_sec();
    while (rd32(REG_STATUS) & 0x5u) {
        if (now_sec() - t0 > timeout_s) {
            fprintf(stderr, "ERROR: timeout waiting for idle (STATUS=0x%08x STEP=%u)\n",
                    rd32(REG_STATUS), rd32(REG_STEP_DONE));
            exit(2);
        }
        usleep(50);
    }
}

static void print_status(void) {
    uint32_t id = rd32(REG_SYSID);
    uint32_t st = rd32(REG_STATUS);
    uint32_t xs = rd32(REG_EXT_STATUS);
    int temp_c = (int)((st >> 8) & 0xFFu) - 128;
    int spd = (int)((xs >> 14) & 3u);
    int lanes = (int)((xs >> 8) & 0xFu);
    int ltssm = (int)(xs & 0x1Fu);
    printf("SYSID=0x%08x STATUS=0x%08x busy=%u done=%u init=%u cal_ok=%u cal_fail=%u "
           "pcie_l0=%u temp=%dC (samples=%u) link=Gen%d x%d ltssm=0x%02x\n",
           id, st, st & 1u, (st >> 1) & 1u, (st >> 3) & 1u, (st >> 4) & 1u,
           (st >> 5) & 1u, (st >> 6) & 1u, temp_c, (st >> 16) & 0xFFu,
           spd, lanes, ltssm);
}

static void cmd_load(const char *bundle) {
    char p[512];
    size_t sz_edges = 0, sz_csr = 0, sz_stim = 0;

    snprintf(p, sizeof(p), "%s/ddr_edges.bin", bundle);
    uint32_t *edges = (uint32_t *)read_file_all(p, &sz_edges);
    snprintf(p, sizeof(p), "%s/csr_ptr.bin", bundle);
    uint32_t *csr = (uint32_t *)read_file_all(p, &sz_csr);
    snprintf(p, sizeof(p), "%s/stim_rows.bin", bundle);
    uint32_t *stim = (uint32_t *)read_file_all(p, &sz_stim);

    uint32_t n_neurons = (uint32_t)(sz_csr / 4);
    uint32_t total_beats = (uint32_t)(sz_edges / 64);
    uint32_t n_stim_rows = (uint32_t)(sz_stim / 8);

    double t0 = now_sec();
    wr32(REG_N_NEURONS, n_neurons);

    /* Stream 512-bit edge beats into DDR3 via BAR0 PIO */
    wr32(REG_DDR_PTR, 0);
    for (uint32_t b = 0; b < total_beats; b++) {
        const uint32_t *w = edges + (size_t)b * 16u;
        for (int k = 0; k < 16; k++) {
            wr32(REG_DDR_WBUF + (uint32_t)(k * 4), w[k]);
        }
    }
    wait_idle(10.0);
    double t_ddr = now_sec() - t0;

    /* Readback spot-check 64 beats across DDR3 */
    uint32_t step_b = total_beats > 64 ? total_beats / 64 : 1;
    for (uint32_t b = 0; b < total_beats; b += step_b) {
        wr32(REG_DDR_PTR, b);
        wr32(REG_CTRL, 1u << 4); /* ddr_rd_go */
        wait_idle(2.0);
        for (int k = 0; k < 16; k++) {
            uint32_t got = rd32(REG_DDR_RBUF + (uint32_t)(k * 4));
            uint32_t exp = edges[(size_t)b * 16u + (size_t)k];
            if (got != exp) {
                fprintf(stderr, "ERROR: DDR3 readback mismatch beat %u word %d: got 0x%08x exp 0x%08x\n",
                        b, k, got, exp);
                exit(3);
            }
        }
    }

    /* Stream CSR pointers */
    double t1 = now_sec();
    wr32(REG_CSR_PTR_ADDR, 0);
    for (uint32_t i = 0; i < n_neurons; i++) {
        wr32(REG_CSR_PTR_DATA, csr[i]);
    }
    /* Stream stimulus group rows */
    wr32(REG_STIM_ROW_ADDR, 0);
    for (uint32_t r = 0; r < n_stim_rows; r++) {
        wr32(REG_STIM_ROW_LO, stim[2 * r]);
        wr32(REG_STIM_ROW_HI, stim[2 * r + 1]);
    }
    double t_sram = now_sec() - t1;

    printf("Loaded N=%u, beats=%u (%.2f MB) into DDR3 in %.3f s (%.1f MB/s, 64-beat spot-check OK); "
           "CSR+stim SRAM in %.3f s\n",
           n_neurons, total_beats, (double)sz_edges / 1e6, t_ddr,
           ((double)sz_edges / 1e6) / t_ddr, t_sram);

    free(edges); free(csr); free(stim);
}

static void run_one(
    uint32_t n_steps, uint32_t seed, uint32_t uniform_prob, uint32_t stim_prob_1,
    uint64_t *out_cycles, uint64_t *out_spikes, uint64_t *out_shash,
    uint32_t *out_gsat, uint32_t *out_vsat, uint64_t *out_beats,
    uint32_t *out_lif_wait, uint32_t *out_deliv_wait, double *out_wall
) {
    wr32(REG_N_STEPS, n_steps);
    wr32(REG_SEED, seed);
    wr32(REG_UNIFORM_PROB, uniform_prob);
    wr32(REG_STIM_PROB_1, stim_prob_1);
    for (int g = 2; g <= 7; g++) wr32(REG_STIM_PROB_1 + (uint32_t)((g - 1) * 4), 0);
    wr32(REG_FLAGS, 0x3u); /* reset_state + clear_counts before run */
    double t0 = now_sec();
    wr32(REG_CTRL, 0x1u);  /* cmd_run */
    wait_idle(600.0);
    double dt = now_sec() - t0;

    if (out_cycles) *out_cycles = rd64(REG_CYCLES_LO, REG_CYCLES_HI);
    if (out_spikes) *out_spikes = rd64(REG_SPIKES_LO, REG_SPIKES_HI);
    if (out_shash)  *out_shash  = rd64(REG_SHASH_LO, REG_SHASH_HI);
    if (out_gsat)   *out_gsat   = rd32(REG_G_SAT);
    if (out_vsat)   *out_vsat   = rd32(REG_V_SAT);
    if (out_beats)  *out_beats  = rd64(REG_DDR_BEATS_LO, REG_DDR_BEATS_HI);
    if (out_lif_wait)   *out_lif_wait   = rd32(REG_LIF_WAIT);
    if (out_deliv_wait) *out_deliv_wait = rd32(REG_DELIV_WAIT);
    if (out_wall)   *out_wall   = dt;
}

static int verify_counts(const char *counts_path, uint32_t n_neurons) {
    size_t sz = 0;
    uint16_t *exp = (uint16_t *)read_file_all(counts_path, &sz);
    if (sz != (size_t)n_neurons * 2u) {
        fprintf(stderr, "ERROR: %s size %zu != %u*2\n", counts_path, sz, n_neurons);
        exit(1);
    }
    uint32_t n_pairs = (n_neurons + 1u) / 2u;
    int mismatches = 0;
    wr32(REG_CNT_RD_ADDR, 0);
    for (uint32_t k = 0; k < n_pairs; k++) {
        uint32_t word = rd32(REG_CNT_RD_DATA);
        uint16_t g0 = (uint16_t)(word & 0xFFFFu);
        uint16_t g1 = (uint16_t)((word >> 16) & 0xFFFFu);
        if (g0 != exp[2 * k]) {
            if (mismatches < 10)
                fprintf(stderr, "  COUNT MISMATCH nid=%u got=%u exp=%u\n", 2 * k, g0, exp[2 * k]);
            mismatches++;
        }
        if ((2 * k + 1) < n_neurons && g1 != exp[2 * k + 1]) {
            if (mismatches < 10)
                fprintf(stderr, "  COUNT MISMATCH nid=%u got=%u exp=%u\n", 2 * k + 1, g1, exp[2 * k + 1]);
            mismatches++;
        }
    }
    free(exp);
    return mismatches;
}

static void cmd_verify(const char *bundle) {
    char p[512];
    snprintf(p, sizeof(p), "%s/meta.json", bundle);
    char *js = (char *)read_file_all(p, NULL);
    uint64_t n_neurons = 138639;
    parse_json_u64(js, "n_neurons", &n_neurons);

    int total_fail = 0;
    const char *names[2] = { "sugar_200hz", "uniform_10hz" };
    const char *cfiles[2] = { "golden_sugar_counts.bin", "golden_unif10_counts.bin" };

    for (int t = 0; t < 2; t++) {
        const char *sec = strstr(js, names[t]);
        if (!sec) continue;
        uint64_t n_steps = 0, seed = 0, sp1 = 0, uprob = 0, exp_spk = 0, exp_hash = 0, exp_gs = 0, exp_vs = 0;
        const char *sec_end = strchr(sec, '}');
        if (!sec_end) sec_end = js + strlen(js);
        parse_json_u64_in(sec, sec_end, "n_steps", &n_steps);
        parse_json_u64_in(sec, sec_end, "seed", &seed);
        parse_json_u64_in(sec, sec_end, "stim_prob_1", &sp1);
        parse_json_u64_in(sec, sec_end, "uniform_prob", &uprob);
        parse_json_u64_in(sec, sec_end, "total_spikes", &exp_spk);
        parse_json_u64_in(sec, sec_end, "spike_hash", &exp_hash);
        parse_json_u64_in(sec, sec_end, "g_sat", &exp_gs);
        parse_json_u64_in(sec, sec_end, "v_sat", &exp_vs);

        uint64_t cyc, spk, sh, beats;
        uint32_t gs, vs, lw, dw;
        double wall;
        run_one((uint32_t)n_steps, (uint32_t)seed, (uint32_t)uprob, (uint32_t)sp1,
                &cyc, &spk, &sh, &gs, &vs, &beats, &lw, &dw, &wall);

        snprintf(p, sizeof(p), "%s/%s", bundle, cfiles[t]);
        int cm = verify_counts(p, (uint32_t)n_neurons);

        double sim_s = (double)n_steps * 1e-4;
        double hw_s = (double)cyc / AFI_CLK_HZ;
        double rt = sim_s / hw_s;
        int ok = (spk == exp_spk) && (sh == exp_hash) && (gs == exp_gs) && (vs == exp_vs) && (cm == 0);
        if (!ok) total_fail++;

        printf("[%s] %s: steps=%llu (%.1fs) spikes=%llu (exp %llu) shash=0x%016llx (exp 0x%016llx) "
               "sat=%u/%u count_mismatches=%d/%llu | %.3fs hw (%.2fx RT, %.2f us/step, beats=%llu, lif_w=%u, deliv_w=%u)\n",
               ok ? "PASS" : "FAIL", names[t],
               (unsigned long long)n_steps, sim_s,
               (unsigned long long)spk, (unsigned long long)exp_spk,
               (unsigned long long)sh, (unsigned long long)exp_hash,
               gs, vs, cm, (unsigned long long)n_neurons,
               hw_s, rt, (hw_s * 1e6) / (double)n_steps,
               (unsigned long long)beats, lw, dw);
    }
    free(js);
    if (total_fail) exit(4);
    printf("VERIFY ALL PASS (0 mismatches across all %llu neurons)\n", (unsigned long long)n_neurons);
}

static void cmd_sweep(uint32_t n_steps) {
    const double rates[] = { 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0 };
    printf("%-14s %10s %10s %8s %10s %10s %9s %9s %6s %5s\n",
           "load", "spikes", "us/step", "xRT", "beats/stp", "DDR_MB/s", "lif_w%", "deliv_w%", "sat", "temp");
    for (size_t i = 0; i < sizeof(rates) / sizeof(rates[0]); i++) {
        uint32_t uprob = rate_hz_to_prob_u24(rates[i]);
        uint64_t cyc, spk, sh, beats;
        uint32_t gs, vs, lw, dw;
        double wall;
        run_one(n_steps, (uint32_t)(100 + i), uprob, 0,
                &cyc, &spk, &sh, &gs, &vs, &beats, &lw, &dw, &wall);
        double hw_s = (double)cyc / AFI_CLK_HZ;
        double us_step = (hw_s * 1e6) / (double)n_steps;
        double rt = 100.0 / us_step;
        double ddr_mbs = ((double)beats * 64.0 / 1e6) / hw_s;
        int temp_c = (int)((rd32(REG_STATUS) >> 8) & 0xFFu) - 128;
        char lbl[32];
        snprintf(lbl, sizeof(lbl), "uniform_%.1fHz", rates[i]);
        printf("%-14s %10llu %10.2f %7.2fx %10.1f %10.1f %8.1f%% %8.1f%% %2u/%-3u %3dC\n",
               lbl, (unsigned long long)spk, us_step, rt,
               (double)beats / (double)n_steps, ddr_mbs,
               100.0 * (double)lw / (double)cyc, 100.0 * (double)dw / (double)cyc,
               gs, vs, temp_c);
    }
    const double sugar[] = { 100.0, 200.0 };
    for (size_t i = 0; i < 2; i++) {
        uint32_t sp1 = rate_hz_to_prob_u24(sugar[i]);
        uint64_t cyc, spk, sh, beats;
        uint32_t gs, vs, lw, dw;
        double wall;
        run_one(n_steps, (uint32_t)(200 + i), 0, sp1,
                &cyc, &spk, &sh, &gs, &vs, &beats, &lw, &dw, &wall);
        double hw_s = (double)cyc / AFI_CLK_HZ;
        double us_step = (hw_s * 1e6) / (double)n_steps;
        double rt = 100.0 / us_step;
        double ddr_mbs = ((double)beats * 64.0 / 1e6) / hw_s;
        int temp_c = (int)((rd32(REG_STATUS) >> 8) & 0xFFu) - 128;
        char lbl[32];
        snprintf(lbl, sizeof(lbl), "sugar_%.0fHz", sugar[i]);
        printf("%-14s %10llu %10.2f %7.2fx %10.1f %10.1f %8.1f%% %8.1f%% %2u/%-3u %3dC\n",
               lbl, (unsigned long long)spk, us_step, rt,
               (double)beats / (double)n_steps, ddr_mbs,
               100.0 * (double)lw / (double)cyc, 100.0 * (double)dw / (double)cyc,
               gs, vs, temp_c);
    }
}

static void cmd_soak(double secs, double rate_hz) {
    uint32_t uprob = rate_hz_to_prob_u24(rate_hz);
    uint32_t chunk_steps = 50000; /* ~2.2 s @ 2.3x RT */
    double t0 = now_sec();
    uint64_t tot_steps = 0, tot_beats = 0, tot_cyc = 0;
    uint32_t iter = 0;
    while (now_sec() - t0 < secs) {
        uint64_t cyc, spk, sh, beats;
        uint32_t gs, vs, lw, dw;
        run_one(chunk_steps, 500 + iter, uprob, 0,
                &cyc, &spk, &sh, &gs, &vs, &beats, &lw, &dw, NULL);
        tot_steps += chunk_steps;
        tot_beats += beats;
        tot_cyc   += cyc;
        iter++;
        int temp_c = (int)((rd32(REG_STATUS) >> 8) & 0xFFu) - 128;
        printf("soak t=%.1fs iter=%u steps=%llu (%.1fs brain) us/step=%.2f temp=%dC\n",
               now_sec() - t0, iter, (unsigned long long)tot_steps,
               (double)tot_steps * 1e-4,
               ((double)tot_cyc / AFI_CLK_HZ * 1e6) / (double)tot_steps, temp_c);
        fflush(stdout);
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <status|load|verify|sweep|soak> ...\n", argv[0]);
        return 2;
    }
    const char *cmd = argv[1];
    if (strcmp(cmd, "status") == 0) {
        open_bar0(argv[2]);
        print_status();
    } else if (strcmp(cmd, "load") == 0 && argc >= 4) {
        open_bar0(argv[3]);
        cmd_load(argv[2]);
    } else if (strcmp(cmd, "verify") == 0 && argc >= 4) {
        open_bar0(argv[3]);
        cmd_verify(argv[2]);
    } else if (strcmp(cmd, "sweep") == 0 && argc >= 4) {
        open_bar0(argv[3]);
        uint32_t ns = argc >= 5 ? (uint32_t)strtoul(argv[4], NULL, 0) : 10000u;
        cmd_sweep(ns);
    } else if (strcmp(cmd, "soak") == 0 && argc >= 6) {
        open_bar0(argv[3]);
        cmd_soak(atof(argv[4]), atof(argv[5]));
    } else {
        fprintf(stderr, "Unknown command or missing args\n");
        return 2;
    }
    return 0;
}
