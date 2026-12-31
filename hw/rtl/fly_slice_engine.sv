// Phase 2 whole-pipeline 1,024-neuron LIF + delay-ring + static CSR + on-chip plastic patch.
// Bit-exact hardware implementation of sim/fixed_point_model.py (`v22f10_g22f8_rnd`):
//   - v: signed 22-bit Q12.10, shifted by V_REST (-52 mV -> 0), V_TH_Q = 26065
//   - g: signed 22-bit Q14.8, GAIN_Q = 327 (Q0.16), DECAY_S_Q = 64238 (Q0.16), round-half-up
//   - r: unsigned 5-bit refractory countdown (REFR_INIT = 21)
//   - delay: 18-step ring buffer of spiking neuron lists
//   - plasticity: on-chip integer KC->MBON depression + recovery FSM with lesion & shuffle modes
//   - verification: running 64-bit ARX spike-stream hash, 64-bit plastic weight hash, and
//     explicit saturation/overflow counters (g_sat_cnt, v_sat_cnt).
`default_nettype none
module fly_slice_engine #(
    parameter int MAX_N       = 1024,
    parameter int MAX_STATIC  = 8192,
    parameter int MAX_PLASTIC = 4096,
    parameter int DELAY_STEPS = 18
) (
    input  wire        clk,
    input  wire        rst_n,

    // Control & configuration
    input  wire        cmd_run,
    input  wire        cmd_reset_state,
    input  wire        cmd_learn,
    input  wire        cmd_forget,
    input  wire        cmd_clear_counts,
    input  wire        cfg_lesion,
    input  wire        cfg_shuffle,
    input  wire        cfg_auto_clear_state,
    input  wire        cfg_auto_clear_counts,
    input  wire [10:0] cfg_n_neurons,
    input  wire [12:0] cfg_n_plastic,
    input  wire [31:0] cfg_n_steps,
    input  wire [31:0] cfg_seed,
    input  wire [31:0] cfg_k_dep_q,
    input  wire [15:0] cfg_lam_q,

    // Host memory-load write ports (active only when !busy)
    input  wire        hl_stim_we,
    input  wire [9:0]  hl_stim_addr,
    input  wire [23:0] hl_stim_wdata,

    input  wire        hl_sptr_we,
    input  wire [9:0]  hl_sptr_addr,
    input  wire [25:0] hl_sptr_wdata,   // {len[12:0], base[12:0]}

    input  wire        hl_pptr_we,
    input  wire [9:0]  hl_pptr_addr,
    input  wire [23:0] hl_pptr_wdata,   // {len[11:0], base[11:0]}

    input  wire        hl_dan_we,
    input  wire [9:0]  hl_dan_addr,
    input  wire        hl_dan_wdata,

    input  wire        hl_sedge_we,
    input  wire [12:0] hl_sedge_addr,
    input  wire [31:0] hl_sedge_wdata,  // [30:18]=signed 13b w, [9:0]=target

    input  wire        hl_pmeta_we,
    input  wire [11:0] hl_pmeta_addr,
    input  wire [31:0] hl_pmeta_wdata,  // {is_appr, sign_neg, kc_shuf[9:0], kc_id[9:0], mbon_id[9:0]}

    input  wire        hl_pw0_we,
    input  wire [11:0] hl_pw0_addr,
    input  wire [21:0] hl_pw0_wdata,    // writes both w0 and current w

    input  wire        hl_pw_we,
    input  wire [11:0] hl_pw_addr,
    input  wire [21:0] hl_pw_wdata,

    // Host readback ports (1-cycle latency when !busy)
    input  wire [9:0]  hr_cnt_addr,
    output wire [31:0] hr_cnt_rdata,
    input  wire [9:0]  hr_v_addr,
    output wire [21:0] hr_v_rdata,
    input  wire [11:0] hr_pw_addr,
    output wire [21:0] hr_pw_rdata,

    // Status & telemetry
    output logic       busy,
    output logic       done,
    output logic [63:0] cycles,
    output logic [63:0] total_spikes,
    output logic [63:0] spike_hash,
    output logic [63:0] weight_hash,
    output logic [31:0] g_sat_cnt,
    output logic [31:0] v_sat_cnt,
    output logic [31:0] step_done,
    output logic [31:0] dan_sum_last
);
    // Exact v22f10_g22f8_rnd hardware constants
    localparam logic signed [21:0] V_MIN     =  22'sh200000;
    localparam logic signed [21:0] V_MAX     =  22'sd2097151;
    localparam logic signed [21:0] G_MIN     =  22'sh200000;
    localparam logic signed [21:0] G_MAX     =  22'sd2097151;
    localparam logic signed [21:0] V_TH_Q    =  22'sd26065;
    localparam logic signed [17:0] GAIN_Q    =  18'sd327;
    localparam logic signed [17:0] DECAY_S_Q =  18'sd64238;
    localparam logic [4:0]         REFR_INIT =  5'd21;
    localparam logic [31:0]        RNG_S1    =  32'h9E3779B1;
    localparam logic [31:0]        RNG_S2    =  32'h85EBCA77;
    localparam logic [63:0]        HASH_INIT =  64'hCBF2_9CE4_8422_2325;
    localparam logic [63:0]        HASH_K    =  64'h9E37_79B9_7F4A_7C15;

    typedef enum logic [5:0] {
        ST_IDLE,
        ST_CLEAR_STATE,
        ST_CLEAR_COUNTS,
        ST_FORGET_RD,
        ST_FORGET_WR,
        ST_DELIV_POP,
        ST_DELIV_PTR_WAIT,
        ST_DELIV_PTR_LATCH,
        ST_DELIV_STATIC_RD,
        ST_DELIV_STATIC_EDGE,
        ST_DELIV_STATIC_ACC,
        ST_DELIV_PLASTIC_RD,
        ST_DELIV_PLASTIC_EDGE,
        ST_DELIV_PLASTIC_ACC,
        ST_LIF_SCAN,
        ST_LIF_DRAIN,
        ST_STEP_NEXT,
        ST_LEARN_DAN_RD,
        ST_LEARN_DAN_LATCH,
        ST_LEARN_DAN_ACC,
        ST_LEARN_EDGE_RD,
        ST_LEARN_KC_WAIT,
        ST_LEARN_KC_LATCH,
        ST_LEARN_MUL1A,
        ST_LEARN_MUL1B,
        ST_LEARN_MUL2A,
        ST_LEARN_MUL2B,
        ST_LEARN_MUL3A,
        ST_LEARN_MUL3B,
        ST_LEARN_MUL3C,
        ST_LEARN_CALC,
        ST_LEARN_REC,
        ST_LEARN_WR
    } state_t;

    state_t st;
    logic   run_after_clear;
    logic   clear_counts_after_state;

    // Active run state
    logic [31:0] step_idx;
    logic [31:0] step_s1;
    logic [4:0]  ring_ptr;          // 0..17
    logic [10:0] delay_len [0:DELAY_STEPS-1];
    logic [10:0] deliv_idx;
    logic [10:0] deliv_cur_len;
    logic [9:0]  deliv_pre;
    logic [12:0] deliv_s_base, deliv_s_rem;
    logic [11:0] deliv_p_base, deliv_p_rem;
    logic [9:0]  deliv_tgt_r;
    logic signed [27:0] deliv_delta_r;

    // Clear / scan counters
    logic [10:0] clr_idx;
    logic [12:0] p_idx;

    // ------------------------------------------------------------------
    // On-chip M20K RAM instances
    // ------------------------------------------------------------------
    logic        v_we, g_we, r_we, acc_we, cnt_we;
    logic [9:0]  v_wa, g_wa, r_wa, acc_wa, cnt_wa;
    logic [21:0] v_wd, g_wd;
    logic [4:0]  r_wd;
    logic [27:0] acc_wd;
    logic [31:0] cnt_wd;
    logic [9:0]  v_ra, g_ra, r_ra, acc_ra, cnt_ra, stim_ra, sptr_ra, pptr_ra, dan_ra;
    wire  [21:0] v_rd, g_rd;
    wire  [4:0]  r_rd;
    wire  [27:0] acc_rd;
    wire  [31:0] cnt_rd;
    wire  [23:0] stim_rd;
    wire  [25:0] sptr_rd;
    wire  [23:0] pptr_rd;
    wire  [0:0]  dan_rd;

    sdp_ram #(.W(22), .D(MAX_N)) u_v_ram   (.clk(clk), .we(v_we),   .wa(v_wa),   .wd(v_wd),   .ra(busy ? v_ra : hr_v_addr), .rd(v_rd));
    sdp_ram #(.W(22), .D(MAX_N)) u_g_ram   (.clk(clk), .we(g_we),   .wa(g_wa),   .wd(g_wd),   .ra(g_ra),   .rd(g_rd));
    sdp_ram #(.W(5),  .D(MAX_N)) u_r_ram   (.clk(clk), .we(r_we),   .wa(r_wa),   .wd(r_wd),   .ra(r_ra),   .rd(r_rd));
    sdp_ram #(.W(28), .D(MAX_N)) u_acc_ram (.clk(clk), .we(acc_we), .wa(acc_wa), .wd(acc_wd), .ra(acc_ra), .rd(acc_rd));
    sdp_ram #(.W(32), .D(MAX_N)) u_cnt_ram (.clk(clk), .we(cnt_we), .wa(cnt_wa), .wd(cnt_wd), .ra(busy ? cnt_ra : hr_cnt_addr), .rd(cnt_rd));

    sdp_ram #(.W(24), .D(MAX_N)) u_stim_ram (.clk(clk), .we(!busy && hl_stim_we), .wa(hl_stim_addr), .wd(hl_stim_wdata), .ra(stim_ra), .rd(stim_rd));
    sdp_ram #(.W(26), .D(MAX_N)) u_sptr_ram (.clk(clk), .we(!busy && hl_sptr_we), .wa(hl_sptr_addr), .wd(hl_sptr_wdata), .ra(sptr_ra), .rd(sptr_rd));
    sdp_ram #(.W(24), .D(MAX_N)) u_pptr_ram (.clk(clk), .we(!busy && hl_pptr_we), .wa(hl_pptr_addr), .wd(hl_pptr_wdata), .ra(pptr_ra), .rd(pptr_rd));
    sdp_ram #(.W(1),  .D(MAX_N)) u_dan_ram  (.clk(clk), .we(!busy && hl_dan_we),  .wa(hl_dan_addr),  .wd(hl_dan_wdata),  .ra(dan_ra),  .rd(dan_rd));

    assign hr_cnt_rdata = cnt_rd;
    assign hr_v_rdata   = v_rd;

    // 18-slot spike delay ring RAM: address = {slot[4:0], idx[9:0]} (0..18431 -> D=20480)
    logic        dring_we;
    logic [14:0] dring_wa, dring_ra;
    logic [9:0]  dring_wd;
    wire  [9:0]  dring_rd;
    sdp_ram #(.W(10), .D(20480)) u_dring_ram (
        .clk(clk), .we(dring_we), .wa(dring_wa), .wd(dring_wd), .ra(dring_ra), .rd(dring_rd)
    );

    // Static CSR edge RAM
    logic [12:0] sedge_ra;
    wire  [31:0] sedge_rd;
    sdp_ram #(.W(32), .D(MAX_STATIC)) u_sedge_ram (
        .clk(clk), .we(!busy && hl_sedge_we), .wa(hl_sedge_addr), .wd(hl_sedge_wdata), .ra(sedge_ra), .rd(sedge_rd)
    );

    // Plastic patch RAMs
    logic        pw_eng_we;
    logic [11:0] pw_eng_wa, pw_eng_ra, pmeta_ra, pw0_ra;
    logic [21:0] pw_eng_wd;
    wire  [31:0] pmeta_rd;
    wire  [21:0] pw0_rd, pw_rd;

    wire         pw_we_mux = busy ? pw_eng_we : (hl_pw0_we || hl_pw_we);
    wire  [11:0] pw_wa_mux = busy ? pw_eng_wa : (hl_pw0_we ? hl_pw0_addr : hl_pw_addr);
    wire  [21:0] pw_wd_mux = busy ? pw_eng_wd : (hl_pw0_we ? hl_pw0_wdata : hl_pw_wdata);

    sdp_ram #(.W(32), .D(MAX_PLASTIC)) u_pmeta_ram (
        .clk(clk), .we(!busy && hl_pmeta_we), .wa(hl_pmeta_addr), .wd(hl_pmeta_wdata), .ra(pmeta_ra), .rd(pmeta_rd)
    );
    sdp_ram #(.W(22), .D(MAX_PLASTIC)) u_pw0_ram (
        .clk(clk), .we(!busy && hl_pw0_we), .wa(hl_pw0_addr), .wd(hl_pw0_wdata), .ra(pw0_ra), .rd(pw0_rd)
    );
    sdp_ram #(.W(22), .D(MAX_PLASTIC)) u_pw_ram (
        .clk(clk), .we(pw_we_mux), .wa(pw_wa_mux), .wd(pw_wd_mux),
        .ra(busy ? pw_eng_ra : hr_pw_addr), .rd(pw_rd)
    );
    assign hr_pw_rdata = pw_rd;

    // ------------------------------------------------------------------
    // 5-stage pipelined counter RNG (aligned with LIF stage p4)
    // ------------------------------------------------------------------
    logic        lif_issue_v;
    logic [9:0]  lif_issue_n;
    logic [31:0] lif_h_acc;
    logic [31:0] lif_issue_h;
    wire         rng_v;
    wire  [23:0] rng_u24;

    fly_rng u_rng (
        .clk(clk), .rst_n(rst_n),
        .valid_in(lif_issue_v),
        .h_in(lif_issue_h),
        .valid_out(rng_v),
        .u24(rng_u24)
    );

    // ------------------------------------------------------------------
    // 8-stage LIF arithmetic pipeline (aligned with 8-stage fly_rng)
    // ------------------------------------------------------------------
    logic        p0_v, p1_v, p2_v, p3_v, p4_v, p5_v, p6_v, p7_v;
    logic [9:0]  p0_n, p1_n, p2_n, p3_n, p4_n, p5_n, p6_n, p7_n;

    logic signed [21:0] p1_v_old, p1_g_old;
    logic signed [27:0] p1_acc;
    logic [4:0]         p1_r;
    logic [23:0]        p1_prob;
    logic [31:0]        p1_cnt;

    logic signed [21:0] p2_v_old, p2_g_sum;
    logic [4:0]         p2_r;
    logic [23:0]        p2_prob;
    logic [31:0]        p2_cnt;
    logic               p2_gsat;

    logic signed [21:0] p3_v_old;
    logic signed [41:0] p3_prod_v;
    logic signed [40:0] p3_prod_g;
    logic [4:0]         p3_r;
    logic [23:0]        p3_prob;
    logic [31:0]        p3_cnt;
    logic               p3_gsat;

    logic signed [21:0] p4_vn, p4_g_next;
    logic [4:0]         p4_r;
    logic [23:0]        p4_prob;
    logic [31:0]        p4_cnt;
    logic               p4_gsat, p4_vsat;

    logic signed [21:0] p5_vn, p5_g_next;
    logic [4:0]         p5_r;
    logic [23:0]        p5_prob;
    logic [31:0]        p5_cnt;
    logic               p5_gsat, p5_vsat;

    logic signed [21:0] p6_vn, p6_g_next;
    logic [4:0]         p6_r;
    logic [23:0]        p6_prob;
    logic [31:0]        p6_cnt;
    logic               p6_gsat, p6_vsat;

    logic signed [21:0] p7_vn, p7_g_next;
    logic [4:0]         p7_r;
    logic [23:0]        p7_prob;
    logic [31:0]        p7_cnt;
    logic               p7_gsat, p7_vsat;

    wire signed [28:0] g_max_ext = $signed({{7{G_MAX[21]}}, G_MAX});
    wire signed [28:0] g_min_ext = $signed({{7{G_MIN[21]}}, G_MIN});
    wire signed [28:0] g_sum_raw = $signed({{7{p1_g_old[21]}}, p1_g_old}) + $signed({{1{p1_acc[27]}}, p1_acc});
    wire               g_sum_hi  = (g_sum_raw > g_max_ext);
    wire               g_sum_lo  = (g_sum_raw < g_min_ext);
    wire signed [21:0] g_sum_sat = g_sum_hi ? G_MAX : (g_sum_lo ? G_MIN : g_sum_raw[21:0]);

    wire signed [24:0] g_aligned_s2 = $signed({{1{p2_g_sum[21]}}, p2_g_sum, 2'b00});
    wire signed [24:0] diff_s2      = g_aligned_s2 - $signed({{3{p2_v_old[21]}}, p2_v_old});

    wire signed [26:0] v_max_ext  = $signed({{5{V_MAX[21]}}, V_MAX});
    wire signed [26:0] v_min_ext  = $signed({{5{V_MIN[21]}}, V_MIN});
    wire signed [41:0] pv_rnd     = p3_prod_v + 42'sd32768;
    wire signed [25:0] dv_s3      = $signed(pv_rnd[41:16]);
    wire signed [26:0] v_old_ext  = $signed({{5{p3_v_old[21]}}, p3_v_old});
    wire signed [26:0] vn_add_s3  = v_old_ext + $signed({{1{dv_s3[25]}}, dv_s3});
    wire signed [26:0] vn_raw_s3  = (p3_r == 5'd0) ? vn_add_s3 : v_old_ext;
    wire               v_sat_hi   = (vn_raw_s3 > v_max_ext);
    wire               v_sat_lo   = (vn_raw_s3 < v_min_ext);
    wire signed [21:0] vn_sat_s3  = v_sat_hi ? V_MAX : (v_sat_lo ? V_MIN : vn_raw_s3[21:0]);
    wire signed [40:0] pg_rnd     = p3_prod_g + 41'sd32768;
    wire signed [21:0] g_next_s3  = $signed(pg_rnd[37:16]);

    wire p7_is_stim = (p7_prob != 24'd0);
    wire p7_poisson = p7_is_stim && (rng_u24 < p7_prob);
    wire p7_fired   = (p7_r == 5'd0) && (!p7_is_stim) && (p7_vn > V_TH_Q);
    wire p7_spk     = p7_fired || p7_poisson;
    wire [4:0] p7_r_next = p7_spk ? REFR_INIT : ((p7_r == 5'd0) ? 5'd0 : (p7_r - 5'd1));

    wire [63:0] spk_word = {step_idx, 22'd0, p7_n};
    wire [63:0] h_tmp    = spike_hash + (spk_word ^ HASH_K);
    wire [63:0] h_next   = {h_tmp[50:0], h_tmp[63:51]} ^ {17'd0, h_tmp[63:17]};

    // Plasticity pipelined datapath registers (22x22 / 22x16 single-DSP partial products)
    logic [31:0] dan_sum;
    logic        dan_is_r;
    logic [31:0] dan_cnt_r;
    logic [31:0] lrn_meta;
    logic [31:0] lrn_kc_cnt;
    logic [21:0] lrn_w0, lrn_wq;
    logic [31:0] m1_ll, m1_lh, m1_hl, m1_hh;
    logic [43:0] m2_0, m2_1, m2_2;
    logic [37:0] m3_a0b0, m3_a1b0, m3_a2b0, m3_a0b1, m3_a1b1, m3_a2b1;
    logic [63:0] lrn_p1, lrn_p2, lrn_p3_lo, lrn_p3_hi, lrn_p3;
    logic [21:0] lrn_w_min, lrn_w_clip, lrn_rec_diff;
    logic [21:0] lrn_w_next;

    // Combinational plasticity helpers (pipelined across MUL1 -> CALC -> REC -> WR)
    wire [37:0] w_min_prod_c = ({16'd0, lrn_w0} * 38'd6554) + 38'd32768;
    wire [21:0] w_min_c      = w_min_prod_c[37:16];
    wire [63:0] dep_val_c    = (lrn_p3 + 64'h0000_0000_2000_0000) >> 30;
    wire [21:0] w_sub_c      = (!cfg_lesion && lrn_meta[31] && (dan_sum != 32'd0))
                               ? (({42'd0, lrn_wq} > dep_val_c) ? (lrn_wq - dep_val_c[21:0]) : 22'd0)
                               : lrn_wq;
    wire [21:0] w_clip_c     = (w_sub_c < lrn_w_min) ? lrn_w_min
                               : ((w_sub_c > lrn_w0) ? lrn_w0 : w_sub_c);
    wire [39:0] rec_prod_c   = ({18'd0, lrn_rec_diff} * {24'd0, cfg_lam_q}) + 40'd32768;
    wire [21:0] rec_val_c    = rec_prod_c[37:16];
    wire [21:0] w_next_c     = lrn_w_clip + rec_val_c;

    // Weight hash combinational helpers
    wire [63:0] wh_forget_tmp  = weight_hash + ({30'd0, p_idx[11:0], pw0_rd} ^ HASH_K);
    wire [63:0] wh_forget_next = {wh_forget_tmp[50:0], wh_forget_tmp[63:51]} ^ {17'd0, wh_forget_tmp[63:17]};
    wire [63:0] wh_learn_tmp   = weight_hash + ({30'd0, p_idx[11:0], lrn_w_next} ^ HASH_K);
    wire [63:0] wh_learn_next  = {wh_learn_tmp[50:0], wh_learn_tmp[63:51]} ^ {17'd0, wh_learn_tmp[63:17]};

    // ------------------------------------------------------------------
    // Address & write-enable muxes
    // ------------------------------------------------------------------
    always_comb begin
        v_we = 1'b0;   v_wa = 10'd0;   v_wd = 22'd0;
        g_we = 1'b0;   g_wa = 10'd0;   g_wd = 22'd0;
        r_we = 1'b0;   r_wa = 10'd0;   r_wd = 5'd0;
        acc_we = 1'b0; acc_wa = 10'd0; acc_wd = 28'd0;
        cnt_we = 1'b0; cnt_wa = 10'd0; cnt_wd = 32'd0;
        dring_we = 1'b0; dring_wa = 15'd0; dring_wd = 10'd0;
        pw_eng_we = 1'b0; pw_eng_wa = 12'd0; pw_eng_wd = 22'd0;

        v_ra = lif_issue_n;
        g_ra = lif_issue_n;
        r_ra = lif_issue_n;
        stim_ra = lif_issue_n;
        sptr_ra = (st == ST_DELIV_PTR_WAIT) ? dring_rd : deliv_pre;
        pptr_ra = (st == ST_DELIV_PTR_WAIT) ? dring_rd : deliv_pre;
        dan_ra  = clr_idx[9:0];
        dring_ra = {ring_ptr, deliv_idx[9:0]};
        sedge_ra = deliv_s_base;

        acc_ra = lif_issue_n;
        cnt_ra = lif_issue_n;
        pmeta_ra = deliv_p_base;
        pw0_ra   = p_idx[11:0];
        pw_eng_ra = deliv_p_base;

        case (st)
            ST_CLEAR_STATE: begin
                v_we = 1'b1;   v_wa = clr_idx[9:0];   v_wd = 22'd0;
                g_we = 1'b1;   g_wa = clr_idx[9:0];   g_wd = 22'd0;
                r_we = 1'b1;   r_wa = clr_idx[9:0];   r_wd = 5'd0;
                acc_we = 1'b1; acc_wa = clr_idx[9:0]; acc_wd = 28'd0;
            end
            ST_CLEAR_COUNTS: begin
                cnt_we = 1'b1; cnt_wa = clr_idx[9:0]; cnt_wd = 32'd0;
            end
            ST_FORGET_RD: begin
                pw0_ra = p_idx[11:0];
            end
            ST_FORGET_WR: begin
                pw_eng_we = 1'b1;
                pw_eng_wa = p_idx[11:0];
                pw_eng_wd = pw0_rd;
            end
            ST_DELIV_STATIC_EDGE: begin
                acc_ra = sedge_rd[9:0];
            end
            ST_DELIV_STATIC_ACC: begin
                acc_we = 1'b1;
                acc_wa = deliv_tgt_r;
                acc_wd = acc_rd + deliv_delta_r;
            end
            ST_DELIV_PLASTIC_RD: begin
                pmeta_ra  = deliv_p_base;
                pw_eng_ra = deliv_p_base;
            end
            ST_DELIV_PLASTIC_EDGE: begin
                acc_ra = pmeta_rd[9:0];
            end
            ST_DELIV_PLASTIC_ACC: begin
                acc_we = 1'b1;
                acc_wa = deliv_tgt_r;
                acc_wd = acc_rd + deliv_delta_r;
            end
            ST_LIF_SCAN, ST_LIF_DRAIN: begin
                if (p0_v) begin
                    acc_we = 1'b1;
                    acc_wa = p0_n;
                    acc_wd = 28'd0;
                end
                if (p7_v) begin
                    v_we = 1'b1; v_wa = p7_n; v_wd = p7_spk ? 22'd0 : p7_vn;
                    g_we = 1'b1; g_wa = p7_n; g_wd = p7_spk ? 22'd0 : p7_g_next;
                    r_we = 1'b1; r_wa = p7_n; r_wd = p7_r_next;
                    if (p7_spk) begin
                        cnt_we   = 1'b1; cnt_wa = p7_n; cnt_wd = p7_cnt + 32'd1;
                        dring_we = 1'b1; dring_wa = {ring_ptr, delay_len[ring_ptr][9:0]}; dring_wd = p7_n;
                    end
                end
            end
            ST_LEARN_DAN_RD: begin
                dan_ra = clr_idx[9:0];
                cnt_ra = clr_idx[9:0];
            end
            ST_LEARN_EDGE_RD: begin
                pmeta_ra  = p_idx[11:0];
                pw0_ra    = p_idx[11:0];
                pw_eng_ra = p_idx[11:0];
            end
            ST_LEARN_KC_WAIT: begin
                cnt_ra = cfg_shuffle ? pmeta_rd[29:20] : pmeta_rd[19:10];
            end
            ST_LEARN_WR: begin
                pw_eng_we = 1'b1;
                pw_eng_wa = p_idx[11:0];
                pw_eng_wd = lrn_w_next;
            end
            default: ;
        endcase
    end

    // ------------------------------------------------------------------
    // Sequential FSM + LIF pipeline
    // ------------------------------------------------------------------
    integer di;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= ST_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            cycles <= 64'd0;
            total_spikes <= 64'd0;
            spike_hash <= HASH_INIT;
            weight_hash <= HASH_INIT;
            g_sat_cnt <= 32'd0;
            v_sat_cnt <= 32'd0;
            step_done <= 32'd0;
            dan_sum_last <= 32'd0;
            run_after_clear <= 1'b0;
            clear_counts_after_state <= 1'b0;
            step_idx <= 32'd0;
            step_s1 <= 32'd0;
            ring_ptr <= 5'd0;
            for (di = 0; di < DELAY_STEPS; di = di + 1)
                delay_len[di] <= 11'd0;
            deliv_idx <= 11'd0;
            deliv_cur_len <= 11'd0;
            deliv_pre <= 10'd0;
            deliv_s_base <= 13'd0;
            deliv_s_rem <= 13'd0;
            deliv_p_base <= 12'd0;
            deliv_p_rem <= 12'd0;
            deliv_tgt_r <= 10'd0;
            deliv_delta_r <= 28'sd0;
            clr_idx <= 11'd0;
            p_idx <= 13'd0;
            lif_issue_v <= 1'b0;
            lif_issue_n <= 10'd0;
            lif_h_acc <= 32'd0;
            lif_issue_h <= 32'd0;
            p0_v <= 1'b0; p1_v <= 1'b0; p2_v <= 1'b0; p3_v <= 1'b0; p4_v <= 1'b0;
            p5_v <= 1'b0; p6_v <= 1'b0; p7_v <= 1'b0;
            p0_n <= 10'd0; p1_n <= 10'd0; p2_n <= 10'd0; p3_n <= 10'd0; p4_n <= 10'd0;
            p5_n <= 10'd0; p6_n <= 10'd0; p7_n <= 10'd0;
            p1_v_old <= 22'sd0; p1_g_old <= 22'sd0; p1_acc <= 28'sd0; p1_r <= 5'd0; p1_prob <= 24'd0; p1_cnt <= 32'd0;
            p2_v_old <= 22'sd0; p2_g_sum <= 22'sd0; p2_r <= 5'd0; p2_prob <= 24'd0; p2_cnt <= 32'd0; p2_gsat <= 1'b0;
            p3_v_old <= 22'sd0; p3_prod_v <= 42'sd0; p3_prod_g <= 41'sd0; p3_r <= 5'd0; p3_prob <= 24'd0; p3_cnt <= 32'd0; p3_gsat <= 1'b0;
            p4_vn <= 22'sd0; p4_g_next <= 22'sd0; p4_r <= 5'd0; p4_prob <= 24'd0; p4_cnt <= 32'd0; p4_gsat <= 1'b0; p4_vsat <= 1'b0;
            p5_vn <= 22'sd0; p5_g_next <= 22'sd0; p5_r <= 5'd0; p5_prob <= 24'd0; p5_cnt <= 32'd0; p5_gsat <= 1'b0; p5_vsat <= 1'b0;
            p6_vn <= 22'sd0; p6_g_next <= 22'sd0; p6_r <= 5'd0; p6_prob <= 24'd0; p6_cnt <= 32'd0; p6_gsat <= 1'b0; p6_vsat <= 1'b0;
            p7_vn <= 22'sd0; p7_g_next <= 22'sd0; p7_r <= 5'd0; p7_prob <= 24'd0; p7_cnt <= 32'd0; p7_gsat <= 1'b0; p7_vsat <= 1'b0;
            dan_sum <= 32'd0;
            dan_is_r <= 1'b0;
            dan_cnt_r <= 32'd0;
            lrn_meta <= 32'd0;
            lrn_kc_cnt <= 32'd0;
            lrn_w0 <= 22'd0;
            lrn_wq <= 22'd0;
            m1_ll <= 32'd0; m1_lh <= 32'd0; m1_hl <= 32'd0; m1_hh <= 32'd0;
            m2_0 <= 44'd0; m2_1 <= 44'd0; m2_2 <= 44'd0;
            m3_a0b0 <= 38'd0; m3_a1b0 <= 38'd0; m3_a2b0 <= 38'd0;
            m3_a0b1 <= 38'd0; m3_a1b1 <= 38'd0; m3_a2b1 <= 38'd0;
            lrn_p1 <= 64'd0;
            lrn_p2 <= 64'd0;
            lrn_p3_lo <= 64'd0;
            lrn_p3_hi <= 64'd0;
            lrn_p3 <= 64'd0;
            lrn_w_min <= 22'd0;
            lrn_w_clip <= 22'd0;
            lrn_rec_diff <= 22'd0;
            lrn_w_next <= 22'd0;
        end else begin
            lif_issue_v <= 1'b0;

            p0_v <= lif_issue_v;
            p0_n <= lif_issue_n;

            p1_v     <= p0_v;
            p1_n     <= p0_n;
            p1_v_old <= $signed(v_rd);
            p1_g_old <= $signed(g_rd);
            p1_acc   <= $signed(acc_rd);
            p1_r     <= r_rd;
            p1_prob  <= stim_rd;
            p1_cnt   <= cnt_rd;

            p2_v      <= p1_v;
            p2_n      <= p1_n;
            p2_v_old  <= p1_v_old;
            p2_g_sum  <= g_sum_sat;
            p2_r      <= p1_r;
            p2_prob   <= p1_prob;
            p2_cnt    <= p1_cnt;
            p2_gsat   <= g_sum_hi || g_sum_lo;

            p3_v      <= p2_v;
            p3_n      <= p2_n;
            p3_v_old  <= p2_v_old;
            p3_prod_v <= diff_s2 * GAIN_Q;
            p3_prod_g <= p2_g_sum * DECAY_S_Q;
            p3_r      <= p2_r;
            p3_prob   <= p2_prob;
            p3_cnt    <= p2_cnt;
            p3_gsat   <= p2_gsat;

            p4_v      <= p3_v;
            p4_n      <= p3_n;
            p4_vn     <= vn_sat_s3;
            p4_g_next <= g_next_s3;
            p4_r      <= p3_r;
            p4_prob   <= p3_prob;
            p4_cnt    <= p3_cnt;
            p4_gsat   <= p3_gsat;
            p4_vsat   <= v_sat_hi || v_sat_lo;

            p5_v      <= p4_v;
            p5_n      <= p4_n;
            p5_vn     <= p4_vn;
            p5_g_next <= p4_g_next;
            p5_r      <= p4_r;
            p5_prob   <= p4_prob;
            p5_cnt    <= p4_cnt;
            p5_gsat   <= p4_gsat;
            p5_vsat   <= p4_vsat;

            p6_v      <= p5_v;
            p6_n      <= p5_n;
            p6_vn     <= p5_vn;
            p6_g_next <= p5_g_next;
            p6_r      <= p5_r;
            p6_prob   <= p5_prob;
            p6_cnt    <= p5_cnt;
            p6_gsat   <= p5_gsat;
            p6_vsat   <= p5_vsat;

            p7_v      <= p6_v;
            p7_n      <= p6_n;
            p7_vn     <= p6_vn;
            p7_g_next <= p6_g_next;
            p7_r      <= p6_r;
            p7_prob   <= p6_prob;
            p7_cnt    <= p6_cnt;
            p7_gsat   <= p6_gsat;
            p7_vsat   <= p6_vsat;

            if (p7_v) begin
                if (p7_gsat) g_sat_cnt <= g_sat_cnt + 32'd1;
                if (p7_vsat) v_sat_cnt <= v_sat_cnt + 32'd1;
                if (p7_spk) begin
                    total_spikes        <= total_spikes + 64'd1;
                    spike_hash          <= h_next;
                    delay_len[ring_ptr] <= delay_len[ring_ptr] + 11'd1;
                end
            end

            if (busy) cycles <= cycles + 64'd1;

            case (st)
                ST_IDLE: begin
                    busy <= 1'b0;
                    if (cmd_reset_state) begin
                        busy <= 1'b1; done <= 1'b0;
                        cycles <= 64'd0;
                        clr_idx <= 11'd0;
                        run_after_clear <= 1'b0;
                        clear_counts_after_state <= 1'b0;
                        ring_ptr <= 5'd0;
                        for (di = 0; di < DELAY_STEPS; di = di + 1)
                            delay_len[di] <= 11'd0;
                        st <= ST_CLEAR_STATE;
                    end else if (cmd_clear_counts) begin
                        busy <= 1'b1; done <= 1'b0;
                        cycles <= 64'd0;
                        clr_idx <= 11'd0;
                        run_after_clear <= 1'b0;
                        st <= ST_CLEAR_COUNTS;
                    end else if (cmd_forget) begin
                        busy <= 1'b1; done <= 1'b0;
                        cycles <= 64'd0;
                        p_idx <= 13'd0;
                        weight_hash <= HASH_INIT;
                        if (cfg_n_plastic == 13'd0) begin
                            busy <= 1'b0; done <= 1'b1;
                        end else begin
                            st <= ST_FORGET_RD;
                        end
                    end else if (cmd_learn) begin
                        busy <= 1'b1; done <= 1'b0;
                        cycles <= 64'd0;
                        clr_idx <= 11'd0;
                        dan_sum <= 32'd0;
                        weight_hash <= HASH_INIT;
                        st <= ST_LEARN_DAN_RD;
                    end else if (cmd_run) begin
                        busy <= 1'b1; done <= 1'b0;
                        cycles <= 64'd0;
                        total_spikes <= 64'd0;
                        spike_hash <= HASH_INIT;
                        g_sat_cnt <= 32'd0;
                        v_sat_cnt <= 32'd0;
                        step_idx <= 32'd0;
                        step_s1 <= 32'd0;
                        step_done <= 32'd0;
                        if (cfg_auto_clear_state) begin
                            clr_idx <= 11'd0;
                            run_after_clear <= 1'b1;
                            clear_counts_after_state <= cfg_auto_clear_counts;
                            ring_ptr <= 5'd0;
                            for (di = 0; di < DELAY_STEPS; di = di + 1)
                                delay_len[di] <= 11'd0;
                            st <= ST_CLEAR_STATE;
                        end else if (cfg_auto_clear_counts) begin
                            clr_idx <= 11'd0;
                            run_after_clear <= 1'b1;
                            st <= ST_CLEAR_COUNTS;
                        end else if (cfg_n_steps == 32'd0) begin
                            busy <= 1'b0; done <= 1'b1;
                        end else begin
                            deliv_idx <= 11'd0;
                            deliv_cur_len <= delay_len[ring_ptr];
                            st <= ST_DELIV_POP;
                        end
                    end
                end

                ST_CLEAR_STATE: begin
                    if (clr_idx + 11'd1 >= cfg_n_neurons) begin
                        if (clear_counts_after_state) begin
                            clr_idx <= 11'd0;
                            clear_counts_after_state <= 1'b0;
                            st <= ST_CLEAR_COUNTS;
                        end else if (run_after_clear) begin
                            run_after_clear <= 1'b0;
                            if (cfg_n_steps == 32'd0) begin
                                busy <= 1'b0; done <= 1'b1; st <= ST_IDLE;
                            end else begin
                                deliv_idx <= 11'd0;
                                deliv_cur_len <= delay_len[ring_ptr];
                                st <= ST_DELIV_POP;
                            end
                        end else begin
                            busy <= 1'b0; done <= 1'b1; st <= ST_IDLE;
                        end
                    end else begin
                        clr_idx <= clr_idx + 11'd1;
                    end
                end

                ST_CLEAR_COUNTS: begin
                    if (clr_idx + 11'd1 >= cfg_n_neurons) begin
                        if (run_after_clear) begin
                            run_after_clear <= 1'b0;
                            if (cfg_n_steps == 32'd0) begin
                                busy <= 1'b0; done <= 1'b1; st <= ST_IDLE;
                            end else begin
                                deliv_idx <= 11'd0;
                                deliv_cur_len <= delay_len[ring_ptr];
                                st <= ST_DELIV_POP;
                            end
                        end else begin
                            busy <= 1'b0; done <= 1'b1; st <= ST_IDLE;
                        end
                    end else begin
                        clr_idx <= clr_idx + 11'd1;
                    end
                end

                ST_FORGET_RD: begin
                    st <= ST_FORGET_WR;
                end

                ST_FORGET_WR: begin
                    weight_hash <= wh_forget_next;
                    if (p_idx + 13'd1 >= cfg_n_plastic) begin
                        busy <= 1'b0; done <= 1'b1; st <= ST_IDLE;
                    end else begin
                        p_idx <= p_idx + 13'd1;
                        st <= ST_FORGET_RD;
                    end
                end

                // ---- Phase A: Deliver arriving spikes from delay_ring[ring_ptr] ----
                ST_DELIV_POP: begin
                    if (deliv_idx >= deliv_cur_len) begin
                        delay_len[ring_ptr] <= 11'd0;
                        clr_idx   <= 11'd0;
                        lif_h_acc <= cfg_seed + step_s1;
                        st <= ST_LIF_SCAN;
                    end else begin
                        st <= ST_DELIV_PTR_WAIT;
                    end
                end

                ST_DELIV_PTR_WAIT: begin
                    // dring_rd is valid; sptr_ra/pptr_ra driven from dring_rd this cycle
                    deliv_pre <= dring_rd;
                    st <= ST_DELIV_PTR_LATCH;
                end

                ST_DELIV_PTR_LATCH: begin
                    // sptr_rd and pptr_rd are now valid for deliv_pre
                    deliv_s_base <= sptr_rd[12:0];
                    deliv_s_rem  <= sptr_rd[25:13];
                    deliv_p_base <= pptr_rd[11:0];
                    deliv_p_rem  <= pptr_rd[23:12];
                    if (sptr_rd[25:13] != 13'd0) begin
                        st <= ST_DELIV_STATIC_RD;
                    end else if (pptr_rd[23:12] != 12'd0) begin
                        st <= ST_DELIV_PLASTIC_RD;
                    end else begin
                        deliv_idx <= deliv_idx + 11'd1;
                        st <= ST_DELIV_POP;
                    end
                end

                ST_DELIV_STATIC_RD: begin
                    // sedge_ra = deliv_s_base -> sedge_rd valid next cycle
                    st <= ST_DELIV_STATIC_EDGE;
                end

                ST_DELIV_STATIC_EDGE: begin
                    // sedge_rd valid; acc_ra = sedge_rd[9:0] -> acc_rd valid next cycle
                    deliv_tgt_r   <= sedge_rd[9:0];
                    deliv_delta_r <= $signed({{7{sedge_rd[30]}}, sedge_rd[30:18], 8'd0});
                    st <= ST_DELIV_STATIC_ACC;
                end

                ST_DELIV_STATIC_ACC: begin
                    if (deliv_s_rem > 13'd1) begin
                        deliv_s_base <= deliv_s_base + 13'd1;
                        deliv_s_rem  <= deliv_s_rem - 13'd1;
                        st <= ST_DELIV_STATIC_RD;
                    end else if (deliv_p_rem != 12'd0) begin
                        st <= ST_DELIV_PLASTIC_RD;
                    end else begin
                        deliv_idx <= deliv_idx + 11'd1;
                        st <= ST_DELIV_POP;
                    end
                end

                ST_DELIV_PLASTIC_RD: begin
                    // pmeta_ra/pw_eng_ra = deliv_p_base -> outputs valid next cycle
                    st <= ST_DELIV_PLASTIC_EDGE;
                end

                ST_DELIV_PLASTIC_EDGE: begin
                    deliv_tgt_r   <= pmeta_rd[9:0];
                    deliv_delta_r <= pmeta_rd[30] ? -$signed({6'd0, pw_rd}) : $signed({6'd0, pw_rd});
                    st <= ST_DELIV_PLASTIC_ACC;
                end

                ST_DELIV_PLASTIC_ACC: begin
                    if (deliv_p_rem > 12'd1) begin
                        deliv_p_base <= deliv_p_base + 12'd1;
                        deliv_p_rem  <= deliv_p_rem - 12'd1;
                        st <= ST_DELIV_PLASTIC_RD;
                    end else begin
                        deliv_idx <= deliv_idx + 11'd1;
                        st <= ST_DELIV_POP;
                    end
                end

                // ---- Phase B: Pipelined LIF sweep across 0 .. N-1 ----
                ST_LIF_SCAN: begin
                    lif_issue_v <= 1'b1;
                    lif_issue_n <= clr_idx[9:0];
                    lif_issue_h <= lif_h_acc;
                    lif_h_acc   <= lif_h_acc + RNG_S2;
                    if (clr_idx + 11'd1 >= cfg_n_neurons) begin
                        st <= ST_LIF_DRAIN;
                    end else begin
                        clr_idx <= clr_idx + 11'd1;
                    end
                end

                ST_LIF_DRAIN: begin
                    if (!lif_issue_v && !p0_v && !p1_v && !p2_v && !p3_v && !p4_v
                        && !p5_v && !p6_v && !p7_v) begin
                        st <= ST_STEP_NEXT;
                    end
                end

                ST_STEP_NEXT: begin
                    step_done <= step_idx + 32'd1;
                    if (step_idx + 32'd1 >= cfg_n_steps) begin
                        ring_ptr <= (ring_ptr + 5'd1 == DELAY_STEPS[4:0]) ? 5'd0 : (ring_ptr + 5'd1);
                        busy <= 1'b0;
                        done <= 1'b1;
                        st <= ST_IDLE;
                    end else begin
                        step_idx <= step_idx + 32'd1;
                        step_s1  <= step_s1 + RNG_S1;
                        if (ring_ptr + 5'd1 == DELAY_STEPS[4:0]) begin
                            ring_ptr <= 5'd0;
                            deliv_cur_len <= delay_len[0];
                        end else begin
                            ring_ptr <= ring_ptr + 5'd1;
                            deliv_cur_len <= delay_len[ring_ptr + 5'd1];
                        end
                        deliv_idx <= 11'd0;
                        st <= ST_DELIV_POP;
                    end
                end

                // ---- Phase C: On-chip integer KC->MBON plasticity FSM ----
                ST_LEARN_DAN_RD: begin
                    st <= ST_LEARN_DAN_LATCH;
                end

                ST_LEARN_DAN_LATCH: begin
                    dan_is_r  <= dan_rd[0];
                    dan_cnt_r <= cnt_rd;
                    st <= ST_LEARN_DAN_ACC;
                end

                ST_LEARN_DAN_ACC: begin
                    if (dan_is_r) dan_sum <= dan_sum + dan_cnt_r;
                    if (clr_idx + 11'd1 >= cfg_n_neurons) begin
                        dan_sum_last <= dan_is_r ? (dan_sum + dan_cnt_r) : dan_sum;
                        p_idx <= 13'd0;
                        if (cfg_n_plastic == 13'd0) begin
                            busy <= 1'b0; done <= 1'b1; st <= ST_IDLE;
                        end else begin
                            st <= ST_LEARN_EDGE_RD;
                        end
                    end else begin
                        clr_idx <= clr_idx + 11'd1;
                        st <= ST_LEARN_DAN_RD;
                    end
                end

                ST_LEARN_EDGE_RD: begin
                    st <= ST_LEARN_KC_WAIT;
                end

                ST_LEARN_KC_WAIT: begin
                    lrn_meta <= pmeta_rd;
                    lrn_w0   <= pw0_rd;
                    lrn_wq   <= pw_rd;
                    st <= ST_LEARN_KC_LATCH;
                end

                ST_LEARN_KC_LATCH: begin
                    lrn_kc_cnt <= cnt_rd;
                    lrn_w_min  <= w_min_c;
                    st <= ST_LEARN_MUL1A;
                end

                ST_LEARN_MUL1A: begin
                    m1_ll <= {16'd0, lrn_kc_cnt[15:0]}  * {16'd0, dan_sum[15:0]};
                    m1_lh <= {16'd0, lrn_kc_cnt[15:0]}  * {16'd0, dan_sum[31:16]};
                    m1_hl <= {16'd0, lrn_kc_cnt[31:16]} * {16'd0, dan_sum[15:0]};
                    m1_hh <= {16'd0, lrn_kc_cnt[31:16]} * {16'd0, dan_sum[31:16]};
                    st <= ST_LEARN_MUL1B;
                end

                ST_LEARN_MUL1B: begin
                    lrn_p1 <= {32'd0, m1_ll} + {16'd0, m1_lh, 16'd0}
                            + {16'd0, m1_hl, 16'd0} + {m1_hh, 32'd0};
                    st <= ST_LEARN_MUL2A;
                end

                ST_LEARN_MUL2A: begin
                    m2_0 <= {22'd0, lrn_p1[21:0]}         * {22'd0, lrn_w0};
                    m2_1 <= {22'd0, lrn_p1[43:22]}        * {22'd0, lrn_w0};
                    m2_2 <= {24'd0, lrn_p1[63:44]}        * {22'd0, lrn_w0};
                    st <= ST_LEARN_MUL2B;
                end

                ST_LEARN_MUL2B: begin
                    lrn_p2 <= {20'd0, m2_0} + {m2_1[41:0], 22'd0} + {m2_2[19:0], 44'd0};
                    st <= ST_LEARN_MUL3A;
                end

                ST_LEARN_MUL3A: begin
                    m3_a0b0 <= {16'd0, lrn_p2[21:0]}  * {22'd0, cfg_k_dep_q[15:0]};
                    m3_a1b0 <= {16'd0, lrn_p2[43:22]} * {22'd0, cfg_k_dep_q[15:0]};
                    m3_a2b0 <= {18'd0, lrn_p2[63:44]} * {22'd0, cfg_k_dep_q[15:0]};
                    m3_a0b1 <= {16'd0, lrn_p2[21:0]}  * {22'd0, cfg_k_dep_q[31:16]};
                    m3_a1b1 <= {16'd0, lrn_p2[43:22]} * {22'd0, cfg_k_dep_q[31:16]};
                    m3_a2b1 <= {18'd0, lrn_p2[63:44]} * {22'd0, cfg_k_dep_q[31:16]};
                    st <= ST_LEARN_MUL3B;
                end

                ST_LEARN_MUL3B: begin
                    // Disjoint bit ranges: m3_a0b0 [37:0] and m3_a2b0<<44 [63:44] don't overlap;
                    // likewise m3_a0b1<<16 [53:16] and m3_a2b1<<60 [63:60].
                    lrn_p3_lo <= {{m3_a2b0[19:0], 6'd0, m3_a0b0[37:22]} + {4'd0, m3_a1b0}, m3_a0b0[21:0]};
                    lrn_p3_hi <= {{m3_a2b1[3:0],  6'd0, m3_a0b1[37:22]} + m3_a1b1[25:0], m3_a0b1[21:0], 16'd0};
                    st <= ST_LEARN_MUL3C;
                end

                ST_LEARN_MUL3C: begin
                    lrn_p3 <= lrn_p3_lo + lrn_p3_hi;
                    st <= ST_LEARN_CALC;
                end

                ST_LEARN_CALC: begin
                    lrn_w_clip   <= w_clip_c;
                    lrn_rec_diff <= lrn_w0 - w_clip_c;
                    st <= ST_LEARN_REC;
                end

                ST_LEARN_REC: begin
                    lrn_w_next <= w_next_c;
                    st <= ST_LEARN_WR;
                end

                ST_LEARN_WR: begin
                    weight_hash <= wh_learn_next;
                    if (p_idx + 13'd1 >= cfg_n_plastic) begin
                        busy <= 1'b0; done <= 1'b1; st <= ST_IDLE;
                    end else begin
                        p_idx <= p_idx + 13'd1;
                        st <= ST_LEARN_EDGE_RD;
                    end
                end

                default: st <= ST_IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
