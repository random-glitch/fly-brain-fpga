// 16-lane whole-brain Drosophila spiking engine with overlapped DDR3 CSR fetch.
//
// During step t:
//   - All 16 lanes sweep rows 0 .. ceil(N/16)-1 on acc_buf[bank_sel], updating v, g, r,
//     16-bit spike counters, 18-step delay ring, and 64-bit ARX row-mask spike_hash.
//   - Concurrently, delayed spikes from step t-17 (popped live at stage p1) stream into
//     pop_fifo -> CSR pointer lookup -> pipelined 512-bit DDR3 burst reads (up to 64 beats
//     in flight) -> beat_fifo -> 8-edge bank distributor -> 16 lane accumulators acc_buf[~bank_sel].
//   - At step barrier (both LIF and DDR3 delivery drained), bank_sel flips and ring_ptr
//     advances, giving exact 18-step (1.8 ms) synaptic delay with full LIF/DDR3 overlap.
//
// Phase 4 adds the on-chip KC->MBON plastic table (18,674 edges, M20K):
//   - A second pop FIFO feeds a parallel plastic fetch FSM: pptr (per-neuron count+base)
//     -> pmeta/pw lookup -> merged into the same lane delivery port as static edges.
//     Static edges win a cycle; a plastic edge waits one cycle if its lane is busy.
//   - cmd_learn runs the exact Phase 2 integer LEARN (DAN-count sum over the 12 PPL1
//     punish DANs, approach-edge depression, recovery toward w0, weight_hash).
//   - cmd_forget restores pw = pw0 for every plastic edge.
`default_nettype none
module fly_brain_engine #(
    parameter int PER_LANE       = 8704,
    parameter int ROW_AW         = (PER_LANE <= 1) ? 1 : $clog2(PER_LANE),
    parameter int N_MAX          = 16 * PER_LANE,
    parameter int NID_AW         = (N_MAX <= 1) ? 1 : $clog2(N_MAX),
    parameter int DDR_AW         = 26,
    parameter int POP_FIFO_DEPTH = 2048,
    parameter int POP_AW         = $clog2(POP_FIFO_DEPTH),
    // A continuous run can leave one plastic pop row per neuron queued at
    // its final barrier.  Size this FIFO for a complete row sweep so the
    // deferred rows cannot back-pressure the final LIF scan.
    parameter int PL_POP_FIFO_DEPTH = (PER_LANE <= 2048) ? 2048 : (1 << $clog2(PER_LANE)),
    parameter int PL_POP_AW         = $clog2(PL_POP_FIFO_DEPTH),
    parameter int BEAT_FIFO_DEPTH= 256,
    parameter int BEAT_AW        = $clog2(BEAT_FIFO_DEPTH),
    parameter int N_PLASTIC      = 18674
) (
    input  wire                clk,
    input  wire                rst_n,

    // Control pulses
    input  wire                cmd_run,
    input  wire                cmd_reset_state,
    input  wire                cmd_clear_counts,
    input  wire                cmd_learn,
    input  wire                cmd_forget,

    // Configuration
    input  wire [17:0]         cfg_n_neurons,
    input  wire [31:0]         cfg_n_steps,
    input  wire [31:0]         cfg_seed,
    input  wire [23:0]         cfg_uniform_prob,
    input  wire [4:0]          cfg_flags,          // [0]=rst_before_run, [1]=clr_cnt_before_run, [2]=bypass_ddr3, [3]=uniform_add, [4]=continuous_life
    input  wire [23:0]         cfg_stim_prob_0,
    input  wire [23:0]         cfg_stim_prob_1,
    input  wire [23:0]         cfg_stim_prob_2,
    input  wire [23:0]         cfg_stim_prob_3,
    input  wire [23:0]         cfg_stim_prob_4,
    input  wire [23:0]         cfg_stim_prob_5,
    input  wire [23:0]         cfg_stim_prob_6,
    input  wire [23:0]         cfg_stim_prob_7,
    input  wire [23:0]         cfg_stim_prob_8,
    input  wire [23:0]         cfg_stim_prob_9,
    input  wire [23:0]         cfg_stim_prob_10,
    input  wire [23:0]         cfg_stim_prob_11,
    input  wire [23:0]         cfg_stim_prob_12,
    input  wire [23:0]         cfg_stim_prob_13,
    input  wire [23:0]         cfg_stim_prob_14,
    input  wire [23:0]         cfg_stim_prob_15,
    input  wire [23:0]         cfg_stim_prob_16,
    input  wire [23:0]         cfg_stim_prob_17,
    input  wire [23:0]         cfg_stim_prob_18,
    input  wire [23:0]         cfg_stim_prob_19,
    input  wire [23:0]         cfg_stim_prob_20,
    input  wire [23:0]         cfg_stim_prob_21,
    input  wire [23:0]         cfg_stim_prob_22,
    input  wire [23:0]         cfg_stim_prob_23,
    input  wire [23:0]         cfg_stim_prob_24,
    input  wire [23:0]         cfg_stim_prob_25,
    input  wire [23:0]         cfg_stim_prob_26,
    input  wire [23:0]         cfg_stim_prob_27,
    input  wire [23:0]         cfg_stim_prob_28,
    input  wire [23:0]         cfg_stim_prob_29,
    input  wire [23:0]         cfg_stim_prob_30,
    input  wire [23:0]         cfg_stim_prob_31,
    input  wire [31:0]         cfg_k_dep_q,        // Phase 4 LEARN depression constant (Q30)
    input  wire [15:0]         cfg_lam_q,          // Phase 4 LEARN recovery constant (Q16)
    input  wire                cfg_lesion,         // Phase 4 LEARN: 1 = no depression (all DANs lesioned)
    input  wire                cfg_shuffle,        // Phase 4 LEARN: 1 = use shuffled KC counts
    input  wire [14:0]         cfg_n_plastic,      // Phase 4: number of plastic edges

    // Host table ports (valid while !busy)
    input  wire                host_csr_we,
    input  wire [NID_AW-1:0]   host_csr_wa,
    input  wire [31:0]         host_csr_wd,        // {n_beats[9:0], base_beat[21:0]}

    input  wire                host_stim_we,
    input  wire [ROW_AW-1:0]   host_stim_row,
    input  wire [47:0]         host_stim_grps,     // 16 lanes x low 3 bits
    input  wire [31:0]         host_stim_grps_hi,  // 16 lanes x high 2 bits

    input  wire                host_pptr_we,
    input  wire [NID_AW-1:0]   host_pptr_wa,
    input  wire [20:0]         host_pptr_wd,       // {n_plastic[5:0], base[14:0]}

    input  wire                host_pmeta_we,
    input  wire [14:0]         host_pmeta_idx,
    input  wire [55:0]         host_pmeta_wd,      // {is_appr, sign_neg, kc_shuf_nid[17:0], kc_nid[17:0], dst_nid[17:0]}

    input  wire                host_pw0_we,
    input  wire [14:0]         host_pw0_idx,
    input  wire [31:0]         host_pw0_wd,        // w0_q (Q.8); also initializes live pw
    input  wire [14:0]         host_pw0_ra,        // idle live-weight readback address

    input  wire                host_dan_we,
    input  wire [3:0]          host_dan_idx,
    input  wire [17:0]         host_dan_wd,        // PPL1 DAN neuron id

    input  wire [ROW_AW-1:0]   host_cnt_row,
    input  wire [2:0]          host_cnt_pair,      // 0..7 selects lanes {2k+1, 2k}
    output logic [31:0]        host_cnt_pair_rd,

    // 512-bit Avalon-MM DDR3 read-only master (64-byte beat address)
    output logic               ddr_read,
    output logic [DDR_AW-1:0]  ddr_address,
    output logic [3:0]         ddr_burstcount,
    input  wire                ddr_waitrequest,
    input  wire                ddr_readdatavalid,
    input  wire [511:0]        ddr_readdata,

    // Telemetry
    output logic               busy,
    output logic               done,
    output logic [63:0]        cycles,
    output logic [63:0]        total_spikes,
    output logic [63:0]        spike_hash,
    output logic [63:0]        weight_hash,
    output logic [31:0]        dan_sum_last,
    output logic [31:0]        g_sat_cnt,
    output logic [31:0]        v_sat_cnt,
    output logic [31:0]        step_done,
    output logic [63:0]        ddr_beats,
    output logic [31:0]        lif_wait_cycles,
    output logic [31:0]        deliv_wait_cycles,
    output wire  [31:0]        pw_debug_rd
);
    localparam logic [31:0] RNG_S1     = 32'h9E3779B1;
    localparam logic [31:0] RNG_S2_X16 = 32'h5EBCA770; // (16 * 0x85EBCA77) mod 2^32
    localparam logic [63:0] HASH_INIT  = 64'hCBF2_9CE4_8422_2325;
    localparam logic [63:0] HASH_K     = 64'h9E37_79B9_7F4A_7C15;

    typedef enum logic [5:0] {
        ST_IDLE,
        ST_CLEAR_STATE,
        ST_CLEAR_COUNTS,
        ST_STEP_ACTIVE,
        ST_STEP_BARRIER,
        ST_STEP_FINISH,
        ST_PLASTIC_DRAIN,
        ST_LEARN_DAN_RD,
        ST_LEARN_DAN_LATCH,
        ST_LEARN_DAN_ADDR,
        ST_LEARN_DAN_ACC,
        ST_LEARN_DAN_SUM,
        ST_LEARN_EDGE_RD,
        ST_LEARN_KC_WAIT,
        ST_LEARN_KC_ADDR,
        ST_LEARN_KC_LATCH,
        ST_LEARN_KC_ACC,
        ST_LEARN_MUL1A,
        ST_LEARN_MUL1B,
        ST_LEARN_MUL2A,
        ST_LEARN_MUL2B,
        ST_LEARN_MUL3A,
        ST_LEARN_MUL3B,
        ST_LEARN_MUL3C,
        ST_LEARN_CALC,
        ST_LEARN_RECDIFF,
        ST_LEARN_REC,
        ST_LEARN_WR,
        ST_LEARN_HASH_SUM,
        ST_LEARN_HASH_ARX,
        ST_FORGET_RD,
        ST_FORGET_WR,
        ST_FORGET_HASH_SUM,
        ST_FORGET_HASH_ARX
    } state_t;

    state_t st;
    logic   run_after_clear;
    logic   clear_counts_after_state;
    // A continuous run's last step deliberately leaves plastic pop rows for
    // the next step queued.  They are replayed after any intervening LEARN or
    // FORGET, before the next LIF scan, so they use the weights visible to the
    // software reference at delivery time.
    logic   defer_plastic;

    // Number of active 16-neuron rows = ceil(cfg_n_neurons / 16)
    wire [14:0] n_rows_full = (cfg_n_neurons + 18'd15) >> 4;
    wire [14:0] n_rows_eff  = (n_rows_full == 15'd0) ? 15'd1 : n_rows_full;

    // Step state
    logic [31:0]       step_idx;       // absolute life step (also legacy run step)
    logic [31:0]       run_step_idx;   // steps completed in the current run command
    logic [31:0]       step_s1;
    logic [4:0]        ring_ptr;
    wire  [4:0]        next_ring_ptr = (ring_ptr == 5'd17) ? 5'd0 : (ring_ptr + 5'd1);
    logic              bank_sel;

    // Only the final step of a continuous run defers plastic rows.  The
    // explicit state qualification keeps this false while LEARN/FORGET or the
    // replay state is active, including a one-step continuation.
    wire last_continuous_step = cfg_flags[4]
                              && ((st == ST_STEP_ACTIVE) || (st == ST_STEP_BARRIER)
                                  || (st == ST_STEP_FINISH))
                              && (run_step_idx + 32'd1 >= cfg_n_steps);
    wire pl_boundary_hold = (defer_plastic || last_continuous_step)
                          && (st != ST_PLASTIC_DRAIN);

    logic [ROW_AW:0]   clr_idx;
    logic [ROW_AW:0]   lif_row_cnt;
    logic              lif_scan_done;
    logic              lif_issue_v;
    (* max_fanout = 1 *) logic [ROW_AW-1:0] lif_issue_row;
    logic [31:0]       row_h_acc;
    logic [31:0]       lif_issue_h_base;

    // ------------------------------------------------------------------
    // Shared CSR row pointer RAM: 32b x N_MAX = {n_beats[9:0], base_beat[21:0]}
    // ------------------------------------------------------------------
    (* max_fanout = 1 *) logic [NID_AW-1:0] csr_ra_hold;
    wire  [NID_AW-1:0] csr_ra = csr_ra_hold;
    wire  [31:0]       csr_rd;

    sdp_ram #(.W(32), .D(N_MAX)) u_csr_ptr_ram (
        .clk(clk), .we(host_csr_we_q), .wa(host_csr_wa_q), .wd(host_csr_wd_q),
        .ra(csr_ra), .rd(csr_rd)
    );

    // ------------------------------------------------------------------
    // Phase 4 plastic table RAMs (M20K)
    //   u_pptr_ram  : 21b x N_MAX  = {n_plastic[5:0], base[14:0]} per neuron
    //   u_pmeta_ram : 56b x N_PLASTIC = {is_appr, sign_neg, kc_shuf_nid[17:0],
    //                                    kc_nid[17:0], dst_nid[17:0]}
    //   u_pw0_ram   : 32b x N_PLASTIC = w0_q (Q.8 baseline magnitude)
    //   u_pw_ram    : 32b x N_PLASTIC = live w_q (Q.8)
    //   u_dan_nid_ram: 18b x 12 = PPL1 punish DAN neuron ids
    // ------------------------------------------------------------------
    (* max_fanout = 1 *) logic [NID_AW-1:0] pptr_ra_hold;
    wire  [NID_AW-1:0] pptr_ra = pptr_ra_hold;
    wire  [20:0]       pptr_rd;
    logic [14:0]       pmeta_ra, pw_ra, pw0_ra;
    wire  [55:0]       pmeta_rd;
    wire  [31:0]       pw0_rd, pw_rd;
    logic [3:0]        dan_nid_ra;
    wire  [17:0]       dan_nid_rd;

    logic              pw_we_c;
    logic [14:0]       pw_wa_c;
    logic [31:0]       pw_wd_c;

    // Register the host table-write bundle at the engine boundary.  The
    // Avalon clock-crossing output otherwise feeds the RAM write-address and
    // write-enable registers through several decode/mux levels.  Capture the
    // current auto-increment address on the accepting edge; the host pointer
    // advances on that same edge, so back-to-back writes retain their order.
    logic              host_csr_we_q;
    (* max_fanout = 1 *) logic [NID_AW-1:0] host_csr_wa_q;
    logic [31:0]       host_csr_wd_q;
    logic              host_stim_we_q;
    (* max_fanout = 1 *) logic [ROW_AW-1:0] host_stim_row_q;
    logic [47:0]       host_stim_grps_q;
    logic [31:0]       host_stim_grps_hi_q;
    logic              host_pptr_we_q;
    (* max_fanout = 1 *) logic [NID_AW-1:0] host_pptr_wa_q;
    logic [20:0]       host_pptr_wd_q;
    logic              host_pmeta_we_q;
    (* max_fanout = 1 *) logic [14:0] host_pmeta_idx_q;
    logic [55:0]       host_pmeta_wd_q;
    logic              host_pw0_we_q;
    (* max_fanout = 1 *) logic [14:0] host_pw0_idx_q;
    logic [31:0]       host_pw0_wd_q;
    logic              host_dan_we_q;
    logic [3:0]        host_dan_idx_q;
    logic [17:0]       host_dan_wd_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            host_csr_we_q <= 1'b0;
            host_csr_wa_q <= '0;
            host_csr_wd_q <= '0;
            host_stim_we_q <= 1'b0;
            host_stim_row_q <= '0;
            host_stim_grps_q <= '0;
            host_stim_grps_hi_q <= '0;
            host_pptr_we_q <= 1'b0;
            host_pptr_wa_q <= '0;
            host_pptr_wd_q <= '0;
            host_pmeta_we_q <= 1'b0;
            host_pmeta_idx_q <= '0;
            host_pmeta_wd_q <= '0;
            host_pw0_we_q <= 1'b0;
            host_pw0_idx_q <= '0;
            host_pw0_wd_q <= '0;
            host_dan_we_q <= 1'b0;
            host_dan_idx_q <= '0;
            host_dan_wd_q <= '0;
        end else begin
            host_csr_we_q <= host_csr_we;
            if (host_csr_we) begin
                host_csr_wa_q <= host_csr_wa;
                host_csr_wd_q <= host_csr_wd;
            end
            host_stim_we_q <= host_stim_we;
            if (host_stim_we) begin
                host_stim_row_q <= host_stim_row;
                host_stim_grps_q <= host_stim_grps;
                host_stim_grps_hi_q <= host_stim_grps_hi;
            end
            host_pptr_we_q <= host_pptr_we;
            if (host_pptr_we) begin
                host_pptr_wa_q <= host_pptr_wa;
                host_pptr_wd_q <= host_pptr_wd;
            end
            host_pmeta_we_q <= host_pmeta_we;
            if (host_pmeta_we) begin
                host_pmeta_idx_q <= host_pmeta_idx;
                host_pmeta_wd_q <= host_pmeta_wd;
            end
            host_pw0_we_q <= host_pw0_we;
            if (host_pw0_we) begin
                host_pw0_idx_q <= host_pw0_idx;
                host_pw0_wd_q <= host_pw0_wd;
            end
            host_dan_we_q <= host_dan_we;
            if (host_dan_we) begin
                host_dan_idx_q <= host_dan_idx;
                host_dan_wd_q <= host_dan_wd;
            end
        end
    end

    sdp_ram #(.W(21), .D(N_MAX)) u_pptr_ram (
        .clk(clk), .we(host_pptr_we_q), .wa(host_pptr_wa_q), .wd(host_pptr_wd_q),
        .ra(pptr_ra), .rd(pptr_rd)
    );
    sdp_ram #(.W(56), .D(N_PLASTIC)) u_pmeta_ram (
        .clk(clk), .we(host_pmeta_we_q), .wa(host_pmeta_idx_q), .wd(host_pmeta_wd_q),
        .ra(pmeta_ra), .rd(pmeta_rd)
    );
    sdp_ram #(.W(32), .D(N_PLASTIC)) u_pw0_ram (
        .clk(clk), .we(host_pw0_we_q), .wa(host_pw0_idx_q), .wd(host_pw0_wd_q),
        .ra(pw0_ra), .rd(pw0_rd)
    );
    sdp_ram #(.W(32), .D(N_PLASTIC)) u_pw_ram (
        .clk(clk), .we(pw_we_c), .wa(pw_wa_c), .wd(pw_wd_c),
        .ra(pw_ra), .rd(pw_rd)
    );
    assign pw_debug_rd = pw_rd;

    sdp_ram #(.W(18), .D(12)) u_dan_nid_ram (
        .clk(clk), .we(host_dan_we_q), .wa(host_dan_idx_q), .wd(host_dan_wd_q),
        .ra(dan_nid_ra), .rd(dan_nid_rd)
    );

    // ------------------------------------------------------------------
    // 16 parallel neuron lanes
    // ------------------------------------------------------------------
    wire [15:0]       lane_pop_v;
    wire [ROW_AW-1:0] lane_pop_row [0:15];
    wire [15:0]       lane_pop_spk;
    wire [15:0]       lane_p7_v;
    wire [ROW_AW-1:0] lane_p7_row  [0:15];
    wire [15:0]       lane_p7_spk;
    wire [15:0]       lane_p7_gsat;
    wire [15:0]       lane_p7_vsat;
    wire [15:0]       lane_pipe_active;
    wire [15:0]       lane_deliv_active;
    wire [15:0]       lane_host_cnt [0:15];

    logic [15:0]       deliv_v_r;
    logic [ROW_AW-1:0] deliv_row_r [0:15];
    logic signed [24:0] deliv_w_r  [0:15];

    wire clr_state_we = (st == ST_CLEAR_STATE);
    wire clr_cnt_we   = (st == ST_CLEAR_COUNTS);

    // Phase 4 LEARN count-read broadcast (DAN scan + KC count).  The
    // metadata is registered for one state before the count RAM address is
    // driven.  This breaks the pmeta/dan RAM output -> count RAM address path
    // without changing the LEARN arithmetic or the living brain state.
    wire learn_cnt_en = (st == ST_LEARN_KC_ADDR) || (st == ST_LEARN_DAN_ADDR);
    wire [17:0] learn_kc_nid_live = cfg_shuffle ? lrn_meta[53:36] : lrn_meta[35:18];
    wire [ROW_AW-1:0] learn_cnt_ra = (st == ST_LEARN_DAN_ADDR)
        ? dan_nid_live[17:4]
        : learn_kc_nid_live[17:4];

    genvar g;
    generate
        for (g = 0; g < 16; g = g + 1) begin : gen_lane
            fly_brain_lane #(
                .LANE_ID(g),
                .PER_LANE(PER_LANE),
                .ROW_AW(ROW_AW)
            ) u_lane (
                .clk(clk), .rst_n(rst_n),
                .cfg_n_neurons(cfg_n_neurons),
                .cfg_uniform_prob(cfg_uniform_prob),
                .cfg_uniform_add(cfg_flags[3]),
                .cfg_stim_prob_0(cfg_stim_prob_0),
                .cfg_stim_prob_1(cfg_stim_prob_1),
                .cfg_stim_prob_2(cfg_stim_prob_2),
                .cfg_stim_prob_3(cfg_stim_prob_3),
                .cfg_stim_prob_4(cfg_stim_prob_4),
                .cfg_stim_prob_5(cfg_stim_prob_5),
                .cfg_stim_prob_6(cfg_stim_prob_6),
                .cfg_stim_prob_7(cfg_stim_prob_7),
                .cfg_stim_prob_8(cfg_stim_prob_8),
                .cfg_stim_prob_9(cfg_stim_prob_9),
                .cfg_stim_prob_10(cfg_stim_prob_10),
                .cfg_stim_prob_11(cfg_stim_prob_11),
                .cfg_stim_prob_12(cfg_stim_prob_12),
                .cfg_stim_prob_13(cfg_stim_prob_13),
                .cfg_stim_prob_14(cfg_stim_prob_14),
                .cfg_stim_prob_15(cfg_stim_prob_15),
                .cfg_stim_prob_16(cfg_stim_prob_16),
                .cfg_stim_prob_17(cfg_stim_prob_17),
                .cfg_stim_prob_18(cfg_stim_prob_18),
                .cfg_stim_prob_19(cfg_stim_prob_19),
                .cfg_stim_prob_20(cfg_stim_prob_20),
                .cfg_stim_prob_21(cfg_stim_prob_21),
                .cfg_stim_prob_22(cfg_stim_prob_22),
                .cfg_stim_prob_23(cfg_stim_prob_23),
                .cfg_stim_prob_24(cfg_stim_prob_24),
                .cfg_stim_prob_25(cfg_stim_prob_25),
                .cfg_stim_prob_26(cfg_stim_prob_26),
                .cfg_stim_prob_27(cfg_stim_prob_27),
                .cfg_stim_prob_28(cfg_stim_prob_28),
                .cfg_stim_prob_29(cfg_stim_prob_29),
                .cfg_stim_prob_30(cfg_stim_prob_30),
                .cfg_stim_prob_31(cfg_stim_prob_31),
                .bank_sel(bank_sel),
                .ring_ptr(ring_ptr),
                .next_ring_ptr(next_ring_ptr),
                .clr_state_we(clr_state_we),
                .clr_cnt_we(clr_cnt_we),
                .clr_row(clr_idx[ROW_AW-1:0]),
                .host_stim_we(host_stim_we_q),
                .host_stim_row(host_stim_row_q),
                .host_stim_grp({host_stim_grps_hi_q[2*g +: 2], host_stim_grps_q[3*g +: 3]}),
                .host_cnt_ra(host_cnt_row),
                .host_cnt_rd(lane_host_cnt[g]),
                .learn_cnt_en(learn_cnt_en),
                .learn_cnt_ra(learn_cnt_ra),
                .lif_issue_v(lif_issue_v),
                .lif_issue_row(lif_issue_row),
                .lif_issue_h_base(lif_issue_h_base),
                .deliv_v(deliv_v_r[g]),
                .deliv_row(deliv_row_r[g]),
                .deliv_w(deliv_w_r[g]),
                .pop_v(lane_pop_v[g]),
                .pop_row(lane_pop_row[g]),
                .pop_spk(lane_pop_spk[g]),
                .p7_v_out(lane_p7_v[g]),
                .p7_row_out(lane_p7_row[g]),
                .p7_spk_out(lane_p7_spk[g]),
                .p7_gsat_out(lane_p7_gsat[g]),
                .p7_vsat_out(lane_p7_vsat[g]),
                .pipe_active(lane_pipe_active[g]),
                .deliv_pipe_active(lane_deliv_active[g])
            );
        end
    endgenerate

    // Host spike-count pair mux (1-cycle after host_cnt_row changes, lanes output cnt_rd)
    always_comb begin
        case (host_cnt_pair)
            3'd0: host_cnt_pair_rd = {lane_host_cnt[1],  lane_host_cnt[0]};
            3'd1: host_cnt_pair_rd = {lane_host_cnt[3],  lane_host_cnt[2]};
            3'd2: host_cnt_pair_rd = {lane_host_cnt[5],  lane_host_cnt[4]};
            3'd3: host_cnt_pair_rd = {lane_host_cnt[7],  lane_host_cnt[6]};
            3'd4: host_cnt_pair_rd = {lane_host_cnt[9],  lane_host_cnt[8]};
            3'd5: host_cnt_pair_rd = {lane_host_cnt[11], lane_host_cnt[10]};
            3'd6: host_cnt_pair_rd = {lane_host_cnt[13], lane_host_cnt[12]};
            3'd7: host_cnt_pair_rd = {lane_host_cnt[15], lane_host_cnt[14]};
        endcase
    end

    // ------------------------------------------------------------------
    // 16-bit popcount helper & 64-bit ARX row-mask spike hash
    // ------------------------------------------------------------------
    function automatic logic [4:0] popcount16(input logic [15:0] x);
        logic [2:0] a, b, c, d;
        a = {2'b0, x[0]}  + {2'b0, x[1]}  + {2'b0, x[2]}  + {2'b0, x[3]};
        b = {2'b0, x[4]}  + {2'b0, x[5]}  + {2'b0, x[6]}  + {2'b0, x[7]};
        c = {2'b0, x[8]}  + {2'b0, x[9]}  + {2'b0, x[10]} + {2'b0, x[11]};
        d = {2'b0, x[12]} + {2'b0, x[13]} + {2'b0, x[14]} + {2'b0, x[15]};
        return {2'b0, a} + {2'b0, b} + {2'b0, c} + {2'b0, d};
    endfunction

    wire [13:0] p7_row14 = {{(14-ROW_AW){1'b0}}, lane_p7_row[0]};
    wire [63:0] spk_word = {step_idx, 2'b00, p7_row14, lane_p7_spk};
    wire [63:0] h_tmp    = spike_hash + (spk_word ^ HASH_K);
    wire [63:0] h_next   = {h_tmp[50:0], h_tmp[63:51]} ^ {17'd0, h_tmp[63:17]};

    // ------------------------------------------------------------------
    // Pop-Row FIFO (M20K): stores {row[ROW_AW-1:0], pop_mask[15:0]}
    // ------------------------------------------------------------------
    localparam int POP_W = ROW_AW + 16;
    logic [POP_AW-1:0] pop_wr_ptr, pop_rd_ptr;
    logic [POP_AW:0]   pop_cnt;
    // Register the lane pop event at the engine boundary.  The lane outputs
    // otherwise feed both FIFO write enables and the large pop-count adders
    // directly, which is one of the failing 200 MHz paths.
    logic              pop_pending;
    logic [ROW_AW-1:0] pop_row_q;
    logic [15:0]       pop_mask_q;
    wire               pop_push = pop_pending && (pop_mask_q != 16'd0)
                                && !cfg_flags[2] && !clr_state_we;
    logic              pop_rd_en;
    wire  [POP_W-1:0]  pop_rd_data;
    wire               pop_afull = (pop_cnt >= (POP_FIFO_DEPTH - 32));

    sdp_ram #(.W(POP_W), .D(POP_FIFO_DEPTH)) u_pop_fifo (
        .clk(clk),
        .we(pop_push),
        .wa(pop_wr_ptr),
        .wd({pop_row_q, pop_mask_q}),
        .ra(pop_rd_ptr),
        .rd(pop_rd_data)
    );

    // Phase 4: identical second pop FIFO feeding the parallel plastic fetch FSM
    logic [PL_POP_AW-1:0] pl_pop_wr_ptr, pl_pop_rd_ptr;
    logic [PL_POP_AW:0]   pl_pop_cnt;
    logic                 pl_pop_rd_en;
    wire  [POP_W-1:0]     pl_pop_rd_data;
    // The PL FSM drains sequentially (~2 cycles/edge), far slower than the
    // static fetch path, so LIF issue must stall on this FIFO too or pop
    // entries are overwritten unread and plastic edges are lost.  At a
    // continuous run's final step the PL FSM is held instead; the larger FIFO
    // below holds the complete deferred row sweep without stalling LIF.
    wire                  pl_pop_afull = (pl_pop_cnt >= (PL_POP_FIFO_DEPTH - 32));

    sdp_ram #(.W(POP_W), .D(PL_POP_FIFO_DEPTH)) u_pop_fifo_pl (
        .clk(clk),
        .we(pop_push),
        .wa(pl_pop_wr_ptr),
        .wd({pop_row_q, pop_mask_q}),
        .ra(pl_pop_rd_ptr),
        .rd(pl_pop_rd_data)
    );

    // ------------------------------------------------------------------
    // CSR Pointer Scanner + Pipelined 512-bit DDR3 Read Issuer
    // ------------------------------------------------------------------
    typedef enum logic [2:0] {
        F_IDLE,
        F_POP_WAIT,
        F_SCAN_MASK,
        F_CSR_WAIT,
        F_ISSUE_DDR
    } fetch_st_t;

    fetch_st_t         f_st;
    logic [ROW_AW-1:0] f_row;
    logic [15:0]       f_mask;
    logic [21:0]       f_base_beat;
    logic [9:0]        f_rem_beats;

    // Lowest set bit priority encoder on 16-bit f_mask
    logic [3:0]  lsb_lane_f;
    logic [15:0] lsb_clr_mask_f;
    always_comb begin
        lsb_lane_f = 4'd0;
        if      (f_mask[0])  lsb_lane_f = 4'd0;
        else if (f_mask[1])  lsb_lane_f = 4'd1;
        else if (f_mask[2])  lsb_lane_f = 4'd2;
        else if (f_mask[3])  lsb_lane_f = 4'd3;
        else if (f_mask[4])  lsb_lane_f = 4'd4;
        else if (f_mask[5])  lsb_lane_f = 4'd5;
        else if (f_mask[6])  lsb_lane_f = 4'd6;
        else if (f_mask[7])  lsb_lane_f = 4'd7;
        else if (f_mask[8])  lsb_lane_f = 4'd8;
        else if (f_mask[9])  lsb_lane_f = 4'd9;
        else if (f_mask[10]) lsb_lane_f = 4'd10;
        else if (f_mask[11]) lsb_lane_f = 4'd11;
        else if (f_mask[12]) lsb_lane_f = 4'd12;
        else if (f_mask[13]) lsb_lane_f = 4'd13;
        else if (f_mask[14]) lsb_lane_f = 4'd14;
        else                 lsb_lane_f = 4'd15;
        lsb_clr_mask_f = 16'd1 << lsb_lane_f;
        // The address is captured in F_SCAN_MASK and held in csr_ra_hold.
        // F_CSR_WAIT then presents that local register to the CSR RAM, avoiding
        // a long f_row/f_mask broadcast directly into the M20K address pins.
    end
    wire [15:0] f_mask_after = f_mask & ~lsb_clr_mask_f;

    // ------------------------------------------------------------------
    // Phase 4 plastic fetch FSM: pop -> pptr -> pmeta/pw -> merged delivery
    // ------------------------------------------------------------------
    typedef enum logic [2:0] {
        PL_IDLE,
        PL_POP_WAIT,
        PL_SCAN,
        PL_PTR_WAIT,
        PL_PTR_DATA,
        PL_EDGE_RD,
        PL_DELIV,
        PL_SEND
    } pl_fetch_st_t;

    pl_fetch_st_t      pl_st;
    logic [ROW_AW-1:0] pl_row;
    logic [15:0]       pl_mask;
    logic [14:0]       pl_p_base;
    logic [5:0]        pl_p_rem;
    // Capture the plastic RAM outputs before the delivery distributor.  PL_SEND
    // then uses these local registers, breaking the RAM-output -> sign/negate ->
    // deliv_w_r combinational path.
    logic [55:0]       pl_meta_q;
    logic [31:0]       pl_pw_q;

    // Lowest set bit priority encoder on 16-bit pl_mask
    logic [3:0]  lsb_lane_pl;
    logic [15:0] lsb_clr_mask_pl;
    always_comb begin
        lsb_lane_pl = 4'd0;
        if      (pl_mask[0])  lsb_lane_pl = 4'd0;
        else if (pl_mask[1])  lsb_lane_pl = 4'd1;
        else if (pl_mask[2])  lsb_lane_pl = 4'd2;
        else if (pl_mask[3])  lsb_lane_pl = 4'd3;
        else if (pl_mask[4])  lsb_lane_pl = 4'd4;
        else if (pl_mask[5])  lsb_lane_pl = 4'd5;
        else if (pl_mask[6])  lsb_lane_pl = 4'd6;
        else if (pl_mask[7])  lsb_lane_pl = 4'd7;
        else if (pl_mask[8])  lsb_lane_pl = 4'd8;
        else if (pl_mask[9])  lsb_lane_pl = 4'd9;
        else if (pl_mask[10]) lsb_lane_pl = 4'd10;
        else if (pl_mask[11]) lsb_lane_pl = 4'd11;
        else if (pl_mask[12]) lsb_lane_pl = 4'd12;
        else if (pl_mask[13]) lsb_lane_pl = 4'd13;
        else if (pl_mask[14]) lsb_lane_pl = 4'd14;
        else                  lsb_lane_pl = 4'd15;
        lsb_clr_mask_pl = 16'd1 << lsb_lane_pl;
    end

    // While the engine is idle, PW0_ADDR can read the live plastic table.
    // Normal run/LEARN traffic keeps the existing plastic-FSM address path.
    wire pw_host_debug = (st == ST_IDLE) && (pl_st == PL_IDLE) && !busy;

    // Plastic RAM read-address muxes.  pptr_ra_hold is captured in PL_SCAN;
    // PL_PTR_WAIT presents it to the RAM and PL_PTR_DATA consumes the result.
    always_comb begin
        // Hold pl_p_base through the capture and send states: a delivery that
        // waits for a busy lane must not let the RAM addresses drift to p_idx.
        pmeta_ra = (pl_st == PL_EDGE_RD || pl_st == PL_DELIV || pl_st == PL_SEND) ? pl_p_base : p_idx;
        pw_ra    = pw_host_debug ? host_pw0_ra :
                   ((pl_st == PL_EDGE_RD || pl_st == PL_DELIV || pl_st == PL_SEND) ? pl_p_base : p_idx);
        pw0_ra   = p_idx;
        dan_nid_ra = dan_idx;
        pw_we_c  = host_pw0_we_q || (st == ST_LEARN_WR) || (st == ST_FORGET_WR);
        pw_wa_c  = host_pw0_we_q ? host_pw0_idx_q : p_idx;
        pw_wd_c  = host_pw0_we_q ? host_pw0_wd_q : ((st == ST_LEARN_WR) ? {10'd0, lrn_w_next} : pw0_rd);
    end

    // ------------------------------------------------------------------
    // Plasticity pipelined datapath registers (mirrors fly_slice_engine.sv LEARN)
    // ------------------------------------------------------------------
    // Twelve 16-bit DAN counts sum to at most 786,420 (20 bits).
    // Keeping the accumulator at 20 bits avoids a long 32-bit carry chain.
    logic [19:0] dan_sum;
    logic [15:0] dan_cnt;
    wire  [19:0] dan_sum_add_c = dan_sum + {4'd0, dan_cnt};
    logic [14:0] p_idx;
    logic [3:0]  dan_idx;
    logic [55:0] lrn_meta;
    logic [17:0] dan_nid_live;
    logic [15:0] lrn_kc_cnt;
    logic [15:0] kc_cnt_live;
    logic [21:0] lrn_w0, lrn_wq;
    logic [31:0] m1_ll, m1_lh, m1_hl, m1_hh;
    logic [43:0] m2_0, m2_1, m2_2;
    logic [37:0] m3_a0b0, m3_a1b0, m3_a2b0, m3_a0b1, m3_a1b1, m3_a2b1;
    logic [63:0] lrn_p1, lrn_p2, lrn_p3_lo, lrn_p3_hi, lrn_p3;
    logic [21:0] lrn_w_min, lrn_w_clip, lrn_rec_diff;
    logic [21:0] lrn_w_next;
    // The weight hash is deliberately split into word-capture, addition and
    // ARX stages.  A RAM output otherwise feeds a 64-bit add/rotate/XOR chain
    // directly into weight_hash, which is too long at the slow corners.
    logic [63:0] hash_word_q, hash_sum_q;

    // Combinational plasticity helpers (pipelined across MUL1 -> CALC -> REC -> WR)
    wire [37:0] w_min_prod_c = ({16'd0, lrn_w0} * 38'd6554) + 38'd32768;
    wire [21:0] w_min_c      = w_min_prod_c[37:16];
    wire [63:0] dep_val_c    = (lrn_p3 + 64'h0000_0000_2000_0000) >> 30;
    wire [21:0] w_sub_c      = (!cfg_lesion && lrn_meta[55] && (dan_sum != 20'd0))
                               ? (({42'd0, lrn_wq} > dep_val_c) ? (lrn_wq - dep_val_c[21:0]) : 22'd0)
                               : lrn_wq;
    wire [21:0] w_clip_c     = (w_sub_c < lrn_w_min) ? lrn_w_min
                               : ((w_sub_c > lrn_w0) ? lrn_w0 : w_sub_c);
    wire [39:0] rec_prod_c   = ({18'd0, lrn_rec_diff} * {24'd0, cfg_lam_q}) + 40'd32768;
    wire [21:0] rec_val_c    = rec_prod_c[37:16];
    wire [21:0] w_next_c     = lrn_w_clip + rec_val_c;

    // Hash words are captured in LEARN_WR/FORGET_WR.  HASH_SUM then performs
    // the 64-bit addition and HASH_ARX performs the rotate/XOR update.
    wire [63:0] hash_arx_c = {hash_sum_q[50:0], hash_sum_q[63:51]}
                           ^ {17'd0, hash_sum_q[63:17]};

    // Plastic delivery from the captured RAM outputs (valid in PL_SEND).
    wire [3:0]         pl_lane_c  = pl_meta_q[3:0];
    wire [ROW_AW-1:0]  pl_row_c   = pl_meta_q[17:4];
    wire signed [24:0] pl_delta_c = pl_meta_q[54] ? -$signed(pl_pw_q[24:0]) : $signed(pl_pw_q[24:0]);

    // ------------------------------------------------------------------
    // 512-bit DDR3 Beat FIFO (credit-controlled: never overflows)
    // ------------------------------------------------------------------
    logic [BEAT_AW-1:0] beat_wr_ptr, beat_rd_ptr;
    logic [BEAT_AW:0]   beat_cnt;
    logic [BEAT_AW:0]   beats_in_flight;
    logic               beat_rd_en;
    wire  [511:0]       beat_rd_data;

    sdp_ram #(.W(512), .D(BEAT_FIFO_DEPTH)) u_beat_fifo (
        .clk(clk),
        .we(ddr_readdatavalid),
        .wa(beat_wr_ptr),
        .wd(ddr_readdata),
        .ra(beat_rd_ptr),
        .rd(beat_rd_data)
    );

    wire [3:0] next_burst = (f_rem_beats >= 10'd8) ? 4'd8 : f_rem_beats[3:0];
    wire [BEAT_AW+1:0] reserved_beats = {1'b0, beat_cnt} + {1'b0, beats_in_flight} + {{(BEAT_AW-2){1'b0}}, next_burst};
    wire can_issue_ddr = (reserved_beats <= (BEAT_FIFO_DEPTH - 8));

    // Registered Avalon-MM DDR3 read command interface (clean 200 MHz timing)
    wire ddr_cmd_fire = ddr_read && !ddr_waitrequest;

    // ------------------------------------------------------------------
    // 8-edge Half-Beat Bank Distributor (static edges; int13 shifted << 8)
    // ------------------------------------------------------------------
    logic         beat_rd_valid;
    logic         hi_valid;
    logic [255:0] hi_hold;

    logic [7:0]         hb_valid;
    logic [3:0]         hb_lane [0:7];
    logic [ROW_AW-1:0]  hb_row  [0:7];
    logic signed [24:0] hb_w    [0:7];

    // Register the priority-selected slots before the per-bank mux.  This
    // splits hb_lane -> priority -> bank mux -> delivery into two register
    // stages without changing the static-over-plastic arbitration rule.
    logic [7:0]         slot_fire_q;
    logic [3:0]         hb_lane_q [0:7];
    logic [ROW_AW-1:0]  hb_row_q  [0:7];
    logic signed [24:0] hb_w_q    [0:7];

    // Slot i fires iff valid and no earlier valid slot j < i targets the same bank
    logic [7:0] slot_fire;
    always_comb begin
        for (int i = 0; i < 8; i = i + 1) begin
            slot_fire[i] = hb_valid[i];
            for (int j = 0; j < i; j = j + 1) begin
                if (hb_valid[j] && (hb_lane[j] == hb_lane[i]))
                    slot_fire[i] = 1'b0;
            end
        end
    end

    // Per-bank 8:1 selector (at most one slot_fire[i] matches bank b)
    logic [15:0]        bank_v_c;
    logic [ROW_AW-1:0]  bank_row_c [0:15];
    logic signed [24:0] bank_w_c   [0:15];
    always_comb begin
        for (int b = 0; b < 16; b = b + 1) begin
            bank_v_c[b]   = 1'b0;
            bank_row_c[b] = '0;
            bank_w_c[b]   = 25'sd0;
            for (int i = 0; i < 8; i = i + 1) begin
                if (slot_fire_q[i] && (hb_lane_q[i] == b[3:0])) begin
                    bank_v_c[b]   = 1'b1;
                    bank_row_c[b] = hb_row_q[i];
                    bank_w_c[b]   = hb_w_q[i];
                end
            end
        end
    end

    // Plastic delivery merges into the same deliv_v_r register: static wins the
    // cycle, plastic waits in PL_SEND if its lane is already busy.
    wire pl_send_ready = (pl_st == PL_SEND) && !bank_v_c[pl_lane_c];

    wire hb_empty_next = ((hb_valid & ~slot_fire) == 8'd0);

    // Overall completion flags
    wire lif_all_done = lif_scan_done && (lane_pipe_active == 16'd0) && !lane_p7_v[0]
                      && !lane_pop_v[0] && !pop_pending;
    wire deliv_all_done = !pop_pending && (pop_cnt == 0)
                       && !pop_rd_en
                       && (f_st == F_IDLE)
                       && !ddr_read
                       && (beats_in_flight == 0)
                       && (beat_cnt == 0)
                       && !beat_rd_en
                       && !beat_rd_valid
                       && !hi_valid
                       && (hb_valid == 8'd0)
                       && (slot_fire_q == 8'd0)
                       && (deliv_v_r == 16'd0)
                       && (lane_deliv_active == 16'd0)
                       // On the final continuous step the plastic FIFO is
                       // intentionally not empty: those rows belong to the
                       // next step and are replayed before the next LIF scan.
                       // An active PL row still has to finish and return idle.
                       && ((pl_pop_cnt == 0) || last_continuous_step)
                       && !pl_pop_rd_en
                       && (pl_st == PL_IDLE);

    // ------------------------------------------------------------------
    // Sequential control, FIFOs, DDR3 fetch, plastic fetch & distributor
    // ------------------------------------------------------------------
    integer k;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= ST_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            run_after_clear <= 1'b0;
            clear_counts_after_state <= 1'b0;
            defer_plastic <= 1'b0;

            step_idx <= 32'd0;
            run_step_idx <= 32'd0;
            step_s1 <= 32'd0;
            ring_ptr <= 5'd0;
            bank_sel <= 1'b0;

            clr_idx <= '0;
            lif_row_cnt <= '0;
            lif_scan_done <= 1'b0;
            lif_issue_v <= 1'b0;
            lif_issue_row <= '0;
            row_h_acc <= 32'd0;
            lif_issue_h_base <= 32'd0;

            cycles <= 64'd0;
            total_spikes <= 64'd0;
            spike_hash <= HASH_INIT;
            weight_hash <= HASH_INIT;
            dan_sum <= 20'd0;
            dan_cnt <= 16'd0;
            dan_sum_last <= 32'd0;
            g_sat_cnt <= 32'd0;
            v_sat_cnt <= 32'd0;
            step_done <= 32'd0;
            ddr_beats <= 64'd0;
            lif_wait_cycles <= 32'd0;
            deliv_wait_cycles <= 32'd0;

            pop_wr_ptr <= '0; pop_rd_ptr <= '0; pop_cnt <= '0; pop_rd_en <= 1'b0;
            pop_pending <= 1'b0; pop_row_q <= '0; pop_mask_q <= 16'd0;
            pl_pop_wr_ptr <= '0; pl_pop_rd_ptr <= '0; pl_pop_cnt <= '0; pl_pop_rd_en <= 1'b0;
            pl_st <= PL_IDLE; pl_row <= '0; pl_mask <= 16'd0;
            pl_p_base <= 15'd0; pl_p_rem <= 6'd0;
            pl_meta_q <= 56'd0; pl_pw_q <= 32'd0;
            pptr_ra_hold <= '0;

            f_st <= F_IDLE; f_row <= '0; f_mask <= 16'd0;
            csr_ra_hold <= '0;
            f_base_beat <= 22'd0; f_rem_beats <= 10'd0;

            ddr_read <= 1'b0; ddr_address <= '0; ddr_burstcount <= 4'd0;
            beat_wr_ptr <= '0; beat_rd_ptr <= '0; beat_cnt <= '0;
            beats_in_flight <= '0; beat_rd_en <= 1'b0; beat_rd_valid <= 1'b0;
            hi_valid <= 1'b0; hi_hold <= 256'd0;
            hb_valid <= 8'd0;
            slot_fire_q <= 8'd0;
            for (k = 0; k < 8; k = k + 1) begin
                hb_lane[k] <= 4'd0; hb_row[k] <= '0; hb_w[k] <= 25'sd0;
                hb_lane_q[k] <= 4'd0; hb_row_q[k] <= '0; hb_w_q[k] <= 25'sd0;
            end
            deliv_v_r <= 16'd0;
            for (k = 0; k < 16; k = k + 1) begin
                deliv_row_r[k] <= '0; deliv_w_r[k] <= 25'sd0;
            end

            p_idx <= 15'd0;
            dan_idx <= 4'd0;
            lrn_meta <= 56'd0;
            dan_nid_live <= 18'd0;
            lrn_kc_cnt <= 16'd0;
            kc_cnt_live <= 16'd0;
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
            hash_word_q <= 64'd0;
            hash_sum_q  <= 64'd0;
        end else begin
            lif_issue_v <= 1'b0;
            pop_rd_en   <= 1'b0;
            pl_pop_rd_en <= 1'b0;
            beat_rd_en  <= 1'b0;

            if (busy) cycles <= cycles + 64'd1;

            // ---- Telemetry accumulation from registered p7 outputs ----
            if (lane_p7_v[0]) begin
                if (lane_p7_spk != 16'd0) begin
                    total_spikes <= total_spikes + {59'd0, popcount16(lane_p7_spk)};
                    spike_hash   <= h_next;
                end
                if (lane_p7_gsat != 16'd0)
                    g_sat_cnt <= g_sat_cnt + {27'd0, popcount16(lane_p7_gsat)};
                if (lane_p7_vsat != 16'd0)
                    v_sat_cnt <= v_sat_cnt + {27'd0, popcount16(lane_p7_vsat)};
            end

            // ---- Pop-Row FIFO pointers (static + plastic, identical pushes) ----
            if (st == ST_CLEAR_STATE) begin
                pop_wr_ptr <= '0; pop_rd_ptr <= '0; pop_cnt <= '0;
                pl_pop_wr_ptr <= '0; pl_pop_rd_ptr <= '0; pl_pop_cnt <= '0;
                pop_pending <= 1'b0; pop_row_q <= '0; pop_mask_q <= 16'd0;
            end else begin
                pop_pending <= lane_pop_v[0];
                if (lane_pop_v[0]) begin
                    pop_row_q  <= lane_pop_row[0];
                    pop_mask_q <= lane_pop_spk;
                end
                if (pop_push)  pop_wr_ptr <= pop_wr_ptr + 1'b1;
                if (pop_rd_en) pop_rd_ptr <= pop_rd_ptr + 1'b1;
                case ({pop_push, pop_rd_en})
                    2'b10: pop_cnt <= pop_cnt + 1'b1;
                    2'b01: pop_cnt <= pop_cnt - 1'b1;
                    default: ;
                endcase
                if (pop_push)  pl_pop_wr_ptr <= pl_pop_wr_ptr + 1'b1;
                if (pl_pop_rd_en) pl_pop_rd_ptr <= pl_pop_rd_ptr + 1'b1;
                case ({pop_push, pl_pop_rd_en})
                    2'b10: pl_pop_cnt <= pl_pop_cnt + 1'b1;
                    2'b01: pl_pop_cnt <= pl_pop_cnt - 1'b1;
                    default: ;
                endcase
            end

            // ---- Beat FIFO pointers & in-flight credit counter ----
            if (st == ST_CLEAR_STATE) begin
                beat_wr_ptr <= '0; beat_rd_ptr <= '0; beat_cnt <= '0;
                beats_in_flight <= '0;
            end else begin
                if (ddr_readdatavalid) begin
                    beat_wr_ptr <= beat_wr_ptr + 1'b1;
                    ddr_beats   <= ddr_beats + 64'd1;
                end
                if (beat_rd_en) beat_rd_ptr <= beat_rd_ptr + 1'b1;
                case ({ddr_readdatavalid, beat_rd_en})
                    2'b10: beat_cnt <= beat_cnt + 1'b1;
                    2'b01: beat_cnt <= beat_cnt - 1'b1;
                    default: ;
                endcase
                beats_in_flight <= beats_in_flight
                                 + (ddr_cmd_fire ? {{(BEAT_AW-3){1'b0}}, ddr_burstcount} : '0)
                                 - (ddr_readdatavalid ? {{BEAT_AW{1'b0}}, 1'b1} : '0);
            end

            // ---- CSR Scanner & DDR3 Read Command FSM ----
            if (ddr_cmd_fire) ddr_read <= 1'b0;

            case (f_st)
                F_IDLE: begin
                    if (pop_cnt != 0 && !pop_rd_en) begin
                        pop_rd_en <= 1'b1;
                        f_st      <= F_POP_WAIT;
                    end
                end
                F_POP_WAIT: begin
                    // pop_rd_en was asserted last cycle; pop_rd_data valid this cycle
                    // (u_pop_fifo sampled old pop_rd_ptr on the clock edge where
                    // pop_rd_en became 1 -> pop_rd_data holds the exact popped word).
                    f_row  <= pop_rd_data[POP_W-1:16];
                    f_mask <= pop_rd_data[15:0];
                    f_st   <= F_SCAN_MASK;
                end
                F_SCAN_MASK: begin
                    if (f_mask == 16'd0) begin
                        f_st <= F_IDLE;
                    end else begin
                        // Capture the selected row/lane locally.  The RAM sees
                        // this register in F_CSR_WAIT, one edge later, while
                        // f_mask remains unchanged until the read is consumed.
                        csr_ra_hold <= {f_row, lsb_lane_f};
                        f_st <= F_CSR_WAIT;
                    end
                end
                F_CSR_WAIT: begin
                    // The RAM sampled the selected address on the previous edge;
                    // hold the address for one more edge so csr_rd is stable here.
                    f_st <= F_ISSUE_DDR;
                end
                F_ISSUE_DDR: begin
                    // csr_rd valid this cycle (see F_SCAN_MASK/F_CSR_WAIT timing).
                    if (f_rem_beats == 10'd0) begin
                        if (csr_rd[31:22] == 10'd0) begin
                            f_mask <= f_mask_after;
                            f_st <= (f_mask_after == 16'd0) ? F_IDLE : F_SCAN_MASK;
                        end else begin
                            f_base_beat <= csr_rd[21:0];
                            f_rem_beats <= csr_rd[31:22];
                        end
                    end else if (!ddr_read && can_issue_ddr) begin
                        ddr_read       <= 1'b1;
                        ddr_address    <= {{(DDR_AW-22){1'b0}}, f_base_beat};
                        ddr_burstcount <= next_burst;
                        if (f_rem_beats <= 10'd8) begin
                            f_mask      <= f_mask_after;
                            f_rem_beats <= 10'd0;
                            f_st        <= (f_mask_after == 16'd0) ? F_IDLE : F_SCAN_MASK;
                        end else begin
                            f_base_beat <= f_base_beat + {18'd0, next_burst};
                            f_rem_beats <= f_rem_beats - {6'd0, next_burst};
                        end
                    end
                end
                default: f_st <= F_IDLE;
            endcase

            // ---- Phase 4 plastic fetch FSM ----
            case (pl_st)
                PL_IDLE: begin
                    if (pl_pop_cnt != 0 && !pl_pop_rd_en && !pl_boundary_hold) begin
                        pl_pop_rd_en <= 1'b1;
                        pl_st        <= PL_POP_WAIT;
                    end
                end
                PL_POP_WAIT: begin
                    // pl_pop_rd_data valid this cycle (same timing as pop FIFO)
                    pl_row  <= pl_pop_rd_data[POP_W-1:16];
                    pl_mask <= pl_pop_rd_data[15:0];
                    pl_st   <= PL_SCAN;
                end
                PL_SCAN: begin
                    if (pl_mask == 16'd0) begin
                        pl_st <= PL_IDLE;
                    end else begin
                        // Capture the pointer address before clearing the mask.
                        // PL_PTR_WAIT drives the held address into the RAM;
                        // PL_PTR_DATA below consumes the synchronous read data.
                        pptr_ra_hold <= {pl_row, lsb_lane_pl};
                        pl_mask <= pl_mask & ~lsb_clr_mask_pl;
                        pl_st   <= PL_PTR_WAIT;
                    end
                end
                PL_PTR_WAIT: begin
                    // The held pptr address was presented to the RAM on the
                    // previous edge; its read data is consumed in PL_PTR_DATA.
                    pl_st <= PL_PTR_DATA;
                end
                PL_PTR_DATA: begin
                    // pptr_rd valid this cycle
                    pl_p_base <= pptr_rd[14:0];
                    pl_p_rem  <= pptr_rd[20:15];
                    if (pptr_rd[20:15] == 6'd0) begin
                        pl_st <= (pl_mask == 16'd0) ? PL_IDLE : PL_SCAN;
                    end else begin
                        pl_st <= PL_EDGE_RD;
                    end
                end
                PL_EDGE_RD: begin
                    // pmeta_ra/pw_ra combinational from pl_p_base; rd valid next cycle
                    pl_st <= PL_DELIV;
                end
                PL_DELIV: begin
                    // pmeta_rd/pw_rd are valid here.  Capture them before the
                    // distributor; PL_SEND performs the actual merge next cycle.
                    pl_meta_q <= pmeta_rd;
                    pl_pw_q   <= pw_rd;
                    pl_st     <= PL_SEND;
                end

                PL_SEND: begin
                    // The registered metadata/weight drive the delivery muxes.
                    // If a static edge owns this lane this cycle, wait and retry.
                    if (pl_send_ready) begin
                        if (pl_p_rem > 6'd1) begin
                            pl_p_base <= pl_p_base + 15'd1;
                            pl_p_rem  <= pl_p_rem - 6'd1;
                            pl_st     <= PL_EDGE_RD;
                        end else begin
                            pl_st <= (pl_mask == 16'd0) ? PL_IDLE : PL_SCAN;
                        end
                    end
                end
                default: pl_st <= PL_IDLE;
            endcase

            // ---- 8-edge Half-Beat Bank Distributor ----
            // Capture the priority-selected slots first.  The bank mux below
            // consumes these q registers on the following cycle.
            slot_fire_q <= slot_fire;
            for (k = 0; k < 8; k = k + 1) begin
                hb_lane_q[k] <= hb_lane[k];
                hb_row_q[k]  <= hb_row[k];
                hb_w_q[k]    <= hb_w[k];
            end
            // Stage registered lane delivery commands from the selected slots
            deliv_v_r <= bank_v_c;
            for (k = 0; k < 16; k = k + 1) begin
                deliv_row_r[k] <= bank_row_c[k];
                deliv_w_r[k]   <= bank_w_c[k];
            end
            // Plastic delivery override (later nonblocking assignment wins for that lane)
            if (pl_send_ready) begin
                deliv_v_r[pl_lane_c] <= 1'b1;
                deliv_row_r[pl_lane_c] <= pl_row_c;
                deliv_w_r[pl_lane_c]   <= pl_delta_c;
            end

            // Track 1-cycle synchronous read from u_beat_fifo
            beat_rd_valid <= beat_rd_en;

            if (st == ST_CLEAR_STATE) begin
                hb_valid <= 8'd0;
                slot_fire_q <= 8'd0;
                deliv_v_r <= 16'd0;
                hi_valid <= 1'b0;
                beat_rd_valid <= 1'b0;
            end else begin
                if (beat_rd_valid) begin
                    // Unpack low 8 edges into hb, save high 8 edges in hi_hold
                    for (k = 0; k < 8; k = k + 1) begin
                        hb_valid[k] <= beat_rd_data[32*k + 31];
                        hb_w[k]     <= $signed({{4{beat_rd_data[32*k + 30]}}, beat_rd_data[32*k + 18 +: 13], 8'd0});
                        hb_row[k]   <= beat_rd_data[32*k + 4  +: ROW_AW];
                        hb_lane[k]  <= beat_rd_data[32*k + 0  +: 4];
                    end
                    hi_hold  <= beat_rd_data[511:256];
                    hi_valid <= 1'b1;
                end else if (hb_empty_next && hi_valid) begin
                    // Load high 8 edges into hb
                    for (k = 0; k < 8; k = k + 1) begin
                        hb_valid[k] <= hi_hold[32*k + 31];
                        hb_w[k]     <= $signed({{4{hi_hold[32*k + 30]}}, hi_hold[32*k + 18 +: 13], 8'd0});
                        hb_row[k]   <= hi_hold[32*k + 4  +: ROW_AW];
                        hb_lane[k]  <= hi_hold[32*k + 0  +: 4];
                    end
                    hi_valid <= 1'b0;
                end else begin
                    hb_valid <= hb_valid & ~slot_fire;
                    // Request next 512-bit beat from beat_fifo when hb will be empty and hi is empty
                    if (hb_empty_next && !hi_valid && !beat_rd_en && !beat_rd_valid && (beat_cnt != 0)) begin
                        beat_rd_en <= 1'b1;
                    end
                end
            end

            // ---- Top-level Step / Reset / LEARN / FORGET FSM ----
            case (st)
                ST_IDLE: begin
                    busy <= 1'b0;
                    if (cmd_reset_state) begin
                        busy <= 1'b1; done <= 1'b0;
                        cycles <= 64'd0;
                        clr_idx <= '0;
                        run_after_clear <= 1'b0;
                        clear_counts_after_state <= 1'b0;
                        ring_ptr <= 5'd0;
                        bank_sel <= 1'b0;
                        st <= ST_CLEAR_STATE;
                    end else if (cmd_clear_counts) begin
                        busy <= 1'b1; done <= 1'b0;
                        cycles <= 64'd0;
                        clr_idx <= '0;
                        run_after_clear <= 1'b0;
                        st <= ST_CLEAR_COUNTS;
                    end else if (cmd_learn) begin
                        busy <= 1'b1; done <= 1'b0;
                        cycles <= 64'd0;
                        dan_sum <= 20'd0;
                        dan_idx <= 4'd0;
                        weight_hash <= HASH_INIT;
                        if (cfg_n_plastic == 15'd0) begin
                            busy <= 1'b0; done <= 1'b1;
                        end else begin
                            st <= ST_LEARN_DAN_RD;
                        end
                    end else if (cmd_forget) begin
                        busy <= 1'b1; done <= 1'b0;
                        cycles <= 64'd0;
                        p_idx <= 15'd0;
                        weight_hash <= HASH_INIT;
                        if (cfg_n_plastic == 15'd0) begin
                            busy <= 1'b0; done <= 1'b1;
                        end else begin
                            st <= ST_FORGET_RD;
                        end
                    end else if (cmd_run) begin
                        busy <= 1'b1; done <= 1'b0;
                        cycles <= 64'd0;
                        run_step_idx <= 32'd0;
                        step_done <= 32'd0;
                        // Legacy commands retain their original per-run telemetry
                        // reset.  Continuous mode resets it only at life start.
                        if (!cfg_flags[4] || cfg_flags[0]) begin
                            total_spikes <= 64'd0;
                            spike_hash <= HASH_INIT;
                            g_sat_cnt <= 32'd0;
                            v_sat_cnt <= 32'd0;
                            ddr_beats <= 64'd0;
                            lif_wait_cycles <= 32'd0;
                            deliv_wait_cycles <= 32'd0;
                            step_idx <= 32'd0;
                            step_s1 <= 32'd0;
                        end
                        // step_s1 already names the next absolute step after a
                        // completed run, so continuation starts its RNG here.
                        if (cfg_flags[4] && !cfg_flags[0])
                            row_h_acc <= cfg_seed + step_s1;
                        else
                            row_h_acc <= cfg_seed;
                        if (cfg_flags[0]) begin
                            clr_idx <= '0;
                            ring_ptr <= 5'd0;
                            bank_sel <= 1'b0;
                            run_after_clear <= 1'b1;
                            clear_counts_after_state <= cfg_flags[1];
                            st <= ST_CLEAR_STATE;
                        end else if (cfg_flags[1]) begin
                            clr_idx <= '0;
                            run_after_clear <= 1'b1;
                            st <= ST_CLEAR_COUNTS;
                        end else if (cfg_n_steps == 32'd0) begin
                            busy <= 1'b0; done <= 1'b1;
                            st <= ST_IDLE;
                        end else begin
                            lif_row_cnt   <= '0;
                            lif_scan_done <= 1'b0;
                            st            <= defer_plastic ? ST_PLASTIC_DRAIN : ST_STEP_ACTIVE;
                            // Replay deliveries must land in the bank the next
                            // LIF scan reads, not in the following bank.
                            if (defer_plastic) bank_sel <= ~bank_sel;
                        end
                    end
                end

                ST_CLEAR_STATE: begin
                    // A reset discards deferred rows with the living state.
                    defer_plastic <= 1'b0;
                    if (clr_idx + 1'b1 >= n_rows_eff[ROW_AW:0]) begin
                        if (clear_counts_after_state) begin
                            clear_counts_after_state <= 1'b0;
                            clr_idx <= '0;
                            st <= ST_CLEAR_COUNTS;
                        end else if (run_after_clear) begin
                            run_after_clear <= 1'b0;
                            if (cfg_n_steps == 32'd0) begin
                                busy <= 1'b0; done <= 1'b1; st <= ST_IDLE;
                            end else begin
                                lif_row_cnt   <= '0;
                                lif_scan_done <= 1'b0;
                                    st            <= ST_STEP_ACTIVE;
                            end
                        end else begin
                            busy <= 1'b0; done <= 1'b1; st <= ST_IDLE;
                        end
                    end else begin
                        clr_idx <= clr_idx + 1'b1;
                    end
                end

                ST_CLEAR_COUNTS: begin
                    if (clr_idx + 1'b1 >= n_rows_eff[ROW_AW:0]) begin
                        if (run_after_clear) begin
                            run_after_clear <= 1'b0;
                            if (cfg_n_steps == 32'd0) begin
                                busy <= 1'b0; done <= 1'b1; st <= ST_IDLE;
                            end else begin
                                lif_row_cnt   <= '0;
                                lif_scan_done <= 1'b0;
                                st            <= defer_plastic ? ST_PLASTIC_DRAIN : ST_STEP_ACTIVE;
                                // Replay deliveries must land in the bank the next
                                // LIF scan reads, not in the following bank.
                                if (defer_plastic) bank_sel <= ~bank_sel;
                            end
                        end else begin
                            busy <= 1'b0; done <= 1'b1; st <= ST_IDLE;
                        end
                    end else begin
                        clr_idx <= clr_idx + 1'b1;
                    end
                end

                ST_STEP_ACTIVE: begin
                    // The final continuous step may fill the deferred plastic
                    // FIFO; its enlarged backing store holds the whole sweep.
                    if (!lif_scan_done && !pop_afull
                        && (!pl_pop_afull || last_continuous_step)) begin
                        lif_issue_v      <= 1'b1;
                        lif_issue_row    <= lif_row_cnt[ROW_AW-1:0];
                        lif_issue_h_base <= row_h_acc;
                        row_h_acc        <= row_h_acc + RNG_S2_X16;
                        if (lif_row_cnt + 1'b1 >= n_rows_eff[ROW_AW:0]) begin
                            lif_scan_done <= 1'b1;
                            st            <= ST_STEP_BARRIER;
                        end else begin
                            lif_row_cnt <= lif_row_cnt + 1'b1;
                        end
                    end
                end

                ST_STEP_BARRIER: begin
                    if (lif_all_done && !deliv_all_done)
                        lif_wait_cycles <= lif_wait_cycles + 32'd1;
                    else if (!lif_all_done && deliv_all_done)
                        deliv_wait_cycles <= deliv_wait_cycles + 32'd1;

                    if (lif_all_done && deliv_all_done)
                        st <= ST_STEP_FINISH;
                end

                // Finish the step one cycle after the drain condition.  In
                // particular, do not route the delivery-pipeline valid signals
                // combinationally through deliv_all_done to ring_ptr's enable:
                // that was a long d1_v -> ring_ptr setup path.
                ST_STEP_FINISH: begin
                    bank_sel     <= ~bank_sel;
                    ring_ptr     <= next_ring_ptr;
                    step_done    <= run_step_idx + 32'd1;
                    run_step_idx <= run_step_idx + 32'd1;
                    // Advance the absolute counters even on the final step;
                    // the next continuous run must start at step N, not N-1.
                    step_idx <= step_idx + 32'd1;
                    step_s1  <= step_s1 + RNG_S1;
                    if (run_step_idx + 32'd1 >= cfg_n_steps) begin
                        // Keep the next step's plastic arrivals pending across
                        // the host boundary.  A reset run clears them below;
                        // a continuation replays them in ST_PLASTIC_DRAIN.
                        defer_plastic <= cfg_flags[4];
                        busy <= 1'b0;
                        done <= 1'b1;
                        st   <= ST_IDLE;
                    end else begin
                        lif_row_cnt   <= '0;
                        lif_scan_done <= 1'b0;
                        row_h_acc     <= cfg_seed + step_s1 + RNG_S1;
                        st            <= ST_STEP_ACTIVE;
                    end
                end

                // Replay rows deferred by the preceding continuous run before
                // issuing the first LIF row of this run.  Static deliveries
                // were already drained at the old barrier; the plastic FSM
                // now consumes its saved rows with the current weight table.
                ST_PLASTIC_DRAIN: begin
                    if (deliv_all_done && (lane_pipe_active == 16'd0)
                        && !lane_p7_v[0] && !lane_pop_v[0]) begin
                        // Restore the bank used by the upcoming LIF scan after
                        // the reversed-bank replay deliveries have completed.
                        bank_sel      <= ~bank_sel;
                        defer_plastic <= 1'b0;
                        lif_row_cnt   <= '0;
                        lif_scan_done <= 1'b0;
                        st            <= ST_STEP_ACTIVE;
                    end
                end

                // ---- Phase 4 LEARN: DAN-count sum over the 12 PPL1 punish DANs ----
                ST_LEARN_DAN_RD: begin
                    st <= ST_LEARN_DAN_LATCH;
                end

                ST_LEARN_DAN_LATCH: begin
                    // Save the DAN id before using it as the count RAM address.
                    dan_nid_live <= dan_nid_rd;
                    st <= ST_LEARN_DAN_ADDR;
                end

                ST_LEARN_DAN_ADDR: begin
                    // The registered DAN id drives the count RAM for one cycle.
                    st <= ST_LEARN_DAN_ACC;
                end

                ST_LEARN_DAN_ACC: begin
                    // Register the RAM count before the 20-bit accumulation.
                    // This keeps the count-RAM output/mux/adder path out of
                    // the dan_sum register's setup path.
                    dan_cnt <= lane_host_cnt[dan_nid_live[3:0]];
                    st <= ST_LEARN_DAN_SUM;
                end

                ST_LEARN_DAN_SUM: begin
                    if (dan_idx + 4'd1 >= 4'd12) begin
                        dan_sum_last <= {12'd0, dan_sum_add_c};
                        dan_sum      <= dan_sum_add_c;
                        p_idx <= 15'd0;
                        st <= ST_LEARN_EDGE_RD;
                    end else begin
                        dan_sum <= dan_sum_add_c;
                        dan_idx <= dan_idx + 4'd1;
                        st <= ST_LEARN_DAN_RD;
                    end
                end

                ST_LEARN_EDGE_RD: begin
                    // pmeta_ra/pw0_ra/pw_ra = p_idx; rd valid next cycle
                    st <= ST_LEARN_KC_WAIT;
                end

                ST_LEARN_KC_WAIT: begin
                    // pmeta_rd/pw0_rd/pw_rd valid.  Register the metadata
                    // before it is used to address the count RAM.
                    lrn_meta <= pmeta_rd;
                    lrn_w0   <= pw0_rd[21:0];
                    lrn_wq   <= pw_rd[21:0];
                    st <= ST_LEARN_KC_ADDR;
                end

                ST_LEARN_KC_ADDR: begin
                    // Registered lrn_meta now drives the count RAM address.
                    st <= ST_LEARN_KC_LATCH;
                end

                ST_LEARN_KC_LATCH: begin
                    // First register the count-RAM output, then register the
                    // value used by the multiplier in the following state.
                    kc_cnt_live <= lane_host_cnt[learn_kc_nid_live[3:0]];
                    lrn_w_min  <= w_min_c;
                    st <= ST_LEARN_KC_ACC;
                end

                ST_LEARN_KC_ACC: begin
                    lrn_kc_cnt <= kc_cnt_live;
                    st <= ST_LEARN_MUL1A;
                end

                ST_LEARN_MUL1A: begin
                    // lrn_kc_cnt is 16-bit: only the low partials are nonzero
                    m1_ll <= {16'd0, lrn_kc_cnt} * {16'd0, dan_sum[15:0]};
                    m1_lh <= {16'd0, lrn_kc_cnt} * {28'd0, dan_sum[19:16]};
                    m1_hl <= 32'd0;
                    m1_hh <= 32'd0;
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
                    lrn_w_clip <= w_clip_c;
                    st <= ST_LEARN_RECDIFF;
                end

                ST_LEARN_RECDIFF: begin
                    // Use the registered clipped weight here.  Combining this
                    // subtraction with w_clip_c made the recovery path too long.
                    lrn_rec_diff <= lrn_w0 - lrn_w_clip;
                    st <= ST_LEARN_REC;
                end

                ST_LEARN_REC: begin
                    lrn_w_next <= w_next_c;
                    st <= ST_LEARN_WR;
                end

                ST_LEARN_WR: begin
                    // lrn_w_next was registered in ST_LEARN_REC.  Capture the
                    // hash word here; the RAM write also happens on this edge.
                    hash_word_q <= {27'd0, p_idx[14:0], lrn_w_next} ^ HASH_K;
                    st <= ST_LEARN_HASH_SUM;
                end

                ST_LEARN_HASH_SUM: begin
                    hash_sum_q <= weight_hash + hash_word_q;
                    st <= ST_LEARN_HASH_ARX;
                end

                ST_LEARN_HASH_ARX: begin
                    weight_hash <= hash_arx_c;
                    if (p_idx + 15'd1 >= cfg_n_plastic) begin
                        busy <= 1'b0; done <= 1'b1; st <= ST_IDLE;
                    end else begin
                        p_idx <= p_idx + 15'd1;
                        st <= ST_LEARN_EDGE_RD;
                    end
                end

                ST_FORGET_RD: begin
                    // pw0_ra = p_idx; pw0_rd valid next cycle
                    st <= ST_FORGET_WR;
                end

                ST_FORGET_WR: begin
                    // pw0_rd is the baseline weight used for recovery.  Capture
                    // it before the hash addition, just as LEARN captures its
                    // already-registered next weight.
                    hash_word_q <= {27'd0, p_idx[14:0], pw0_rd[21:0]} ^ HASH_K;
                    st <= ST_FORGET_HASH_SUM;
                end

                ST_FORGET_HASH_SUM: begin
                    hash_sum_q <= weight_hash + hash_word_q;
                    st <= ST_FORGET_HASH_ARX;
                end

                ST_FORGET_HASH_ARX: begin
                    weight_hash <= hash_arx_c;
                    if (p_idx + 15'd1 >= cfg_n_plastic) begin
                        busy <= 1'b0; done <= 1'b1; st <= ST_IDLE;
                    end else begin
                        p_idx <= p_idx + 15'd1;
                        st <= ST_FORGET_RD;
                    end
                end

                default: st <= ST_IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
