// Single neuron lane of the 16-lane Stratix V whole-brain spiking engine.
// Implements the exact Phase 1/2 fixed-point v24f12_g24f8_rnd LIF datapath
// (24-bit membrane/conductance, bit-identical to sim/fixed_point_model.py),
// 8-stage pipelined Murmur3 counter RNG (fly_rng), 18-step binary spike delay ring,
// double-buffered 25-bit signed postsynaptic accumulators with 1-cycle hazard-free
// RMW forwarding, and 16-bit per-neuron spike counters.
`default_nettype none
module fly_brain_lane #(
    parameter int LANE_ID     = 0,
    parameter int PER_LANE    = 8704,
    parameter int ROW_AW      = (PER_LANE <= 1) ? 1 : $clog2(PER_LANE),
    parameter int DELAY_STEPS = 18
) (
    input  wire                clk,
    input  wire                rst_n,

    // Configuration
    input  wire [17:0]         cfg_n_neurons,
    input  wire [23:0]         cfg_uniform_prob,
    input  wire                cfg_uniform_add,    // 0: replace LIF (FixedPointBrainCPU exact), 1: OR with LIF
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

    // Step control
    input  wire                bank_sel,           // 0: LIF uses acc0 & deliv writes acc1; 1: swapped
    input  wire [4:0]          ring_ptr,           // 0..17 current step slot (write new spike)
    input  wire [4:0]          next_ring_ptr,      // (ring_ptr+1)%18 slot (pop for step t+1 delivery)

    // Clear / reset control
    input  wire                clr_state_we,       // clear v, g, r, acc0, acc1, delay_ring
    input  wire                clr_cnt_we,         // clear cnt
    input  wire [ROW_AW-1:0]   clr_row,

    // Host stimulus-group write & spike-count read (engine idle)
    input  wire                host_stim_we,
    input  wire [ROW_AW-1:0]   host_stim_row,
    input  wire [4:0]          host_stim_grp,
    input  wire [ROW_AW-1:0]   host_cnt_ra,
    output wire [15:0]         host_cnt_rd,

    // LIF pipeline issue (synchronized across all 16 lanes)
    input  wire                lif_issue_v,
    input  wire [ROW_AW-1:0]   lif_issue_row,
    input  wire [31:0]         lif_issue_h_base,   // cfg_seed + step*S1 + row*16*S2

    // Synaptic delivery port (from 8-edge distributor into acc[~bank_sel])
    input  wire                deliv_v,
    input  wire [ROW_AW-1:0]   deliv_row,
    input  wire signed [24:0]  deliv_w,            // g-scale Q.8 delta (static int13 << 8, plastic signed w_q)

    // Phase 4 LEARN: spike-count read broadcast from engine (DAN/KC counts)
    input  wire                learn_cnt_en,
    input  wire [ROW_AW-1:0]   learn_cnt_ra,

    // Outputs back to top engine
    output logic               pop_v,              // valid at p1
    output logic [ROW_AW-1:0]  pop_row,
    output logic               pop_spk,            // neuron spiked 17 steps ago -> deliver for t+1
    output logic               p7_v_out,
    output logic [ROW_AW-1:0]  p7_row_out,
    output logic               p7_spk_out,
    output logic               p7_gsat_out,
    output logic               p7_vsat_out,
    output wire                pipe_active,
    output wire                deliv_pipe_active
);
    // Exact v24f12_g24f8_rnd hardware constants (bit-identical to Phase 1/2)
    localparam logic signed [23:0] V_MIN     =  24'sh800000;
    localparam logic signed [23:0] V_MAX     =  24'sd8388607;
    localparam logic signed [23:0] G_MIN     =  24'sh800000;
    localparam logic signed [23:0] G_MAX     =  24'sd8388607;
    localparam logic signed [23:0] V_TH_Q    =  24'sd104262;
    localparam logic signed [17:0] GAIN_Q    =  18'sd327;
    localparam logic signed [17:0] DECAY_S_Q =  18'sd64238;
    localparam logic [4:0]         REFR_INIT =  5'd21;
    localparam logic [31:0]        LANE_OFFS =  LANE_ID * 32'h85EBCA77;

    // ------------------------------------------------------------------
    // Local M20K RAMs
    // ------------------------------------------------------------------
    logic              vr_we, g_we, delay_we, cnt_we;
    logic [ROW_AW-1:0] vr_wa, g_wa, delay_wa, cnt_wa;
    logic [28:0]       vr_wd;
    logic [23:0]       g_wd;
    logic [17:0]       delay_wd;
    logic [15:0]       cnt_wd;

    wire [28:0] vr_rd;
    wire [23:0] g_rd;
    wire [4:0]  stim_rd;
    wire [17:0] delay_rd;
    wire [15:0] cnt_rd;

    logic [ROW_AW-1:0] cnt_ra;

    // Keep the LIF issue bundle local to this lane.  The engine broadcasts a
    // row to every lane, but a single high-fanout net also feeds every chunk of
    // every state RAM.  Registering the bundle here gives each RAM a short,
    // local address route; the valid pipeline preserves one-issue-per-cycle
    // throughput while adding only one cycle of initial latency.
    logic               lif_issue_v_q;
    (* max_fanout = 1 *) logic [ROW_AW-1:0] lif_issue_row_q;
    logic [31:0]        lif_issue_h_base_q;

    sdp_ram #(.W(29), .D(PER_LANE)) u_vr_ram (
        .clk(clk), .we(vr_we), .wa(vr_wa), .wd(vr_wd),
        .ra(lif_issue_row_q), .rd(vr_rd)
    );
    sdp_ram #(.W(24), .D(PER_LANE)) u_g_ram (
        .clk(clk), .we(g_we), .wa(g_wa), .wd(g_wd),
        .ra(lif_issue_row_q), .rd(g_rd)
    );
    sdp_ram #(.W(5), .D(PER_LANE)) u_stim_ram (
        .clk(clk), .we(host_stim_we), .wa(host_stim_row), .wd(host_stim_grp),
        .ra(lif_issue_row_q), .rd(stim_rd)
    );
    sdp_ram #(.W(18), .D(PER_LANE)) u_delay_ram (
        .clk(clk), .we(delay_we), .wa(delay_wa), .wd(delay_wd),
        .ra(lif_issue_row_q), .rd(delay_rd)
    );
    sdp_ram #(.W(16), .D(PER_LANE)) u_cnt_ram (
        .clk(clk), .we(cnt_we), .wa(cnt_wa), .wd(cnt_wd),
        .ra(cnt_ra), .rd(cnt_rd)
    );
    assign host_cnt_rd = cnt_rd;

    // Double-buffered signed 25-bit accumulators (acc0 / acc1)
    logic              acc0_we, acc1_we;
    logic [ROW_AW-1:0] acc0_wa, acc1_wa, acc0_ra, acc1_ra;
    logic [24:0]       acc0_wd, acc1_wd;
    wire  [24:0]       acc0_rd, acc1_rd;

    sdp_ram #(.W(25), .D(PER_LANE)) u_acc0_ram (
        .clk(clk), .we(acc0_we), .wa(acc0_wa), .wd(acc0_wd),
        .ra(acc0_ra), .rd(acc0_rd)
    );
    sdp_ram #(.W(25), .D(PER_LANE)) u_acc1_ram (
        .clk(clk), .we(acc1_we), .wa(acc1_wa), .wd(acc1_wd),
        .ra(acc1_ra), .rd(acc1_rd)
    );

    // ------------------------------------------------------------------
    // Pipelined 1-cycle-per-edge delivery RMW with write-to-read bypass
    // ------------------------------------------------------------------
    logic              d1_v, d2_v, d3_v;
    logic [ROW_AW-1:0] d1_row, d2_row, d3_row;
    logic signed [24:0] d1_w;
    logic signed [24:0] d2_sum, d3_sum;

    // Delivery inputs are registered in the same local lane.  This keeps the
    // engine's per-lane delivery row/data nets off the accumulator RAM input
    // registers and makes the RMW read address local to the RAM as well.
    logic               deliv_v_q;
    (* max_fanout = 1 *) logic [ROW_AW-1:0] deliv_row_q;
    logic signed [24:0] deliv_w_q;

    wire signed [24:0] deliv_acc_rd = bank_sel ? $signed(acc0_rd) : $signed(acc1_rd);
    // The accumulator write is one stage behind the arithmetic.  Consequently
    // a read can coincide with the write from d3, while d2 is still pending.
    // Forward from the most recent matching prior delivery in either stage.
    wire               deliv_fwd2   = d2_v && (d2_row == d1_row);
    wire               deliv_fwd3   = d3_v && (d3_row == d1_row);
    wire signed [24:0] deliv_base   = deliv_fwd2 ? d2_sum :
                                      (deliv_fwd3 ? d3_sum : deliv_acc_rd);
    wire signed [24:0] deliv_delta  = d1_w; // already g-scale Q.8 (engine shifts static int13 << 8)
    wire signed [24:0] deliv_next   = deliv_base + deliv_delta;

    assign deliv_pipe_active = deliv_v || deliv_v_q || d1_v || d2_v || d3_v;

    // ------------------------------------------------------------------
    // 8-stage pipelined Murmur3 counter RNG (aligned with p7)
    // ------------------------------------------------------------------
    wire [31:0] rng_h_in = lif_issue_h_base_q + LANE_OFFS;
    wire        rng_v;
    wire [23:0] rng_u24;

    fly_rng u_rng (
        .clk(clk), .rst_n(rst_n),
        .valid_in(lif_issue_v_q),
        .h_in(rng_h_in),
        .valid_out(rng_v),
        .u24(rng_u24)
    );

    // ------------------------------------------------------------------
    // 8-stage LIF arithmetic pipeline (exact Phase 2 structure)
    // ------------------------------------------------------------------
    logic              p0_v, p1_v, p2_v, p3_v, p4_v, p5_v, p6_v, p7_v;
    logic [ROW_AW-1:0] p0_row, p1_row, p2_row, p3_row, p4_row, p5_row, p6_row, p7_row;
    // Carry the range decision with the row through the LIF pipeline.  This
    // keeps cfg_n_neurons out of the final p7 RAM-write data path.
    logic              p1_in_range, p2_in_range, p3_in_range, p4_in_range;
    logic              p5_in_range, p6_in_range, p7_in_range;

    logic signed [23:0] p1_v_old, p1_g_old;
    logic signed [24:0] p1_acc;
    logic [4:0]         p1_r;
    logic [4:0]         p1_stim_grp;
    logic [15:0]        p1_cnt;
    logic [17:0]        p1_delay;

    logic signed [23:0] p2_v_old, p2_g_sum;
    logic [4:0]         p2_r;
    logic [23:0]        p2_prob;
    logic               p2_is_stim;
    logic [15:0]        p2_cnt;
    logic [17:0]        p2_delay;
    logic               p2_gsat;

    logic signed [23:0] p3_v_old;
    logic signed [45:0] p3_prod_v;
    logic signed [41:0] p3_prod_g;
    logic [4:0]         p3_r;
    logic [23:0]        p3_prob;
    logic               p3_is_stim;
    logic [15:0]        p3_cnt;
    logic [17:0]        p3_delay;
    logic               p3_gsat;

    logic signed [23:0] p4_vn, p4_g_next;
    logic [4:0]         p4_r;
    logic [23:0]        p4_prob;
    logic               p4_is_stim;
    logic [15:0]        p4_cnt;
    logic [17:0]        p4_delay;
    logic               p4_gsat, p4_vsat;

    logic signed [23:0] p5_vn, p5_g_next;
    logic [4:0]         p5_r;
    logic [23:0]        p5_prob;
    logic               p5_is_stim;
    logic [15:0]        p5_cnt;
    logic [17:0]        p5_delay;
    logic               p5_gsat, p5_vsat;

    logic signed [23:0] p6_vn, p6_g_next;
    logic [4:0]         p6_r;
    logic [23:0]        p6_prob;
    logic               p6_is_stim;
    logic [15:0]        p6_cnt;
    logic [17:0]        p6_delay;
    logic               p6_gsat, p6_vsat;

    logic signed [23:0] p7_vn, p7_g_next;
    logic [4:0]         p7_r;
    logic [23:0]        p7_prob;
    logic               p7_is_stim;
    logic [15:0]        p7_cnt;
    logic [17:0]        p7_delay;
    logic [17:0]        p7_delay_wd;
    // Registered writeback values let all state-RAM writes use p7_v_out.
    // This removes the p7 arithmetic/RNG logic from the RAM input registers.
    logic [28:0]        p7_vr_wd;
    logic [23:0]        p7_g_wd;
    logic [15:0]        p7_cnt_wd;
    logic               p7_spk_wr;
    logic               p7_gsat, p7_vsat;

    // Stage 1 -> 2 combinational: g + acc saturation & stimulus prob lookup
    wire signed [25:0] g_max_ext = $signed({{2{G_MAX[23]}}, G_MAX});
    wire signed [25:0] g_min_ext = $signed({{2{G_MIN[23]}}, G_MIN});
    wire signed [25:0] g_sum_raw = $signed({{2{p1_g_old[23]}}, p1_g_old})
                                 + $signed({{1{p1_acc[24]}}, p1_acc});
    wire               g_sum_hi  = (g_sum_raw > g_max_ext);
    wire               g_sum_lo  = (g_sum_raw < g_min_ext);
    wire signed [23:0] g_sum_sat = g_sum_hi ? G_MAX : (g_sum_lo ? G_MIN : g_sum_raw[23:0]);

    logic [23:0] grp_prob_c;
    always_comb begin
        case (p1_stim_grp)
            5'd0:  grp_prob_c = cfg_stim_prob_0;
            5'd1:  grp_prob_c = cfg_stim_prob_1;
            5'd2:  grp_prob_c = cfg_stim_prob_2;
            5'd3:  grp_prob_c = cfg_stim_prob_3;
            5'd4:  grp_prob_c = cfg_stim_prob_4;
            5'd5:  grp_prob_c = cfg_stim_prob_5;
            5'd6:  grp_prob_c = cfg_stim_prob_6;
            5'd7:  grp_prob_c = cfg_stim_prob_7;
            5'd8:  grp_prob_c = cfg_stim_prob_8;
            5'd9:  grp_prob_c = cfg_stim_prob_9;
            5'd10: grp_prob_c = cfg_stim_prob_10;
            5'd11: grp_prob_c = cfg_stim_prob_11;
            5'd12: grp_prob_c = cfg_stim_prob_12;
            5'd13: grp_prob_c = cfg_stim_prob_13;
            5'd14: grp_prob_c = cfg_stim_prob_14;
            5'd15: grp_prob_c = cfg_stim_prob_15;
            5'd16: grp_prob_c = cfg_stim_prob_16;
            5'd17: grp_prob_c = cfg_stim_prob_17;
            5'd18: grp_prob_c = cfg_stim_prob_18;
            5'd19: grp_prob_c = cfg_stim_prob_19;
            5'd20: grp_prob_c = cfg_stim_prob_20;
            5'd21: grp_prob_c = cfg_stim_prob_21;
            5'd22: grp_prob_c = cfg_stim_prob_22;
            5'd23: grp_prob_c = cfg_stim_prob_23;
            5'd24: grp_prob_c = cfg_stim_prob_24;
            5'd25: grp_prob_c = cfg_stim_prob_25;
            5'd26: grp_prob_c = cfg_stim_prob_26;
            5'd27: grp_prob_c = cfg_stim_prob_27;
            5'd28: grp_prob_c = cfg_stim_prob_28;
            5'd29: grp_prob_c = cfg_stim_prob_29;
            5'd30: grp_prob_c = cfg_stim_prob_30;
            5'd31: grp_prob_c = cfg_stim_prob_31;
            default: grp_prob_c = 24'd0;
        endcase
    end
    wire        use_unif_c = (cfg_uniform_prob != 24'd0);
    wire [23:0] prob_s1    = use_unif_c ? cfg_uniform_prob : grp_prob_c;
    // is_stim suppresses LIF threshold firing when true (exact FixedPointBrainCPU semantics).
    wire        is_stim_s1 = (prob_s1 != 24'd0) && !(use_unif_c && cfg_uniform_add);

    // Stage 2 -> 3 combinational: LIF difference
    wire signed [27:0] g_aligned_s2 = $signed({{1{p2_g_sum[23]}}, p2_g_sum, 4'b0000});
    wire signed [27:0] diff_s2      = g_aligned_s2 - $signed({{4{p2_v_old[23]}}, p2_v_old});

    // Stage 3 -> 4 combinational: rounding & membrane saturation
    wire signed [29:0] v_max_ext = $signed({{6{V_MAX[23]}}, V_MAX});
    wire signed [29:0] v_min_ext = $signed({{6{V_MIN[23]}}, V_MIN});
    wire signed [45:0] pv_rnd    = p3_prod_v + 46'sd32768;
    wire signed [29:0] dv_s3     = $signed(pv_rnd[45:16]);
    wire signed [29:0] v_old_ext = $signed({{6{p3_v_old[23]}}, p3_v_old});
    wire signed [29:0] vn_add_s3 = v_old_ext + dv_s3;
    wire signed [29:0] vn_raw_s3 = (p3_r == 5'd0) ? vn_add_s3 : v_old_ext;
    wire               v_sat_hi  = (vn_raw_s3 > v_max_ext);
    wire               v_sat_lo  = (vn_raw_s3 < v_min_ext);
    wire signed [23:0] vn_sat_s3 = v_sat_hi ? V_MAX : (v_sat_lo ? V_MIN : vn_raw_s3[23:0]);
    wire signed [41:0] pg_rnd    = p3_prod_g + 42'sd32768;
    wire signed [23:0] g_next_s3 = $signed(pg_rnd[39:16]);

    // Stage 7 combinational: threshold + RNG spike, next state.  The range
    // bit arrived with p7_row through the pipeline above.
    wire        p7_poisson  = (p7_prob != 24'd0) && (rng_u24 < p7_prob);
    wire        p7_fired    = (p7_r == 5'd0) && (!p7_is_stim) && (p7_vn > V_TH_Q);
    wire        p7_spk      = p7_in_range && (p7_fired || p7_poisson);
    wire [4:0]  p7_r_next   = p7_spk ? REFR_INIT : ((p7_r == 5'd0) ? 5'd0 : (p7_r - 5'd1));
    wire [15:0] p7_cnt_next = (p7_cnt == 16'hFFFF) ? 16'hFFFF : (p7_cnt + 16'd1);

    wire [17:0] ring_bit_mask = 18'd1 << ring_ptr;
    wire [17:0] p7_delay_next = p7_spk ? (p7_delay | ring_bit_mask) : (p7_delay & ~ring_bit_mask);

    wire [24:0] lif_acc_rd = bank_sel ? acc1_rd : acc0_rd;
    wire [17:0] p0_nid     = {{(14-ROW_AW){1'b0}}, p0_row, LANE_ID[3:0]};
    wire        p0_in_range = (p0_nid < cfg_n_neurons);

    assign pipe_active = lif_issue_v || lif_issue_v_q || p0_v || p1_v || p2_v || p3_v || p4_v || p5_v || p6_v || p7_v;

    // ------------------------------------------------------------------
    // RAM port muxing
    // ------------------------------------------------------------------
    always_comb begin
        cnt_ra = learn_cnt_en ? learn_cnt_ra : (lif_issue_v_q ? lif_issue_row_q : host_cnt_ra);

        vr_we = 1'b0; vr_wa = '0; vr_wd = 27'd0;
        g_we  = 1'b0; g_wa  = '0; g_wd  = 24'd0;
        delay_we = 1'b0; delay_wa = '0; delay_wd = 18'd0;
        cnt_we = 1'b0; cnt_wa = '0; cnt_wd = 16'd0;

        if (clr_state_we) begin
            vr_we    = 1'b1; vr_wa    = clr_row; vr_wd    = 29'd0;
            g_we     = 1'b1; g_wa     = clr_row; g_wd     = 24'd0;
            delay_we = 1'b1; delay_wa = clr_row; delay_wd = 18'd0;
        end else if (p7_v_out) begin
            // All state writes use the registered p7 writeback bundle.  The
            // address, data and valid therefore arrive at the RAM as registers,
            // rather than through the final LIF/RNG combinational logic.
            vr_we = 1'b1; vr_wa = p7_row_out; vr_wd = p7_vr_wd;
            g_we  = 1'b1; g_wa  = p7_row_out; g_wd  = p7_g_wd;
            delay_we = 1'b1; delay_wa = p7_row_out; delay_wd = p7_delay_wd;
        end

        if (clr_cnt_we) begin
            cnt_we = 1'b1; cnt_wa = clr_row; cnt_wd = 16'd0;
        end else if (p7_v_out) begin
            cnt_we = p7_spk_wr; cnt_wa = p7_row_out; cnt_wd = p7_cnt_wd;
        end

        // Double-buffered accumulators:
        //   bank_sel==0 -> acc0 owned by LIF (read at lif_issue, zeroed at p0),
        //                  acc1 owned by delivery RMW (read at deliv, written at d1).
        //   bank_sel==1 -> swapped.
        acc0_ra = bank_sel ? deliv_row_q : lif_issue_row_q;
        acc1_ra = bank_sel ? lif_issue_row_q : deliv_row_q;

        acc0_we = 1'b0; acc0_wa = '0; acc0_wd = 25'd0;
        acc1_we = 1'b0; acc1_wa = '0; acc1_wd = 25'd0;
        if (clr_state_we) begin
            acc0_we = 1'b1; acc0_wa = clr_row; acc0_wd = 25'd0;
            acc1_we = 1'b1; acc1_wa = clr_row; acc1_wd = 25'd0;
        end else if (!bank_sel) begin
            if (p0_v) begin
                acc0_we = 1'b1; acc0_wa = p0_row; acc0_wd = 25'd0;
            end
            // d2 is the registered result of the previous d1 delivery.  Writing
            // it here moves the RAM read -> forwarding mux -> adder -> RAM
            // write-data path off the accumulator RAM's input register.  d3
            // covers the read-during-write case from the preceding delivery.
            if (d2_v) begin
                acc1_we = 1'b1; acc1_wa = d2_row; acc1_wd = d2_sum;
            end
        end else begin
            if (d2_v) begin
                acc0_we = 1'b1; acc0_wa = d2_row; acc0_wd = d2_sum;
            end
            if (p0_v) begin
                acc1_we = 1'b1; acc1_wa = p0_row; acc1_wd = 25'd0;
            end
        end
    end

    // ------------------------------------------------------------------
    // Sequential pipeline registers
    // ------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            d1_v <= 1'b0; d2_v <= 1'b0; d3_v <= 1'b0;
            d1_row <= '0; d2_row <= '0; d3_row <= '0;
            d1_w <= 25'sd0; d2_sum <= 25'sd0; d3_sum <= 25'sd0;
            lif_issue_v_q <= 1'b0; lif_issue_row_q <= '0; lif_issue_h_base_q <= 32'd0;
            deliv_v_q <= 1'b0; deliv_row_q <= '0; deliv_w_q <= 25'sd0;

            p0_v <= 1'b0; p1_v <= 1'b0; p2_v <= 1'b0; p3_v <= 1'b0;
            p4_v <= 1'b0; p5_v <= 1'b0; p6_v <= 1'b0; p7_v <= 1'b0;
            p0_row <= '0; p1_row <= '0; p2_row <= '0; p3_row <= '0;
            p4_row <= '0; p5_row <= '0; p6_row <= '0; p7_row <= '0;
            p1_in_range <= 1'b0; p2_in_range <= 1'b0; p3_in_range <= 1'b0;
            p4_in_range <= 1'b0; p5_in_range <= 1'b0; p6_in_range <= 1'b0;
            p7_in_range <= 1'b0;

            p1_v_old <= 24'sd0; p1_g_old <= 24'sd0; p1_acc <= 25'sd0;
            p1_r <= 5'd0; p1_stim_grp <= 5'd0; p1_cnt <= 16'd0; p1_delay <= 18'd0;

            p2_v_old <= 24'sd0; p2_g_sum <= 24'sd0; p2_r <= 5'd0; p2_prob <= 24'd0;
            p2_is_stim <= 1'b0; p2_cnt <= 16'd0; p2_delay <= 18'd0; p2_gsat <= 1'b0;

            p3_v_old <= 24'sd0; p3_prod_v <= 46'sd0; p3_prod_g <= 42'sd0;
            p3_r <= 5'd0; p3_prob <= 24'd0; p3_is_stim <= 1'b0;
            p3_cnt <= 16'd0; p3_delay <= 18'd0; p3_gsat <= 1'b0;

            p4_vn <= 24'sd0; p4_g_next <= 24'sd0; p4_r <= 5'd0; p4_prob <= 24'd0;
            p4_is_stim <= 1'b0; p4_cnt <= 16'd0; p4_delay <= 18'd0;
            p4_gsat <= 1'b0; p4_vsat <= 1'b0;

            p5_vn <= 24'sd0; p5_g_next <= 24'sd0; p5_r <= 5'd0; p5_prob <= 24'd0;
            p5_is_stim <= 1'b0; p5_cnt <= 16'd0; p5_delay <= 18'd0;
            p5_gsat <= 1'b0; p5_vsat <= 1'b0;

            p6_vn <= 24'sd0; p6_g_next <= 24'sd0; p6_r <= 5'd0; p6_prob <= 24'd0;
            p6_is_stim <= 1'b0; p6_cnt <= 16'd0; p6_delay <= 18'd0;
            p6_gsat <= 1'b0; p6_vsat <= 1'b0;

            p7_vn <= 24'sd0; p7_g_next <= 24'sd0; p7_r <= 5'd0; p7_prob <= 24'd0;
            p7_is_stim <= 1'b0; p7_cnt <= 16'd0; p7_delay <= 18'd0;
            p7_delay_wd <= 18'd0;
            p7_vr_wd <= 29'd0; p7_g_wd <= 24'd0;
            p7_cnt_wd <= 16'd0; p7_spk_wr <= 1'b0;
            p7_gsat <= 1'b0; p7_vsat <= 1'b0;

            pop_v <= 1'b0; pop_row <= '0; pop_spk <= 1'b0;
            p7_v_out <= 1'b0; p7_row_out <= '0;
            p7_spk_out <= 1'b0; p7_gsat_out <= 1'b0; p7_vsat_out <= 1'b0;
        end else begin
            // Capture the broadcast issue bundle once per lane.  The q copy is
            // what the RAMs and the LIF pipeline consume below.
            lif_issue_v_q <= lif_issue_v;
            if (lif_issue_v) begin
                lif_issue_row_q    <= lif_issue_row;
                lif_issue_h_base_q <= lif_issue_h_base;
            end

            // Delivery RMW pipeline (cleared on state reset)
            if (clr_state_we) begin
                d1_v <= 1'b0; d2_v <= 1'b0; d3_v <= 1'b0;
                d3_sum <= 25'sd0;
                deliv_v_q <= 1'b0;
            end else begin
                deliv_v_q <= deliv_v;
                if (deliv_v) begin
                    deliv_row_q <= deliv_row;
                    deliv_w_q   <= deliv_w;
                end
                d1_v   <= deliv_v_q;
                d1_row <= deliv_row_q;
                d1_w   <= deliv_w_q;
                d2_v   <= d1_v;
                d2_row <= d1_row;
                d2_sum <= deliv_next;
                d3_v   <= d2_v;
                d3_row <= d2_row;
                d3_sum <= d2_sum;
            end

            // LIF pipeline stages 0..7
            p0_v   <= lif_issue_v_q;
            p0_row <= lif_issue_row_q;

            p1_v        <= p0_v;
            p1_row      <= p0_row;
            p1_in_range <= p0_in_range;
            p1_v_old    <= $signed(vr_rd[23:0]);
            p1_r        <= vr_rd[28:24];
            p1_g_old    <= $signed(g_rd);
            p1_acc      <= $signed(lif_acc_rd);
            p1_stim_grp <= stim_rd;
            p1_cnt      <= cnt_rd;
            p1_delay    <= delay_rd;

            // Emit delayed spike due for step t+1 directly from delay_rd at p0->p1
            pop_v   <= p0_v;
            pop_row <= p0_row;
            pop_spk <= p0_v && p0_in_range && delay_rd[next_ring_ptr];

            p2_v       <= p1_v;
            p2_row     <= p1_row;
            p2_in_range <= p1_in_range;
            p2_v_old   <= p1_v_old;
            p2_g_sum   <= g_sum_sat;
            p2_r       <= p1_r;
            p2_prob    <= prob_s1;
            p2_is_stim <= is_stim_s1;
            p2_cnt     <= p1_cnt;
            p2_delay   <= p1_delay;
            p2_gsat    <= g_sum_hi || g_sum_lo;

            p3_v       <= p2_v;
            p3_row     <= p2_row;
            p3_in_range <= p2_in_range;
            p3_v_old   <= p2_v_old;
            p3_prod_v  <= diff_s2 * GAIN_Q;
            p3_prod_g  <= p2_g_sum * DECAY_S_Q;
            p3_r       <= p2_r;
            p3_prob    <= p2_prob;
            p3_is_stim <= p2_is_stim;
            p3_cnt     <= p2_cnt;
            p3_delay   <= p2_delay;
            p3_gsat    <= p2_gsat;

            p4_v       <= p3_v;
            p4_row     <= p3_row;
            p4_in_range <= p3_in_range;
            p4_vn      <= vn_sat_s3;
            p4_g_next  <= g_next_s3;
            p4_r       <= p3_r;
            p4_prob    <= p3_prob;
            p4_is_stim <= p3_is_stim;
            p4_cnt     <= p3_cnt;
            p4_delay   <= p3_delay;
            p4_gsat    <= p3_gsat;
            p4_vsat    <= v_sat_hi || v_sat_lo;

            p5_v       <= p4_v;
            p5_row     <= p4_row;
            p5_in_range <= p4_in_range;
            p5_vn      <= p4_vn;
            p5_g_next  <= p4_g_next;
            p5_r       <= p4_r;
            p5_prob    <= p4_prob;
            p5_is_stim <= p4_is_stim;
            p5_cnt     <= p4_cnt;
            p5_delay   <= p4_delay;
            p5_gsat    <= p4_gsat;
            p5_vsat    <= p4_vsat;

            p6_v       <= p5_v;
            p6_row     <= p5_row;
            p6_in_range <= p5_in_range;
            p6_vn      <= p5_vn;
            p6_g_next  <= p5_g_next;
            p6_r       <= p5_r;
            p6_prob    <= p5_prob;
            p6_is_stim <= p5_is_stim;
            p6_cnt     <= p5_cnt;
            p6_delay   <= p5_delay;
            p6_gsat    <= p5_gsat;
            p6_vsat    <= p5_vsat;

            p7_v       <= p6_v;
            p7_row     <= p6_row;
            p7_in_range <= p6_in_range;
            p7_vn      <= p6_vn;
            p7_g_next  <= p6_g_next;
            p7_r       <= p6_r;
            p7_prob    <= p6_prob;
            p7_is_stim <= p6_is_stim;
            p7_cnt     <= p6_cnt;
            p7_delay   <= p6_delay;
            p7_gsat    <= p6_gsat;
            p7_vsat    <= p6_vsat;

            // Capture writeback data every cycle.  p7_v_out qualifies the RAM
            // writes one cycle later, so these registers need no p7_v clock
            // enable; removing that enable also avoids a very high-fanout
            // p7_v -> data-register route at 200 MHz.
            p7_delay_wd <= p7_delay_next;
            p7_vr_wd    <= {p7_r_next, p7_spk ? 24'd0 : p7_vn};
            p7_g_wd     <= p7_spk ? 24'd0 : p7_g_next;
            p7_cnt_wd   <= p7_cnt_next;
            p7_spk_wr   <= p7_spk;

            // Registered telemetry outputs (1 cycle after p7 writeback)
            p7_v_out    <= p7_v;
            p7_row_out  <= p7_row;
            p7_spk_out  <= p7_v && p7_spk;
            p7_gsat_out <= p7_v && p7_in_range && p7_gsat;
            p7_vsat_out <= p7_v && p7_in_range && p7_vsat;
        end
    end
endmodule
`default_nettype wire
