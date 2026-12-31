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
`default_nettype none
module fly_brain_engine #(
    parameter int PER_LANE       = 8704,
    parameter int ROW_AW         = (PER_LANE <= 1) ? 1 : $clog2(PER_LANE),
    parameter int N_MAX          = 16 * PER_LANE,
    parameter int NID_AW         = (N_MAX <= 1) ? 1 : $clog2(N_MAX),
    parameter int DDR_AW         = 26,
    parameter int POP_FIFO_DEPTH = 2048,
    parameter int POP_AW         = $clog2(POP_FIFO_DEPTH),
    parameter int BEAT_FIFO_DEPTH= 256,
    parameter int BEAT_AW        = $clog2(BEAT_FIFO_DEPTH)
) (
    input  wire                clk,
    input  wire                rst_n,

    // Control pulses
    input  wire                cmd_run,
    input  wire                cmd_reset_state,
    input  wire                cmd_clear_counts,

    // Configuration
    input  wire [17:0]         cfg_n_neurons,
    input  wire [31:0]         cfg_n_steps,
    input  wire [31:0]         cfg_seed,
    input  wire [23:0]         cfg_uniform_prob,
    input  wire [3:0]          cfg_flags,          // [0]=rst_before_run, [1]=clr_cnt_before_run, [2]=bypass_ddr3, [3]=uniform_add
    input  wire [23:0]         cfg_stim_prob_1,
    input  wire [23:0]         cfg_stim_prob_2,
    input  wire [23:0]         cfg_stim_prob_3,
    input  wire [23:0]         cfg_stim_prob_4,
    input  wire [23:0]         cfg_stim_prob_5,
    input  wire [23:0]         cfg_stim_prob_6,
    input  wire [23:0]         cfg_stim_prob_7,

    // Host table ports (valid while !busy)
    input  wire                host_csr_we,
    input  wire [NID_AW-1:0]   host_csr_wa,
    input  wire [31:0]         host_csr_wd,        // {n_beats[9:0], base_beat[21:0]}

    input  wire                host_stim_we,
    input  wire [ROW_AW-1:0]   host_stim_row,
    input  wire [47:0]         host_stim_grps,     // 16 lanes x 3 bits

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
    output logic [31:0]        g_sat_cnt,
    output logic [31:0]        v_sat_cnt,
    output logic [31:0]        step_done,
    output logic [63:0]        ddr_beats,
    output logic [31:0]        lif_wait_cycles,
    output logic [31:0]        deliv_wait_cycles
);
    localparam logic [31:0] RNG_S1     = 32'h9E3779B1;
    localparam logic [31:0] RNG_S2_X16 = 32'h5EBCA770; // (16 * 0x85EBCA77) mod 2^32
    localparam logic [63:0] HASH_INIT  = 64'hCBF2_9CE4_8422_2325;
    localparam logic [63:0] HASH_K     = 64'h9E37_79B9_7F4A_7C15;

    typedef enum logic [2:0] {
        ST_IDLE,
        ST_CLEAR_STATE,
        ST_CLEAR_COUNTS,
        ST_STEP_ACTIVE,
        ST_STEP_BARRIER
    } state_t;

    state_t st;
    logic   run_after_clear;
    logic   clear_counts_after_state;

    // Number of active 16-neuron rows = ceil(cfg_n_neurons / 16)
    wire [14:0] n_rows_full = (cfg_n_neurons + 18'd15) >> 4;
    wire [14:0] n_rows_eff  = (n_rows_full == 15'd0) ? 15'd1 : n_rows_full;

    // Step state
    logic [31:0]       step_idx;
    logic [31:0]       step_s1;
    logic [4:0]        ring_ptr;
    wire  [4:0]        next_ring_ptr = (ring_ptr == 5'd17) ? 5'd0 : (ring_ptr + 5'd1);
    logic              bank_sel;

    logic [ROW_AW:0]   clr_idx;
    logic [ROW_AW:0]   lif_row_cnt;
    logic              lif_scan_done;
    logic              lif_issue_v;
    logic [ROW_AW-1:0] lif_issue_row;
    logic [31:0]       row_h_acc;
    logic [31:0]       lif_issue_h_base;

    // ------------------------------------------------------------------
    // Shared CSR row pointer RAM: 32b x N_MAX = {n_beats[9:0], base_beat[21:0]}
    // ------------------------------------------------------------------
    logic [NID_AW-1:0] csr_ra;
    wire  [31:0]       csr_rd;

    sdp_ram #(.W(32), .D(N_MAX)) u_csr_ptr_ram (
        .clk(clk), .we(host_csr_we), .wa(host_csr_wa), .wd(host_csr_wd),
        .ra(csr_ra), .rd(csr_rd)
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
    logic signed [12:0] deliv_w_r  [0:15];

    wire clr_state_we = (st == ST_CLEAR_STATE);
    wire clr_cnt_we   = (st == ST_CLEAR_COUNTS);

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
                .cfg_stim_prob_1(cfg_stim_prob_1),
                .cfg_stim_prob_2(cfg_stim_prob_2),
                .cfg_stim_prob_3(cfg_stim_prob_3),
                .cfg_stim_prob_4(cfg_stim_prob_4),
                .cfg_stim_prob_5(cfg_stim_prob_5),
                .cfg_stim_prob_6(cfg_stim_prob_6),
                .cfg_stim_prob_7(cfg_stim_prob_7),
                .bank_sel(bank_sel),
                .ring_ptr(ring_ptr),
                .next_ring_ptr(next_ring_ptr),
                .clr_state_we(clr_state_we),
                .clr_cnt_we(clr_cnt_we),
                .clr_row(clr_idx[ROW_AW-1:0]),
                .host_stim_we(host_stim_we),
                .host_stim_row(host_stim_row),
                .host_stim_grp(host_stim_grps[3*g +: 3]),
                .host_cnt_ra(host_cnt_row),
                .host_cnt_rd(lane_host_cnt[g]),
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
    wire               pop_push = lane_pop_v[0] && (lane_pop_spk != 16'd0) && !cfg_flags[2];
    logic              pop_rd_en;
    wire  [POP_W-1:0]  pop_rd_data;
    wire               pop_afull = (pop_cnt >= (POP_FIFO_DEPTH - 32));

    sdp_ram #(.W(POP_W), .D(POP_FIFO_DEPTH)) u_pop_fifo (
        .clk(clk),
        .we(pop_push),
        .wa(pop_wr_ptr),
        .wd({lane_pop_row[0], lane_pop_spk}),
        .ra(pop_rd_ptr),
        .rd(pop_rd_data)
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
    logic [3:0]  lsb_lane;
    logic [15:0] lsb_clr_mask;
    always_comb begin
        lsb_lane = 4'd0;
        if      (f_mask[0])  lsb_lane = 4'd0;
        else if (f_mask[1])  lsb_lane = 4'd1;
        else if (f_mask[2])  lsb_lane = 4'd2;
        else if (f_mask[3])  lsb_lane = 4'd3;
        else if (f_mask[4])  lsb_lane = 4'd4;
        else if (f_mask[5])  lsb_lane = 4'd5;
        else if (f_mask[6])  lsb_lane = 4'd6;
        else if (f_mask[7])  lsb_lane = 4'd7;
        else if (f_mask[8])  lsb_lane = 4'd8;
        else if (f_mask[9])  lsb_lane = 4'd9;
        else if (f_mask[10]) lsb_lane = 4'd10;
        else if (f_mask[11]) lsb_lane = 4'd11;
        else if (f_mask[12]) lsb_lane = 4'd12;
        else if (f_mask[13]) lsb_lane = 4'd13;
        else if (f_mask[14]) lsb_lane = 4'd14;
        else                 lsb_lane = 4'd15;
        lsb_clr_mask = 16'd1 << lsb_lane;
    end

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
    // 8-edge Half-Beat Bank Distributor
    // ------------------------------------------------------------------
    logic         beat_rd_valid;
    logic         hi_valid;
    logic [255:0] hi_hold;

    logic [7:0]         hb_valid;
    logic [3:0]         hb_lane [0:7];
    logic [ROW_AW-1:0]  hb_row  [0:7];
    logic signed [12:0] hb_w    [0:7];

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
    logic signed [12:0] bank_w_c   [0:15];
    always_comb begin
        for (int b = 0; b < 16; b = b + 1) begin
            bank_v_c[b]   = 1'b0;
            bank_row_c[b] = '0;
            bank_w_c[b]   = 13'sd0;
            for (int i = 0; i < 8; i = i + 1) begin
                if (slot_fire[i] && (hb_lane[i] == b[3:0])) begin
                    bank_v_c[b]   = 1'b1;
                    bank_row_c[b] = hb_row[i];
                    bank_w_c[b]   = hb_w[i];
                end
            end
        end
    end

    wire hb_empty_next = ((hb_valid & ~slot_fire) == 8'd0);

    // Overall completion flags
    wire lif_all_done = lif_scan_done && (lane_pipe_active == 16'd0) && !lane_p7_v[0] && !lane_pop_v[0];
    wire deliv_all_done = (pop_cnt == 0)
                       && !pop_rd_en
                       && (f_st == F_IDLE)
                       && !ddr_read
                       && (beats_in_flight == 0)
                       && (beat_cnt == 0)
                       && !beat_rd_en
                       && !beat_rd_valid
                       && !hi_valid
                       && (hb_valid == 8'd0)
                       && (deliv_v_r == 16'd0)
                       && (lane_deliv_active == 16'd0);

    // ------------------------------------------------------------------
    // Sequential control, FIFOs, DDR3 fetch & distributor
    // ------------------------------------------------------------------
    integer k;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= ST_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            run_after_clear <= 1'b0;
            clear_counts_after_state <= 1'b0;

            step_idx <= 32'd0;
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
            g_sat_cnt <= 32'd0;
            v_sat_cnt <= 32'd0;
            step_done <= 32'd0;
            ddr_beats <= 64'd0;
            lif_wait_cycles <= 32'd0;
            deliv_wait_cycles <= 32'd0;

            pop_wr_ptr <= '0; pop_rd_ptr <= '0; pop_cnt <= '0; pop_rd_en <= 1'b0;
            f_st <= F_IDLE; f_row <= '0; f_mask <= 16'd0;
            f_base_beat <= 22'd0; f_rem_beats <= 10'd0;
            csr_ra <= '0;

            ddr_read <= 1'b0; ddr_address <= '0; ddr_burstcount <= 4'd0;
            beat_wr_ptr <= '0; beat_rd_ptr <= '0; beat_cnt <= '0;
            beats_in_flight <= '0; beat_rd_en <= 1'b0; beat_rd_valid <= 1'b0;
            hi_valid <= 1'b0; hi_hold <= 256'd0;
            hb_valid <= 8'd0;
            for (k = 0; k < 8; k = k + 1) begin
                hb_lane[k] <= 4'd0; hb_row[k] <= '0; hb_w[k] <= 13'sd0;
            end
            deliv_v_r <= 16'd0;
            for (k = 0; k < 16; k = k + 1) begin
                deliv_row_r[k] <= '0; deliv_w_r[k] <= 13'sd0;
            end
        end else begin
            lif_issue_v <= 1'b0;
            pop_rd_en   <= 1'b0;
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

            // ---- Pop-Row FIFO pointers ----
            if (st == ST_CLEAR_STATE) begin
                pop_wr_ptr <= '0; pop_rd_ptr <= '0; pop_cnt <= '0;
            end else begin
                if (pop_push)  pop_wr_ptr <= pop_wr_ptr + 1'b1;
                if (pop_rd_en) pop_rd_ptr <= pop_rd_ptr + 1'b1;
                case ({pop_push, pop_rd_en})
                    2'b10: pop_cnt <= pop_cnt + 1'b1;
                    2'b01: pop_cnt <= pop_cnt - 1'b1;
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
                    // pop_rd_en was asserted last cycle; pop_rd_data valid next cycle?
                    // Note: u_pop_fifo reads continuously from pop_rd_ptr, so pop_rd_data is
                    // ALREADY valid on the cycle pop_rd_en is asserted when pop_rd_ptr hasn't
                    // moved yet; wait 1 cycle after pop_rd_ptr update? Wait: pop_rd_ptr updates
                    // on the SAME posedge pop_rd_en is sampled! Let's capture pop_rd_data cleanly
                    // using pop_rd_en registered: u_pop_fifo sampled old pop_rd_ptr on the clock
                    // edge where pop_rd_en became 1 -> so on F_POP_WAIT, pop_rd_data holds the
                    // exact popped word!
                    f_row  <= pop_rd_data[POP_W-1:16];
                    f_mask <= pop_rd_data[15:0];
                    f_st   <= F_SCAN_MASK;
                end
                F_SCAN_MASK: begin
                    if (f_mask == 16'd0) begin
                        f_st <= F_IDLE;
                    end else begin
                        csr_ra <= {f_row, lsb_lane};
                        f_mask <= f_mask & ~lsb_clr_mask;
                        f_st   <= F_CSR_WAIT;
                    end
                end
                F_CSR_WAIT: begin
                    // csr_ra registered on previous posedge -> csr_rd valid NEXT cycle!
                    f_st <= F_ISSUE_DDR;
                end
                F_ISSUE_DDR: begin
                    // First cycle in F_ISSUE_DDR latches csr_rd? Wait: avoid extra state by
                    // latching in a dedicated F_CSR_LATCH or checking f_rem_beats==0.
                    // Better: latch in F_CSR_WAIT -> wait 1 cycle -> issue!
                    // Let's check exact M20K timing:
                    //   Cycle T (F_SCAN_MASK): csr_ra <= {f_row, lsb_lane}; f_st <= F_CSR_WAIT.
                    //   Cycle T+1 (F_CSR_WAIT): u_csr_ptr_ram samples csr_ra at posedge T+1!
                    //   Cycle T+2 (F_ISSUE_DDR): csr_rd is valid!
                    if (f_rem_beats == 10'd0) begin
                        if (csr_rd[31:22] == 10'd0) begin
                            f_st <= (f_mask == 16'd0) ? F_IDLE : F_SCAN_MASK;
                        end else begin
                            f_base_beat <= csr_rd[21:0];
                            f_rem_beats <= csr_rd[31:22];
                        end
                    end else if (!ddr_read && can_issue_ddr) begin
                        ddr_read       <= 1'b1;
                        ddr_address    <= {{(DDR_AW-22){1'b0}}, f_base_beat};
                        ddr_burstcount <= next_burst;
                        if (f_rem_beats <= 10'd8) begin
                            f_rem_beats <= 10'd0;
                            f_st        <= (f_mask == 16'd0) ? F_IDLE : F_SCAN_MASK;
                        end else begin
                            f_base_beat <= f_base_beat + {18'd0, next_burst};
                            f_rem_beats <= f_rem_beats - {6'd0, next_burst};
                        end
                    end
                end
                default: f_st <= F_IDLE;
            endcase

            // ---- 8-edge Half-Beat Bank Distributor ----
            // Stage registered lane delivery commands from current hb slots
            deliv_v_r <= bank_v_c;
            for (k = 0; k < 16; k = k + 1) begin
                deliv_row_r[k] <= bank_row_c[k];
                deliv_w_r[k]   <= bank_w_c[k];
            end

            // Track 1-cycle synchronous read from u_beat_fifo:
            // On cycle C when beat_rd_en is set to 1 (Wait: beat_rd_ptr increments on C+1,
            // so u_beat_fifo ALREADY has mem[beat_rd_ptr] on beat_rd_data on cycle C+1!).
            beat_rd_valid <= beat_rd_en;

            if (st == ST_CLEAR_STATE) begin
                hb_valid <= 8'd0;
                hi_valid <= 1'b0;
                beat_rd_valid <= 1'b0;
            end else begin
                if (beat_rd_valid) begin
                    // Unpack low 8 edges into hb, save high 8 edges in hi_hold
                    for (k = 0; k < 8; k = k + 1) begin
                        hb_valid[k] <= beat_rd_data[32*k + 31];
                        hb_w[k]     <= $signed(beat_rd_data[32*k + 18 +: 13]);
                        hb_row[k]   <= beat_rd_data[32*k + 4  +: ROW_AW];
                        hb_lane[k]  <= beat_rd_data[32*k + 0  +: 4];
                    end
                    hi_hold  <= beat_rd_data[511:256];
                    hi_valid <= 1'b1;
                end else if (hb_empty_next && hi_valid) begin
                    // Load high 8 edges into hb
                    for (k = 0; k < 8; k = k + 1) begin
                        hb_valid[k] <= hi_hold[32*k + 31];
                        hb_w[k]     <= $signed(hi_hold[32*k + 18 +: 13]);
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

            // ---- Top-level Step / Reset FSM ----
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
                    end else if (cmd_run) begin
                        busy <= 1'b1; done <= 1'b0;
                        cycles <= 64'd0;
                        total_spikes <= 64'd0;
                        spike_hash <= HASH_INIT;
                        g_sat_cnt <= 32'd0;
                        v_sat_cnt <= 32'd0;
                        step_done <= 32'd0;
                        ddr_beats <= 64'd0;
                        lif_wait_cycles <= 32'd0;
                        deliv_wait_cycles <= 32'd0;
                        step_idx <= 32'd0;
                        step_s1 <= 32'd0;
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
                            row_h_acc     <= cfg_seed;
                            st            <= ST_STEP_ACTIVE;
                        end
                    end
                end

                ST_CLEAR_STATE: begin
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
                                row_h_acc     <= cfg_seed;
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
                                row_h_acc     <= cfg_seed;
                                st            <= ST_STEP_ACTIVE;
                            end
                        end else begin
                            busy <= 1'b0; done <= 1'b1; st <= ST_IDLE;
                        end
                    end else begin
                        clr_idx <= clr_idx + 1'b1;
                    end
                end

                ST_STEP_ACTIVE: begin
                    if (!lif_scan_done && !pop_afull) begin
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

                    if (lif_all_done && deliv_all_done) begin
                        bank_sel  <= ~bank_sel;
                        ring_ptr  <= next_ring_ptr;
                        step_done <= step_idx + 32'd1;
                        if (step_idx + 32'd1 >= cfg_n_steps) begin
                            busy <= 1'b0;
                            done <= 1'b1;
                            st   <= ST_IDLE;
                        end else begin
                            step_idx      <= step_idx + 32'd1;
                            step_s1       <= step_s1 + RNG_S1;
                            lif_row_cnt   <= '0;
                            lif_scan_done <= 1'b0;
                            row_h_acc     <= cfg_seed + step_s1 + RNG_S1;
                            st            <= ST_STEP_ACTIVE;
                        end
                    end
                end

                default: st <= ST_IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
