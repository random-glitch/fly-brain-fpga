// Avalon-MM 32-bit slave wrapper around fly_slice_engine (18-bit byte address = 256 KiB).
// Connects directly to the Stratix V JTAG-to-Avalon clock-crossing bridge.
`default_nettype none
module fly_slice_host (
    input  wire        clk,
    input  wire        rst_n,

    // Avalon-MM slave (byte address [17:0], 32-bit data, 1-cycle read latency)
    input  wire [17:0] avs_address,
    input  wire        avs_read,
    input  wire        avs_write,
    input  wire [31:0] avs_writedata,
    output wire        avs_waitrequest,
    output logic [31:0] avs_readdata,
    output logic       avs_readdatavalid,

    output wire        busy_out
);
    localparam logic [31:0] SYSID = 32'hFB02_0001;

    assign avs_waitrequest = 1'b0;

    // Configuration registers
    logic        cfg_lesion, cfg_shuffle, cfg_auto_clear_state, cfg_auto_clear_counts;
    logic [10:0] cfg_n_neurons;
    logic [12:0] cfg_n_plastic;
    logic [31:0] cfg_n_steps;
    logic [31:0] cfg_seed;
    logic [31:0] cfg_k_dep_q;
    logic [15:0] cfg_lam_q;

    // Single-cycle command pulses
    logic cmd_run, cmd_reset_state, cmd_learn, cmd_forget, cmd_clear_counts;

    // Engine status/telemetry
    wire        busy, done;
    wire [63:0] cycles, total_spikes, spike_hash, weight_hash;
    wire [31:0] g_sat_cnt, v_sat_cnt, step_done, dan_sum_last;

    assign busy_out = busy;

    // Address decode (word offset = avs_address[17:2])
    wire [15:0] waddr = avs_address[17:2];

    // Window decodes (byte ranges -> word ranges)
    //   0x00000..0x00FFF: CSRs          (waddr[15:10] == 6'h00)
    //   0x01000..0x01FFF: stim_ram      (waddr[15:10] == 6'h01)
    //   0x02000..0x02FFF: sptr_ram      (waddr[15:10] == 6'h02)
    //   0x03000..0x03FFF: pptr_ram      (waddr[15:10] == 6'h03)
    //   0x04000..0x04FFF: dan_ram       (waddr[15:10] == 6'h04)
    //   0x05000..0x05FFF: cnt_ram (RO)  (waddr[15:10] == 6'h05)
    //   0x06000..0x06FFF: v_ram   (RO)  (waddr[15:10] == 6'h06)
    //   0x08000..0x0FFFF: static_edge   (waddr[15:13] == 3'b001)
    //   0x10000..0x13FFF: plastic_meta  (waddr[15:12] == 4'h4)
    //   0x14000..0x17FFF: plastic_w0    (waddr[15:12] == 4'h5)
    //   0x18000..0x1BFFF: plastic_w     (waddr[15:12] == 4'h6)
    wire sel_csr    = (waddr[15:10] == 6'h00);
    wire sel_stim   = (waddr[15:10] == 6'h01);
    wire sel_sptr   = (waddr[15:10] == 6'h02);
    wire sel_pptr   = (waddr[15:10] == 6'h03);
    wire sel_dan    = (waddr[15:10] == 6'h04);
    wire sel_cnt    = (waddr[15:10] == 6'h05);
    wire sel_v      = (waddr[15:10] == 6'h06);
    wire sel_sedge  = (waddr[15:13] == 3'b001);
    wire sel_pmeta  = (waddr[15:12] == 4'h4);
    wire sel_pw0    = (waddr[15:12] == 4'h5);
    wire sel_pw     = (waddr[15:12] == 4'h6);

    wire [31:0] hr_cnt_rdata;
    wire [21:0] hr_v_rdata, hr_pw_rdata;

    fly_slice_engine u_eng (
        .clk(clk), .rst_n(rst_n),
        .cmd_run(cmd_run),
        .cmd_reset_state(cmd_reset_state),
        .cmd_learn(cmd_learn),
        .cmd_forget(cmd_forget),
        .cmd_clear_counts(cmd_clear_counts),
        .cfg_lesion(cfg_lesion),
        .cfg_shuffle(cfg_shuffle),
        .cfg_auto_clear_state(cfg_auto_clear_state),
        .cfg_auto_clear_counts(cfg_auto_clear_counts),
        .cfg_n_neurons(cfg_n_neurons),
        .cfg_n_plastic(cfg_n_plastic),
        .cfg_n_steps(cfg_n_steps),
        .cfg_seed(cfg_seed),
        .cfg_k_dep_q(cfg_k_dep_q),
        .cfg_lam_q(cfg_lam_q),

        .hl_stim_we(avs_write && sel_stim),   .hl_stim_addr(waddr[9:0]),   .hl_stim_wdata(avs_writedata[23:0]),
        .hl_sptr_we(avs_write && sel_sptr),   .hl_sptr_addr(waddr[9:0]),   .hl_sptr_wdata(avs_writedata[25:0]),
        .hl_pptr_we(avs_write && sel_pptr),   .hl_pptr_addr(waddr[9:0]),   .hl_pptr_wdata(avs_writedata[23:0]),
        .hl_dan_we(avs_write && sel_dan),     .hl_dan_addr(waddr[9:0]),    .hl_dan_wdata(avs_writedata[0]),
        .hl_sedge_we(avs_write && sel_sedge), .hl_sedge_addr(waddr[12:0]), .hl_sedge_wdata(avs_writedata),
        .hl_pmeta_we(avs_write && sel_pmeta), .hl_pmeta_addr(waddr[11:0]), .hl_pmeta_wdata(avs_writedata),
        .hl_pw0_we(avs_write && sel_pw0),     .hl_pw0_addr(waddr[11:0]),   .hl_pw0_wdata(avs_writedata[21:0]),
        .hl_pw_we(avs_write && sel_pw),       .hl_pw_addr(waddr[11:0]),    .hl_pw_wdata(avs_writedata[21:0]),

        .hr_cnt_addr(waddr[9:0]),  .hr_cnt_rdata(hr_cnt_rdata),
        .hr_v_addr(waddr[9:0]),    .hr_v_rdata(hr_v_rdata),
        .hr_pw_addr(waddr[11:0]),  .hr_pw_rdata(hr_pw_rdata),

        .busy(busy), .done(done),
        .cycles(cycles), .total_spikes(total_spikes),
        .spike_hash(spike_hash), .weight_hash(weight_hash),
        .g_sat_cnt(g_sat_cnt), .v_sat_cnt(v_sat_cnt),
        .step_done(step_done), .dan_sum_last(dan_sum_last)
    );

    // 2-stage registered read response so 1-cycle RAM reads align cleanly with Avalon readdatavalid
    logic        rd_d1;
    logic [1:0]  rd_src_d1;   // 0=CSR, 1=cnt_ram, 2=v_ram, 3=pw_ram
    logic [31:0] rd_csr_d1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cfg_lesion            <= 1'b0;
            cfg_shuffle           <= 1'b0;
            cfg_auto_clear_state  <= 1'b1;
            cfg_auto_clear_counts <= 1'b1;
            cfg_n_neurons         <= 11'd1000;
            cfg_n_plastic         <= 13'd0;
            cfg_n_steps           <= 32'd3000;
            cfg_seed              <= 32'd0;
            cfg_k_dep_q           <= 32'd4971;
            cfg_lam_q             <= 16'd655;
            cmd_run               <= 1'b0;
            cmd_reset_state       <= 1'b0;
            cmd_learn             <= 1'b0;
            cmd_forget            <= 1'b0;
            cmd_clear_counts      <= 1'b0;
            rd_d1                 <= 1'b0;
            rd_src_d1             <= 2'd0;
            rd_csr_d1             <= 32'd0;
            avs_readdatavalid     <= 1'b0;
            avs_readdata          <= 32'd0;
        end else begin
            cmd_run          <= 1'b0;
            cmd_reset_state  <= 1'b0;
            cmd_learn        <= 1'b0;
            cmd_forget       <= 1'b0;
            cmd_clear_counts <= 1'b0;

            if (avs_write && sel_csr && !busy) begin
                case (waddr[5:0])
                    6'h02: begin
                        cmd_run          <= avs_writedata[0];
                        cmd_reset_state  <= avs_writedata[1];
                        cmd_learn        <= avs_writedata[2];
                        cmd_forget       <= avs_writedata[3];
                        cmd_clear_counts <= avs_writedata[4];
                    end
                    6'h03: begin
                        cfg_lesion            <= avs_writedata[0];
                        cfg_shuffle           <= avs_writedata[1];
                        cfg_auto_clear_state  <= avs_writedata[2];
                        cfg_auto_clear_counts <= avs_writedata[3];
                    end
                    6'h04: cfg_n_neurons <= avs_writedata[10:0];
                    6'h05: cfg_n_plastic <= avs_writedata[12:0];
                    6'h06: cfg_n_steps   <= avs_writedata;
                    6'h07: cfg_seed      <= avs_writedata;
                    6'h08: cfg_k_dep_q   <= avs_writedata;
                    6'h09: cfg_lam_q     <= avs_writedata[15:0];
                    default: ;
                endcase
            end

            // Stage 1: capture read request and CSR value
            rd_d1 <= avs_read;
            if (avs_read) begin
                if (sel_cnt) begin
                    rd_src_d1 <= 2'd1;
                end else if (sel_v) begin
                    rd_src_d1 <= 2'd2;
                end else if (sel_pw) begin
                    rd_src_d1 <= 2'd3;
                end else begin
                    rd_src_d1 <= 2'd0;
                    case (waddr[5:0])
                        6'h00: rd_csr_d1 <= SYSID;
                        6'h01: rd_csr_d1 <= {28'd0, (v_sat_cnt != 32'd0), (g_sat_cnt != 32'd0), done, busy};
                        6'h03: rd_csr_d1 <= {28'd0, cfg_auto_clear_counts, cfg_auto_clear_state, cfg_shuffle, cfg_lesion};
                        6'h04: rd_csr_d1 <= {21'd0, cfg_n_neurons};
                        6'h05: rd_csr_d1 <= {19'd0, cfg_n_plastic};
                        6'h06: rd_csr_d1 <= cfg_n_steps;
                        6'h07: rd_csr_d1 <= cfg_seed;
                        6'h08: rd_csr_d1 <= cfg_k_dep_q;
                        6'h09: rd_csr_d1 <= {16'd0, cfg_lam_q};
                        6'h0A: rd_csr_d1 <= cycles[31:0];
                        6'h0B: rd_csr_d1 <= cycles[63:32];
                        6'h0C: rd_csr_d1 <= total_spikes[31:0];
                        6'h0D: rd_csr_d1 <= total_spikes[63:32];
                        6'h0E: rd_csr_d1 <= spike_hash[31:0];
                        6'h0F: rd_csr_d1 <= spike_hash[63:32];
                        6'h10: rd_csr_d1 <= g_sat_cnt;
                        6'h11: rd_csr_d1 <= v_sat_cnt;
                        6'h12: rd_csr_d1 <= weight_hash[31:0];
                        6'h13: rd_csr_d1 <= weight_hash[63:32];
                        6'h14: rd_csr_d1 <= step_done;
                        6'h15: rd_csr_d1 <= dan_sum_last;
                        default: rd_csr_d1 <= 32'hDEAD_BEEF;
                    endcase
                end
            end

            // Stage 2: return muxed CSR or RAM output with readdatavalid
            avs_readdatavalid <= rd_d1;
            if (rd_d1) begin
                case (rd_src_d1)
                    2'd1: avs_readdata <= hr_cnt_rdata;
                    2'd2: avs_readdata <= {{10{hr_v_rdata[21]}}, hr_v_rdata};
                    2'd3: avs_readdata <= {10'd0, hr_pw_rdata};
                    default: avs_readdata <= rd_csr_d1;
                endcase
            end
        end
    end
endmodule
`default_nettype wire
