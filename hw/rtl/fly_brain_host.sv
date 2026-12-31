// Avalon-MM BAR0 / JTAG host wrapper + 512-bit DDR3 PIO stream around fly_brain_engine.
// Runs directly in the DDR3 EMIF afi_clk (200 MHz) domain with zero CDC to DDR3.
//
// Byte address map (17-bit byte address = 128 KiB window matching aa_sys xbr):
//   0x0000 R  SYSID               = 32'hFB03_0001
//   0x0004 R  STATUS              : [0] busy, [1] done, [2] ddr_host_busy,
//                                   [3] ddr_init_done, [4] ddr_cal_success, [5] ddr_cal_fail,
//                                   [6] pcie_l0, [15:8] tsd_code (degC = code - 128),
//                                   [23:16] tsd_samples
//   0x0008 W  CTRL                : [0] cmd_run (pulse), [1] cmd_reset_state (pulse),
//                                   [2] cmd_clear_counts (pulse), [3] pcie_rst (level),
//                                   [4] ddr_rd_go (pulse), [5] ddr_wr_go (pulse),
//                                   [6] soft_rst (level)
//   0x000C RW CFG_N_NEURONS       (default 138639)
//   0x0010 RW CFG_N_STEPS
//   0x0014 RW CFG_SEED
//   0x0018 RW CFG_UNIFORM_PROB    (24-bit Poisson prob for all neurons when nonzero)
//   0x001C RW CFG_FLAGS           ([0]=rst_before_run, [1]=clr_cnt_before_run,
//                                  [2]=bypass_ddr3, [3]=uniform_add)
//   0x0020..0x0038 RW CFG_STIM_PROB[1..7]
//   0x0040 R  CYCLES_LO           0x0044 R  CYCLES_HI
//   0x0048 R  TOTAL_SPIKES_LO     0x004C R  TOTAL_SPIKES_HI
//   0x0050 R  SPIKE_HASH_LO       0x0054 R  SPIKE_HASH_HI
//   0x0058 R  G_SAT_CNT           0x005C R  V_SAT_CNT
//   0x0060 R  STEP_DONE
//   0x0064 R  DDR_BEATS_LO        0x0068 R  DDR_BEATS_HI
//   0x006C R  LIF_WAIT_CYCLES     0x0070 R  DELIV_WAIT_CYCLES
//   0x0080 RW CSR_PTR_ADDR        (auto-inc on CSR_PTR_DATA write)
//   0x0084 W  CSR_PTR_DATA        (writes {n_beats[9:0], base_beat[21:0]})
//   0x0088 RW STIM_ROW_ADDR       (auto-inc on STIM_ROW_HI write)
//   0x008C W  STIM_ROW_LO         (lanes 0..7 x 3b = [23:0])
//   0x0090 W  STIM_ROW_HI         (lanes 8..15 x 3b = [23:0], commits row)
//   0x0094 RW CNT_RD_ADDR         (17-bit pair idx = {row, pair[2:0]}, auto-inc on CNT_RD_DATA read)
//   0x0098 R  CNT_RD_DATA         ({cnt[2k+1], cnt[2k]})
//   0x00A0 RW DDR_PTR             (26-bit 512b beat address, auto-inc on PIO write/read)
//   0x00B0 R  EXT_STATUS          (board PCIe LTSSM / speed / lanes)
//   0x3800..0x383C W DDR_WBUF[0..15] (word 0..14 stage; word 15 commits 512b beat to DDR_PTR++)
//   0x4400..0x443C R DDR_RBUF[0..15] (16 x 32b words from last ddr_rd_go)
`default_nettype none
module fly_brain_host #(
    parameter int PER_LANE = 8704,
    parameter int ROW_AW   = (PER_LANE <= 1) ? 1 : $clog2(PER_LANE),
    parameter int N_MAX    = 16 * PER_LANE,
    parameter int NID_AW   = (N_MAX <= 1) ? 1 : $clog2(N_MAX),
    parameter int DDR_AW   = 26
) (
    input  wire                clk,
    input  wire                rst,                // active-high sync reset

    // 32-bit Avalon-MM slave (BAR0 128 KiB / JTAG)
    input  wire  [16:0]        av_address,
    input  wire                av_read,
    input  wire                av_write,
    input  wire  [31:0]        av_writedata,
    input  wire  [3:0]         av_byteenable,
    output logic               av_waitrequest,
    output logic [31:0]        av_readdata,
    output logic               av_readdatavalid,

    // 512-bit Avalon-MM DDR3 master (64-byte beat address)
    output logic               ddr_read,
    output logic               ddr_write,
    output logic [DDR_AW-1:0]  ddr_address,
    output logic [3:0]         ddr_burstcount,
    output logic [511:0]       ddr_writedata,
    output logic [63:0]        ddr_byteenable,
    input  wire                ddr_waitrequest,
    input  wire                ddr_readdatavalid,
    input  wire  [511:0]       ddr_readdata,

    // Board telemetry / control
    output wire                led_busy,
    output logic               pcie_rst,
    input  wire  [31:0]        ext_status,
    input  wire  [18:0]        board_status        // {tsd_n[7:0], tsd_last[7:0], cal_fail, cal_ok, init_done}
);
    localparam logic [31:0] SYSID = 32'hFB03_0001;

    // Resynchronize board_status & ext_status into afi_clk
    (* preserve *) logic [18:0] bs1, bs2;
    (* preserve *) logic [31:0] xs1, xs2;
    always_ff @(posedge clk) begin
        bs1 <= board_status; bs2 <= bs1;
        xs1 <= ext_status;   xs2 <= xs1;
    end

    // Host configuration registers
    logic        soft_rst;
    logic [17:0] cfg_n_neurons;
    logic [31:0] cfg_n_steps;
    logic [31:0] cfg_seed;
    logic [23:0] cfg_uniform_prob;
    logic [3:0]  cfg_flags;
    logic [23:0] cfg_stim_prob [1:7];

    logic [NID_AW-1:0] csr_ptr_addr;
    logic [ROW_AW-1:0] stim_row_addr;
    logic [23:0]       stim_lo_hold;
    logic [ROW_AW+2:0] cnt_rd_addr;

    // Engine interface signals
    logic        cmd_run, cmd_reset_state, cmd_clear_counts;
    logic        host_csr_we;
    logic [31:0] host_csr_wd;
    logic        host_stim_we;
    logic [47:0] host_stim_grps;
    wire  [31:0] host_cnt_pair_rd;

    wire               eng_ddr_read;
    wire [DDR_AW-1:0]  eng_ddr_address;
    wire [3:0]         eng_ddr_burstcount;

    wire        eng_busy, eng_done;
    wire [63:0] eng_cycles, eng_total_spikes, eng_spike_hash, eng_ddr_beats;
    wire [31:0] eng_g_sat_cnt, eng_v_sat_cnt, eng_step_done;
    wire [31:0] eng_lif_wait, eng_deliv_wait;

    wire eng_rst_n = !(rst || soft_rst);
    assign led_busy = eng_busy;

    // Host 512-bit DDR3 PIO state machine
    logic [DDR_AW-1:0] ddr_ptr;
    logic [31:0]       ddr_wbuf [0:15];
    logic [31:0]       ddr_rbuf [0:15];
    logic              pio_wr_req, pio_rd_req, pio_rd_wait;
    wire               ddr_host_busy = pio_wr_req || pio_rd_req || pio_rd_wait;

    // Mux 512-bit DDR3 port: engine owns DDR3 while eng_busy, host PIO while !eng_busy
    always_comb begin
        ddr_byteenable = 64'hFFFF_FFFF_FFFF_FFFF;
        for (int i = 0; i < 16; i = i + 1)
            ddr_writedata[32*i +: 32] = ddr_wbuf[i];

        if (eng_busy) begin
            ddr_read       = eng_ddr_read;
            ddr_write      = 1'b0;
            ddr_address    = eng_ddr_address;
            ddr_burstcount = eng_ddr_burstcount;
        end else begin
            ddr_read       = pio_rd_req;
            ddr_write      = pio_wr_req;
            ddr_address    = ddr_ptr;
            ddr_burstcount = 4'd1;
        end
    end

    fly_brain_engine #(
        .PER_LANE(PER_LANE),
        .ROW_AW(ROW_AW),
        .N_MAX(N_MAX),
        .NID_AW(NID_AW),
        .DDR_AW(DDR_AW)
    ) u_eng (
        .clk(clk), .rst_n(eng_rst_n),
        .cmd_run(cmd_run),
        .cmd_reset_state(cmd_reset_state),
        .cmd_clear_counts(cmd_clear_counts),
        .cfg_n_neurons(cfg_n_neurons),
        .cfg_n_steps(cfg_n_steps),
        .cfg_seed(cfg_seed),
        .cfg_uniform_prob(cfg_uniform_prob),
        .cfg_flags(cfg_flags),
        .cfg_stim_prob_1(cfg_stim_prob[1]),
        .cfg_stim_prob_2(cfg_stim_prob[2]),
        .cfg_stim_prob_3(cfg_stim_prob[3]),
        .cfg_stim_prob_4(cfg_stim_prob[4]),
        .cfg_stim_prob_5(cfg_stim_prob[5]),
        .cfg_stim_prob_6(cfg_stim_prob[6]),
        .cfg_stim_prob_7(cfg_stim_prob[7]),
        .host_csr_we(host_csr_we),
        .host_csr_wa(csr_ptr_addr),
        .host_csr_wd(host_csr_wd),
        .host_stim_we(host_stim_we),
        .host_stim_row(stim_row_addr),
        .host_stim_grps(host_stim_grps),
        .host_cnt_row(cnt_rd_addr[ROW_AW+2:3]),
        .host_cnt_pair(cnt_rd_addr[2:0]),
        .host_cnt_pair_rd(host_cnt_pair_rd),
        .ddr_read(eng_ddr_read),
        .ddr_address(eng_ddr_address),
        .ddr_burstcount(eng_ddr_burstcount),
        .ddr_waitrequest(ddr_waitrequest),
        .ddr_readdatavalid(eng_busy && ddr_readdatavalid),
        .ddr_readdata(ddr_readdata),
        .busy(eng_busy),
        .done(eng_done),
        .cycles(eng_cycles),
        .total_spikes(eng_total_spikes),
        .spike_hash(eng_spike_hash),
        .g_sat_cnt(eng_g_sat_cnt),
        .v_sat_cnt(eng_v_sat_cnt),
        .step_done(eng_step_done),
        .ddr_beats(eng_ddr_beats),
        .lif_wait_cycles(eng_lif_wait),
        .deliv_wait_cycles(eng_deliv_wait)
    );

    // ------------------------------------------------------------------
    // Avalon-MM slave control & pipelined readback
    // ------------------------------------------------------------------
    wire [14:0] wa = av_address[16:2];  // 32-bit word address
    // Backpressure DDR_WBUF writes while a previous PIO DDR3 beat is still committing
    wire is_ddr_wbuf = (wa[14:4] == 11'h0E0); // 0x3800..0x383C (word 0x0E00..0x0E0F)
    wire is_ddr_rbuf = (wa[14:4] == 11'h110); // 0x4400..0x443C (word 0x1100..0x110F)
    wire is_cnt_rd   = (wa == 15'h0026);      // 0x0098

    // 2-stage read pipeline so CNT_RD_DATA (1-cycle M20K latency after cnt_rd_addr update) is always valid
    logic        rd_p1_v, rd_p1_is_cnt;
    logic [31:0] rd_p1_data;
    logic        cnt_addr_dirty;

    // Stall CNT_RD_DATA reads for 1 cycle right after cnt_rd_addr changes so u_cnt_ram latches new row
    assign av_waitrequest = (av_write && is_ddr_wbuf && ddr_host_busy)
                         || (av_read && is_cnt_rd && cnt_addr_dirty);

    integer i;
    always_ff @(posedge clk) begin
        if (rst) begin
            soft_rst <= 1'b0;
            pcie_rst <= 1'b0;
            cfg_n_neurons <= 18'd138639;
            cfg_n_steps <= 32'd0;
            cfg_seed <= 32'd0;
            cfg_uniform_prob <= 24'd0;
            cfg_flags <= 4'd0;
            for (i = 1; i <= 7; i = i + 1) cfg_stim_prob[i] <= 24'd0;

            csr_ptr_addr <= '0;
            stim_row_addr <= '0;
            stim_lo_hold <= 24'd0;
            cnt_rd_addr <= '0;
            cnt_addr_dirty <= 1'b0;

            cmd_run <= 1'b0; cmd_reset_state <= 1'b0; cmd_clear_counts <= 1'b0;
            host_csr_we <= 1'b0; host_csr_wd <= 32'd0;
            host_stim_we <= 1'b0; host_stim_grps <= 48'd0;

            ddr_ptr <= '0;
            pio_wr_req <= 1'b0; pio_rd_req <= 1'b0; pio_rd_wait <= 1'b0;
            for (i = 0; i < 16; i = i + 1) begin
                ddr_wbuf[i] <= 32'd0;
                ddr_rbuf[i] <= 32'd0;
            end

            rd_p1_v <= 1'b0; rd_p1_is_cnt <= 1'b0; rd_p1_data <= 32'd0;
            av_readdatavalid <= 1'b0; av_readdata <= 32'd0;
        end else begin
            cmd_run          <= 1'b0;
            cmd_reset_state  <= 1'b0;
            cmd_clear_counts <= 1'b0;
            host_csr_we      <= 1'b0;
            host_stim_we     <= 1'b0;
            cnt_addr_dirty   <= 1'b0;

            // Advance auto-inc pointers on the cycle AFTER write strobe
            if (host_csr_we)  csr_ptr_addr  <= csr_ptr_addr + 1'b1;
            if (host_stim_we) stim_row_addr <= stim_row_addr + 1'b1;

            // Host DDR3 PIO handshakes
            if (pio_wr_req && !ddr_waitrequest) begin
                pio_wr_req <= 1'b0;
                ddr_ptr    <= ddr_ptr + 1'b1;
            end
            if (pio_rd_req && !ddr_waitrequest) begin
                pio_rd_req  <= 1'b0;
                pio_rd_wait <= 1'b1;
                ddr_ptr     <= ddr_ptr + 1'b1;
            end
            if (pio_rd_wait && !eng_busy && ddr_readdatavalid) begin
                pio_rd_wait <= 1'b0;
                for (i = 0; i < 16; i = i + 1)
                    ddr_rbuf[i] <= ddr_readdata[32*i +: 32];
            end

            // Avalon-MM Writes
            if (av_write && !av_waitrequest) begin
                if (is_ddr_wbuf) begin
                    ddr_wbuf[wa[3:0]] <= av_writedata;
                    if (wa[3:0] == 4'd15 && !eng_busy) begin
                        pio_wr_req <= 1'b1;
                    end
                end else begin
                    case (wa)
                        15'h0002: begin // 0x0008 CTRL
                            cmd_run          <= av_writedata[0];
                            cmd_reset_state  <= av_writedata[1];
                            cmd_clear_counts <= av_writedata[2];
                            pcie_rst         <= av_writedata[3];
                            if (av_writedata[4] && !eng_busy && !ddr_host_busy) pio_rd_req <= 1'b1;
                            if (av_writedata[5] && !eng_busy && !ddr_host_busy) pio_wr_req <= 1'b1;
                            soft_rst         <= av_writedata[6];
                        end
                        15'h0003: cfg_n_neurons    <= av_writedata[17:0];  // 0x000C
                        15'h0004: cfg_n_steps      <= av_writedata;        // 0x0010
                        15'h0005: cfg_seed         <= av_writedata;        // 0x0014
                        15'h0006: cfg_uniform_prob <= av_writedata[23:0];  // 0x0018
                        15'h0007: cfg_flags        <= av_writedata[3:0];   // 0x001C
                        15'h0008: cfg_stim_prob[1] <= av_writedata[23:0];  // 0x0020
                        15'h0009: cfg_stim_prob[2] <= av_writedata[23:0];  // 0x0024
                        15'h000A: cfg_stim_prob[3] <= av_writedata[23:0];  // 0x0028
                        15'h000B: cfg_stim_prob[4] <= av_writedata[23:0];  // 0x002C
                        15'h000C: cfg_stim_prob[5] <= av_writedata[23:0];  // 0x0030
                        15'h000D: cfg_stim_prob[6] <= av_writedata[23:0];  // 0x0034
                        15'h000E: cfg_stim_prob[7] <= av_writedata[23:0];  // 0x0038
                        15'h0020: csr_ptr_addr     <= av_writedata[NID_AW-1:0]; // 0x0080
                        15'h0021: begin                                    // 0x0084
                            host_csr_we <= 1'b1;
                            host_csr_wd <= av_writedata;
                        end
                        15'h0022: stim_row_addr    <= av_writedata[ROW_AW-1:0]; // 0x0088
                        15'h0023: stim_lo_hold     <= av_writedata[23:0];  // 0x008C
                        15'h0024: begin                                    // 0x0090
                            host_stim_we   <= 1'b1;
                            host_stim_grps <= {av_writedata[23:0], stim_lo_hold};
                        end
                        15'h0025: begin                                    // 0x0094
                            cnt_rd_addr    <= av_writedata[ROW_AW+2:0];
                            cnt_addr_dirty <= 1'b1;
                        end
                        15'h0028: ddr_ptr          <= av_writedata[DDR_AW-1:0]; // 0x00A0
                        default: ;
                    endcase
                end
            end

            // Avalon-MM Reads (1-cycle registered response)
            rd_p1_v      <= av_read && !av_waitrequest;
            rd_p1_is_cnt <= 1'b0;
            rd_p1_data   <= 32'd0;

            if (av_read && !av_waitrequest) begin
                if (is_ddr_rbuf) begin
                    rd_p1_data <= ddr_rbuf[wa[3:0]];
                end else if (is_cnt_rd) begin
                    rd_p1_is_cnt   <= 1'b1;
                    rd_p1_data     <= host_cnt_pair_rd;
                    cnt_rd_addr    <= cnt_rd_addr + 1'b1;
                    if (cnt_rd_addr[2:0] == 3'd7) cnt_addr_dirty <= 1'b1;
                end else begin
                    case (wa)
                        15'h0000: rd_p1_data <= SYSID;
                        15'h0001: rd_p1_data <= {8'd0, bs2[18:11], bs2[10:3], 1'b0, xs2[7],
                                                 bs2[2], bs2[1], bs2[0], ddr_host_busy, eng_done, eng_busy};
                        15'h0003: rd_p1_data <= {14'd0, cfg_n_neurons};
                        15'h0004: rd_p1_data <= cfg_n_steps;
                        15'h0005: rd_p1_data <= cfg_seed;
                        15'h0006: rd_p1_data <= {8'd0, cfg_uniform_prob};
                        15'h0007: rd_p1_data <= {28'd0, cfg_flags};
                        15'h0008: rd_p1_data <= {8'd0, cfg_stim_prob[1]};
                        15'h0009: rd_p1_data <= {8'd0, cfg_stim_prob[2]};
                        15'h000A: rd_p1_data <= {8'd0, cfg_stim_prob[3]};
                        15'h000B: rd_p1_data <= {8'd0, cfg_stim_prob[4]};
                        15'h000C: rd_p1_data <= {8'd0, cfg_stim_prob[5]};
                        15'h000D: rd_p1_data <= {8'd0, cfg_stim_prob[6]};
                        15'h000E: rd_p1_data <= {8'd0, cfg_stim_prob[7]};
                        15'h0010: rd_p1_data <= eng_cycles[31:0];       // 0x0040
                        15'h0011: rd_p1_data <= eng_cycles[63:32];      // 0x0044
                        15'h0012: rd_p1_data <= eng_total_spikes[31:0]; // 0x0048
                        15'h0013: rd_p1_data <= eng_total_spikes[63:32];// 0x004C
                        15'h0014: rd_p1_data <= eng_spike_hash[31:0];   // 0x0050
                        15'h0015: rd_p1_data <= eng_spike_hash[63:32];  // 0x0054
                        15'h0016: rd_p1_data <= eng_g_sat_cnt;          // 0x0058
                        15'h0017: rd_p1_data <= eng_v_sat_cnt;          // 0x005C
                        15'h0018: rd_p1_data <= eng_step_done;          // 0x0060
                        15'h0019: rd_p1_data <= eng_ddr_beats[31:0];    // 0x0064
                        15'h001A: rd_p1_data <= eng_ddr_beats[63:32];   // 0x0068
                        15'h001B: rd_p1_data <= eng_lif_wait;           // 0x006C
                        15'h001C: rd_p1_data <= eng_deliv_wait;         // 0x0070
                        15'h0020: rd_p1_data <= {{(32-NID_AW){1'b0}}, csr_ptr_addr};
                        15'h0022: rd_p1_data <= {{(32-ROW_AW){1'b0}}, stim_row_addr};
                        15'h0025: rd_p1_data <= {{(29-ROW_AW){1'b0}}, cnt_rd_addr};
                        15'h0028: rd_p1_data <= {{(32-DDR_AW){1'b0}}, ddr_ptr};
                        15'h002C: rd_p1_data <= xs2;                    // 0x00B0
                        default:  rd_p1_data <= 32'd0;
                    endcase
                end
            end

            av_readdatavalid <= rd_p1_v;
            av_readdata      <= rd_p1_data;
        end
    end
endmodule
`default_nettype wire
