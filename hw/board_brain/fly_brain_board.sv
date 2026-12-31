// Catapult v2 ("Storey Peak") Whole-Brain Drosophila FPGA Top-Level (Phase 3):
//   - 72-bit ECC 4 GiB DDR3-1600 EMIF (afi_clk = 200 MHz)
//   - PCIe Gen2 x8 Hard IP (pcie1, BAR0 = 128 KiB fly_brain_host + Cra)
//   - JTAG-to-Avalon master fallback (125 MHz)
//   - 16-lane whole-brain spiking engine (N_MAX = 139,264 neurons, 15.1M synapses in DDR3)
//   - Stratix V on-chip die temperature sensor (stratixv_tsdblock)
//
// LEDs:
//   [7] 125M heartbeat   [6] DDR3 init_done   [5] DDR3 cal_success   [4] DDR3 cal_fail
//   [3] PCIe L0          [2] engine busy      [1] afi_reset_n        [0] afi_clk heartbeat
`default_nettype none

module fly_brain_board (
    input  wire        CLK_125M,
    // PCIe Gen2 x8 (edge slot, pcie1)
    input  wire        CLK_PCIE1,
    input  wire        PCIE1_PERSTN,
    input  wire  [7:0] PCIE1_SERIAL_RX,
    output wire  [7:0] PCIE1_SERIAL_TX,
    // 72-bit ECC DDR3-1600 (4 GiB)
    output wire [15:0] memory_mem_a,
    output wire  [2:0] memory_mem_ba,
    output wire  [0:0] memory_mem_ck,
    output wire  [0:0] memory_mem_ck_n,
    output wire  [0:0] memory_mem_cke,
    output wire  [0:0] memory_mem_cs_n,
    output wire  [8:0] memory_mem_dm,
    output wire  [0:0] memory_mem_ras_n,
    output wire  [0:0] memory_mem_cas_n,
    output wire  [0:0] memory_mem_we_n,
    output wire        memory_mem_reset_n,
    inout  wire [71:0] memory_mem_dq,
    inout  wire  [8:0] memory_mem_dqs,
    inout  wire  [8:0] memory_mem_dqs_n,
    output wire  [0:0] memory_mem_odt,
    input  wire        oct_rzqin,
    // Status LEDs
    output logic [7:0] LEDS
);
    // 125 MHz heartbeat & Stratix V die temperature sensor (~0.98 MHz = 125M / 128)
    logic [27:0] cntr = '0;
    always_ff @(posedge CLK_125M) cntr <= cntr + 1'd1;

    wire        tsd_clk = cntr[6];
    wire  [7:0] tsd_code;
    wire        tsd_done;
    logic       tsd_clr = 1'b1;
    logic [7:0] tsd_last = '0, tsd_n = '0;
    always_ff @(posedge tsd_clk) begin
        tsd_clr <= 1'b0;
        if (tsd_done && !tsd_clr) begin
            tsd_last <= tsd_code;
            tsd_n    <= tsd_n + 1'd1;
            tsd_clr  <= 1'b1;
        end
    end
    stratixv_tsdblock #(.clock_divider_enable("false")) tsd (
        .ce(1'b1), .clk(tsd_clk), .clr(tsd_clr), .tsdcaldone(tsd_done), .tsdcalo(tsd_code)
    );

    // Qsys system clocks, resets & status
    wire afi_clk, afi_reset_n;
    wire init_done, cal_success, cal_fail;

`ifdef FLY_CLK_R_125
    wire clk_r = CLK_125M;
`else
    (* preserve *) logic clk_r_reg = 1'b0;
    always_ff @(posedge afi_clk) clk_r_reg <= ~clk_r_reg;
    wire clk_r = clk_r_reg;
`endif

    // Synchronize afi_reset_n into afi_clk and clk_r
    logic [2:0] rst_afi_s, rst_r_s;
    always_ff @(posedge afi_clk or negedge afi_reset_n)
        if (!afi_reset_n) rst_afi_s <= '0; else rst_afi_s <= {rst_afi_s[1:0], 1'b1};
    wire rst_e = !rst_afi_s[2];

    always_ff @(posedge clk_r or negedge afi_reset_n)
        if (!afi_reset_n) rst_r_s <= '0; else rst_r_s <= {rst_r_s[1:0], 1'b1};
    wire rst_r_n = rst_r_s[2];

    // PCIe npor sequencer (wait for xcvr_reconfig + ~42 ms settle)
    localparam logic [31:0] TEST_IN = 32'h0000_00a8;
    logic [1:0]  sp1;
    logic [3:0]  la1;
    logic [4:0]  lt1;
    logic        rcfg_busy, pcie_rst;
    logic [22:0] pcie_por;
    (* preserve *) logic [1:0] prst_s;
    (* preserve *) logic       pcie_npor_r;

    always_ff @(posedge clk_r or negedge rst_r_n) begin
        if (!rst_r_n) begin
            pcie_por    <= '0;
            prst_s      <= '0;
            pcie_npor_r <= 1'b0;
        end else begin
            prst_s <= {prst_s[0], pcie_rst};
            if (!pcie_por[22]) begin
                if (rcfg_busy) pcie_por <= '0;
                else           pcie_por <= pcie_por + 1'b1;
            end
            pcie_npor_r <= pcie_por[22] & ~prst_s[1];
        end
    end

    // Avalon-MM BAR0/JTAG host slave & 512-bit DDR3 master
    logic [16:0]  av_address;
    logic         av_read, av_write, av_waitrequest, av_readdatavalid;
    logic [3:0]   av_byteenable;
    logic [31:0]  av_writedata, av_readdata;

    logic         ddr_read, ddr_write, ddr_waitrequest, ddr_readdatavalid;
    logic [25:0]  ddr_address;
    logic [3:0]   ddr_burstcount;
    logic [511:0] ddr_writedata, ddr_readdata;
    logic [63:0]  ddr_byteenable;
    logic         eng_busy;

    aa_sys sys (
        .clk_clk                            (CLK_125M),
        .reset_reset_n                      (1'b1),
        .afi_clk_clk                        (afi_clk),
        .afi_reset_reset_n                  (afi_reset_n),
        .clk_r_clk                          (clk_r),
        .rst_r_reset_n                      (rst_r_n),
        .ddr3_mem_status_local_init_done    (init_done),
        .ddr3_mem_status_local_cal_success  (cal_success),
        .ddr3_mem_status_local_cal_fail     (cal_fail),
        // DDR3 pins
        .memory_mem_a                       (memory_mem_a),
        .memory_mem_ba                      (memory_mem_ba),
        .memory_mem_ck                      (memory_mem_ck),
        .memory_mem_ck_n                    (memory_mem_ck_n),
        .memory_mem_cke                     (memory_mem_cke),
        .memory_mem_cs_n                    (memory_mem_cs_n),
        .memory_mem_dm                      (memory_mem_dm),
        .memory_mem_ras_n                   (memory_mem_ras_n),
        .memory_mem_cas_n                   (memory_mem_cas_n),
        .memory_mem_we_n                    (memory_mem_we_n),
        .memory_mem_reset_n                 (memory_mem_reset_n),
        .memory_mem_dq                      (memory_mem_dq),
        .memory_mem_dqs                     (memory_mem_dqs),
        .memory_mem_dqs_n                   (memory_mem_dqs_n),
        .memory_mem_odt                     (memory_mem_odt),
        .oct_rzqin                          (oct_rzqin),
        // 512-bit DDR3 Avalon-MM slave (byte-addressed: beat_addr << 6)
        .ddr_s0_waitrequest                 (ddr_waitrequest),
        .ddr_s0_readdata                    (ddr_readdata),
        .ddr_s0_readdatavalid               (ddr_readdatavalid),
        .ddr_s0_burstcount                  (ddr_burstcount),
        .ddr_s0_writedata                   (ddr_writedata),
        .ddr_s0_address                     ({ddr_address, 6'b0}),
        .ddr_s0_write                       (ddr_write),
        .ddr_s0_read                        (ddr_read),
        .ddr_s0_byteenable                  (ddr_byteenable),
        .ddr_s0_debugaccess                 (1'b0),
        // Host 32-bit BAR0/JTAG Avalon-MM master (0x00000..0x1FFFF)
        .host_waitrequest                   (av_waitrequest),
        .host_readdata                      (av_readdata),
        .host_readdatavalid                 (av_readdatavalid),
        .host_burstcount                    (),
        .host_writedata                     (av_writedata),
        .host_address                       (av_address),
        .host_write                         (av_write),
        .host_read                          (av_read),
        .host_byteenable                    (av_byteenable),
        .host_debugaccess                   (),
        // Tie off unused 128-bit PCIe bus-master DMA slave
        .pcie_dma_waitrequest               (),
        .pcie_dma_readdata                  (),
        .pcie_dma_readdatavalid             (),
        .pcie_dma_burstcount                (6'd1),
        .pcie_dma_writedata                 (128'd0),
        .pcie_dma_address                   (40'd0),
        .pcie_dma_write                     (1'b0),
        .pcie_dma_read                      (1'b0),
        .pcie_dma_byteenable                (16'hFFFF),
        .pcie_dma_debugaccess               (1'b0),
        // PCIe Gen2 x8
        .pcie1_refclk_clk                   (CLK_PCIE1),
        .pcie1_npor_npor                    (pcie_npor_r),
        .pcie1_npor_pin_perst               (PCIE1_PERSTN),
        .pcie1_reconfig_busy_reconfig_busy  (rcfg_busy),
        .pcie1_hip_ctrl_test_in             (TEST_IN),
        .pcie1_hip_ctrl_simu_mode_pipe      (1'b0),
        .pcie1_hip_serial_rx_in0            (PCIE1_SERIAL_RX[0]),
        .pcie1_hip_serial_rx_in1            (PCIE1_SERIAL_RX[1]),
        .pcie1_hip_serial_rx_in2            (PCIE1_SERIAL_RX[2]),
        .pcie1_hip_serial_rx_in3            (PCIE1_SERIAL_RX[3]),
        .pcie1_hip_serial_rx_in4            (PCIE1_SERIAL_RX[4]),
        .pcie1_hip_serial_rx_in5            (PCIE1_SERIAL_RX[5]),
        .pcie1_hip_serial_rx_in6            (PCIE1_SERIAL_RX[6]),
        .pcie1_hip_serial_rx_in7            (PCIE1_SERIAL_RX[7]),
        .pcie1_hip_serial_tx_out0           (PCIE1_SERIAL_TX[0]),
        .pcie1_hip_serial_tx_out1           (PCIE1_SERIAL_TX[1]),
        .pcie1_hip_serial_tx_out2           (PCIE1_SERIAL_TX[2]),
        .pcie1_hip_serial_tx_out3           (PCIE1_SERIAL_TX[3]),
        .pcie1_hip_serial_tx_out4           (PCIE1_SERIAL_TX[4]),
        .pcie1_hip_serial_tx_out5           (PCIE1_SERIAL_TX[5]),
        .pcie1_hip_serial_tx_out6           (PCIE1_SERIAL_TX[6]),
        .pcie1_hip_serial_tx_out7           (PCIE1_SERIAL_TX[7]),
        .pcie1_hip_currentspeed_currentspeed(sp1),
        .pcie1_hip_status_lane_act          (la1),
        .pcie1_hip_status_dlup              (),
        .pcie1_hip_status_ltssmstate        (lt1),
        .pcie1_hip_status_derr_cor_ext_rcv  (),
        .pcie1_hip_status_derr_cor_ext_rpl  (),
        .pcie1_hip_status_derr_rpl          (),
        .pcie1_hip_status_dlup_exit         (),
        .pcie1_hip_status_ev128ns           (),
        .pcie1_hip_status_ev1us             (),
        .pcie1_hip_status_hotrst_exit       (),
        .pcie1_hip_status_int_status        (),
        .pcie1_hip_status_l2_exit           (),
        .pcie1_hip_status_rx_par_err        (),
        .pcie1_hip_status_tx_par_err        (),
        .pcie1_hip_status_cfg_par_err       (),
        .pcie1_hip_status_ko_cpl_spc_header (),
        .pcie1_hip_status_ko_cpl_spc_data   ()
    );

    wire        up1        = (lt1 == 5'h0f);
    wire [31:0] ext_status = {14'b0, pcie_npor_r, rcfg_busy, sp1, 2'b0, la1, up1, 2'b0, lt1};
    wire [18:0] brd_status = {tsd_n, tsd_last, cal_fail, cal_success, init_done};

    fly_brain_host #(
        .PER_LANE(8704),
        .DDR_AW(26)
    ) u_host (
        .clk               (afi_clk),
        .rst               (rst_e),
        .av_address        (av_address),
        .av_read           (av_read),
        .av_write          (av_write),
        .av_writedata      (av_writedata),
        .av_byteenable     (av_byteenable),
        .av_waitrequest    (av_waitrequest),
        .av_readdata       (av_readdata),
        .av_readdatavalid  (av_readdatavalid),
        .ddr_read          (ddr_read),
        .ddr_write         (ddr_write),
        .ddr_address       (ddr_address),
        .ddr_burstcount    (ddr_burstcount),
        .ddr_writedata     (ddr_writedata),
        .ddr_byteenable    (ddr_byteenable),
        .ddr_waitrequest   (ddr_waitrequest),
        .ddr_readdatavalid (ddr_readdatavalid),
        .ddr_readdata      (ddr_readdata),
        .led_busy          (eng_busy),
        .pcie_rst          (pcie_rst),
        .ext_status        (ext_status),
        .board_status      (brd_status)
    );

    logic [27:0] hb_afi;
    always_ff @(posedge afi_clk) hb_afi <= hb_afi + 1'b1;
    (* preserve *) logic up_s1, up_s2;
    always_ff @(posedge afi_clk) begin up_s1 <= up1; up_s2 <= up_s1; end
    always_ff @(posedge afi_clk)
        LEDS <= {cntr[26], init_done, cal_success, cal_fail, up_s2, eng_busy, rst_afi_s[2], hb_afi[27]};
endmodule
`default_nettype wire
