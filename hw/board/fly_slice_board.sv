// Stratix V Catapult v2 ("Storey Peak") board wrapper for Phase 2 1,000-neuron slice.
// 125 MHz board clock -> PLL -> 200 MHz engine clock.
// JTAG-to-Avalon master (125 MHz) crosses into the 200 MHz engine domain via Qsys bridge.
// LEDS: 0 = 200 MHz heartbeat, 1 = PLL locked, 2 = engine busy.
`default_nettype none
module fly_slice_board (
    input  wire        CLK_125M,
    output logic [7:0] LEDS
);
    logic clk, locked;
    altera_pll #(
        .fractional_vco_multiplier("false"),
        .reference_clock_frequency("125.0 MHz"),
        .operation_mode("direct"),
        .number_of_clocks(1),
        .output_clock_frequency0("200.000000 MHz"),
        .phase_shift0("0 ps"),
        .duty_cycle0(50),
        .pll_type("General"),
        .pll_subtype("General")
    ) pll (
        .refclk(CLK_125M),
        .rst(1'b0),
        .outclk(clk),
        .locked(locked),
        .fboutclk(),
        .fbclk(1'b0)
    );

    // Board-clock POR for JTAG side
    logic [7:0] por = 8'd0;
    always_ff @(posedge CLK_125M) if (!por[7]) por <= por + 8'd1;

    // Synchronized reset release into 200 MHz engine clock
    logic [2:0] lk;
    always_ff @(posedge clk or negedge locked) begin
        if (!locked) lk <= 3'd0;
        else         lk <= {lk[1:0], 1'b1};
    end
    wire rst_n = lk[2];

    logic [17:0] address;
    logic        read, write, waitrequest, readdatavalid, busy;
    logic [3:0]  byteenable;
    logic [31:0] writedata, readdata;

    jtag_sys sys (
        .clk_j_clk(CLK_125M),
        .rst_j_reset_n(por[7]),
        .clk_e_clk(clk),
        .rst_e_reset_n(rst_n),
        .host_address(address),
        .host_read(read),
        .host_write(write),
        .host_writedata(writedata),
        .host_waitrequest(waitrequest),
        .host_readdata(readdata),
        .host_readdatavalid(readdatavalid),
        .host_burstcount(),
        .host_byteenable(byteenable),
        .host_debugaccess()
    );

    fly_slice_host u_host (
        .clk(clk),
        .rst_n(rst_n),
        .avs_address(address),
        .avs_read(read),
        .avs_write(write),
        .avs_writedata(writedata),
        .avs_waitrequest(waitrequest),
        .avs_readdata(readdata),
        .avs_readdatavalid(readdatavalid),
        .busy_out(busy)
    );

    logic [26:0] hb;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) hb <= 27'd0;
        else        hb <= hb + 27'd1;
    end

    assign LEDS = {5'b0, busy, locked, hb[26]};
endmodule
`default_nettype wire
