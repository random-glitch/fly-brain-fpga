// Portable simple dual-port RAM (1 write port, 1 registered read port).
// Infers Stratix V M20K block RAM in Quartus and simulates cleanly in iverilog.
`default_nettype none
module sdp_ram #(
    parameter int W  = 32,
    parameter int D  = 1024,
    parameter int AW = (D <= 1) ? 1 : $clog2(D)
) (
    input  wire          clk,
    input  wire          we,
    input  wire [AW-1:0] wa,
    input  wire [W-1:0]  wd,
    input  wire [AW-1:0] ra,
    output logic [W-1:0] rd
);
    (* ramstyle = "M20K, no_rw_check" *) logic [W-1:0] mem [0:D-1];

`ifdef __ICARUS__
    integer init_i;
    initial begin
        for (init_i = 0; init_i < D; init_i = init_i + 1)
            mem[init_i] = '0;
        rd = '0;
    end
`endif

    always_ff @(posedge clk) begin
        if (we) mem[wa] <= wd;
        rd <= mem[ra];
    end
endmodule
`default_nettype wire
