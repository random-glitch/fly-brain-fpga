// Portable simple dual-port RAM (1 write port, 1 registered read port).
// Infers Stratix V M20K block RAM in Quartus and simulates cleanly in iverilog.
//
// The array is split into chunks of depth <= 2048. A single >2048-deep
// array infers as one M20K per data bit (the fitter cannot merge the
// unmerged bit-slices before its block-count pre-check), which overflows
// the device's 2014 M20Ks for the 16-lane state RAMs. At depth <= 2048
// Quartus packs W bits into ceil(W/9) M20K blocks (2048x9 config), so
// e.g. an 8704x25 array uses 5 chunks x 3 blocks = 15 blocks instead of 25.
`default_nettype none

module sdp_ram_chunk #(
    parameter int W = 32,
    parameter int D = 2048,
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
    output wire [W-1:0]  rd
);
    localparam int CHUNK_D = 2048;
    localparam int NCH     = (D + CHUNK_D - 1) / CHUNK_D;
    localparam int COFF    = (NCH <= 1) ? 1 : $clog2(NCH);

    logic [W-1:0] chunk_rd [0:NCH-1];
    logic [AW-1:0] ra_d;

    // Read address delayed one cycle so the chunk-read register (captured
    // on ra) and the output mux use the same address.
    always_ff @(posedge clk) ra_d <= ra;

    genvar gi;
    generate
        for (gi = 0; gi < NCH; gi++) begin : g_chunk
            localparam int CD     = (gi == NCH - 1) ? (D - gi * CHUNK_D) : CHUNK_D;
            localparam int OFF_AW = (CD <= 1) ? 1 : $clog2(CD);
            sdp_ram_chunk #(.W(W), .D(CD)) u_chunk (
                .clk(clk),
                .we (we && (wa >> 11) == gi[COFF-1:0]),
                .wa (wa[OFF_AW-1:0]),
                .wd (wd),
                .ra (ra[OFF_AW-1:0]),
                .rd (chunk_rd[gi])
            );
        end
    endgenerate

    assign rd = chunk_rd[ra_d >> 11];
endmodule
`default_nettype wire
