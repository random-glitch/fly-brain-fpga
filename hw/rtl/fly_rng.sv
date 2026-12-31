// 8-stage pipelined 32-bit Murmur3 counter RNG, bit-exact with sim/fixed_point_model.py.
// Computes mix32(mix32(h_in)) >> 8 where h_in = seed + step * 0x9E3779B1 + nid * 0x85EBCA77.
// Each 32x32 constant multiply is split into 16x16 partial products so every DSP stage
// closes >250 MHz on Stratix V speed-grade 3 with zero DSP cascading.
// Latency from inputs registered at posedge clk to u24 output: 8 clock cycles.
`default_nettype none
module fly_rng (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        valid_in,
    input  wire [31:0] h_in,
    output logic       valid_out,
    output logic [23:0] u24
);
    localparam logic [15:0] M1_LO = 16'hCA6B;
    localparam logic [15:0] M1_HI = 16'h85EB;
    localparam logic [15:0] M2_LO = 16'hAE35;
    localparam logic [15:0] M2_HI = 16'hC2B2;

    logic        v0, v1, v2, v3, v4, v5, v6, v7;
    logic [31:0] p1_ll, p2_ll, p3_ll, p4_ll;
    logic [15:0] p1_lh, p1_hl, p2_lh, p2_hl, p3_lh, p3_hl, p4_lh, p4_hl;
    logic [31:0] s1_m, s2_m, s3_m, s4_m;

    wire [31:0] a1 = h_in ^ {16'd0, h_in[31:16]};
    wire [31:0] a2 = s1_m ^ {13'd0, s1_m[31:13]};
    wire [31:0] h1 = s2_m ^ {16'd0, s2_m[31:16]};
    wire [31:0] a3 = h1   ^ {16'd0, h1[31:16]};
    wire [31:0] a4 = s3_m ^ {13'd0, s3_m[31:13]};
    wire [31:0] h2 = s4_m ^ {16'd0, s4_m[31:16]};

    wire [31:0] t1_lh = {16'd0, a1[15:0]}  * {16'd0, M1_HI};
    wire [31:0] t1_hl = {16'd0, a1[31:16]} * {16'd0, M1_LO};
    wire [31:0] t2_lh = {16'd0, a2[15:0]}  * {16'd0, M2_HI};
    wire [31:0] t2_hl = {16'd0, a2[31:16]} * {16'd0, M2_LO};
    wire [31:0] t3_lh = {16'd0, a3[15:0]}  * {16'd0, M1_HI};
    wire [31:0] t3_hl = {16'd0, a3[31:16]} * {16'd0, M1_LO};
    wire [31:0] t4_lh = {16'd0, a4[15:0]}  * {16'd0, M2_HI};
    wire [31:0] t4_hl = {16'd0, a4[31:16]} * {16'd0, M2_LO};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v0 <= 1'b0; v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0;
            v4 <= 1'b0; v5 <= 1'b0; v6 <= 1'b0; v7 <= 1'b0;
            p1_ll <= 32'd0; p1_lh <= 16'd0; p1_hl <= 16'd0; s1_m <= 32'd0;
            p2_ll <= 32'd0; p2_lh <= 16'd0; p2_hl <= 16'd0; s2_m <= 32'd0;
            p3_ll <= 32'd0; p3_lh <= 16'd0; p3_hl <= 16'd0; s3_m <= 32'd0;
            p4_ll <= 32'd0; p4_lh <= 16'd0; p4_hl <= 16'd0; s4_m <= 32'd0;
        end else begin
            // Mix #1, multiply 1 (a1 * M1)
            v0    <= valid_in;
            p1_ll <= {16'd0, a1[15:0]} * {16'd0, M1_LO};
            p1_lh <= t1_lh[15:0];
            p1_hl <= t1_hl[15:0];
            v1    <= v0;
            s1_m  <= p1_ll + {(p1_lh + p1_hl), 16'd0};

            // Mix #1, multiply 2 (a2 * M2)
            v2    <= v1;
            p2_ll <= {16'd0, a2[15:0]} * {16'd0, M2_LO};
            p2_lh <= t2_lh[15:0];
            p2_hl <= t2_hl[15:0];
            v3    <= v2;
            s2_m  <= p2_ll + {(p2_lh + p2_hl), 16'd0};

            // Mix #2, multiply 1 (a3 * M1)
            v4    <= v3;
            p3_ll <= {16'd0, a3[15:0]} * {16'd0, M1_LO};
            p3_lh <= t3_lh[15:0];
            p3_hl <= t3_hl[15:0];
            v5    <= v4;
            s3_m  <= p3_ll + {(p3_lh + p3_hl), 16'd0};

            // Mix #2, multiply 2 (a4 * M2)
            v6    <= v5;
            p4_ll <= {16'd0, a4[15:0]} * {16'd0, M2_LO};
            p4_lh <= t4_lh[15:0];
            p4_hl <= t4_hl[15:0];
            v7    <= v6;
            s4_m  <= p4_ll + {(p4_lh + p4_hl), 16'd0};
        end
    end

    assign valid_out = v7;
    assign u24       = h2[31:8];
endmodule
`default_nettype wire
