// Data-driven Avalon-MM + realistic 512-bit DDR3 testbench for fly_brain_host.
// Simulates variable-latency DDR3 bursts with pseudo-random waitrequest stalls
// to verify credit control, 16-lane LIF/delivery overlap, 8-edge bank collisions,
// and bit-exact match against sim/fixed_point_model.py.
//
// Command file format (+CMD=<path>):
//   W <hex_byte_addr> <hex_u32>   Avalon-MM write
//   POLL                          Wait until STATUS[0] (busy) == 0 and STATUS[2] (ddr_host_busy) == 0
//   E <hex_byte_addr> <hex_u32>   Avalon-MM read and assert exact equality
//   P <label> <hex_byte_addr>     Avalon-MM read and print
`timescale 1ns/1ps
`default_nettype none

module tb_fly_brain #(
    parameter int PER_LANE = 64             // 1,024 neurons max in fast sim
);
    localparam int DDR_BEATS = 8192;        // 512 KiB behavioral DDR3

    logic clk = 1'b0;
    always #2.5 clk = ~clk;                 // 200 MHz

    logic rst = 1'b1;

    // Host Avalon-MM
    logic [16:0] av_address = 17'd0;
    logic        av_read = 1'b0;
    logic        av_write = 1'b0;
    logic [31:0] av_writedata = 32'd0;
    wire         av_waitrequest;
    wire  [31:0] av_readdata;
    wire         av_readdatavalid;

    // 512-bit DDR3 interface
    wire         ddr_read;
    wire         ddr_write;
    wire  [25:0] ddr_address;
    wire  [3:0]  ddr_burstcount;
    wire [511:0] ddr_writedata;
    wire  [63:0] ddr_byteenable;
    logic        ddr_waitrequest = 1'b0;
    logic        ddr_readdatavalid = 1'b0;
    logic [511:0] ddr_readdata = 512'd0;

    wire led_busy, pcie_rst;

    fly_brain_host #(
        .PER_LANE(PER_LANE),
        .DDR_AW(26)
    ) dut (
        .clk(clk), .rst(rst),
        .av_address(av_address), .av_read(av_read), .av_write(av_write),
        .av_writedata(av_writedata), .av_byteenable(4'hF),
        .av_waitrequest(av_waitrequest), .av_readdata(av_readdata),
        .av_readdatavalid(av_readdatavalid),
        .ddr_read(ddr_read), .ddr_write(ddr_write), .ddr_address(ddr_address),
        .ddr_burstcount(ddr_burstcount), .ddr_writedata(ddr_writedata),
        .ddr_byteenable(ddr_byteenable), .ddr_waitrequest(ddr_waitrequest),
        .ddr_readdatavalid(ddr_readdatavalid), .ddr_readdata(ddr_readdata),
        .led_busy(led_busy), .pcie_rst(pcie_rst),
        .ext_status(32'h0002_808f),
        .board_status({8'd1, 8'd168, 1'b0, 1'b1, 1'b1})
    );

    // ------------------------------------------------------------------
    // Behavioral 512-bit DDR3 model with pipelined bursts & random stalls
    // ------------------------------------------------------------------
    logic [511:0] ddr_mem [0:DDR_BEATS-1];
    logic [25:0]  rq_addr [0:255];
    integer       rq_due  [0:255];
    integer       rq_head = 0, rq_tail = 0, rq_cnt = 0;
    integer       sim_cyc = 0;
    logic [31:0]  lfsr = 32'hACE1_1234;

    integer mi;
    initial begin
        for (mi = 0; mi < DDR_BEATS; mi = mi + 1)
            ddr_mem[mi] = 512'd0;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            sim_cyc <= 0;
            rq_head <= 0; rq_tail <= 0; rq_cnt <= 0;
            ddr_waitrequest <= 1'b0;
            ddr_readdatavalid <= 1'b0;
            ddr_readdata <= 512'd0;
            lfsr <= 32'hACE1_1234;
        end else begin
            sim_cyc <= sim_cyc + 1;
            lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
            // Inject ~25% random waitrequest stalls on DDR3 port
            ddr_waitrequest <= (lfsr[1:0] == 2'b11) || (rq_cnt > 180);

            if (ddr_write && !ddr_waitrequest) begin
                if (ddr_address < DDR_BEATS)
                    ddr_mem[ddr_address] <= ddr_writedata;
            end

            // Queue burst reads with variable latency (4..19 cycles)
            if (ddr_read && !ddr_waitrequest) begin
                integer bi, lat, idx;
                lat = 4 + (lfsr[5:2]);
                for (bi = 0; bi < ddr_burstcount; bi = bi + 1) begin
                    idx = (rq_tail + bi) & 255;
                    rq_addr[idx] <= ddr_address + bi;
                    rq_due[idx]  <= sim_cyc + lat + bi;
                end
                rq_tail <= (rq_tail + ddr_burstcount) & 255;
                rq_cnt  <= rq_cnt + ddr_burstcount - ((rq_cnt > 0 && sim_cyc >= rq_due[rq_head]) ? 1 : 0);
            end else if (rq_cnt > 0 && sim_cyc >= rq_due[rq_head]) begin
                rq_cnt <= rq_cnt - 1;
            end

            if (rq_cnt > 0 && sim_cyc >= rq_due[rq_head]) begin
                ddr_readdatavalid <= 1'b1;
                ddr_readdata      <= (rq_addr[rq_head] < DDR_BEATS) ? ddr_mem[rq_addr[rq_head]] : 512'd0;
                rq_head           <= (rq_head + 1) & 255;
            end else begin
                ddr_readdatavalid <= 1'b0;
            end
        end
    end

    // ------------------------------------------------------------------
    // Avalon-MM helper tasks
    // ------------------------------------------------------------------
    task automatic av_wr(input logic [16:0] addr, input logic [31:0] data);
        begin
            @(negedge clk);
            av_address   <= addr;
            av_writedata <= data;
            av_write     <= 1'b1;
            av_read      <= 1'b0;
            @(posedge clk);
            while (av_waitrequest) @(posedge clk);
            @(negedge clk);
            av_write <= 1'b0;
        end
    endtask

    task automatic av_rd(input logic [16:0] addr, output logic [31:0] data);
        begin
            @(negedge clk);
            av_address <= addr;
            av_read    <= 1'b1;
            av_write   <= 1'b0;
            @(posedge clk);
            while (av_waitrequest) @(posedge clk);
            @(negedge clk);
            av_read <= 1'b0;
            while (!av_readdatavalid) @(posedge clk);
            data = av_readdata;
        end
    endtask

    // ------------------------------------------------------------------
    // Command file driver
    // ------------------------------------------------------------------
    string cmd_path;
    integer fd, rc, checks, fails;
    string op, lbl;
    logic [31:0] a32, v32, got;
    integer poll_guard;

    initial begin
        if (!$value$plusargs("CMD=%s", cmd_path)) begin
            $display("ERROR: pass +CMD=<path>");
            $finish;
        end
        fd = $fopen(cmd_path, "r");
        if (fd == 0) begin
            $display("ERROR: cannot open %s", cmd_path);
            $finish;
        end

        repeat (8) @(posedge clk);
        rst <= 1'b0;
        repeat (4) @(posedge clk);

        checks = 0;
        fails  = 0;

        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%s", op);
            if (rc == 1) begin
                if (op == "W") begin
                    rc = $fscanf(fd, "%h %h", a32, v32);
                    av_wr(a32[16:0], v32);
                end else if (op == "POLL") begin
                    poll_guard = 0;
                    av_rd(17'h0004, got);
                    while ((got[0] || got[2]) && poll_guard < 5000000) begin
                        repeat (4) @(posedge clk);
                        av_rd(17'h0004, got);
                        poll_guard = poll_guard + 1;
                    end
                    if (got[0] || got[2]) begin
                        $display("FAIL: POLL timeout (STATUS=0x%08x)", got);
                        fails = fails + 1;
                    end
                end else if (op == "E") begin
                    rc = $fscanf(fd, "%h %h", a32, v32);
                    av_rd(a32[16:0], got);
                    checks = checks + 1;
                    if (got !== v32) begin
                        if (fails < 20)
                            $display("MISMATCH @0x%05x: got 0x%08x, expected 0x%08x", a32, got, v32);
                        fails = fails + 1;
                    end
                end else if (op == "P") begin
                    rc = $fscanf(fd, "%s %h", lbl, a32);
                    av_rd(a32[16:0], got);
                    $display("READ %s = 0x%08x (%0d)", lbl, got, got);
                end
            end
        end
        $fclose(fd);

        if (fails == 0) begin
            $display("PASS: %0d checks, 0 mismatches", checks);
        end else begin
            $display("FAIL: %0d/%0d mismatches", fails, checks);
        end
        $finish;
    end
endmodule
`default_nettype wire
