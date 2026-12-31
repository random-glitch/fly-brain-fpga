// Data-driven Avalon-MM testbench for fly_slice_host (iverilog -g2012).
// Reads a command script passed via +CMD=<path> with lines:
//   W <hex_byte_addr> <hex_u32_data>
//   POLL <max_cycles>
//   E <hex_byte_addr> <hex_u32_expected>   (read and assert exact match)
//   P <label> <hex_byte_addr>              (read and print label=hex)
`default_nettype none
`timescale 1ns/1ps

module tb_fly_slice;
    logic        clk = 1'b0;
    logic        rst_n = 1'b0;
    logic [17:0] avs_address = 18'd0;
    logic        avs_read = 1'b0;
    logic        avs_write = 1'b0;
    logic [31:0] avs_writedata = 32'd0;
    wire         avs_waitrequest;
    wire  [31:0] avs_readdata;
    wire         avs_readdatavalid;
    wire         busy_out;

    always #2.5 clk = ~clk; // 200 MHz

    fly_slice_host dut (
        .clk(clk), .rst_n(rst_n),
        .avs_address(avs_address),
        .avs_read(avs_read),
        .avs_write(avs_write),
        .avs_writedata(avs_writedata),
        .avs_waitrequest(avs_waitrequest),
        .avs_readdata(avs_readdata),
        .avs_readdatavalid(avs_readdatavalid),
        .busy_out(busy_out)
    );

    task automatic avs_wr(input logic [17:0] addr, input logic [31:0] data);
        begin
            @(negedge clk);
            avs_address   = addr;
            avs_writedata = data;
            avs_write     = 1'b1;
            avs_read      = 1'b0;
            @(posedge clk);
            @(negedge clk);
            avs_write     = 1'b0;
        end
    endtask

    task automatic avs_rd(input logic [17:0] addr, output logic [31:0] data);
        integer guard;
        begin
            @(negedge clk);
            avs_address = addr;
            avs_read    = 1'b1;
            avs_write   = 1'b0;
            @(posedge clk);
            @(negedge clk);
            avs_read    = 1'b0;
            guard = 0;
            while (!avs_readdatavalid) begin
                @(posedge clk);
                guard = guard + 1;
                if (guard > 20) begin
                    $display("FAIL: read timeout at 0x%05x", addr);
                    $finish(1);
                end
            end
            data = avs_readdata;
        end
    endtask

    string cmd_path;
    integer fd, rc, checks, fails, max_cyc, wait_c;
    reg [8*32-1:0] op_s, lbl_s;
    logic [31:0] addr_v, data_v, got_v;

    initial begin
        if (!$value$plusargs("CMD=%s", cmd_path)) begin
            $display("Usage: vvp tb_fly_slice +CMD=<cmdfile>");
            $finish(1);
        end
        fd = $fopen(cmd_path, "r");
        if (fd == 0) begin
            $display("FAIL: cannot open %s", cmd_path);
            $finish(1);
        end

        rst_n = 1'b0;
        repeat (6) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        checks = 0;
        fails  = 0;

        while (!$feof(fd)) begin
            op_s = "";
            rc = $fscanf(fd, "%s", op_s);
            if (rc == 1) begin
                if (op_s == "W") begin
                    rc = $fscanf(fd, "%h %h", addr_v, data_v);
                    avs_wr(addr_v[17:0], data_v);
                end else if (op_s == "POLL") begin
                    rc = $fscanf(fd, "%d", max_cyc);
                    repeat (2) @(posedge clk);
                    wait_c = 0;
                    avs_rd(18'h00004, got_v);
                    while (got_v[0] == 1'b1) begin
                        repeat (8) @(posedge clk);
                        wait_c = wait_c + 8;
                        if (wait_c > max_cyc) begin
                            $display("FAIL: POLL timeout after %0d cycles", wait_c);
                            $finish(1);
                        end
                        avs_rd(18'h00004, got_v);
                    end
                end else if (op_s == "E") begin
                    rc = $fscanf(fd, "%h %h", addr_v, data_v);
                    avs_rd(addr_v[17:0], got_v);
                    checks = checks + 1;
                    if (got_v !== data_v) begin
                        $display("FAIL: addr 0x%05x got 0x%08x expected 0x%08x", addr_v, got_v, data_v);
                        fails = fails + 1;
                        if (fails >= 20) begin
                            $display("FAIL: aborting after 20 mismatches");
                            $finish(1);
                        end
                    end
                end else if (op_s == "P") begin
                    rc = $fscanf(fd, "%s %h", lbl_s, addr_v);
                    avs_rd(addr_v[17:0], got_v);
                    $display("READ %0s = 0x%08x (%0d)", lbl_s, got_v, got_v);
                end
            end
        end

        $fclose(fd);
        if (fails == 0) begin
            $display("PASS: %0d checks, 0 mismatches", checks);
            $finish(0);
        end else begin
            $display("FAIL: %0d/%0d mismatches", fails, checks);
            $finish(1);
        end
    end
endmodule
`default_nettype wire
