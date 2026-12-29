// ============================================================
// common.v - shared building blocks
//   ram_sdp        simple dual-port RAM (1 write, 1 sync read)
//   div_seq        multi-cycle unsigned restoring divider
//   div_frac_pipe  pipelined fractional divider  floor(n*2^QW/d), n<d
//   isqrt_pipe     pipelined integer square root floor(sqrt(x))
// ============================================================
`timescale 1ns/1ps
`default_nettype none

// ------------------------------------------------------------
module ram_sdp #(
    parameter integer DW    = 8,
    parameter integer AW    = 19,
    parameter integer DEPTH = (1 << AW)
) (
    input  wire          clk,
    input  wire          we,
    input  wire [AW-1:0] waddr,
    input  wire [DW-1:0] wdata,
    input  wire [AW-1:0] raddr,
    output reg  [DW-1:0] rdata
);
    (* ram_style = "block" *) reg [DW-1:0] mem [0:DEPTH-1];
    integer i;
    initial begin
        for (i = 0; i < DEPTH; i = i + 1) mem[i] = {DW{1'b0}};
        rdata = {DW{1'b0}};
    end
    always @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        rdata <= mem[raddr];            // read-first
    end
endmodule

// ------------------------------------------------------------
// quo = num / den, rem = num % den   (den must be non-zero)
// start -> done after WN+1 cycles
module div_seq #(
    parameter integer WN = 32,
    parameter integer WD = 32
) (
    input  wire          clk,
    input  wire          rst,
    input  wire          start,
    input  wire [WN-1:0] num,
    input  wire [WD-1:0] den,
    output reg           busy,
    output reg           done,
    output wire [WN-1:0] quo,
    output wire [WD-1:0] rem
);
    reg [WD:0]   r;
    reg [WN-1:0] q;
    reg [WD-1:0] d;
    reg [7:0]    cnt;
    wire [WD:0]  rs   = {r[WD-1:0], q[WN-1]};
    wire [WD:0]  diff = rs - {1'b0, d};
    assign quo = q;
    assign rem = r[WD-1:0];
    always @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            busy <= 1'b0;
        end else if (start) begin
            r    <= {(WD+1){1'b0}};
            q    <= num;
            d    <= den;
            cnt  <= WN;
            busy <= 1'b1;
        end else if (busy) begin
            if (!diff[WD]) begin
                r <= diff;
                q <= {q[WN-2:0], 1'b1};
            end else begin
                r <= rs;
                q <= {q[WN-2:0], 1'b0};
            end
            cnt <= cnt - 8'd1;
            if (cnt == 8'd1) begin
                busy <= 1'b0;
                done <= 1'b1;
            end
        end
    end
endmodule

// ------------------------------------------------------------
// quo = floor(num * 2^QW / den), requires num < den.  Latency QW+1.
module div_frac_pipe #(
    parameter integer DW = 26,
    parameter integer QW = 16,
    parameter integer SW = 1
) (
    input  wire          clk,
    input  wire          in_valid,
    input  wire [DW-1:0] num,
    input  wire [DW-1:0] den,
    input  wire [SW-1:0] side_in,
    output wire          out_valid,
    output wire [QW-1:0] quo,
    output wire [SW-1:0] side_out
);
    reg [DW:0]   r [0:QW];
    reg [DW-1:0] d [0:QW];
    reg [QW-1:0] q [0:QW];
    reg [SW-1:0] s [0:QW];
    reg          v [0:QW];
    reg [DW:0]   rs;
    integer k;
    initial for (k = 0; k <= QW; k = k + 1) v[k] = 1'b0;
    always @(posedge clk) begin
        r[0] <= {1'b0, num};
        d[0] <= den;
        q[0] <= {QW{1'b0}};
        s[0] <= side_in;
        v[0] <= in_valid;
        for (k = 1; k <= QW; k = k + 1) begin
            rs = {r[k-1][DW-1:0], 1'b0};
            if (rs >= {1'b0, d[k-1]}) begin
                r[k] <= rs - {1'b0, d[k-1]};
                q[k] <= {q[k-1][QW-2:0], 1'b1};
            end else begin
                r[k] <= rs;
                q[k] <= {q[k-1][QW-2:0], 1'b0};
            end
            d[k] <= d[k-1];
            s[k] <= s[k-1];
            v[k] <= v[k-1];
        end
    end
    assign out_valid = v[QW];
    assign quo       = q[QW];
    assign side_out  = s[QW];
endmodule

// ------------------------------------------------------------
// root = floor(sqrt(x)), XW even.  Latency XW/2 + 1.
module isqrt_pipe #(
    parameter integer XW = 50,
    parameter integer SW = 1
) (
    input  wire            clk,
    input  wire            in_valid,
    input  wire [XW-1:0]   x,
    input  wire [SW-1:0]   side_in,
    output wire            out_valid,
    output wire [XW/2-1:0] root,
    output wire [SW-1:0]   side_out
);
    localparam integer RW = XW / 2;
    reg [XW-1:0] xs [0:RW];
    reg [RW+1:0] rm [0:RW];
    reg [RW-1:0] rt [0:RW];
    reg [SW-1:0] s  [0:RW];
    reg          v  [0:RW];
    reg [RW+1:0] rr, tr;
    integer k;
    initial for (k = 0; k <= RW; k = k + 1) v[k] = 1'b0;
    always @(posedge clk) begin
        xs[0] <= x;
        rm[0] <= {(RW+2){1'b0}};
        rt[0] <= {RW{1'b0}};
        s[0]  <= side_in;
        v[0]  <= in_valid;
        for (k = 1; k <= RW; k = k + 1) begin
            rr = {rm[k-1][RW-1:0], xs[k-1][XW-1:XW-2]};
            tr = {rt[k-1], 2'b01};
            if (rr >= tr) begin
                rm[k] <= rr - tr;
                rt[k] <= {rt[k-1][RW-2:0], 1'b1};
            end else begin
                rm[k] <= rr;
                rt[k] <= {rt[k-1][RW-2:0], 1'b0};
            end
            xs[k] <= {xs[k-1][XW-3:0], 2'b00};
            s[k]  <= s[k-1];
            v[k]  <= v[k-1];
        end
    end
    assign out_valid = v[RW];
    assign root      = rt[RW];
    assign side_out  = s[RW];
endmodule

`default_nettype wire
