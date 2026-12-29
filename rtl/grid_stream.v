// ============================================================
// grid_stream.v - streaming 3x3 neighbourhood engines
//
// A frame is streamed on a (W+1) x (H+1) "tick grid": real pixels at
// x<W, y<H, dummy ticks in column W and row H.  A 3x3 stage then becomes a
// pure delay of exactly W+2 ticks, so any number of stages can be chained
// (cascade = several filter iterations in ONE pass over memory).
// The source appends NST*(W+2) flush ticks so the last stage completes.
//
//   grid_source   frame RAM  -> tick stream
//   grid_sink     tick stream -> frame RAM
//   grid_win3x3   line buffers + 3x3 window + neighbour-in-image mask
//   erode_stage   3x3 binary erosion, outside image = 1 (cv2 default)
//   peel_stage    one onion-peel inpainting iteration (Jacobi)
//   erode_engine  8-stage erosion cascade, taps -> inner / pred_fov
//   peel_engine   K-stage peel cascade, ping -> pong, reports "changed"
// ============================================================
`timescale 1ns/1ps
`default_nettype none

module grid_source #(
    parameter integer W   = 565,
    parameter integer H   = 584,
    parameter integer NST = 1,
    parameter integer DW  = 8,
    parameter integer AW  = 19
) (
    input  wire          clk,
    input  wire          rst,
    input  wire          start,
    output wire [AW-1:0] raddr,
    input  wire [DW-1:0] rdata,
    output wire          o_valid,
    output wire [DW-1:0] o_data,
    output reg           busy
);
    localparam integer TOTAL = (W + 1) * (H + 1) + NST * (W + 2);
    reg [AW-1:0] acnt;
    reg [11:0]   x, y;
    reg [23:0]   t;
    reg          dv, dreal;
    wire         real_px = (x < W) && (y < H);
    assign raddr   = acnt;
    assign o_valid = dv;
    assign o_data  = dreal ? rdata : {DW{1'b0}};
    always @(posedge clk) begin
        if (rst) begin
            busy <= 1'b0;
            dv   <= 1'b0;
        end else begin
            dv <= 1'b0;
            if (start) begin
                busy <= 1'b1;
                acnt <= {AW{1'b0}};
                x <= 12'd0; y <= 12'd0; t <= 24'd0;
            end else if (busy) begin
                dv    <= 1'b1;
                dreal <= real_px;
                if (real_px && acnt != W * H - 1) acnt <= acnt + 1'b1;
                if (x == W) begin x <= 12'd0; y <= y + 12'd1; end
                else x <= x + 12'd1;
                t <= t + 24'd1;
                if (t == TOTAL - 1) busy <= 1'b0;
            end
        end
    end
endmodule

// ------------------------------------------------------------
module grid_sink #(
    parameter integer W  = 565,
    parameter integer H  = 584,
    parameter integer DW = 8,
    parameter integer AW = 19
) (
    input  wire          clk,
    input  wire          rst,
    input  wire          start,
    input  wire          i_valid,
    input  wire [DW-1:0] i_data,
    output reg           we,
    output reg  [AW-1:0] waddr,
    output reg  [DW-1:0] wdata,
    output reg           done,
    output reg           busy
);
    localparam integer GRID = (W + 1) * (H + 1);
    reg [AW-1:0] acnt;
    reg [11:0]   x, y;
    reg [23:0]   cnt;
    wire         real_px = (x < W) && (y < H);
    always @(posedge clk) begin
        we   <= 1'b0;
        done <= 1'b0;
        if (rst) begin
            busy <= 1'b0;
        end else if (start) begin
            busy <= 1'b1;
            acnt <= {AW{1'b0}};
            x <= 12'd0; y <= 12'd0; cnt <= 24'd0;
        end else if (busy && i_valid) begin
            we    <= real_px;
            waddr <= acnt;
            wdata <= i_data;
            if (real_px) acnt <= acnt + 1'b1;
            if (x == W) begin x <= 12'd0; y <= y + 12'd1; end
            else x <= x + 12'd1;
            cnt <= cnt + 24'd1;
            if (cnt == GRID - 1) begin
                busy <= 1'b0;
                done <= 1'b1;
            end
        end
    end
endmodule

// ------------------------------------------------------------
// Window index k = (dy+1)*3 + (dx+1); k = 4 is the centre.
// Outputs are valid in the cycle after the input tick.
module grid_win3x3 #(
    parameter integer W  = 565,
    parameter integer H  = 584,
    parameter integer DW = 8
) (
    input  wire            clk,
    input  wire            rst,
    input  wire            start,
    input  wire            i_valid,
    input  wire [DW-1:0]   i_data,
    output reg             o_valid,
    output wire [9*DW-1:0] o_win,
    output reg  [8:0]      o_ok,      // neighbour lies inside the image
    output reg             o_creal    // centre is a real pixel
);
    reg [DW-1:0] lb1 [0:W];
    reg [DW-1:0] lb2 [0:W];
    reg [DW-1:0] w0, w1, w2, w3, w4, w5, w6, w7, w8;
    reg [11:0]   ptr, x, y;
    reg          warm;
    reg [23:0]   tcnt;
    integer      i;
    initial begin
        for (i = 0; i <= W; i = i + 1) begin lb1[i] = {DW{1'b0}}; lb2[i] = {DW{1'b0}}; end
        o_valid = 1'b0;
    end
    assign o_win = {w8, w7, w6, w5, w4, w3, w2, w1, w0};

    wire [DW-1:0] l1 = lb1[ptr];
    wire [DW-1:0] l2 = lb2[ptr];

    // centre of the window that this tick completes = grid index t-(W+2)
    reg signed [13:0] cx, cy, nx, ny;
    reg [8:0]         ok_n;
    reg               creal_n;
    integer dx, dy;
    always @* begin
        if (x == 0) begin
            cx = W;
            cy = $signed({2'b00, y}) - 14'sd2;
        end else begin
            cx = $signed({2'b00, x}) - 14'sd1;
            cy = $signed({2'b00, y}) - 14'sd1;
        end
        creal_n = (cx < W) && (cy >= 0) && (cy < H);
        for (dy = -1; dy <= 1; dy = dy + 1)
            for (dx = -1; dx <= 1; dx = dx + 1) begin
                nx = cx + dx;
                ny = cy + dy;
                ok_n[(dy + 1) * 3 + dx + 1] = (nx >= 0) && (nx < W) && (ny >= 0) && (ny < H);
            end
    end

    always @(posedge clk) begin
        if (rst) begin
            o_valid <= 1'b0;
        end else if (start) begin
            o_valid <= 1'b0;
            ptr <= 12'd0; x <= 12'd0; y <= 12'd0;
            tcnt <= 24'd0; warm <= 1'b0;
        end else begin
            o_valid <= 1'b0;
            if (i_valid) begin
                lb1[ptr] <= i_data;
                lb2[ptr] <= l1;
                ptr <= (ptr == W) ? 12'd0 : ptr + 12'd1;
                w8 <= i_data; w7 <= w8; w6 <= w7;      // bottom row (dy=+1)
                w5 <= l1;     w4 <= w5; w3 <= w4;      // middle row
                w2 <= l2;     w1 <= w2; w0 <= w1;      // top row (dy=-1)
                if (x == W) begin x <= 12'd0; y <= y + 12'd1; end
                else x <= x + 12'd1;
                if (tcnt == W + 1) warm <= 1'b1;
                tcnt <= tcnt + 24'd1;
                o_valid <= warm;                 // ticks t >= W+2 only
                o_ok    <= ok_n;
                o_creal <= creal_n;
            end
        end
    end
endmodule

// ------------------------------------------------------------
module erode_stage #(
    parameter integer W = 565,
    parameter integer H = 584
) (
    input  wire clk, rst, start,
    input  wire i_valid,
    input  wire i_data,
    output reg  o_valid,
    output reg  o_data
);
    wire       wv, wcr;
    wire [8:0] win, ok;
    grid_win3x3 #(.W(W), .H(H), .DW(1)) u_win (
        .clk(clk), .rst(rst), .start(start), .i_valid(i_valid), .i_data(i_data),
        .o_valid(wv), .o_win(win), .o_ok(ok), .o_creal(wcr));
    always @(posedge clk) begin
        if (rst || start) o_valid <= 1'b0;
        else begin
            o_valid <= wv;
            o_data  <= wcr & (&(win | ~ok));
        end
    end
endmodule

// ------------------------------------------------------------
// data = {known, value[7:0]}
module peel_stage #(
    parameter integer W = 565,
    parameter integer H = 584
) (
    input  wire       clk, rst, start,
    input  wire       i_valid,
    input  wire [8:0] i_data,
    output reg        o_valid,
    output reg  [8:0] o_data,
    output reg        o_changed
);
    wire        wv, wcr;
    wire [80:0] win;
    wire [8:0]  ok;
    grid_win3x3 #(.W(W), .H(H), .DW(9)) u_win (
        .clk(clk), .rst(rst), .start(start), .i_valid(i_valid), .i_data(i_data),
        .o_valid(wv), .o_win(win), .o_ok(ok), .o_creal(wcr));

    // stage A (combinational from the window): neighbour sum / count
    reg [10:0] sum;
    reg [3:0]  cnt;
    reg [16:0] recip;
    reg [8:0]  nb;
    integer k;
    always @* begin
        sum = 11'd0;
        cnt = 4'd0;
        for (k = 0; k < 9; k = k + 1) begin
            nb = win[k*9 +: 9];
            if (k != 4 && ok[k] && nb[8]) begin
                sum = sum + nb[7:0];
                cnt = cnt + 4'd1;
            end
        end
        case (cnt)
            4'd1: recip = 17'd65536;
            4'd2: recip = 17'd32768;
            4'd3: recip = 17'd21845;
            4'd4: recip = 17'd16384;
            4'd5: recip = 17'd13107;
            4'd6: recip = 17'd10923;
            4'd7: recip = 17'd9362;
            4'd8: recip = 17'd8192;
            default: recip = 17'd0;
        endcase
    end
    wire upd_n = wcr && !win[4*9+8] && (cnt != 4'd0);

    // stage A registers
    reg        a_v, a_upd, a_cr;
    reg [10:0] a_sum;
    reg [16:0] a_rec;
    reg [8:0]  a_ctr;
    // stage B: multiply, round, clamp
    wire [27:0] prod = a_sum * a_rec + 28'd32768;
    always @(posedge clk) begin
        if (rst || start) begin
            a_v       <= 1'b0;
            o_valid   <= 1'b0;
            o_changed <= 1'b0;
        end else begin
            a_v   <= wv;
            a_upd <= upd_n;
            a_cr  <= wcr;
            a_sum <= sum;
            a_rec <= recip;
            a_ctr <= win[4*9 +: 9];
            o_valid   <= a_v;
            o_changed <= a_v & a_upd;
            if (!a_cr)
                o_data <= 9'd0;
            else if (a_upd)
                o_data <= {1'b1, (prod[27:16] > 12'd255) ? 8'd255 : prod[23:16]};
            else
                o_data <= a_ctr;
        end
    end
endmodule

// ------------------------------------------------------------
module erode_engine #(
    parameter integer W  = 565,
    parameter integer H  = 584,
    parameter integer AW = 19,
    parameter integer NB = 3,     // tap -> inner   (fix_border erosion)
    parameter integer NM = 8      // tap -> pred_fov (MASK_ERODE_ITERS)
) (
    input  wire          clk, rst, start,
    output wire [AW-1:0] fov_raddr,
    input  wire          fov_rdata,
    output wire          inner_we,
    output wire [AW-1:0] inner_waddr,
    output wire          inner_wdata,
    output wire          pfov_we,
    output wire [AW-1:0] pfov_waddr,
    output wire          pfov_wdata,
    output reg           done
);
    wire [NM:0] cv, cd;
    wire        src_busy, da, db, ba, bb;
    grid_source #(.W(W), .H(H), .NST(NM), .DW(1), .AW(AW)) u_src (
        .clk(clk), .rst(rst), .start(start), .raddr(fov_raddr), .rdata(fov_rdata),
        .o_valid(cv[0]), .o_data(cd[0]), .busy(src_busy));
    genvar g;
    generate
        for (g = 0; g < NM; g = g + 1) begin : st
            erode_stage #(.W(W), .H(H)) u_e (
                .clk(clk), .rst(rst), .start(start),
                .i_valid(cv[g]), .i_data(cd[g]), .o_valid(cv[g+1]), .o_data(cd[g+1]));
        end
    endgenerate
    grid_sink #(.W(W), .H(H), .DW(1), .AW(AW)) u_ka (
        .clk(clk), .rst(rst), .start(start), .i_valid(cv[NB]), .i_data(cd[NB]),
        .we(inner_we), .waddr(inner_waddr), .wdata(inner_wdata), .done(da), .busy(ba));
    grid_sink #(.W(W), .H(H), .DW(1), .AW(AW)) u_kb (
        .clk(clk), .rst(rst), .start(start), .i_valid(cv[NM]), .i_data(cd[NM]),
        .we(pfov_we), .waddr(pfov_waddr), .wdata(pfov_wdata), .done(db), .busy(bb));
    // last write of sink B happens one cycle after its done pulse
    always @(posedge clk) done <= (rst || start) ? 1'b0 : db;
endmodule

// ------------------------------------------------------------
module peel_engine #(
    parameter integer W   = 565,
    parameter integer H   = 584,
    parameter integer AW  = 19,
    parameter integer NST = 8
) (
    input  wire          clk, rst, start,
    output wire [AW-1:0] raddr,
    input  wire [8:0]    rdata,
    output wire          we,
    output wire [AW-1:0] waddr,
    output wire [8:0]    wdata,
    output reg           done,
    output reg           changed
);
    wire [NST:0]       cv;
    wire [9*NST+8:0]   cd;
    wire [NST-1:0]     ch;
    wire               src_busy, sd, sb;
    grid_source #(.W(W), .H(H), .NST(NST), .DW(9), .AW(AW)) u_src (
        .clk(clk), .rst(rst), .start(start), .raddr(raddr), .rdata(rdata),
        .o_valid(cv[0]), .o_data(cd[8:0]), .busy(src_busy));
    genvar g;
    generate
        for (g = 0; g < NST; g = g + 1) begin : st
            peel_stage #(.W(W), .H(H)) u_p (
                .clk(clk), .rst(rst), .start(start),
                .i_valid(cv[g]), .i_data(cd[g*9 +: 9]),
                .o_valid(cv[g+1]), .o_data(cd[(g+1)*9 +: 9]), .o_changed(ch[g]));
        end
    endgenerate
    grid_sink #(.W(W), .H(H), .DW(9), .AW(AW)) u_snk (
        .clk(clk), .rst(rst), .start(start), .i_valid(cv[NST]), .i_data(cd[NST*9 +: 9]),
        .we(we), .waddr(waddr), .wdata(wdata), .done(sd), .busy(sb));
    always @(posedge clk) begin
        if (rst || start) begin
            changed <= 1'b0;
            done    <= 1'b0;
        end else begin
            if (|ch) changed <= 1'b1;
            done <= sd;
        end
    end
endmodule

`default_nettype wire
