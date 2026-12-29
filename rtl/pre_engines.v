// ============================================================
// pre_engines.v
//   norm_engine   cv2.normalize(green, 0, 255, NORM_MINMAX)
//                 scale = floor((255<<16)/(max-min)), round half up
//   inpaint_init  mean = floor(sum(g1[inner]) / count(inner))
//                 pa[p] = {known=inner, value = fov ? g1 : mean}
// ============================================================
`timescale 1ns/1ps
`default_nettype none

module norm_engine #(
    parameter integer N  = 565 * 584,
    parameter integer AW = 19
) (
    input  wire          clk, rst, start,
    input  wire [7:0]    mn,
    input  wire [7:0]    mx,
    output wire [AW-1:0] raddr,
    input  wire [7:0]    rdata,
    output reg           we,
    output reg  [AW-1:0] waddr,
    output reg  [7:0]    wdata,
    output reg           done
);
    localparam S_IDLE = 2'd0, S_DIV = 2'd1, S_RUN = 2'd2, S_END = 2'd3;
    reg [1:0]    st;
    reg [AW-1:0] a;
    reg [23:0]   scale;
    reg          dv;
    reg [AW-1:0] da;
    wire         dbusy, ddone;
    wire [23:0]  dq;
    wire [7:0]   drem;
    reg          dstart;
    div_seq #(.WN(24), .WD(8)) u_div (
        .clk(clk), .rst(rst), .start(dstart), .num(24'hFF0000), .den(mx - mn),
        .busy(dbusy), .done(ddone), .quo(dq), .rem(drem));
    assign raddr = a;

    reg         dv2, dv3;
    reg  [AW-1:0] da2, da3;
    reg  [7:0]  diff_r;
    reg  [32:0] t_r;

    always @(posedge clk) begin
        we     <= 1'b0;
        done   <= 1'b0;
        dstart <= 1'b0;
        if (rst) begin
            st <= S_IDLE;
            dv <= 1'b0; dv2 <= 1'b0; dv3 <= 1'b0;
        end else begin
            // data path: subtract -> multiply/round -> clamp/write
            dv  <= 1'b0;
            dv2 <= dv;  da2 <= da;  diff_r <= rdata - mn;
            dv3 <= dv2; da3 <= da2; t_r    <= diff_r * scale + 33'd32768;
            if (dv3) begin
                we    <= 1'b1;
                waddr <= da3;
                wdata <= (t_r[32:16] > 17'd255) ? 8'd255 : t_r[23:16];
            end
            case (st)
                S_IDLE: if (start) begin
                    if (mx == mn) begin
                        scale <= 24'd0;
                        a     <= {AW{1'b0}};
                        st    <= S_RUN;
                    end else begin
                        dstart <= 1'b1;
                        st     <= S_DIV;
                    end
                end
                S_DIV: if (ddone) begin
                    scale <= dq;
                    a     <= {AW{1'b0}};
                    st    <= S_RUN;
                end
                S_RUN: begin
                    dv <= 1'b1;
                    da <= a;
                    if (a == N - 1) st <= S_END;
                    else a <= a + 1'b1;
                end
                S_END: if (!dv && !dv2 && !dv3 && !we) begin   // last write issued
                    done <= 1'b1;
                    st   <= S_IDLE;
                end
            endcase
        end
    end
endmodule

// ------------------------------------------------------------
module inpaint_init #(
    parameter integer N  = 565 * 584,
    parameter integer AW = 19
) (
    input  wire          clk, rst, start,
    output wire [AW-1:0] raddr,          // shared by g1 / fov / inner
    input  wire [7:0]    g1_rdata,
    input  wire          fov_rdata,
    input  wire          inner_rdata,
    output reg           we,
    output reg  [AW-1:0] waddr,
    output reg  [8:0]    wdata,
    output reg  [7:0]    mean,
    output reg           done
);
    localparam S_IDLE = 3'd0, S_SUM = 3'd1, S_SUMW = 3'd2, S_DIV = 3'd3,
               S_WR = 3'd4, S_END = 3'd5;
    reg [2:0]    st;
    reg [AW-1:0] a, da;
    reg          dv;
    reg [27:0]   sum;
    reg [19:0]   cnt;
    reg          dstart;
    wire         dbusy, ddone;
    wire [27:0]  dq;
    wire [19:0]  drem;
    div_seq #(.WN(28), .WD(20)) u_div (
        .clk(clk), .rst(rst), .start(dstart), .num(sum), .den(cnt),
        .busy(dbusy), .done(ddone), .quo(dq), .rem(drem));
    assign raddr = a;

    always @(posedge clk) begin
        we     <= 1'b0;
        done   <= 1'b0;
        dstart <= 1'b0;
        if (rst) begin
            st <= S_IDLE;
            dv <= 1'b0;
        end else begin
            dv <= 1'b0;
            case (st)
                S_IDLE: if (start) begin
                    a <= {AW{1'b0}}; sum <= 28'd0; cnt <= 20'd0;
                    st <= S_SUM;
                end
                S_SUM: begin                        // pass 1: accumulate
                    dv <= 1'b1;
                    if (a == N - 1) st <= S_SUMW;
                    else a <= a + 1'b1;
                end
                S_SUMW: if (!dv) begin
                    if (cnt == 20'd0) begin
                        mean <= 8'd0;
                        a  <= {AW{1'b0}};
                        st <= S_WR;
                    end else begin
                        dstart <= 1'b1;
                        st <= S_DIV;
                    end
                end
                S_DIV: if (ddone) begin
                    mean <= dq[7:0];
                    a  <= {AW{1'b0}};
                    st <= S_WR;
                end
                S_WR: begin                         // pass 2: write {known,value}
                    dv <= 1'b1;
                    da <= a;
                    if (a == N - 1) st <= S_END;
                    else a <= a + 1'b1;
                end
                S_END: if (!dv && !we) begin
                    done <= 1'b1;
                    st   <= S_IDLE;
                end
                default: st <= S_IDLE;
            endcase
            // data stage
            if (dv && (st == S_SUM || st == S_SUMW)) begin
                if (inner_rdata) begin
                    sum <= sum + g1_rdata;
                    cnt <= cnt + 20'd1;
                end
            end
            if (dv && (st == S_WR || st == S_END)) begin
                we    <= 1'b1;
                waddr <= da;
                wdata <= {inner_rdata, fov_rdata ? g1_rdata : mean};
            end
        end
    end
endmodule

`default_nettype wire
