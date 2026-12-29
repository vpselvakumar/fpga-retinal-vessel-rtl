// ============================================================
// pct_engine.v - exact np.percentile(V[fov], p) (method 'linear')
//
// 65536-bin histogram of the Q0.16 vesselness inside the FOV, then
//   idx = p*(n-1)/100 = r + f/100
//   thr = v[r]*256 + floor(f*(v[r+1]-v[r])*256/100)        (Q16.8)
// and the comparison  (V<<8) > thr  equals  V > percentile  exactly.
// Two percentiles (low / high) are produced in one histogram scan.
// ============================================================
`timescale 1ns/1ps
`default_nettype none

module pct_engine #(
    parameter integer N  = 565 * 584,
    parameter integer AW = 19
) (
    input  wire          clk, rst, start,
    input  wire [6:0]    p_low,
    input  wire [6:0]    p_high,
    output reg  [AW-1:0] raddr,          // V and FOV read address
    input  wire [15:0]   v_rdata,
    input  wire          fov_rdata,
    output reg  [23:0]   thr_low,
    output reg  [23:0]   thr_high,
    output reg  [19:0]   nfov,
    output reg           done
);
    reg          h_we;
    reg  [15:0]  h_waddr, h_raddr;
    reg  [19:0]  h_wdata;
    wire [19:0]  h_rdata;
    ram_sdp #(.DW(20), .AW(16)) u_hist (
        .clk(clk), .we(h_we), .waddr(h_waddr), .wdata(h_wdata), .raddr(h_raddr), .rdata(h_rdata));

    reg          dstart;
    reg  [31:0]  dnum;
    wire         dbusy, ddone;
    wire [31:0]  dq;
    wire [6:0]   drem;
    div_seq #(.WN(32), .WD(7)) u_div (
        .clk(clk), .rst(rst), .start(dstart), .num(dnum), .den(7'd100),
        .busy(dbusy), .done(ddone), .quo(dq), .rem(drem));

    localparam [4:0]
        S_IDLE = 5'd0, S_H0 = 5'd1, S_H1 = 5'd2, S_H2 = 5'd3, S_H3 = 5'd4, S_H4 = 5'd5,
        S_RL = 5'd6, S_RLW = 5'd7, S_RH = 5'd8, S_RHW = 5'd9,
        S_SCAN = 5'd10, S_TL = 5'd11, S_TLW = 5'd12, S_TH = 5'd13, S_THW = 5'd14,
        S_DONE = 5'd15, S_H3B = 5'd16;
    reg [4:0]  st;
    reg [AW-1:0] a;
    reg [15:0] vreg;
    reg [19:0] rk0, rk1, rk2, rk3;       // target ranks
    reg [6:0]  fl, fh;
    reg [15:0] vk0, vk1, vk2, vk3;
    reg [3:0]  found;
    reg [16:0] bi;
    reg        bv1, bv2, bv3;
    reg [15:0] bd1, bd2, bd3;
    reg [19:0] hreg;
    reg [19:0] cum;
    wire [19:0] nm1 = nfov - 20'd1;
    wire [20:0] cumh = cum + hreg;               // registered bin count (timing)

    always @(posedge clk) begin
        h_we   <= 1'b0;
        done   <= 1'b0;
        dstart <= 1'b0;
        if (rst) begin
            st <= S_IDLE; bv1 <= 1'b0; bv2 <= 1'b0; bv3 <= 1'b0;
        end else begin
            case (st)
            S_IDLE: if (start) begin
                a <= {AW{1'b0}}; nfov <= 20'd0;
                st <= S_H0;
            end
            // ---------------- histogram, FOV pixels only
            S_H0: begin raddr <= a; st <= S_H1; end
            S_H1: st <= S_H2;
            S_H2: begin
                if (fov_rdata) begin
                    h_raddr <= v_rdata;
                    vreg    <= v_rdata;
                    st <= S_H3;
                end else st <= S_H4;
            end
            S_H3: st <= S_H3B;
            S_H3B: begin                                        // bin data valid
                h_we    <= 1'b1;
                h_waddr <= vreg;
                h_wdata <= h_rdata + 20'd1;
                nfov    <= nfov + 20'd1;
                st <= S_H4;
            end
            S_H4: begin
                if (a == N - 1) st <= S_RL;
                else begin a <= a + 1'b1; st <= S_H0; end
            end
            // ---------------- ranks  r = p*(n-1)/100, f = remainder
            S_RL: begin dnum <= p_low * nm1; dstart <= 1'b1; st <= S_RLW; end
            S_RLW: if (ddone) begin
                rk0 <= dq[19:0];
                rk1 <= (dq[19:0] < nm1) ? dq[19:0] + 20'd1 : nm1;
                fl  <= drem;
                st  <= S_RH;
            end
            S_RH: begin dnum <= p_high * nm1; dstart <= 1'b1; st <= S_RHW; end
            S_RHW: if (ddone) begin
                rk2 <= dq[19:0];
                rk3 <= (dq[19:0] < nm1) ? dq[19:0] + 20'd1 : nm1;
                fh  <= drem;
                bi <= 17'd0; bv1 <= 1'b0; bv2 <= 1'b0; bv3 <= 1'b0; cum <= 20'd0; found <= 4'd0;
                st  <= S_SCAN;
            end
            // ---------------- cumulative scan (and clear)
            S_SCAN: begin
                if (bi < 17'd65536) begin
                    h_raddr <= bi[15:0];
                    bi <= bi + 17'd1;
                end
                bv1 <= (bi < 17'd65536); bd1 <= bi[15:0];
                bv2 <= bv1;              bd2 <= bd1;
                bv3 <= bv2;              bd3 <= bd2;   hreg <= h_rdata;
                if (bv2) begin                       // clear the bin for the next image
                    h_we    <= 1'b1;
                    h_waddr <= bd2;
                    h_wdata <= 20'd0;
                end
                if (bv3) begin
                    if (!found[0] && {1'b0, rk0} < cumh) begin vk0 <= bd3; found[0] <= 1'b1; end
                    if (!found[1] && {1'b0, rk1} < cumh) begin vk1 <= bd3; found[1] <= 1'b1; end
                    if (!found[2] && {1'b0, rk2} < cumh) begin vk2 <= bd3; found[2] <= 1'b1; end
                    if (!found[3] && {1'b0, rk3} < cumh) begin vk3 <= bd3; found[3] <= 1'b1; end
                    cum <= cumh[19:0];
                end
                if (bi == 17'd65536 && !bv1 && !bv2 && !bv3) st <= S_TL;
            end
            // ---------------- interpolated thresholds
            S_TL: begin dnum <= fl * (vk1 - vk0) * 256; dstart <= 1'b1; st <= S_TLW; end
            S_TLW: if (ddone) begin thr_low <= {vk0, 8'd0} + dq[23:0]; st <= S_TH; end
            S_TH: begin dnum <= fh * (vk3 - vk2) * 256; dstart <= 1'b1; st <= S_THW; end
            S_THW: if (ddone) begin thr_high <= {vk2, 8'd0} + dq[23:0]; st <= S_DONE; end
            S_DONE: begin done <= 1'b1; st <= S_IDLE; end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
