// ============================================================
// clahe_engine.v - OpenCV-compatible CLAHE (clipLimit 2.0, 8x8 tiles)
//
//  A  histogram of every tile of the REFLECT_101-padded image
//     (OpenCV pads right/bottom when W or H is not a multiple of 8)
//  B  per tile: clip at CLIP, redistribute (batch + residual steps),
//     cumulative LUT = round(cum * 255 / tileArea)
//  C  bilinear interpolation of the 4 neighbouring tile LUTs (Q16 weights)
//
//  All RAM addresses are registered, so read data is valid 2 cycles after
//  the state that assigns the address.
// ============================================================
`timescale 1ns/1ps
`default_nettype none

module clahe_engine #(
    parameter integer W  = 565,
    parameter integer H  = 584,
    parameter integer AW = 19
) (
    input  wire          clk, rst, start,
    output reg  [AW-1:0] src_raddr,
    input  wire [7:0]    src_rdata,
    output reg           dst_we,
    output reg  [AW-1:0] dst_waddr,
    output reg  [7:0]    dst_wdata,
    output reg           done
);
    // ---------------- constants (identical to hw_model.clahe_params)
    localparam integer PW    = ((W % 8) == 0 && (H % 8) == 0) ? 0 : 8 - (W % 8);
    localparam integer PH    = ((W % 8) == 0 && (H % 8) == 0) ? 0 : 8 - (H % 8);
    localparam integer WE    = W + PW;
    localparam integer HE    = H + PH;
    localparam integer TW    = WE / 8;
    localparam integer TH    = HE / 8;
    localparam integer AREA  = TW * TH;
    localparam integer CLIP0 = (2 * AREA) / 256;
    localparam integer CLIP  = (CLIP0 < 1) ? 1 : CLIP0;
    localparam [63:0]  LUTK  = ((64'd255 << 24) + AREA / 2) / AREA;
    localparam [63:0]  INVX  = ((64'd1 << 24) + TW / 2) / TW;
    localparam [63:0]  INVY  = ((64'd1 << 24) + TH / 2) / TH;

    // ---------------- RAMs
    reg          h_we;
    reg  [13:0]  h_waddr, h_raddr;
    reg  [15:0]  h_wdata;
    wire [15:0]  h_rdata;
    ram_sdp #(.DW(16), .AW(14)) u_hist (
        .clk(clk), .we(h_we), .waddr(h_waddr), .wdata(h_wdata), .raddr(h_raddr), .rdata(h_rdata));
    reg          l_we;
    reg  [13:0]  l_waddr, l_raddr;
    reg  [7:0]   l_wdata;
    wire [7:0]   l_rdata;
    ram_sdp #(.DW(8), .AW(14)) u_lut (
        .clk(clk), .we(l_we), .waddr(l_waddr), .wdata(l_wdata), .raddr(l_raddr), .rdata(l_rdata));

    // ---------------- residual-step divider (256 / residual)
    reg          dstart;
    reg  [7:0]   resid;
    wire         dbusy, ddone;
    wire [8:0]   dq;
    wire [7:0]   drem;
    div_seq #(.WN(9), .WD(8)) u_div (
        .clk(clk), .rst(rst), .start(dstart), .num(9'd256), .den(resid),
        .busy(dbusy), .done(ddone), .quo(dq), .rem(drem));

    // ---------------- states
    localparam [4:0]
        S_IDLE  = 5'd0,
        S_A0    = 5'd1,  S_A1 = 5'd2,  S_A2 = 5'd3,  S_A3 = 5'd4,  S_A4 = 5'd5,
        S_BCLIP = 5'd6,  S_BDIV = 5'd7, S_BDIVW = 5'd8, S_BLUT = 5'd9,
        S_C0    = 5'd10, S_C1 = 5'd11, S_C2 = 5'd12, S_C3 = 5'd13, S_C4 = 5'd14,
        S_C5    = 5'd15, S_C6 = 5'd16, S_C7 = 5'd17, S_C8 = 5'd18,
        S_DONE  = 5'd19, S_C9 = 5'd20, S_C10 = 5'd21;
    reg [4:0] st;

    // phase A counters (padded raster, tile counters)
    reg [11:0] xe, ye, txi, tyi;
    reg [2:0]  tx, ty;
    // phase B
    reg [5:0]  tile;
    reg [8:0]  bi;
    reg        bv1, bv2, bv3, bv4, bv5;
    reg [7:0]  bd1, bd2, bd3, bd4, bd5;
    reg [15:0] hnew_r, cum_r;
    reg [47:0] lprod_r;
    reg [15:0] clipped, batch, cum;
    reg [8:0]  step, nextpos;
    reg [7:0]  remcnt;
    // phase C
    reg [11:0] x, y;
    reg [7:0]  pv, l11, l12, l21, l22;
    reg [2:0]  r_tx1, r_tx2, r_ty1, r_ty2;   // per-pixel registered coordinates
    reg [15:0] r_xa, r_ya;
    reg [25:0] r_top, r_bot;
    reg [43:0] r_res;

    // ---------------- phase A source address (REFLECT_101)
    wire [11:0]   sx     = (xe < W) ? xe : (2 * (W - 1) - xe);
    wire [11:0]   sy     = (ye < H) ? ye : (2 * (H - 1) - ye);
    wire [AW-1:0] a_addr = sy * W + sx;

    // ---------------- phase B: clipped + redistributed bin, LUT value
    wire [15:0] hcl   = (h_rdata > CLIP) ? CLIP[15:0] : h_rdata;
    wire        bonus = (remcnt != 8'd0) && ({1'b0, bd2} == nextpos);
    wire [15:0] hnew  = hcl + batch + (bonus ? 16'd1 : 16'd0);
    // LUT pipeline: hnew_r (stage 3) -> cum_r (stage 4) -> lprod_r (stage 5) -> write
    wire [7:0]  lval  = (lprod_r[47:24] > 24'd255) ? 8'd255 : lprod_r[31:24];

    // ---------------- phase C: tile coordinates and Q16 weights
    wire signed [35:0] txf = $signed({24'd0, x}) * $signed({11'd0, INVX[24:0]}) - 36'sd8388608;
    wire signed [35:0] tyf = $signed({24'd0, y}) * $signed({11'd0, INVY[24:0]}) - 36'sd8388608;
    wire signed [11:0] tx1 = txf[35:24];
    wire signed [11:0] ty1 = tyf[35:24];
    wire [15:0] xa   = txf[23:8];
    wire [15:0] ya   = tyf[23:8];
    wire [2:0]  tx1c = (tx1 < 0) ? 3'd0 : tx1[2:0];
    wire [2:0]  ty1c = (ty1 < 0) ? 3'd0 : ty1[2:0];
    wire [2:0]  tx2c = (tx1 >= 7) ? 3'd7 : (tx1[2:0] + 3'd1);
    wire [2:0]  ty2c = (ty1 >= 7) ? 3'd7 : (ty1[2:0] + 3'd1);
    wire [16:0] xa1  = 17'd65536 - {1'b0, r_xa};
    wire [16:0] ya1  = 17'd65536 - {1'b0, r_ya};
    wire [25:0] top  = l11 * xa1 + l12 * r_xa;
    wire [25:0] bot  = l21 * xa1 + l22 * r_xa;
    wire [43:0] res  = r_top * ya1 + r_bot * r_ya + 44'h0080000000;
    wire [7:0]  cval = (r_res[43:32] > 12'd255) ? 8'd255 : r_res[39:32];

    always @(posedge clk) begin
        h_we   <= 1'b0;
        l_we   <= 1'b0;
        dst_we <= 1'b0;
        done   <= 1'b0;
        dstart <= 1'b0;
        if (rst) begin
            st  <= S_IDLE;
            bv1 <= 1'b0; bv2 <= 1'b0; bv3 <= 1'b0; bv4 <= 1'b0; bv5 <= 1'b0;
        end else begin
            case (st)
            S_IDLE: if (start) begin
                xe <= 0; ye <= 0; txi <= 0; tyi <= 0; tx <= 0; ty <= 0;
                st <= S_A0;
            end
            // ================= A: tile histograms, 5 cycles / pixel
            S_A0: begin src_raddr <= a_addr; st <= S_A1; end
            S_A1: st <= S_A2;
            S_A2: begin h_raddr <= {ty, tx, src_rdata}; st <= S_A3; end
            S_A3: st <= S_A4;
            S_A4: begin
                h_we    <= 1'b1;
                h_waddr <= h_raddr;
                h_wdata <= h_rdata + 16'd1;
                if (xe == WE - 1) begin
                    xe <= 0; txi <= 0; tx <= 0;
                    if (tyi == TH - 1) begin tyi <= 0; ty <= ty + 3'd1; end
                    else tyi <= tyi + 12'd1;
                    if (ye == HE - 1) begin
                        tile <= 6'd0;
                        bi <= 9'd0; bv1 <= 1'b0; bv2 <= 1'b0; bv3 <= 1'b0; bv4 <= 1'b0; bv5 <= 1'b0;
                        clipped <= 16'd0;
                        st <= S_BCLIP;
                    end else begin
                        ye <= ye + 12'd1;
                        st <= S_A0;
                    end
                end else begin
                    xe <= xe + 12'd1;
                    if (txi == TW - 1) begin txi <= 0; tx <= tx + 3'd1; end
                    else txi <= txi + 12'd1;
                    st <= S_A0;
                end
            end
            // ================= B1: excess above the clip limit
            S_BCLIP: begin
                if (bi < 9'd256) begin
                    h_raddr <= {tile, bi[7:0]};
                    bi <= bi + 9'd1;
                end
                bv1 <= (bi < 9'd256);
                bd1 <= bi[7:0];
                bv2 <= bv1;
                bd2 <= bd1;
                if (bv2 && (h_rdata > CLIP)) clipped <= clipped + (h_rdata - CLIP[15:0]);
                if (bi == 9'd256 && !bv1 && !bv2) st <= S_BDIV;
            end
            S_BDIV: begin
                batch   <= {8'd0, clipped[15:8]};
                resid   <= clipped[7:0];
                remcnt  <= clipped[7:0];
                nextpos <= 9'd0;
                cum     <= 16'd0;
                bi <= 9'd0; bv1 <= 1'b0; bv2 <= 1'b0; bv3 <= 1'b0; bv4 <= 1'b0; bv5 <= 1'b0;
                if (clipped[7:0] != 8'd0) begin
                    dstart <= 1'b1;
                    st <= S_BDIVW;
                end else begin
                    step <= 9'd1;
                    st <= S_BLUT;
                end
            end
            S_BDIVW: if (ddone) begin
                step <= (dq == 9'd0) ? 9'd1 : dq;
                st <= S_BLUT;
            end
            // ================= B2: LUT, clear histogram bins
            S_BLUT: begin
                if (bi < 9'd256) begin
                    h_raddr <= {tile, bi[7:0]};
                    bi <= bi + 9'd1;
                end
                bv1 <= (bi < 9'd256);
                bd1 <= bi[7:0];
                bv2 <= bv1;
                bd2 <= bd1;
                bv3 <= bv2; bd3 <= bd2;
                bv4 <= bv3; bd4 <= bd3;
                bv5 <= bv4; bd5 <= bd4;
                if (bv2) begin                     // clipped + redistributed bin
                    hnew_r  <= hnew;
                    h_we    <= 1'b1;               // clear bin for next image
                    h_waddr <= {tile, bd2};
                    h_wdata <= 16'd0;
                    if (bonus) begin
                        nextpos <= nextpos + step;
                        remcnt  <= remcnt - 8'd1;
                    end
                end
                if (bv3) begin                     // cumulative sum
                    cum   <= cum + hnew_r;
                    cum_r <= cum + hnew_r;
                end
                if (bv4) lprod_r <= cum_r * LUTK[31:0] + 48'd8388608;
                if (bv5) begin                     // LUT write
                    l_we    <= 1'b1;
                    l_waddr <= {tile, bd5};
                    l_wdata <= lval;
                end
                if (bi == 9'd256 && !bv1 && !bv2 && !bv3 && !bv4 && !bv5) begin
                    if (tile == 6'd63) begin
                        x <= 0; y <= 0;
                        st <= S_C0;
                    end else begin
                        tile <= tile + 6'd1;
                        bi <= 9'd0;
                        clipped <= 16'd0;
                        st <= S_BCLIP;
                    end
                end
            end
            // ================= C: bilinear interpolation, 9 cycles / pixel
            S_C0: begin
                src_raddr <= y * W + x;
                r_tx1 <= tx1c; r_tx2 <= tx2c; r_ty1 <= ty1c; r_ty2 <= ty2c;
                r_xa  <= xa;   r_ya  <= ya;
                st <= S_C1;
            end
            S_C1: st <= S_C2;
            S_C2: begin pv <= src_rdata; l_raddr <= {r_ty1, r_tx1, src_rdata}; st <= S_C3; end
            S_C3: begin l_raddr <= {r_ty1, r_tx2, pv}; st <= S_C4; end
            S_C4: begin l11 <= l_rdata; l_raddr <= {r_ty2, r_tx1, pv}; st <= S_C5; end
            S_C5: begin l12 <= l_rdata; l_raddr <= {r_ty2, r_tx2, pv}; st <= S_C6; end
            S_C6: begin l21 <= l_rdata; st <= S_C7; end
            S_C7: begin l22 <= l_rdata; st <= S_C8; end
            S_C8: begin r_top <= top; r_bot <= bot; st <= S_C9; end
            S_C9: begin r_res <= res; st <= S_C10; end
            S_C10: begin
                dst_we    <= 1'b1;
                dst_waddr <= y * W + x;
                dst_wdata <= cval;
                if (x == W - 1) begin
                    x <= 0;
                    if (y == H - 1) st <= S_DONE;
                    else begin y <= y + 12'd1; st <= S_C0; end
                end else begin
                    x <= x + 12'd1;
                    st <= S_C0;
                end
            end
            S_DONE: begin done <= 1'b1; st <= S_IDLE; end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
