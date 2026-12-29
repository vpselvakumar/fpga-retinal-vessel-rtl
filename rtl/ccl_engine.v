// ============================================================
// ccl_engine.v - two-pass connected-component labelling with union-find
//
// Used twice:
//   HYST : conn8=0 (4-connectivity, = scipy.ndimage.label default),
//          fg = V > low, attr = V > high, keep component if any attr,
//          output = keep & mask (pred_fov)  -> skimage apply_hysteresis_threshold
//   SMALL: conn8=1 (8-connectivity, = cv2 connectivity=8),
//          keep component if area >= min_size  -> remove_small_components
//
// Pass 1  raster scan, provisional labels, union(max-root -> min-root),
//         per-label area / flag accumulation
// Pass 2  ascending flatten: par[l] = root, area/flag summed into roots
// Pass 3  per pixel: keep = flag[root] or area[root] >= min_size
//
// All RAM addresses are registered: data valid 2 cycles after the state
// that assigns an address (states *_W are the wait cycles).
// ============================================================
`timescale 1ns/1ps
`default_nettype none

module ccl_engine #(
    parameter integer W   = 565,
    parameter integer H   = 584,
    parameter integer AW  = 19,
    parameter integer LBW = 17
) (
    input  wire          clk, rst, start,
    input  wire          conn8,
    input  wire          use_flag,
    input  wire [15:0]   min_size,
    output reg  [AW-1:0] src_addr,
    input  wire          src_fg,
    input  wire          src_attr,
    input  wire          src_mask,
    output reg           dst_we,
    output reg  [AW-1:0] dst_waddr,
    output reg           dst_wdata,
    output reg  [LBW-1:0] nlabels,
    output reg           overflow,
    output reg           done
);
    localparam integer N    = W * H;
    localparam [LBW-1:0] MAXL = {LBW{1'b1}};

    // ---------------- RAMs
    reg            lab_we;   reg [AW-1:0]  lab_waddr, lab_raddr; reg [LBW-1:0] lab_wdata; wire [LBW-1:0] lab_rdata;
    reg            par_we;   reg [LBW-1:0] par_waddr, par_raddr, par_wdata;            wire [LBW-1:0] par_rdata;
    reg            ar_we;    reg [LBW-1:0] ar_waddr, ar_raddr;   reg [19:0] ar_wdata;   wire [19:0]    ar_rdata;
    reg            fl_we;    reg [LBW-1:0] fl_waddr, fl_raddr;   reg fl_wdata;          wire           fl_rdata;
    ram_sdp #(.DW(LBW), .AW(AW), .DEPTH(N)) u_lab (.clk(clk), .we(lab_we), .waddr(lab_waddr), .wdata(lab_wdata), .raddr(lab_raddr), .rdata(lab_rdata));
    ram_sdp #(.DW(LBW), .AW(LBW))           u_par (.clk(clk), .we(par_we), .waddr(par_waddr), .wdata(par_wdata), .raddr(par_raddr), .rdata(par_rdata));
    ram_sdp #(.DW(20),  .AW(LBW))           u_ar  (.clk(clk), .we(ar_we),  .waddr(ar_waddr),  .wdata(ar_wdata),  .raddr(ar_raddr),  .rdata(ar_rdata));
    ram_sdp #(.DW(1),   .AW(LBW))           u_fl  (.clk(clk), .we(fl_we),  .waddr(fl_waddr),  .wdata(fl_wdata),  .raddr(fl_raddr),  .rdata(fl_rdata));

    // previous-row label line buffer (distributed RAM, async read)
    reg [LBW-1:0] lb [0:W-1];
    integer i;
    initial for (i = 0; i < W; i = i + 1) lb[i] = {LBW{1'b0}};

    // ---------------- state
    localparam [5:0]
        S_IDLE = 6'd0,
        P_RD = 6'd1,  P_W1 = 6'd2,  P_DEC = 6'd3,
        P_AR = 6'd4,  P_AW1 = 6'd5, P_AW2 = 6'd6,
        P_FA = 6'd7,  P_FAW = 6'd8, P_FA2 = 6'd9,
        P_FB = 6'd10, P_FBW = 6'd11, P_FB2 = 6'd12,
        P_UN = 6'd13, P_FIN = 6'd14,
        R_RD = 6'd15, R_W1 = 6'd16, R_C1 = 6'd17, R_W2 = 6'd18, R_C2 = 6'd19,
        R_W3 = 6'd20, R_C3 = 6'd21, R_W4 = 6'd22, R_C4 = 6'd23, R_NX = 6'd24,
        O_RD = 6'd25, O_W1 = 6'd26, O_C1 = 6'd27, O_W2 = 6'd28, O_C2 = 6'd29,
        O_W3 = 6'd30, O_C3 = 6'd31, O_NX = 6'd32, S_DONE = 6'd33;
    reg [5:0] st;

    reg [AW-1:0]  p;
    reg [11:0]    x, y;
    reg [LBW-1:0] curW, prevN, nextl;
    reg [LBW-1:0] L, ua, ub, r, ra, rb, lcur, root;
    reg           do_union, attr_r, mreg;
    reg [19:0]    al;
    reg           fla;

    // ---------------- neighbours of pixel (x,y)
    wire [LBW-1:0] nW  = (x > 0)                ? curW    : {LBW{1'b0}};
    wire [LBW-1:0] nN  = (y > 0)                ? lb[x]   : {LBW{1'b0}};
    wire [LBW-1:0] nNW = (y > 0 && x > 0)       ? prevN   : {LBW{1'b0}};
    wire [LBW-1:0] nNE = (y > 0 && x < W - 1)   ? lb[x+1] : {LBW{1'b0}};
    wire hW = (nW != 0), hN = (nN != 0), hNW = (nNW != 0), hNE = (nNE != 0);

    // label decision (combinational)
    reg           d_new, d_un;
    reg [LBW-1:0] d_L, d_a, d_b;
    always @* begin
        d_new = 1'b0; d_un = 1'b0; d_L = {LBW{1'b0}}; d_a = {LBW{1'b0}}; d_b = {LBW{1'b0}};
        if (conn8) begin
            if (hN)        begin d_L = nN; end
            else if (hW)   begin d_L = nW;  if (hNE) begin d_un = 1'b1; d_a = nW;  d_b = nNE; end end
            else if (hNW)  begin d_L = nNW; if (hNE) begin d_un = 1'b1; d_a = nNW; d_b = nNE; end end
            else if (hNE)  begin d_L = nNE; end
            else           d_new = 1'b1;
        end else begin
            if (hW && hN)  begin d_L = nW; d_un = (nW != nN); d_a = nW; d_b = nN; end
            else if (hW)   d_L = nW;
            else if (hN)   d_L = nN;
            else           d_new = 1'b1;
        end
        if (d_un && d_a == d_b) d_un = 1'b0;
    end

    always @(posedge clk) begin
        lab_we <= 1'b0; par_we <= 1'b0; ar_we <= 1'b0; fl_we <= 1'b0;
        dst_we <= 1'b0; done <= 1'b0;
        if (rst) begin
            st <= S_IDLE;
        end else begin
            case (st)
            S_IDLE: if (start) begin
                p <= 0; x <= 0; y <= 0;
                curW <= 0; prevN <= 0;
                nextl <= {{(LBW-1){1'b0}}, 1'b1};
                overflow <= 1'b0;
                st <= P_RD;
            end
            // =============================== pass 1
            P_RD: begin src_addr <= p; st <= P_W1; end
            P_W1: st <= P_DEC;
            P_DEC: begin
                attr_r <= src_attr;
                if (!src_fg) begin
                    L  <= {LBW{1'b0}};
                    st <= P_FIN;
                end else if (d_new) begin
                    if (nextl == MAXL) overflow <= 1'b1;
                    else nextl <= nextl + 1'b1;
                    L <= nextl;
                    par_we <= 1'b1; par_waddr <= nextl; par_wdata <= nextl;
                    ar_we  <= 1'b1; ar_waddr  <= nextl; ar_wdata  <= 20'd1;
                    fl_we  <= 1'b1; fl_waddr  <= nextl; fl_wdata  <= src_attr;
                    st <= P_FIN;
                end else begin
                    L <= d_L;
                    do_union <= d_un;
                    ua <= d_a; ub <= d_b;
                    st <= P_AR;
                end
            end
            P_AR:  begin ar_raddr <= L; fl_raddr <= L; st <= P_AW1; end
            P_AW1: st <= P_AW2;
            P_AW2: begin
                ar_we <= 1'b1; ar_waddr <= L; ar_wdata <= ar_rdata + 20'd1;
                fl_we <= 1'b1; fl_waddr <= L; fl_wdata <= fl_rdata | attr_r;
                if (do_union) begin r <= ua; st <= P_FA; end
                else st <= P_FIN;
            end
            P_FA:  begin par_raddr <= r; st <= P_FAW; end
            P_FAW: st <= P_FA2;
            P_FA2: begin
                if (par_rdata == r) begin ra <= r; r <= ub; st <= P_FB; end
                else begin r <= par_rdata; st <= P_FA; end
            end
            P_FB:  begin par_raddr <= r; st <= P_FBW; end
            P_FBW: st <= P_FB2;
            P_FB2: begin
                if (par_rdata == r) begin rb <= r; st <= P_UN; end
                else begin r <= par_rdata; st <= P_FB; end
            end
            P_UN: begin
                if (ra != rb) begin
                    par_we    <= 1'b1;
                    par_waddr <= (ra > rb) ? ra : rb;
                    par_wdata <= (ra > rb) ? rb : ra;
                end
                st <= P_FIN;
            end
            P_FIN: begin
                lab_we <= 1'b1; lab_waddr <= p; lab_wdata <= L;
                prevN  <= nN;              // old lb[x] -> NW of next pixel
                lb[x]  <= L;
                curW   <= L;
                if (x == W - 1) begin
                    x <= 0; curW <= 0; prevN <= 0;
                    y <= y + 12'd1;
                end else x <= x + 12'd1;
                if (p == N - 1) begin
                    nlabels <= nextl;
                    lcur <= {{(LBW-1){1'b0}}, 1'b1};
                    st <= (nextl == {{(LBW-1){1'b0}}, 1'b1}) ? O_RD : R_RD;
                    p <= 0;
                end else begin
                    p <= p + 1'b1;
                    st <= P_RD;
                end
            end
            // =============================== pass 2: flatten
            R_RD: begin par_raddr <= lcur; st <= R_W1; end
            R_W1: st <= R_C1;
            R_C1: begin
                if (par_rdata == lcur) st <= R_NX;
                else begin par_raddr <= par_rdata; st <= R_W2; end
            end
            R_W2: st <= R_C2;
            R_C2: begin
                root <= par_rdata;
                par_we <= 1'b1; par_waddr <= lcur; par_wdata <= par_rdata;
                ar_raddr <= lcur; fl_raddr <= lcur;
                st <= R_W3;
            end
            R_W3: st <= R_C3;
            R_C3: begin
                al  <= ar_rdata;
                fla <= fl_rdata;
                ar_raddr <= root; fl_raddr <= root;
                st <= R_W4;
            end
            R_W4: st <= R_C4;
            R_C4: begin
                ar_we <= 1'b1; ar_waddr <= root; ar_wdata <= ar_rdata + al;
                fl_we <= 1'b1; fl_waddr <= root; fl_wdata <= fl_rdata | fla;
                st <= R_NX;
            end
            R_NX: begin
                if (lcur == nlabels - 1'b1) begin p <= 0; st <= O_RD; end
                else begin lcur <= lcur + 1'b1; st <= R_RD; end
            end
            // =============================== pass 3: output
            O_RD: begin lab_raddr <= p; src_addr <= p; st <= O_W1; end
            O_W1: st <= O_C1;
            O_C1: begin
                mreg <= src_mask;
                if (lab_rdata == 0) begin
                    dst_we <= 1'b1; dst_waddr <= p; dst_wdata <= 1'b0;
                    st <= O_NX;
                end else begin
                    par_raddr <= lab_rdata;
                    st <= O_W2;
                end
            end
            O_W2: st <= O_C2;
            O_C2: begin ar_raddr <= par_rdata; fl_raddr <= par_rdata; st <= O_W3; end
            O_W3: st <= O_C3;
            O_C3: begin
                dst_we    <= 1'b1;
                dst_waddr <= p;
                dst_wdata <= (use_flag ? fl_rdata : (ar_rdata >= {4'd0, min_size})) & (use_flag ? mreg : 1'b1);
                st <= O_NX;
            end
            O_NX: begin
                if (p == N - 1) st <= S_DONE;
                else begin p <= p + 1'b1; st <= O_RD; end
            end
            S_DONE: begin done <= 1'b1; st <= S_IDLE; end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
