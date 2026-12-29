// ============================================================
// frangi_engine.v - multi-scale Frangi vesselness (skimage semantics)
//
// For every enabled sigma (bank: 1, 1.5, 2, 2.5, 3, 4):
//   H pass : rows,    reflect padding, 33-tap 3-lane MAC
//            T0 = E*K0, T1 = E*K2, T2 = E*K1          (>>7,  Q.10)
//   V pass : columns, reflect padding
//            Hrr = T0*K2, Hcc = T1*K0, Hrc = T2*K1    (>>15, Q.12)
//            -> vesselness pipeline (1 pixel / clock):
//               S2 = Hrr^2 + Hcc^2 + 2 Hrc^2
//               2*lambda = (Hrr+Hcc) +/- isqrt((Hrr-Hcc)^2 + 4 Hrc^2)
//               q  = |l1| / l2        (Q0.16)  -> T1 ROM (blobness, beta)
//               x  = 2 S2 / maxS2     (Q3.9)   -> T2 ROM (structuredness)
//               V  = T1 * T2 (Q0.16), 0 if l2 <= 0, max over sigmas
// gamma (maxS2) is taken from the FIRST enabled sigma, as in skimage,
// using an extra V pass in "gamma mode".
// ============================================================
`timescale 1ns/1ps
`default_nettype none

module frangi_engine #(
    parameter integer W  = 565,
    parameter integer H  = 584,
    parameter integer AW = 19,
    // ---- approximation knobs (all 0/16 = exact design; set by AX_MODE in the top)
    parameter integer AX_R    = 16,  // kernel radius kept (taps with |t| > AX_R removed)
    parameter integer AX_DC   = 0,   // coefficient LSBs dropped   (Q1.17 -> Q1.(17-AX_DC))
    parameter integer AX_D    = 0,   // T / Hessian LSBs dropped   (stored 24-AX_D bits)
    parameter integer AX_TR   = 0,   // MAC product LSBs truncated
    parameter integer AX_SQRT = 0,   // 0 exact isqrt, 1 max+min/2, 2 max+3min/8
    parameter integer AX_GP2  = 0    // 1: gamma divisor rounded to 2^p (shift, no divider)
) (
    input  wire          clk, rst, start,
    input  wire [5:0]    sigma_mask,
    input  wire          beta_sel,
    output reg  [AW-1:0] e_raddr,
    input  wire [7:0]    e_rdata,
    output wire [AW-1:0] v_raddr,
    input  wire [15:0]   v_rdata,
    output reg           v_we,
    output reg  [AW-1:0] v_waddr,
    output reg  [15:0]   v_wdata,
    output reg           done,
    output reg  [47:0]   maxs2,
    output reg  [5:0]    sh
);
    localparam integer N  = W * H;
    localparam integer R  = 16;
    localparam integer NT = 2 * R + 1;
    localparam integer TW  = 24 - AX_D;          // stored T width
    localparam integer HW  = 24 - AX_D;          // Hessian width
    localparam integer CFW = 18 - AX_DC;         // coefficient width
    localparam signed [49:0] HALF_D = (50'sd1 <<< AX_D) >>> 1;
    localparam signed [18:0] HALF_C = (19'sd1 <<< AX_DC) >>> 1;

    // ================= intermediate T frames
    reg           t_we;
    reg  [AW-1:0] t_waddr, t_raddr;
    reg  [TW-1:0] t_wd0, t_wd1, t_wd2;
    wire [TW-1:0] t_rd0, t_rd1, t_rd2;
    ram_sdp #(.DW(TW), .AW(AW), .DEPTH(N)) u_t0 (.clk(clk), .we(t_we), .waddr(t_waddr), .wdata(t_wd0), .raddr(t_raddr), .rdata(t_rd0));
    ram_sdp #(.DW(TW), .AW(AW), .DEPTH(N)) u_t1 (.clk(clk), .we(t_we), .waddr(t_waddr), .wdata(t_wd1), .raddr(t_raddr), .rdata(t_rd1));
    ram_sdp #(.DW(TW), .AW(AW), .DEPTH(N)) u_t2 (.clk(clk), .we(t_we), .waddr(t_waddr), .wdata(t_wd2), .raddr(t_raddr), .rdata(t_rd2));

    // ================= kernel coefficients
    reg  [2:0] si;
    reg  [1:0] ld_lane;
    reg  [5:0] ld_tap;
    reg        pass_h;           // 1: H pass (rows), 0: V pass (columns)
    wire [1:0] ld_kern = pass_h ? ((ld_lane == 2'd0) ? 2'd0 : (ld_lane == 2'd1) ? 2'd2 : 2'd1)
                                : ((ld_lane == 2'd0) ? 2'd2 : (ld_lane == 2'd1) ? 2'd0 : 2'd1);
    wire signed [17:0] rom_coef;
    frangi_kernel_rom u_krom (.sigma_idx(si), .kern(ld_kern), .tap(ld_tap), .coef(rom_coef));
    wire signed [18:0] rom_r = ($signed({rom_coef[17], rom_coef}) + HALF_C) >>> AX_DC;
    reg signed [CFW-1:0] cf [0:3*NT-1];

    // ================= scanner
    reg         scan_go, scan_busy, issuing;
    reg  [11:0] line, ii;
    reg  [6:0]  drain;
    wire [11:0] LEN   = pass_h ? W : H;
    wire [11:0] LINES = pass_h ? H : W;
    wire signed [13:0] pos = $signed({2'b00, ii}) - R;
    wire signed [13:0] len_s = $signed({2'b00, LEN});
    wire signed [13:0] rps = (pos < 0) ? (-pos - 14'sd1) :
                             (pos >= len_s) ? (2 * len_s - 14'sd1 - pos) : pos;
    wire [11:0] rp = rps[11:0];
    wire [AW-1:0] iss_addr = pass_h ? (line * W + rp) : (rp * W + line);

    reg         s0_v, s1_v;
    reg  [11:0] s0_i, s1_i, s0_l, s1_l;
    reg signed [TW-1:0] sr [0:3*NT-1];
    reg         w_v;
    reg  [11:0] w_c, w_l;
    reg signed [49:0] acc0, acc1, acc2;
    reg         a_v;
    reg  [11:0] a_c, a_l;

    // MAC: blocking temporaries inside the clocked block (reads the window
    // as it is during the cycle, i.e. before this edge's shift)
    // pipelined MAC: 99 product registers + 6-level adder tree per lane
    reg signed [42:0] pr [0:3*NT-1];
    reg signed [49:0] tl1 [0:3*17-1];
    reg signed [49:0] tl2 [0:3*9-1];
    reg signed [49:0] tl3 [0:3*5-1];
    reg signed [49:0] tl4 [0:3*3-1];
    reg signed [49:0] tl5 [0:3*2-1];
    reg        [5:0]  vp;                 // valid along the tree
    reg        [11:0] cp [0:5];
    reg        [11:0] lp [0:5];
    integer t, j;
    reg signed [42:0] prod_t;
    wire signed [49:0] rh0 = (acc0 + 50'sd64) >>> 7;
    wire signed [49:0] rh1 = (acc1 + 50'sd64) >>> 7;
    wire signed [49:0] rh2 = (acc2 + 50'sd64) >>> 7;
    wire signed [49:0] rv0 = (acc0 + 50'sd16384) >>> 15;
    wire signed [49:0] rv1 = (acc1 + 50'sd16384) >>> 15;
    wire signed [49:0] rv2 = (acc2 + 50'sd16384) >>> 15;
    // drop AX_D LSBs (round half up), values are stored without those LSBs
    wire signed [49:0] tq0 = (rh0 + HALF_D) >>> AX_D;
    wire signed [49:0] tq1 = (rh1 + HALF_D) >>> AX_D;
    wire signed [49:0] tq2 = (rh2 + HALF_D) >>> AX_D;
    wire signed [49:0] hq0 = (rv0 + HALF_D) >>> AX_D;
    wire signed [49:0] hq1 = (rv1 + HALF_D) >>> AX_D;
    wire signed [49:0] hq2 = (rv2 + HALF_D) >>> AX_D;

    // ================= vesselness pipeline
    reg         gmode;          // 1: gamma pass (max S2 only), 0: vessel pass
    reg         first_v;        // first vessel pass: overwrite V
    reg  [24:0] dn;             // normalised 4*maxS2 (or 2^p2 when AX_GP2)
    reg  [4:0]  p2;             // log2 of dn when AX_GP2
    reg         p_v;
    reg  [AW-1:0] p_addr;
    reg signed [HW-1:0] pa, pc, pb;           // Hessian without the AX_D LSBs

    wire signed [HW:0]  dif  = pa - pc;
    wire signed [HW:0]  smn  = pa + pc;
    wire        [HW:0]  adif = dif[HW] ? -dif : dif;
    wire        [HW-1:0] apb = pb[HW-1] ? -pb : pb;
    reg         [24:0]  au, bv;               // |Hrr-Hcc| and |2 Hrc| (full scale)
    // squarer stage (registered)
    reg               g_v;
    reg  [AW-1:0]     g_addr;
    reg signed [47:0] aa, cc, bb;
    reg signed [49:0] dd;
    reg signed [24:0] sm;
    wire [47:0] s2   = aa + cc + (bb <<< 1);
    wire [49:0] d2   = dd + (bb <<< 2);

    localparam integer SQS = 25 + 48 + AW;
    wire           sq_v;
    wire [24:0]    sq;
    wire [SQS-1:0] sq_side;
    generate
        if (AX_SQRT == 0) begin : g_isqrt
            isqrt_pipe #(.XW(50), .SW(SQS)) u_sqrt (
                .clk(clk), .in_valid(g_v), .x(d2), .side_in({sm, s2, g_addr}),
                .out_valid(sq_v), .root(sq), .side_out(sq_side));
        end else begin : g_amb
            // alpha-max + beta-min magnitude: no squarer, no 25-stage isqrt
            reg            r_v;
            reg  [24:0]    r_sq;
            reg  [SQS-1:0] r_sd;
            wire [24:0]    mx = (au > bv) ? au : bv;
            wire [24:0]    mn = (au > bv) ? bv : au;
            initial r_v = 1'b0;
            always @(posedge clk) begin
                r_v  <= rst ? 1'b0 : g_v;
                r_sq <= (AX_SQRT == 1) ? (mx + (mn >> 1)) : (mx + (mn >> 2) + (mn >> 3));
                r_sd <= {sm, s2, g_addr};
            end
            assign sq_v = r_v;
            assign sq = r_sq;
            assign sq_side = r_sd;
        end
    endgenerate

    wire signed [24:0] q_sum  = sq_side[SQS-1 -: 25];
    wire [47:0]        q_s2   = sq_side[AW +: 48];
    wire [AW-1:0]      q_addr = sq_side[AW-1:0];
    wire signed [26:0] e1_n = {{2{q_sum[24]}}, q_sum} + $signed({2'b00, sq});
    wire signed [26:0] e2_n = {{2{q_sum[24]}}, q_sum} - $signed({2'b00, sq});
    wire [26:0] ae1_n = e1_n[26] ? -e1_n : e1_n;
    wire [26:0] ae2_n = e2_n[26] ? -e2_n : e2_n;
    reg               e_v;
    reg  [47:0]       e_s2;
    reg  [AW-1:0]     e_addr;
    reg signed [26:0] e1, e2;
    reg  [26:0]       ae1, ae2;
    wire        sel = (ae1 <= ae2);
    wire signed [26:0] l2 = sel ? e2 : e1;
    wire [25:0] a1  = sel ? ae1[25:0] : ae2[25:0];
    wire        lpos = (l2 > 0);
    wire [25:0] l2u  = l2[25:0];
    wire        qsat = (!lpos) || (a1 >= l2u);
    wire [47:0] sn   = e_s2 >> sh;
    wire        xsat = (sn >= {23'd0, dn});
    wire [35:0] xsh  = {sn[23:0], 12'd0} >> p2;   // AX_GP2: x = S2 / 2^p2 by shifting
    wire [11:0] xq_g = xsh[11:0];

    localparam integer DSS = 15 + AW;
    wire           dq_v, dx_v;
    wire [15:0]    dq_q, dx_q;
    wire [DSS-1:0] dq_side;
    wire           dx_side;
    div_frac_pipe #(.DW(26), .QW(16), .SW(DSS)) u_divq (
        .clk(clk), .in_valid(e_v), .num(qsat ? 26'd0 : a1), .den(lpos ? l2u : 26'd1),
        .side_in({xq_g, lpos, qsat, xsat, e_addr}), .out_valid(dq_v), .quo(dq_q), .side_out(dq_side));
    generate
        if (AX_GP2 == 0) begin : g_divx
            div_frac_pipe #(.DW(24), .QW(16), .SW(1)) u_divx (
                .clk(clk), .in_valid(e_v), .num(xsat ? 24'd0 : sn[23:0]), .den(dn[23:0]),
                .side_in(1'b0), .out_valid(dx_v), .quo(dx_q), .side_out(dx_side));
        end else begin : g_nodivx
            assign dx_v = 1'b0;
            assign dx_q = 16'd0;
            assign dx_side = 1'b0;
        end
    endgenerate

    wire        d_pos  = dq_side[AW+2];
    wire        d_qsat = dq_side[AW+1];
    wire        d_xsat = dq_side[AW];
    wire [AW-1:0] d_addr = dq_side[AW-1:0];
    wire [15:0] qv = d_qsat ? 16'hFFFF : dq_q;
    wire [11:0] d_xqg  = dq_side[AW+14 -: 12];
    wire [11:0] xq = d_xsat ? 12'hFFF : ((AX_GP2 != 0) ? d_xqg : dx_q[15:4]);
    wire [15:0] t1d, t2d;
    frangi_t1_rom u_rom_t1 (.clk(clk), .beta_sel(beta_sel), .addr(qv[15:4]), .data(t1d));
    frangi_t2_rom u_rom_t2 (.clk(clk), .addr(xq), .data(t2d));
    assign v_raddr = d_addr;                      // V RAM data valid next cycle

    reg         m_v, m_pos;
    reg [AW-1:0] m_addr;
    wire [31:0] vprod = t1d * t2d + 32'd32768;
    wire [15:0] vnew  = m_pos ? vprod[31:16] : 16'd0;
    wire [15:0] vout  = (first_v || vnew > v_rdata) ? vnew : v_rdata;

    // normalisation of 4*maxS2 to 24 bits (combinational, used in F_SH)
    wire [49:0] dfull = {maxs2, 2'b00};
    reg  [5:0]  bl;
    integer b;
    always @* begin
        bl = 6'd0;
        for (b = 0; b < 50; b = b + 1) if (dfull[b]) bl = b + 1;
    end
    wire [5:0]  sh_n = (bl > 6'd24) ? (bl - 6'd24) : 6'd0;
    // gamma set-up is done once per image over 4 states (F_SH..F_SH3)
    wire [49:0] dn_f = dfull >> sh;                    // uses the registered shift
    wire [23:0] dn_n = (dn_f[23:0] == 24'd0) ? 24'd1 : dn_f[23:0];
    reg  [23:0] dnn_r;
    reg  [47:0] dsq_r;
    reg  [4:0]  bl2_r;
    reg  [4:0]  bl2;
    integer b2;
    always @* begin
        bl2 = 5'd0;
        for (b2 = 0; b2 < 24; b2 = b2 + 1) if (dnn_r[b2]) bl2 = b2 + 1;
    end
    wire [4:0]  p2_n   = (dsq_r >= (48'd1 << (2 * bl2_r - 1))) ? bl2_r : (bl2_r - 5'd1);

    // ================= control FSM
    localparam [3:0] F_IDLE = 4'd0, F_FIND = 4'd1, F_LD = 4'd2, F_RUN = 4'd3,
                     F_WAIT = 4'd4, F_SH = 4'd5, F_DONE = 4'd6,
                     F_SH1 = 4'd7, F_SH2 = 4'd8, F_SH3 = 4'd9;
    reg [3:0] fs;
    reg       gamma_done;
    integer k;

    always @(posedge clk) begin
        done    <= 1'b0;
        t_we    <= 1'b0;
        v_we    <= 1'b0;
        scan_go <= 1'b0;
        if (rst) begin
            fs <= F_IDLE;
            scan_busy <= 1'b0; issuing <= 1'b0;
            s0_v <= 1'b0; s1_v <= 1'b0; w_v <= 1'b0; a_v <= 1'b0; p_v <= 1'b0; m_v <= 1'b0;
            vp <= 6'd0; g_v <= 1'b0; e_v <= 1'b0;
        end else begin
            // ---------------------------------------------- FSM
            case (fs)
            F_IDLE: if (start) begin
                si <= 3'd0; first_v <= 1'b1; gamma_done <= 1'b0;
                fs <= F_FIND;
            end
            F_FIND: begin
                if (si == 3'd6) fs <= F_DONE;
                else if (sigma_mask[si]) begin
                    pass_h <= 1'b1;
                    ld_lane <= 2'd0; ld_tap <= 6'd0;
                    fs <= F_LD;
                end else si <= si + 3'd1;
            end
            F_LD: begin                                   // 3*NT cycles
                cf[ld_lane * NT + ld_tap] <= rom_r[CFW-1:0];
                if (ld_tap == NT - 1) begin
                    ld_tap <= 6'd0;
                    if (ld_lane == 2'd2) fs <= F_RUN;
                    else ld_lane <= ld_lane + 2'd1;
                end else ld_tap <= ld_tap + 6'd1;
            end
            F_RUN: begin
                scan_go <= 1'b1;
                if (!pass_h && !gamma_done) begin
                    gmode <= 1'b1;
                    maxs2 <= 48'd0;
                end else gmode <= 1'b0;
                fs <= F_WAIT;
            end
            F_WAIT: if (!scan_go && !scan_busy) begin
                if (pass_h) begin
                    pass_h <= 1'b0;
                    ld_lane <= 2'd0; ld_tap <= 6'd0;
                    fs <= F_LD;
                end else if (gmode) begin
                    fs <= F_SH;
                end else begin
                    first_v <= 1'b0;
                    si <= si + 3'd1;
                    fs <= F_FIND;
                end
            end
            F_SH:  begin sh <= sh_n; fs <= F_SH1; end
            F_SH1: begin dnn_r <= dn_n; fs <= F_SH2; end
            F_SH2: begin dsq_r <= dnn_r * dnn_r; bl2_r <= bl2; fs <= F_SH3; end
            F_SH3: begin
                p2 <= p2_n;
                dn <= (AX_GP2 != 0) ? (25'd1 << p2_n) : {1'b0, dnn_r};
                gamma_done <= 1'b1;
                fs <= F_RUN;                              // same coefs, vessel mode
            end
            F_DONE: begin done <= 1'b1; fs <= F_IDLE; end
            default: fs <= F_IDLE;
            endcase

            // ---------------------------------------------- scanner (issue)
            s0_v <= 1'b0;
            if (scan_go) begin
                scan_busy <= 1'b1; issuing <= 1'b1;
                line <= 12'd0; ii <= 12'd0; drain <= 7'd0;
            end else if (issuing) begin
                e_raddr <= iss_addr;
                t_raddr <= iss_addr;
                s0_v <= 1'b1; s0_i <= ii; s0_l <= line;
                if (ii == LEN + 2 * R - 1) begin
                    ii <= 12'd0;
                    if (line == LINES - 1) issuing <= 1'b0;
                    else line <= line + 12'd1;
                end else ii <= ii + 12'd1;
            end else if (scan_busy) begin
                drain <= drain + 7'd1;
                if (drain == 7'd100) scan_busy <= 1'b0;
            end
            // RAM capture cycle
            s1_v <= s0_v; s1_i <= s0_i; s1_l <= s0_l;
            // data cycle: shift window
            if (s1_v) begin
                for (k = 0; k < NT - 1; k = k + 1) begin
                    sr[k]        <= sr[k + 1];
                    sr[NT + k]   <= sr[NT + k + 1];
                    sr[2*NT + k] <= sr[2*NT + k + 1];
                end
                if (pass_h) begin
                    sr[NT - 1]   <= $signed({{(TW-8){1'b0}}, e_rdata});
                    sr[2*NT - 1] <= $signed({{(TW-8){1'b0}}, e_rdata});
                    sr[3*NT - 1] <= $signed({{(TW-8){1'b0}}, e_rdata});
                end else begin
                    sr[NT - 1]   <= $signed(t_rd0);
                    sr[2*NT - 1] <= $signed(t_rd1);
                    sr[3*NT - 1] <= $signed(t_rd2);
                end
            end
            w_v <= s1_v && (s1_i >= 2 * R);
            w_c <= s1_i - 2 * R;
            w_l <= s1_l;
            // MAC: products (stage 0) and adder tree (stages 1..6)
            for (j = 0; j < 3; j = j + 1) begin
                for (t = 0; t < NT; t = t + 1) begin
                    prod_t = sr[j*NT + t] * cf[j*NT + t];
                    prod_t = pass_h ? (prod_t <<< AX_DC) : (prod_t <<< (AX_DC + AX_D));
                    prod_t = (prod_t >>> AX_TR) <<< AX_TR;
                    if ((t - R > AX_R) || (R - t > AX_R)) prod_t = 43'sd0;   // pruned tap
                    pr[j*NT + t] <= prod_t;
                end
                for (t = 0; t < 17; t = t + 1)
                    if (2*t + 1 < NT) tl1[j*17 + t] <= pr[j*NT + 2*t] + pr[j*NT + 2*t + 1];
                    else              tl1[j*17 + t] <= pr[j*NT + 2*t];
                for (t = 0; t < 9; t = t + 1)
                    if (2*t + 1 < 17) tl2[j*9 + t] <= tl1[j*17 + 2*t] + tl1[j*17 + 2*t + 1];
                    else              tl2[j*9 + t] <= tl1[j*17 + 2*t];
                for (t = 0; t < 5; t = t + 1)
                    if (2*t + 1 < 9) tl3[j*5 + t] <= tl2[j*9 + 2*t] + tl2[j*9 + 2*t + 1];
                    else             tl3[j*5 + t] <= tl2[j*9 + 2*t];
                for (t = 0; t < 3; t = t + 1)
                    if (2*t + 1 < 5) tl4[j*3 + t] <= tl3[j*5 + 2*t] + tl3[j*5 + 2*t + 1];
                    else             tl4[j*3 + t] <= tl3[j*5 + 2*t];
                for (t = 0; t < 2; t = t + 1)
                    if (2*t + 1 < 3) tl5[j*2 + t] <= tl4[j*3 + 2*t] + tl4[j*3 + 2*t + 1];
                    else             tl5[j*2 + t] <= tl4[j*3 + 2*t];
            end
            acc0 <= tl5[0] + tl5[1];
            acc1 <= tl5[2] + tl5[3];
            acc2 <= tl5[4] + tl5[5];
            vp    <= {vp[4:0], w_v};
            cp[0] <= w_c; lp[0] <= w_l;
            for (t = 1; t < 6; t = t + 1) begin cp[t] <= cp[t-1]; lp[t] <= lp[t-1]; end
            a_v <= vp[5]; a_c <= cp[5]; a_l <= lp[5];
            // output of the convolution
            p_v <= 1'b0;
            if (a_v) begin
                if (pass_h) begin
                    t_we    <= 1'b1;
                    t_waddr <= a_l * W + a_c;
                    t_wd0   <= tq0[TW-1:0];
                    t_wd1   <= tq1[TW-1:0];
                    t_wd2   <= tq2[TW-1:0];
                end else begin
                    p_v    <= 1'b1;
                    p_addr <= a_c * W + a_l;
                    pa <= hq0[HW-1:0];
                    pc <= hq1[HW-1:0];
                    pb <= hq2[HW-1:0];
                end
            end
            // gamma (max S2 of the first sigma)
            g_v <= p_v; g_addr <= p_addr;
            aa <= (pa * pa) <<< (2 * AX_D);
            cc <= (pc * pc) <<< (2 * AX_D);
            bb <= (pb * pb) <<< (2 * AX_D);
            dd <= (dif * dif) <<< (2 * AX_D);
            sm <= smn <<< AX_D;
            au <= adif << AX_D;            // zero-extended to 25 bits
            bv <= apb << (AX_D + 1);
            if (g_v && gmode && s2 > maxs2) maxs2 <= s2;
            // eigenvalue stage (registered after isqrt)
            e_v <= sq_v; e_s2 <= q_s2; e_addr <= q_addr;
            e1 <= e1_n; e2 <= e2_n; ae1 <= ae1_n; ae2 <= ae2_n;
            // ROM / V-read cycle -> merge cycle
            m_v    <= dq_v;
            m_pos  <= d_pos;
            m_addr <= d_addr;
            if (m_v && !gmode) begin
                v_we    <= 1'b1;
                v_waddr <= m_addr;
                v_wdata <= vout;
            end
        end
    end
endmodule

`default_nettype wire
