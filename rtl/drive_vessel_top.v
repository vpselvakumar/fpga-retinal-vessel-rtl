// ============================================================
// drive_vessel_top.v
// EXPERIMENT 3 - DRIVE retinal vessel extraction, complete flow in RTL
//
//   pixel stream in (RGB + FOV + GT)
//     -> LOAD -> NORM -> [ERODE -> INIT -> PEEL x n]   (FOV border fix)
//     -> CLAHE -> FRANGI (sigma 1..3, beta 0.3) -> PERCENTILE (74 / 96)
//     -> HYSTERESIS (4-conn CCL) & pred_fov -> SMALL-OBJECT (8-conn, <60)
//     -> METRICS + result stream out (prediction bit + Q0.16 vesselness)
//
// cfg_baseline = 1 runs the Experiment-1 baseline on the same datapath
// (no border fix / erosion, sigma 1..4, beta 0.5, single 91st percentile).
// ============================================================
`timescale 1ns/1ps
`default_nettype none

module drive_vessel_top #(
    parameter integer W               = 565,
    parameter integer H               = 584,
    parameter integer AW              = 19,
    parameter integer PEEL_STAGES     = 8,
    parameter integer PEEL_MAX_PASSES = 32,
    parameter integer BORDER_ERODE    = 3,
    parameter integer MASK_ERODE      = 8,
    parameter integer LBW             = 17,          // CCL label bits (14 is enough for 128x128)
    // Approximate Frangi hardware: 0 exact (verified), 1 = C1, 2 = C2, 3 = C3
    //   C1: kernel radius 8 (51 multipliers), max+3min/8 sqrt, power-of-two gamma
    //   C2: C1 + 11-bit coefficients + 14-bit T / Hessian
    //   C3: C2 + 10 truncated product LSBs
    parameter integer AX_MODE         = 0,
    // Experiment 3 (tuned) settings
    parameter [5:0]   T_SIGMA_MASK    = 6'b011111,   // 1, 1.5, 2, 2.5, 3
    parameter         T_BETA_SEL      = 1'b0,        // beta 0.3
    parameter [6:0]   T_LOW_PCT       = 7'd74,
    parameter [6:0]   T_HIGH_PCT      = 7'd96,
    parameter [15:0]  T_MIN_SIZE      = 16'd60,
    // Experiment 1 (baseline) settings
    parameter [5:0]   B_SIGMA_MASK    = 6'b110101,   // 1, 2, 3, 4
    parameter         B_BETA_SEL      = 1'b1,        // beta 0.5
    parameter [6:0]   B_PCT           = 7'd91
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire        cfg_baseline,
    // input pixel stream, raster order, W*H beats
    output wire        in_ready,
    input  wire        in_valid,
    input  wire [23:0] in_rgb,          // {R, G, B}
    input  wire        in_fov,
    input  wire        in_gt,
    // result stream, raster order, W*H beats
    output wire        out_valid,
    output wire        out_pred,
    output wire [15:0] out_v,
    // status
    output wire        busy,
    output reg         done,
    output wire [19:0] tp, tn, fp, fn,
    output wire [20:0] sens, spec, acc, prec, f1,   // Q0.20
    output wire [23:0] thr_low, thr_high,           // Q16.8 on the Q0.16 vesselness
    output wire [47:0] maxs2,
    output wire [7:0]  fov_mean,
    output reg  [7:0]  peel_passes,
    output reg  [16:0] nlab_hyst,
    output reg  [16:0] nlab_small,
    output reg         ccl_overflow,
    output reg  [31:0] cycles,
    output wire [4:0]  state
);
    localparam integer N = W * H;
    localparam integer AX_R    = (AX_MODE == 0) ? 16 : 8;
    localparam integer AX_SQRT = (AX_MODE == 0) ? 0 : 2;
    localparam integer AX_GP2  = (AX_MODE == 0) ? 0 : 1;
    localparam integer AX_DC   = (AX_MODE >= 2) ? 7 : 0;
    localparam integer AX_D    = (AX_MODE >= 2) ? 10 : 0;
    localparam integer AX_TR   = (AX_MODE == 3) ? 10 : 0;

    // ======================================================= sequencer
    localparam [4:0] T_IDLE = 5'd0,  T_LOAD = 5'd1,  T_NORM = 5'd2,  T_ERODE = 5'd3,
                     T_INIT = 5'd4,  T_PEEL = 5'd5,  T_CLAHE = 5'd6, T_FRANGI = 5'd7,
                     T_PCT  = 5'd8,  T_HYST = 5'd9,  T_SMALL = 5'd10, T_THRESH = 5'd11,
                     T_METRICS = 5'd12, T_DONE = 5'd13;
    reg  [4:0] ts;
    reg        go;
    reg        base;
    reg        peel_dir;          // 0: pa -> pb, 1: pb -> pa
    reg        clean_sel;         // final inpainted frame: 0 pa, 1 pb
    reg [AW-1:0] laddr;
    reg [7:0]  gmin, gmax;
    assign state = ts;
    assign busy  = (ts != T_IDLE);

    wire [5:0]  cur_sigma = base ? B_SIGMA_MASK : T_SIGMA_MASK;
    wire        cur_beta  = base ? B_BETA_SEL   : T_BETA_SEL;
    wire [6:0]  cur_low   = base ? B_PCT        : T_LOW_PCT;
    wire [6:0]  cur_high  = base ? B_PCT        : T_HIGH_PCT;

    // ======================================================= frame memories
    wire          g0_we;    wire [AW-1:0] g0_wa, g0_ra;   wire [7:0]  g0_wd, g0_rd;
    wire          g1_we;    wire [AW-1:0] g1_wa;  reg [AW-1:0] g1_ra;   wire [7:0]  g1_wd, g1_rd;
    wire          fv_we;    wire [AW-1:0] fv_wa;  reg [AW-1:0] fv_ra;   wire        fv_wd, fv_rd;
    wire          gt_we;    wire [AW-1:0] gt_wa, gt_ra;   wire        gt_wd, gt_rd;
    wire          in_we;    wire [AW-1:0] in_wa, in_ra;   wire        in_wd, in_rd;
    wire          pf_we;    wire [AW-1:0] pf_wa, pf_ra;   wire        pf_wd, pf_rd;
    reg           pa_we;    reg  [AW-1:0] pa_wa, pa_ra;   reg  [8:0]  pa_wd;  wire [8:0] pa_rd;
    reg           pb_we;    reg  [AW-1:0] pb_wa, pb_ra;   reg  [8:0]  pb_wd;  wire [8:0] pb_rd;
    wire          e_we;     wire [AW-1:0] e_wa, e_ra;     wire [7:0]  e_wd, e_rd;
    wire          v_we;     wire [AW-1:0] v_wa;   reg [AW-1:0] v_ra;    wire [15:0] v_wd, v_rd;
    wire          p1_we;    wire [AW-1:0] p1_wa, p1_ra;   wire        p1_wd, p1_rd;
    reg           p2_we;    reg  [AW-1:0] p2_wa;  reg [AW-1:0] p2_ra;   reg         p2_wd;  wire p2_rd;

    ram_sdp #(.DW(8),  .AW(AW), .DEPTH(N)) m_g0 (.clk(clk), .we(g0_we), .waddr(g0_wa), .wdata(g0_wd), .raddr(g0_ra), .rdata(g0_rd));
    ram_sdp #(.DW(8),  .AW(AW), .DEPTH(N)) m_g1 (.clk(clk), .we(g1_we), .waddr(g1_wa), .wdata(g1_wd), .raddr(g1_ra), .rdata(g1_rd));
    ram_sdp #(.DW(1),  .AW(AW), .DEPTH(N)) m_fv (.clk(clk), .we(fv_we), .waddr(fv_wa), .wdata(fv_wd), .raddr(fv_ra), .rdata(fv_rd));
    ram_sdp #(.DW(1),  .AW(AW), .DEPTH(N)) m_gt (.clk(clk), .we(gt_we), .waddr(gt_wa), .wdata(gt_wd), .raddr(gt_ra), .rdata(gt_rd));
    ram_sdp #(.DW(1),  .AW(AW), .DEPTH(N)) m_in (.clk(clk), .we(in_we), .waddr(in_wa), .wdata(in_wd), .raddr(in_ra), .rdata(in_rd));
    ram_sdp #(.DW(1),  .AW(AW), .DEPTH(N)) m_pf (.clk(clk), .we(pf_we), .waddr(pf_wa), .wdata(pf_wd), .raddr(pf_ra), .rdata(pf_rd));
    ram_sdp #(.DW(9),  .AW(AW), .DEPTH(N)) m_pa (.clk(clk), .we(pa_we), .waddr(pa_wa), .wdata(pa_wd), .raddr(pa_ra), .rdata(pa_rd));
    ram_sdp #(.DW(9),  .AW(AW), .DEPTH(N)) m_pb (.clk(clk), .we(pb_we), .waddr(pb_wa), .wdata(pb_wd), .raddr(pb_ra), .rdata(pb_rd));
    ram_sdp #(.DW(8),  .AW(AW), .DEPTH(N)) m_e  (.clk(clk), .we(e_we),  .waddr(e_wa),  .wdata(e_wd),  .raddr(e_ra),  .rdata(e_rd));
    ram_sdp #(.DW(16), .AW(AW), .DEPTH(N)) m_v  (.clk(clk), .we(v_we),  .waddr(v_wa),  .wdata(v_wd),  .raddr(v_ra),  .rdata(v_rd));
    ram_sdp #(.DW(1),  .AW(AW), .DEPTH(N)) m_p1 (.clk(clk), .we(p1_we), .waddr(p1_wa), .wdata(p1_wd), .raddr(p1_ra), .rdata(p1_rd));
    ram_sdp #(.DW(1),  .AW(AW), .DEPTH(N)) m_p2 (.clk(clk), .we(p2_we), .waddr(p2_wa), .wdata(p2_wd), .raddr(p2_ra), .rdata(p2_rd));

    // ======================================================= LOAD
    assign in_ready = (ts == T_LOAD);
    wire   ld = in_ready && in_valid;
    assign g0_we = ld;  assign g0_wa = laddr;  assign g0_wd = in_rgb[15:8];
    assign fv_we = ld;  assign fv_wa = laddr;  assign fv_wd = in_fov;
    assign gt_we = ld;  assign gt_wa = laddr;  assign gt_wd = in_gt;

    // ======================================================= NORM
    wire nm_done;
    norm_engine #(.N(N), .AW(AW)) u_norm (
        .clk(clk), .rst(rst), .start(go && ts == T_NORM), .mn(gmin), .mx(gmax),
        .raddr(g0_ra), .rdata(g0_rd), .we(g1_we), .waddr(g1_wa), .wdata(g1_wd), .done(nm_done));

    // ======================================================= ERODE (inner / pred_fov)
    wire [AW-1:0] er_fov_ra;
    wire er_done;
    erode_engine #(.W(W), .H(H), .AW(AW), .NB(BORDER_ERODE), .NM(MASK_ERODE)) u_erode (
        .clk(clk), .rst(rst), .start(go && ts == T_ERODE),
        .fov_raddr(er_fov_ra), .fov_rdata(fv_rd),
        .inner_we(in_we), .inner_waddr(in_wa), .inner_wdata(in_wd),
        .pfov_we(pf_we), .pfov_waddr(pf_wa), .pfov_wdata(pf_wd), .done(er_done));

    // ======================================================= INIT (mean fill)
    wire [AW-1:0] ini_ra;
    wire          ini_we;  wire [AW-1:0] ini_wa;  wire [8:0] ini_wd;
    wire          ini_done;
    inpaint_init #(.N(N), .AW(AW)) u_init (
        .clk(clk), .rst(rst), .start(go && ts == T_INIT),
        .raddr(ini_ra), .g1_rdata(g1_rd), .fov_rdata(fv_rd), .inner_rdata(in_rd),
        .we(ini_we), .waddr(ini_wa), .wdata(ini_wd), .mean(fov_mean), .done(ini_done));
    assign in_ra = ini_ra;

    // ======================================================= PEEL (inpainting)
    wire [AW-1:0] pl_ra;
    wire          pl_we;  wire [AW-1:0] pl_wa;  wire [8:0] pl_wd;
    wire          pl_done, pl_changed;
    peel_engine #(.W(W), .H(H), .AW(AW), .NST(PEEL_STAGES)) u_peel (
        .clk(clk), .rst(rst), .start(go && ts == T_PEEL),
        .raddr(pl_ra), .rdata(peel_dir ? pb_rd : pa_rd),
        .we(pl_we), .waddr(pl_wa), .wdata(pl_wd), .done(pl_done), .changed(pl_changed));

    // ======================================================= CLAHE
    wire [AW-1:0] cl_ra;
    wire          cl_done;
    wire [7:0]    cl_src = base ? g1_rd : (clean_sel ? pb_rd[7:0] : pa_rd[7:0]);
    clahe_engine #(.W(W), .H(H), .AW(AW)) u_clahe (
        .clk(clk), .rst(rst), .start(go && ts == T_CLAHE),
        .src_raddr(cl_ra), .src_rdata(cl_src),
        .dst_we(e_we), .dst_waddr(e_wa), .dst_wdata(e_wd), .done(cl_done));

    // ======================================================= FRANGI
    wire [AW-1:0] fr_v_ra;
    wire          fr_done;
    wire [5:0]    fr_sh;
    frangi_engine #(.W(W), .H(H), .AW(AW),
                    .AX_R(AX_R), .AX_DC(AX_DC), .AX_D(AX_D), .AX_TR(AX_TR),
                    .AX_SQRT(AX_SQRT), .AX_GP2(AX_GP2)) u_frangi (
        .clk(clk), .rst(rst), .start(go && ts == T_FRANGI),
        .sigma_mask(cur_sigma), .beta_sel(cur_beta),
        .e_raddr(e_ra), .e_rdata(e_rd),
        .v_raddr(fr_v_ra), .v_rdata(v_rd), .v_we(v_we), .v_waddr(v_wa), .v_wdata(v_wd),
        .done(fr_done), .maxs2(maxs2), .sh(fr_sh));

    // ======================================================= PERCENTILES
    wire [AW-1:0] pc_ra;
    wire          pc_done;
    wire [19:0]   nfov;
    pct_engine #(.N(N), .AW(AW)) u_pct (
        .clk(clk), .rst(rst), .start(go && ts == T_PCT),
        .p_low(cur_low), .p_high(cur_high),
        .raddr(pc_ra), .v_rdata(v_rd), .fov_rdata(fv_rd),
        .thr_low(thr_low), .thr_high(thr_high), .nfov(nfov), .done(pc_done));

    // ======================================================= CCL (hysteresis, small objects)
    wire [AW-1:0] cc_sa;
    wire          cc_we;  wire [AW-1:0] cc_wa;  wire cc_wd;
    wire [LBW-1:0] cc_nl;
    wire          cc_ovf, cc_done;
    wire [23:0]   v_ext  = {v_rd, 8'd0};
    wire          cc_fg   = (ts == T_HYST) ? (v_ext > thr_low)  : p1_rd;
    wire          cc_attr = (ts == T_HYST) ? (v_ext > thr_high) : 1'b0;
    ccl_engine #(.W(W), .H(H), .AW(AW), .LBW(LBW)) u_ccl (
        .clk(clk), .rst(rst), .start(go && (ts == T_HYST || ts == T_SMALL)),
        .conn8(ts == T_SMALL), .use_flag(ts == T_HYST), .min_size(T_MIN_SIZE),
        .src_addr(cc_sa), .src_fg(cc_fg), .src_attr(cc_attr), .src_mask(pf_rd),
        .dst_we(cc_we), .dst_waddr(cc_wa), .dst_wdata(cc_wd),
        .nlabels(cc_nl), .overflow(cc_ovf), .done(cc_done));
    assign pf_ra = cc_sa;
    assign p1_ra = cc_sa;
    assign p1_we = cc_we && (ts == T_HYST);
    assign p1_wa = cc_wa;
    assign p1_wd = cc_wd;

    // ======================================================= THRESH (baseline)
    reg [AW-1:0] th_a;
    reg          th_run, th_dv, th_done;
    reg [AW-1:0] th_da;

    // ======================================================= METRICS / OUTPUT
    wire [AW-1:0] mt_ra;
    wire          mt_done;
    metrics_engine #(.N(N), .AW(AW)) u_met (
        .clk(clk), .rst(rst), .start(go && ts == T_METRICS),
        .raddr(mt_ra), .pred_rdata(p2_rd), .gt_rdata(gt_rd), .fov_rdata(fv_rd), .v_rdata(v_rd),
        .out_valid(out_valid), .out_pred(out_pred), .out_v(out_v),
        .tp(tp), .tn(tn), .fp(fp), .fn(fn),
        .sens(sens), .spec(spec), .acc(acc), .prec(prec), .f1(f1), .done(mt_done));
    assign gt_ra = mt_ra;

    // ======================================================= read-address muxes
    always @* begin
        case (ts)
            T_ERODE:   fv_ra = er_fov_ra;
            T_INIT:    fv_ra = ini_ra;
            T_PCT:     fv_ra = pc_ra;
            T_THRESH:  fv_ra = th_a;
            default:   fv_ra = mt_ra;
        endcase
        g1_ra = (ts == T_INIT) ? ini_ra : cl_ra;
        pa_ra = (ts == T_PEEL) ? pl_ra : cl_ra;
        pb_ra = (ts == T_PEEL) ? pl_ra : cl_ra;
        case (ts)
            T_FRANGI:  v_ra = fr_v_ra;
            T_PCT:     v_ra = pc_ra;
            T_HYST:    v_ra = cc_sa;
            T_THRESH:  v_ra = th_a;
            default:   v_ra = mt_ra;
        endcase
        p2_ra = mt_ra;
        // inpainting frames: INIT writes pa, PEEL writes the pong frame
        pa_we = 1'b0; pa_wa = ini_wa; pa_wd = ini_wd;
        pb_we = 1'b0; pb_wa = pl_wa;  pb_wd = pl_wd;
        if (ts == T_INIT) begin
            pa_we = ini_we;
        end else if (ts == T_PEEL) begin
            if (peel_dir) begin pa_we = pl_we; pa_wa = pl_wa; pa_wd = pl_wd; end
            else          begin pb_we = pl_we; end
        end
        // final prediction: SMALL (tuned) or THRESH (baseline)
        if (ts == T_THRESH) begin
            p2_we = th_dv; p2_wa = th_da; p2_wd = (v_ext > thr_low) & fv_rd;
        end else begin
            p2_we = cc_we && (ts == T_SMALL); p2_wa = cc_wa; p2_wd = cc_wd;
        end
    end

    // ======================================================= sequencer FSM
    always @(posedge clk) begin
        go   <= 1'b0;
        done <= 1'b0;
        if (rst) begin
            ts <= T_IDLE;
            th_run <= 1'b0; th_dv <= 1'b0; th_done <= 1'b0;
            cycles <= 32'd0;
        end else begin
            if (ts != T_IDLE) cycles <= cycles + 32'd1;
            // ---- baseline threshold pass (V, FOV -> p2), 1 pixel / clock
            th_dv   <= 1'b0;
            th_done <= 1'b0;
            if (go && ts == T_THRESH) begin th_run <= 1'b1; th_a <= 0; end
            else if (th_run) begin
                th_dv <= 1'b1; th_da <= th_a;
                if (th_a == N - 1) th_run <= 1'b0;
                else th_a <= th_a + 1'b1;
            end
            if (ts == T_THRESH && !th_run && !go && th_dv) th_done <= 1'b1;

            case (ts)
            T_IDLE: if (start) begin
                base  <= cfg_baseline;
                laddr <= 0; gmin <= 8'hFF; gmax <= 8'h00;
                peel_passes <= 8'd0; ccl_overflow <= 1'b0;
                nlab_hyst <= 17'd0; nlab_small <= 17'd0;
                cycles <= 32'd0;
                ts <= T_LOAD;
            end
            T_LOAD: if (ld) begin
                if (in_rgb[15:8] < gmin) gmin <= in_rgb[15:8];
                if (in_rgb[15:8] > gmax) gmax <= in_rgb[15:8];
                if (laddr == N - 1) begin ts <= T_NORM; go <= 1'b1; end
                else laddr <= laddr + 1'b1;
            end
            T_NORM: if (nm_done) begin
                ts <= base ? T_CLAHE : T_ERODE; go <= 1'b1;
            end
            T_ERODE: if (er_done) begin ts <= T_INIT; go <= 1'b1; end
            T_INIT:  if (ini_done) begin ts <= T_PEEL; go <= 1'b1; peel_dir <= 1'b0; end
            T_PEEL:  if (pl_done) begin
                peel_passes <= peel_passes + 8'd1;
                if (pl_changed && (peel_passes + 8'd1 < PEEL_MAX_PASSES)) begin
                    peel_dir <= ~peel_dir;
                    go <= 1'b1;                       // next pass, same state
                end else begin
                    clean_sel <= ~peel_dir;           // frame just written
                    ts <= T_CLAHE; go <= 1'b1;
                end
            end
            T_CLAHE:  if (cl_done) begin ts <= T_FRANGI; go <= 1'b1; end
            T_FRANGI: if (fr_done) begin ts <= T_PCT; go <= 1'b1; end
            T_PCT:    if (pc_done) begin ts <= base ? T_THRESH : T_HYST; go <= 1'b1; end
            T_HYST:   if (cc_done) begin
                nlab_hyst <= cc_nl; ccl_overflow <= ccl_overflow | cc_ovf;
                ts <= T_SMALL; go <= 1'b1;
            end
            T_SMALL:  if (cc_done) begin
                nlab_small <= cc_nl; ccl_overflow <= ccl_overflow | cc_ovf;
                ts <= T_METRICS; go <= 1'b1;
            end
            T_THRESH: if (th_done) begin ts <= T_METRICS; go <= 1'b1; end
            T_METRICS: if (mt_done) ts <= T_DONE;
            T_DONE: begin done <= 1'b1; ts <= T_IDLE; end
            default: ts <= T_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
