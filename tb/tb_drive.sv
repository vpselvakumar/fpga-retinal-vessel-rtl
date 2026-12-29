// ============================================================
// tb_drive.sv - Vivado xsim testbench for drive_vessel_top
//
// Plusargs (xsim -testplusarg NAME=value):
//   DATADIR=<abs path>   folder written by python/prepare_drive.py   (default ../data)
//   BASELINE=0|1         also run the Experiment-1 baseline config    (default 1)
//   MAXIMG=<n>           process only the first n images of the list  (default all)
//   DUMP=1               also dump intermediate frames (debug, large files)
//
// Inputs : DATADIR/image_list.txt, DATADIR/img_<id>_in.mem
//          (one 28-bit hex word per pixel: {gt, fov, R, G, B})
// Outputs: DATADIR/rtl_out_<id>_<tuned|base>.mem  ("pred vvvv" per pixel)
//          DATADIR/rtl_metrics.csv, DATADIR/rtl_stage_cycles.csv
// ============================================================
`timescale 1ns/1ps

module tb_drive;
    parameter int W = 565;
    parameter int H = 584;
    parameter int AX_MODE = 0;      // 0 exact, 1..3 approximate designs C1..C3
    localparam int N = W * H;

    // ---------------- clock 100 MHz / reset
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic rst = 1'b1;

    // ---------------- DUT
    logic        start = 1'b0, cfg_baseline = 1'b0;
    logic        in_valid = 1'b0, in_fov = 1'b0, in_gt = 1'b0;
    logic [23:0] in_rgb = '0;
    wire         in_ready, out_valid, out_pred, busy, done, ccl_overflow;
    wire [15:0]  out_v;
    wire [19:0]  tp, tn, fp, fn;
    wire [20:0]  sens, spec, acc, prec, f1;
    wire [23:0]  thr_low, thr_high;
    wire [47:0]  maxs2;
    wire [7:0]   fov_mean, peel_passes;
    wire [16:0]  nlab_hyst, nlab_small;
    wire [31:0]  cycles;
    wire [4:0]   state;

    drive_vessel_top #(.W(W), .H(H), .AX_MODE(AX_MODE)) dut (
        .clk(clk), .rst(rst), .start(start), .cfg_baseline(cfg_baseline),
        .in_ready(in_ready), .in_valid(in_valid), .in_rgb(in_rgb), .in_fov(in_fov), .in_gt(in_gt),
        .out_valid(out_valid), .out_pred(out_pred), .out_v(out_v),
        .busy(busy), .done(done),
        .tp(tp), .tn(tn), .fp(fp), .fn(fn),
        .sens(sens), .spec(spec), .acc(acc), .prec(prec), .f1(f1),
        .thr_low(thr_low), .thr_high(thr_high), .maxs2(maxs2), .fov_mean(fov_mean),
        .peel_passes(peel_passes), .nlab_hyst(nlab_hyst), .nlab_small(nlab_small),
        .ccl_overflow(ccl_overflow), .cycles(cycles), .state(state));

    // ---------------- per-stage cycle counters
    localparam int NST = 14;
    longint stage_cyc [NST];
    string  stage_name [NST] = '{"IDLE","LOAD","NORM","ERODE","INIT","PEEL","CLAHE","FRANGI",
                                 "PCT","HYST","SMALL","THRESH","METRICS","DONE"};
    always @(posedge clk) if (!rst && state < NST) stage_cyc[state] <= stage_cyc[state] + 1;

    // ---------------- stimulus
    logic [27:0] img [0:N-1];
    string  datadir, fname, mode_s;
    int     ids [$];
    int     fl, fo, fm, fc, id, rc, maxi, base_en, nout, dump_en;
    longint t0;

    task automatic drive_frame();
        wait (in_ready === 1'b1);
        for (int p = 0; p < N; p++) begin
            in_valid <= 1'b1;
            in_rgb   <= img[p][23:0];
            in_fov   <= img[p][24];
            in_gt    <= img[p][25];
            @(posedge clk);
        end
        in_valid <= 1'b0;
    endtask

    task automatic collect_frame();
        nout = 0;
        while (nout < N) begin
            @(posedge clk);
            if (out_valid) begin
                $fwrite(fo, "%0d %04h\n", out_pred, out_v);
                nout++;
            end
        end
    endtask

    initial begin
        if (!$value$plusargs("DATADIR=%s", datadir)) datadir = "../data";
        if (!$value$plusargs("BASELINE=%d", base_en)) base_en = 1;
        if (!$value$plusargs("MAXIMG=%d", maxi)) maxi = 1000;
        if (!$value$plusargs("DUMP=%d", dump_en)) dump_en = 0;

        fl = $fopen({datadir, "/image_list.txt"}, "r");
        if (fl == 0) $fatal(1, "cannot open %s/image_list.txt", datadir);
        while (!$feof(fl)) begin
            rc = $fscanf(fl, "%d\n", id);
            if (rc == 1 && ids.size() < maxi) ids.push_back(id);
        end
        $fclose(fl);
        $display("[tb] %0d image(s), W=%0d H=%0d, AX_MODE=%0d, baseline=%0d, data=%s", ids.size(), W, H, AX_MODE, base_en, datadir);

        fm = $fopen({datadir, "/rtl_metrics.csv"}, "w");
        $fwrite(fm, "image,mode,TP,TN,FP,FN,sens_q20,spec_q20,acc_q20,prec_q20,f1_q20,thr_low_q8,thr_high_q8,maxs2,fov_mean,peel_passes,nlab_hyst,nlab_small,ccl_overflow,cycles\n");
        fc = $fopen({datadir, "/rtl_stage_cycles.csv"}, "w");
        $fwrite(fc, "image,mode");
        for (int s = 1; s < NST - 1; s++) $fwrite(fc, ",%s", stage_name[s]);
        $fwrite(fc, ",TOTAL\n");

        repeat (10) @(posedge clk);
        rst <= 1'b0;
        repeat (5) @(posedge clk);

        foreach (ids[i]) begin
            for (int m = 0; m <= base_en; m++) begin
                id = ids[i];
                mode_s = (m == 0) ? "tuned" : "base";
                $sformat(fname, "%s/img_%02d_in.mem", datadir, id);
                $readmemh(fname, img);
                $sformat(fname, "%s/rtl_out_%02d_%s.mem", datadir, id, mode_s);
                fo = $fopen(fname, "w");
                if (fo == 0) $fatal(1, "cannot write %s", fname);
                for (int s = 0; s < NST; s++) stage_cyc[s] = 0;

                cfg_baseline <= (m == 1);
                start <= 1'b1;
                @(posedge clk);
                start <= 1'b0;
                t0 = $time;
                fork
                    drive_frame();
                    collect_frame();
                join
                wait (done === 1'b1);
                @(posedge clk);
                $fclose(fo);

                $fwrite(fm, "%0d,%s,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d\n",
                        id, mode_s, tp, tn, fp, fn, sens, spec, acc, prec, f1,
                        thr_low, thr_high, maxs2, fov_mean, peel_passes, nlab_hyst, nlab_small,
                        ccl_overflow, cycles);
                $fflush(fm);
                $fwrite(fc, "%0d,%s", id, mode_s);
                for (int s = 1; s < NST - 1; s++) $fwrite(fc, ",%0d", stage_cyc[s]);
                $fwrite(fc, ",%0d\n", cycles);
                $fflush(fc);
                if (dump_en) begin   // intermediate frames for compare_results.py --debug
                    $sformat(fname, "%s/dbg_%02d_%s_", datadir, id, mode_s);
                    $writememh({fname, "g1.mem"},    dut.m_g1.mem);
                    $writememh({fname, "inner.mem"}, dut.m_in.mem);
                    $writememh({fname, "pfov.mem"},  dut.m_pf.mem);
                    if (dut.clean_sel) $writememh({fname, "clean.mem"}, dut.m_pb.mem);
                    else               $writememh({fname, "clean.mem"}, dut.m_pa.mem);
                    $writememh({fname, "e.mem"},     dut.m_e.mem);
                    $writememh({fname, "v.mem"},     dut.m_v.mem);
                    $writememh({fname, "p1.mem"},    dut.m_p1.mem);
                    $writememh({fname, "p2.mem"},    dut.m_p2.mem);
                end
                $display("[tb] image %02d %-5s  F1=%.4f  Se=%.4f  Sp=%.4f  Acc=%.4f  cycles=%0d (%.2f ms @100MHz)%s",
                         id, mode_s, f1 / 1048576.0, sens / 1048576.0, spec / 1048576.0, acc / 1048576.0,
                         cycles, cycles / 1.0e5, ccl_overflow ? "  [CCL LABEL OVERFLOW]" : "");
            end
        end
        $fclose(fm);
        $fclose(fc);
        $display("[tb] EXPERIMENT 3 RTL SIMULATION COMPLETED");
        $finish;
    end

    // watchdog: 400 M cycles per frame is far above the expected ~20 M
    initial begin
        forever begin
            @(posedge clk);
            if (busy && cycles > 32'd400_000_000) $fatal(1, "[tb] watchdog: state %0d stuck", state);
        end
    end
endmodule
