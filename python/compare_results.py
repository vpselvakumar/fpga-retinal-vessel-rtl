"""
compare_results.py - check the Vivado RTL simulation and report Experiment-3 results.

  python compare_results.py [--data ../data] [--no-float] [--debug]

1. Bit-exact check: RTL prediction + 16-bit vesselness vs hw_model.py
2. Experiment-3 style tables (STEP 6/7): per-image metrics from the RTL
   TP/TN/FP/FN, mean / std, F1 gain over the Experiment-1 baseline
3. Comparison with the original floating-point Python pipeline
4. Plot + CSV files, per-stage latency at 100 MHz
--debug compares the intermediate frames dumped with +DUMP=1.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hw_model as hm  # noqa: E402

FCLK_MHZ = 100.0


def read_out(path, shape):
    pred, v = [], []
    with open(path) as f:
        for line in f:
            a, b = line.split()
            pred.append(int(a))
            v.append(int(b, 16))
    n = shape[0] * shape[1]
    if len(pred) != n:
        raise ValueError("%s: %d pixels, expected %d" % (path, len(pred), n))
    return np.array(pred, bool).reshape(shape), np.array(v, np.int64).reshape(shape)


def read_memh(path, shape):
    vals = []
    with open(path) as f:
        for line in f:
            for tok in line.split():
                if tok.startswith('@') or tok.startswith('//'):
                    continue
                vals.append(int(tok, 16) if all(c in '0123456789abcdefABCDEF' for c in tok) else -1)
    n = shape[0] * shape[1]
    return np.array(vals[:n], np.int64).reshape(shape)


def first_diff(a, b):
    d = np.argwhere(a != b)
    if d.size == 0:
        return "identical"
    y, x = d[0]
    return "%d diffs, first at (x=%d, y=%d): rtl=%s model=%s" % (len(d), x, y, a[y, x], b[y, x])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(HERE, '..', 'data'))
    ap.add_argument('--no-float', action='store_true', help='skip the float (skimage/OpenCV) reference')
    ap.add_argument('--debug', action='store_true', help='compare intermediate frames (needs +DUMP=1)')
    ap.add_argument('--ax', type=int, default=0, help='AX_MODE used in the simulation (0 exact, 1-3 = C1-C3)')
    a = ap.parse_args()
    data = os.path.abspath(a.data)
    if not a.no_float:
        import float_reference as fr

    met = pd.read_csv(os.path.join(data, 'rtl_metrics.csv'))
    cyc_path = os.path.join(data, 'rtl_stage_cycles.csv')
    cyc = pd.read_csv(cyc_path) if os.path.exists(cyc_path) else None
    ids = [int(l) for l in open(os.path.join(data, 'image_list.txt')) if l.strip()]
    have_base = (met['mode'] == 'base').any()

    rows, all_exact = [], True
    for iid in ids:
        sel = met[(met['image'] == iid) & (met['mode'] == 'tuned')]
        if sel.empty:
            continue
        m = sel.iloc[0]
        ref = np.load(os.path.join(data, 'img_%02d_ref.npz' % iid))
        bgr, fov, gt = ref['bgr'], ref['fov'], ref['gt']
        row = {'Image': '%02d' % iid}

        for mode, cfg in (('tuned', hm.TUNED), ('base', hm.BASELINE)):
            mm = met[(met['image'] == iid) & (met['mode'] == mode)]
            if mm.empty:
                continue
            mm = mm.iloc[0]
            out = os.path.join(data, 'rtl_out_%02d_%s.mem' % (iid, mode))
            p_rtl, v_rtl = read_out(out, fov.shape)
            info = {}
            p_mod, v_mod, _ = hm.run(bgr, fov, gt, cfg, info)
            if a.ax and mode == 'tuned':          # approximate Frangi model
                import approx_explore as ae
                v_mod = ae.frangi(info['E'], ae.AX_MODES[a.ax])
                p_mod = ae.postprocess(v_mod, fov, info['pfov'])
                pp, gg = p_mod[fov], gt[fov]
                info['counts'] = dict(TP=int(np.sum(pp & gg)), TN=int(np.sum(~pp & ~gg)),
                                      FP=int(np.sum(pp & ~gg)), FN=int(np.sum(~pp & gg)))
            ok_p = np.array_equal(p_rtl, p_mod)
            ok_v = np.array_equal(v_rtl, v_mod)
            cnt_ok = all(int(mm[k]) == info['counts'][k] for k in ('TP', 'TN', 'FP', 'FN'))
            exact = ok_p and ok_v and cnt_ok
            all_exact &= exact
            tag = 'OK ' if exact else 'MISMATCH'
            print("image %02d %-5s bit-exact vs model: %s" % (iid, mode, tag), end='')
            if not exact:
                print("\n   pred: %s\n   V   : %s\n   counts rtl %s / model %s" % (
                    first_diff(p_rtl, p_mod), first_diff(v_rtl, v_mod),
                    {k: int(mm[k]) for k in ('TP', 'TN', 'FP', 'FN')}, info['counts']), end='')
            if (not exact or a.debug) and os.path.exists(os.path.join(data, 'dbg_%02d_%s_e.mem' % (iid, mode))):
                pre = os.path.join(data, 'dbg_%02d_%s_' % (iid, mode))
                stages = [('g1', info['g1']), ('e', info['E']), ('v', info['V']), ('p2', info['pred'].astype(int))]
                if mode == 'tuned':
                    stages[1:1] = [('inner', info['inner'].astype(int)), ('pfov', info['pfov'].astype(int)),
                                   ('clean', None)]
                    stages.insert(-1, ('p1', info['p1'].astype(int)))
                print()
                for name, ref_arr in stages:
                    arr = read_memh(pre + name + '.mem', fov.shape)
                    if name == 'clean':
                        arr = arr & 0xFF
                        ref_arr = info['clean']
                    print("   %-6s %s" % (name, first_diff(arr, ref_arr)))
            else:
                print()
            mt = hm.metrics_from_counts(int(mm['TP']), int(mm['TN']), int(mm['FP']), int(mm['FN']))
            if mode == 'tuned':
                row['Threshold (low)'] = mm['thr_low_q8'] / 256.0 / 65535.0
                row.update(mt)
                row['Cycles'] = int(mm['cycles'])
            else:
                row['Baseline F1'] = mt['F1 Score']

        if not a.no_float:
            pf = fr.tuned(bgr, fov)
            row['Python F1'] = fr.evaluate(pf, gt, fov)['F1 Score']
            if have_base:
                pb = fr.baseline(bgr, fov)
                row['Python Baseline F1'] = fr.evaluate(pb, gt, fov)['F1 Score']
        rows.append(row)

    df = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print("\n======================================")
    print("INDIVIDUAL IMAGE RESULTS (FPGA RTL, TUNED)")
    print("======================================")
    print(df.round(4).to_string(index=False))

    cols = [c for c in ['Threshold (low)', 'Sensitivity', 'Specificity', 'Accuracy', 'Precision',
                        'F1 Score', 'Baseline F1', 'Python F1', 'Python Baseline F1'] if c in df]
    summary = pd.DataFrame({'Mean': df[cols].mean(), 'Standard Deviation': df[cols].std()})
    print("\n======================================")
    print("OVERALL PERFORMANCE - %d IMAGES" % len(df))
    print("======================================")
    print(summary.round(4).to_string())
    if 'Baseline F1' in df:
        print("\nMean F1 gain over Experiment 1 baseline: %+.4f" % (df['F1 Score'].mean() - df['Baseline F1'].mean()))
        print("Images improved: %d / %d" % ((df['F1 Score'] > df['Baseline F1']).sum(), len(df)))
    if 'Python F1' in df:
        print("Mean |F1(FPGA) - F1(Python float)|: %.4f" % (df['F1 Score'] - df['Python F1']).abs().mean())
    print("\nRTL (AX_MODE=%d) vs bit-accurate model: %s" % (a.ax, "ALL BIT-EXACT" if all_exact else "MISMATCHES FOUND (see above)"))

    if cyc is not None:
        c = cyc[cyc['mode'] == 'tuned'].drop(columns=['image', 'mode'])
        lat = pd.DataFrame({'Mean cycles': c.mean().round(0),
                            'ms @ %.0f MHz' % FCLK_MHZ: (c.mean() / (FCLK_MHZ * 1e3)).round(3)})
        lat = lat[lat['Mean cycles'] > 0]
        print("\nPer-stage latency (tuned):")
        print(lat.to_string())
        lat.to_csv(os.path.join(data, 'DRIVE_FPGA_Exp3_Latency.csv'))

    plt.figure(figsize=(10, 5))
    plt.plot(df['Image'], df['F1 Score'], marker='o', label='FPGA RTL - tuned (Exp. 3)')
    if 'Python F1' in df:
        plt.plot(df['Image'], df['Python F1'], marker='x', linestyle=':', label='Python float - tuned')
    if 'Baseline F1' in df:
        plt.plot(df['Image'], df['Baseline F1'], marker='s', linestyle='--', label='FPGA RTL - baseline (Exp. 1)')
    plt.xlabel("DRIVE Image ID")
    plt.ylabel("F1 Score")
    plt.title("Experiment 3 on FPGA (Vivado RTL simulation) - F1 Across %d Images" % len(df))
    plt.legend()
    plt.grid(True)
    png = os.path.join(data, 'DRIVE_FPGA_Exp3_F1.png')
    plt.savefig(png, dpi=150)
    df.to_csv(os.path.join(data, 'DRIVE_FPGA_Exp3.csv'), index=False)
    summary.to_csv(os.path.join(data, 'DRIVE_FPGA_Exp3_Summary.csv'))
    print("\nSaved: DRIVE_FPGA_Exp3.csv, DRIVE_FPGA_Exp3_Summary.csv, DRIVE_FPGA_Exp3_F1.png in", data)


if __name__ == '__main__':
    main()
