"""
software_results.py - software results for the paper (Section 5.2 / 5.3).

  python software_results.py --data ../data_test        # DRIVE test images 01-20
  python software_results.py --data ../data              # DRIVE training images 21-40

For every image it runs
  * Experiment 1 baseline  (Python float, OpenCV + scikit-image)
  * Experiment 3 tuned     (Python float)
  * Experiment 3 tuned     (bit-accurate fixed-point model = FPGA design)
and reports Se, Sp, Acc, Pr, F1, MCC and AUC (AUC from the vesselness map
inside the FOV), mean +/- SD, and a paired Wilcoxon signed-rank test.

Outputs in --data: sw_per_image.csv, sw_summary.csv
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import float_reference as fr   # noqa: E402
import hw_model as hm          # noqa: E402


def metrics(pred, gt, fov, score):
    p, g = pred[fov], gt[fov]
    tp = float(np.sum(p & g)); tn = float(np.sum(~p & ~g))
    fp = float(np.sum(p & ~g)); fn = float(np.sum(~p & g))
    se = tp / (tp + fn + 1e-10)
    sp = tn / (tn + fp + 1e-10)
    acc = (tp + tn) / (tp + tn + fp + fn + 1e-10)
    pr = tp / (tp + fp + 1e-10)
    f1 = 2 * pr * se / (pr + se + 1e-10)
    mcc = (tp * tn - fp * fn) / (np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + 1e-10)
    # AUC (Mann-Whitney U) from the continuous vesselness map inside the FOV
    s = score[fov].astype(np.float64)
    r = rankdata(s)
    npos, nneg = float(g.sum()), float((~g).sum())     # float: avoids int32 overflow on Windows
    auc = (r[g].sum() - npos * (npos + 1) / 2.0) / (npos * nneg) if npos and nneg else np.nan
    return dict(Se=se, Sp=sp, Acc=acc, Pr=pr, F1=f1, MCC=mcc, AUC=auc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(HERE, '..', 'data_test'))
    a = ap.parse_args()
    data = os.path.abspath(a.data)
    ids = [int(l) for l in open(os.path.join(data, 'image_list.txt')) if l.strip()]
    print("Software results on %d image(s) from %s\n" % (len(ids), data))

    rows, t0 = [], time.time()
    times = {'Baseline (float)': [], 'Tuned (float)': [], 'Tuned (fixed-point)': []}
    for n, iid in enumerate(ids):
        r = np.load(os.path.join(data, 'img_%02d_ref.npz' % iid))
        bgr, fov, gt = r['bgr'], r['fov'], r['gt']

        t = time.time(); ib = {}; pb = fr.baseline(bgr, fov, ib); times['Baseline (float)'].append(time.time() - t)
        t = time.time(); it = {}; pt = fr.tuned(bgr, fov, it);    times['Tuned (float)'].append(time.time() - t)
        t = time.time(); ih = {}; ph, Vh, _ = hm.run(bgr, fov, gt, hm.TUNED, ih)
        times['Tuned (fixed-point)'].append(time.time() - t)

        for name, pred, score in (('Baseline (float)', pb, ib['V']),
                                  ('Tuned (float)', pt, it['V']),
                                  ('Tuned (fixed-point)', ph, Vh)):
            m = metrics(pred, gt, fov, score)
            rows.append(dict(Image='%02d' % iid, Method=name, **m))
        agree = float(np.mean(ph[fov] == pt[fov])) * 100
        rows[-1]['AgreeFloat%'] = agree
        el = time.time() - t0
        print("  image %02d  F1: base %.4f  tuned %.4f  fixed %.4f   (%d/%d, ~%.0f s left)" % (
            iid, rows[-3]['F1'], rows[-2]['F1'], rows[-1]['F1'], n + 1, len(ids),
            el / (n + 1) * (len(ids) - n - 1)))

    df = pd.DataFrame(rows)
    cols = ['Se', 'Sp', 'Acc', 'Pr', 'F1', 'MCC', 'AUC']
    order = ['Baseline (float)', 'Tuned (float)', 'Tuned (fixed-point)']
    mean = df.groupby('Method')[cols].mean().reindex(order)
    sd = df.groupby('Method')[cols].std().reindex(order)
    table = mean.copy().astype(object)
    for c in cols:
        table[c] = ["%.4f ± %.4f" % (m, s) for m, s in zip(mean[c], sd[c])]

    pd.set_option('display.width', 220)
    print("\n================ PER-IMAGE F1 ================")
    piv = df.pivot(index='Image', columns='Method', values='F1')[order]
    piv = piv.reindex(['%02d' % i for i in ids])
    print(piv.round(4).to_string())
    print("\n================ MEAN ± SD (%d images) ================" % len(ids))
    print(table.to_string())

    fb = piv['Baseline (float)'].values
    ftf = piv['Tuned (float)'].values
    ftx = piv['Tuned (fixed-point)'].values
    print("\nF1 gain, tuned vs baseline (float):        %+.4f   images improved: %d / %d" %
          (ftf.mean() - fb.mean(), int((ftf > fb).sum()), len(fb)))
    try:
        st, pv = wilcoxon(ftf, fb)
        print("Wilcoxon signed-rank, tuned vs baseline:   W = %.1f, p = %.2e" % (st, pv))
    except ValueError as e:
        print("Wilcoxon not computed:", e)
    print("Fixed-point vs float (tuned): mean |dF1| = %.4f, max |dF1| = %.4f, pixel agreement = %.2f %%" %
          (np.mean(np.abs(ftx - ftf)), np.max(np.abs(ftx - ftf)),
           df.loc[df['Method'] == 'Tuned (fixed-point)', 'AgreeFloat%'].mean()))
    print("Mean Python run time per image: " + ", ".join(
        "%s %.2f s" % (k, np.mean(v)) for k, v in times.items()))

    df.to_csv(os.path.join(data, 'sw_per_image.csv'), index=False)
    out = table.copy()
    out['Mean time (s)'] = [np.mean(times[k]) for k in order]
    out.to_csv(os.path.join(data, 'sw_summary.csv'))
    print("\nSaved sw_per_image.csv and sw_summary.csv in", data)


if __name__ == '__main__':
    main()
