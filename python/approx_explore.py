"""
approx_explore.py - design-space exploration of APPROXIMATE Frangi hardware.

Runs the bit-accurate model on the prepared DRIVE images, with one
approximation switched on at a time, and reports how much the
segmentation changes compared with the exact (verified) design.

  python approx_explore.py                    # first 5 images of ../data
  python approx_explore.py --images 0         # all images
  python approx_explore.py --data ../data_test --images 0

Approximations (all inside the Frangi engine, the largest hardware block):
  A1c  coefficient word length       Q1.17 -> Q1.f  (narrower multipliers)
  A1w  T / Hessian word length       drop d LSBs     (narrower frames + multipliers)
  A2   truncated products            drop k LSBs of every MAC product
  A3   shorter kernels               radius 16 -> R  (fewer multipliers)
  A4   smaller exp ROMs              4096 -> 2^b entries
  A5   fewer scales                  sigma {1,2,3} or {1,2}
  A6   approximate square root       alpha-max + beta-min (no squarers/isqrt)
  A7   power-of-two gamma            x = S2 / 2^k  (shifter instead of divider)

Outputs (in --data):  approx_summary.csv, approx_per_image.csv, approx_dF1.png
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_tables as gt   # noqa: E402
import hw_model as hm     # noqa: E402

EXACT = dict(coef_frac=17, drop=0, trunc=0, radius=16, rom_bits=12,
             sigma_mask=gt.SIGMA_MASK_TUNED, sqrt='exact', gamma_pow2=False)

# RTL AX_MODE -> approximation settings (must match drive_vessel_top.v)
AX_MODES = {
    0: dict(EXACT),
    1: dict(EXACT, radius=8, sqrt='amb38', gamma_pow2=True),
    2: dict(EXACT, radius=8, sqrt='amb38', gamma_pow2=True, coef_frac=10, drop=10),
    3: dict(EXACT, radius=8, sqrt='amb38', gamma_pow2=True, coef_frac=10, drop=10, trunc=10),
}

# (name, group, changes, hardware effect)
CONFIGS = [
    ("exact",        "-",   {},                               "verified design (reference)"),
    ("A1c coef Q14", "A1c", dict(coef_frac=14),               "coef 18->15 bit"),
    ("A1c coef Q12", "A1c", dict(coef_frac=12),               "coef 18->13 bit"),
    ("A1c coef Q10", "A1c", dict(coef_frac=10),               "coef 18->11 bit"),
    ("A1c coef Q8",  "A1c", dict(coef_frac=8),                "coef 18->9 bit"),
    ("A1w drop 2",   "A1w", dict(drop=2),                     "T/H 24->22 bit"),
    ("A1w drop 4",   "A1w", dict(drop=4),                     "T/H 24->20 bit"),
    ("A1w drop 6",   "A1w", dict(drop=6),                     "T/H 24->18 bit"),
    ("A1w drop 8",   "A1w", dict(drop=8),                     "T/H 24->16 bit"),
    ("A1w drop 10",  "A1w", dict(drop=10),                    "T/H 24->14 bit"),
    ("A2 trunc 6",   "A2",  dict(trunc=6),                    "6 product LSBs dropped"),
    ("A2 trunc 10",  "A2",  dict(trunc=10),                   "10 product LSBs dropped"),
    ("A2 trunc 14",  "A2",  dict(trunc=14),                   "14 product LSBs dropped"),
    ("A2 trunc 18",  "A2",  dict(trunc=18),                   "18 product LSBs dropped"),
    ("A3 radius 12", "A3",  dict(radius=12),                  "99 -> 75 multipliers"),
    ("A3 radius 10", "A3",  dict(radius=10),                  "99 -> 63 multipliers"),
    ("A3 radius 8",  "A3",  dict(radius=8),                   "99 -> 51 multipliers"),
    ("A4 ROM 1024",  "A4",  dict(rom_bits=10),                "ROMs 4x smaller"),
    ("A4 ROM 256",   "A4",  dict(rom_bits=8),                 "ROMs 16x smaller"),
    ("A4 ROM 64",    "A4",  dict(rom_bits=6),                 "ROMs 64x smaller"),
    ("A5 sigma 1,2,3", "A5", dict(sigma_mask=0b010101),       "3 of 5 scales (-40% Frangi time)"),
    ("A5 sigma 1,2",   "A5", dict(sigma_mask=0b000101),       "2 of 5 scales (-60% Frangi time)"),
    ("A6 sqrt max+min/2",   "A6", dict(sqrt='amb2'),          "no squarers / 25-stage isqrt"),
    ("A6 sqrt max+3min/8",  "A6", dict(sqrt='amb38'),         "no squarers / 25-stage isqrt"),
    ("A7 gamma pow2", "A7", dict(gamma_pow2=True),            "x-divider -> shifter"),
    # ---- combined approximate designs
    ("C1 = A3r8+A6+A7", "C", dict(radius=8, sqrt='amb38', gamma_pow2=True),
     "51 mults, no isqrt, no x-divider"),
    ("C2 = C1+Q10+drop10", "C", dict(radius=8, sqrt='amb38', gamma_pow2=True, coef_frac=10, drop=10),
     "C1 + 11-bit coef, 14-bit T/H"),
    ("C3 = C2+trunc10", "C", dict(radius=8, sqrt='amb38', gamma_pow2=True, coef_frac=10, drop=10, trunc=10),
     "C2 + truncated products"),
]


# ------------------------------------------------------------------ approx Frangi
_KQ = gt.quant_kernels()            # the Q1.17 ROM contents used by the RTL


def kernels(si, coef_frac, radius):
    """Coefficients exactly as the RTL derives them from the Q1.17 ROM:
    q = (rom + 2^(d-1)) >> d  (arithmetic), used as q << d,  d = 17 - coef_frac."""
    out = []
    d = gt.COEF_FRAC - coef_frac
    t = np.arange(gt.NTAP) - gt.R
    for j in range(3):
        q = _KQ[si, j].copy()
        if d > 0:
            q = ((q + (1 << (d - 1))) >> d) << d
        q[np.abs(t) > radius] = 0
        out.append(q)
    return out


def pow2_round(Dn):
    """Nearest power of two of Dn (integer rule used by the RTL): 2^L if Dn^2 >= 2^(2L-1)."""
    L = int(Dn).bit_length()
    return 1 << (L if Dn * Dn >= (1 << (2 * L - 1)) else L - 1)


def corr(img, w, axis, trunc):
    R = gt.R
    pad = [(0, 0), (0, 0)]
    pad[axis] = (R, R)
    p = np.pad(img, pad, mode='symmetric')
    n = img.shape[axis]
    out = np.zeros(img.shape, np.int64)
    for t in range(2 * R + 1):
        if w[t] == 0:
            continue
        sl = [slice(None), slice(None)]
        sl[axis] = slice(t, t + n)
        prod = int(w[t]) * p[tuple(sl)]
        if trunc:
            prod = (prod >> trunc) << trunc
        out += prod
    return out


def drop_lsb(x, d):
    if d <= 0:
        return x
    return ((x + (1 << (d - 1))) >> d) << d


def hessian(E, si, c):
    K0, K1, K2 = kernels(si, c['coef_frac'], c['radius'])
    tr = c['trunc']
    T0 = drop_lsb((corr(E, K0, 1, tr) + 64) >> 7, c['drop'])
    T1 = drop_lsb((corr(E, K2, 1, tr) + 64) >> 7, c['drop'])
    T2 = drop_lsb((corr(E, K1, 1, tr) + 64) >> 7, c['drop'])
    a = drop_lsb((corr(T0, K2, 0, tr) + (1 << 14)) >> 15, c['drop'])
    cc = drop_lsb((corr(T1, K0, 0, tr) + (1 << 14)) >> 15, c['drop'])
    b = drop_lsb((corr(T2, K1, 0, tr) + (1 << 14)) >> 15, c['drop'])
    return a, cc, b


_ROM = {}


def roms(bits, beta_sel):
    key = (bits, beta_sel)
    if key not in _ROM:
        n = 1 << bits
        i = np.arange(n)
        beta = gt.BETA_LIST[beta_sel]
        t1 = np.round(65535.0 * np.exp(-((i + 0.5) / n) ** 2 / (2 * beta ** 2))).astype(np.int64)
        t2 = np.round(65535.0 * (1.0 - np.exp(-8.0 * (i + 0.5) / n))).astype(np.int64)
        _ROM[key] = (t1, t2)
    return _ROM[key]


def vessel(a, c_, b, sh, Dn, c):
    S2 = a * a + c_ * c_ + 2 * b * b
    DIFF = a - c_
    if c['sqrt'] == 'exact':
        SQ = hm.isqrt_arr(DIFF * DIFF + 4 * b * b)
    else:
        u, v = np.abs(DIFF), np.abs(2 * b)
        mx, mn = np.maximum(u, v), np.minimum(u, v)
        SQ = mx + (mn >> 1) if c['sqrt'] == 'amb2' else mx + (mn >> 2) + (mn >> 3)
    SUM = a + c_
    E1, E2 = SUM + SQ, SUM - SQ
    sel = np.abs(E1) <= np.abs(E2)
    L1 = np.where(sel, E1, E2)
    L2 = np.where(sel, E2, E1)
    A1 = np.abs(L1)
    pos = L2 > 0
    L2s = np.where(pos, L2, 1)
    q = np.minimum(np.where(A1 >= L2s, 65535, (A1 << 16) // L2s), 65535)
    Sn = S2 >> sh
    xq = np.where(Sn >= Dn, 4095, (Sn << 12) // Dn)
    rb = c['rom_bits']
    t1r, t2r = roms(rb, 0)
    t1 = t1r[q >> (16 - rb)]
    t2 = t2r[xq >> (12 - rb)]
    V = (t1 * t2 + 32768) >> 16
    return np.where(pos, V, 0)


def frangi(E, c):
    V, sh, Dn = None, None, None
    for si in range(len(gt.SIGMA_LIST)):
        if not (c['sigma_mask'] >> si) & 1:
            continue
        a, c_, b = hessian(E, si, c)
        if sh is None:
            sh, Dn = hm.norm_shift(int((a * a + c_ * c_ + 2 * b * b).max()))
            if c['gamma_pow2']:
                Dn = pow2_round(Dn)
        v = vessel(a, c_, b, sh, Dn, c)
        V = v if V is None else np.maximum(V, v)
    return V


# ------------------------------------------------------------------ post-processing (same as hw_model.run)
def postprocess(V, fov, pfov, cfg=hm.TUNED):
    thl = hm.percentile_thr(V, fov, cfg['low_pct'])
    thh = hm.percentile_thr(V, fov, cfg['high_pct'])
    V8 = V << 8
    low, high = V8 > thl, V8 > thh
    lab, n = ndi.label(low)
    has = np.zeros(n + 1, bool)
    has[np.unique(lab[high])] = True
    has[0] = False
    p1 = has[lab] & pfov
    lab8, n8 = ndi.label(p1, structure=np.ones((3, 3)))
    area = np.bincount(lab8.ravel(), minlength=n8 + 1)
    keep = area >= cfg['min_size']
    keep[0] = False
    return keep[lab8]


def scores(pred, gtm, fov):
    p, g = pred[fov], gtm[fov]
    tp = int(np.sum(p & g)); tn = int(np.sum(~p & ~g))
    fp = int(np.sum(p & ~g)); fn = int(np.sum(~p & g))
    return hm.metrics_from_counts(tp, tn, fp, fn)


def psnr(V, Vref, fov):
    mse = np.mean((V[fov].astype(float) - Vref[fov]) ** 2)
    return float('inf') if mse == 0 else 10 * np.log10(65535.0 ** 2 / mse)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(HERE, '..', 'data'))
    ap.add_argument('--images', type=int, default=5, help='number of images (0 = all)')
    a = ap.parse_args()
    data = os.path.abspath(a.data)
    ids = [int(l) for l in open(os.path.join(data, 'image_list.txt')) if l.strip()]
    if a.images > 0:
        ids = ids[:a.images]
    print("Approximate-design exploration on %d image(s) from %s\n" % (len(ids), data))

    rows = []
    t0 = time.time()
    for n, iid in enumerate(ids):
        r = np.load(os.path.join(data, 'img_%02d_ref.npz' % iid))
        bgr, fov, gtm = r['bgr'], r['fov'], r['gt']
        info = {}
        pred_ex, V_ex, _ = hm.run(bgr, fov, gtm, hm.TUNED, info)        # verified exact model
        E, pfov = info['E'], info['pfov']
        for name, group, ch, eff in CONFIGS:
            c = dict(EXACT, **ch)
            V = frangi(E, c)
            pred = postprocess(V, fov, pfov)
            if name == "exact":                                         # self-check
                assert np.array_equal(V, V_ex) and np.array_equal(pred, pred_ex), \
                    "exact configuration does not reproduce hw_model - stop"
            m = scores(pred, gtm, fov)
            rows.append(dict(Image=iid, Config=name, Group=group, HW=eff,
                             F1=m['F1 Score'], Se=m['Sensitivity'], Sp=m['Specificity'],
                             Acc=m['Accuracy'],
                             MaskAgree=float(np.mean(pred[fov] == pred_ex[fov])) * 100,
                             V_PSNR=psnr(V, V_ex, fov)))
        el = time.time() - t0
        print("  image %02d done  (%d/%d, %.0f s elapsed, ~%.0f s left)" %
              (iid, n + 1, len(ids), el, el / (n + 1) * (len(ids) - n - 1)))

    df = pd.DataFrame(rows)
    order = [c[0] for c in CONFIGS]
    s = df.groupby('Config', sort=False).agg(
        Group=('Group', 'first'), HW=('HW', 'first'), F1=('F1', 'mean'), F1_sd=('F1', 'std'),
        Se=('Se', 'mean'), Sp=('Sp', 'mean'), Acc=('Acc', 'mean'),
        MaskAgree=('MaskAgree', 'mean'), V_PSNR=('V_PSNR', 'mean')).reindex(order)
    s.insert(3, 'dF1', s['F1'] - s.loc['exact', 'F1'])
    pd.set_option('display.width', 220)
    print("\n================ APPROXIMATE DESIGN EXPLORATION (mean over %d images) ================" % len(ids))
    out = s.copy()
    out['V_PSNR'] = out['V_PSNR'].replace(np.inf, np.nan)
    print(out.round({'F1': 4, 'F1_sd': 4, 'dF1': 4, 'Se': 4, 'Sp': 4, 'Acc': 4,
                     'MaskAgree': 2, 'V_PSNR': 1}).to_string())
    print("\nMaskAgree = % of FOV pixels identical to the exact design;  V_PSNR in dB (exact = inf)")
    good = s[(s.index != 'exact') & (s['dF1'].abs() <= 0.005)]
    print("Candidates with |dF1| <= 0.005:", ", ".join(good.index) if len(good) else "none")

    s.to_csv(os.path.join(data, 'approx_summary.csv'))
    df.to_csv(os.path.join(data, 'approx_per_image.csv'), index=False)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        d = s.drop(index='exact')
        plt.figure(figsize=(11, 5))
        cols = ['tab:green' if abs(v) <= 0.005 else 'tab:orange' if abs(v) <= 0.02 else 'tab:red'
                for v in d['dF1']]
        plt.barh(d.index[::-1], d['dF1'][::-1], color=cols[::-1])
        plt.axvline(0, color='k', lw=0.8)
        plt.xlabel('Change in mean F1 vs exact design')
        plt.title('Approximate Frangi hardware - accuracy impact (%d DRIVE images)' % len(ids))
        plt.tight_layout()
        plt.savefig(os.path.join(data, 'approx_dF1.png'), dpi=150)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)
    print("\nSaved approx_summary.csv, approx_per_image.csv, approx_dF1.png in", data)


if __name__ == '__main__':
    main()
