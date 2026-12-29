"""
hw_model.py - BIT-ACCURATE golden model of the Experiment-3 FPGA pipeline.

Every integer operation here is the one the RTL performs, so the RTL output
(prediction mask and 16-bit vesselness map) must match this model EXACTLY.
Where the hardware result does not depend on the algorithm used (erosion,
connected components, percentile rank), library routines are used.

Pipeline (tuned / Experiment 3):
  1  LOAD     green = RGB[:, :, G]
  2  NORM     min-max normalise to 0..255 (Q8.16 scale, round half up)
  3  ERODE    8-stage 3x3 erosion cascade, tap 3 -> inner, tap 8 -> pred_fov
  4  INIT     mean of inner, outside FOV = mean, known = inner
  5  PEEL     onion-peel inpainting (approximation of cv2.INPAINT_TELEA),
              iterated in passes of PEEL_STAGES until no change
  6  CLAHE    OpenCV-compatible CLAHE (clip 2.0, 8x8 tiles, REFLECT_101 pad)
  7  FRANGI   separable Hessian (H pass + V pass), eigen analysis, Frangi
              vesselness (Q0.16), gamma from first sigma, max over sigmas
  8  PCT      exact np.percentile('linear') on quantised V inside FOV
  9  HYST     4-connected hysteresis (skimage semantics) & pred_fov
 10  SMALL    8-connected components, remove area < MIN_OBJECT_SIZE
 11  METRICS  TP/TN/FP/FN over official FOV
Baseline (Experiment 1) = same datapath with: no border fix, no erosion,
sigma {1,2,3,4}, beta 0.5, single 91st-percentile threshold.
"""
import math
import numpy as np
from scipy import ndimage as ndi

import gen_tables as gt

# ----------------------------------------------------------------- config
TUNED = dict(baseline=False, sigma_mask=gt.SIGMA_MASK_TUNED, beta_sel=0,
             low_pct=74, high_pct=96, min_size=60)
BASELINE = dict(baseline=True, sigma_mask=gt.SIGMA_MASK_BASELINE, beta_sel=1,
                low_pct=91, high_pct=91, min_size=0)

BORDER_ERODE = 3        # fix_border inner erosion iterations
MASK_ERODE = 8          # MASK_ERODE_ITERS
PEEL_STAGES = 8         # peel iterations per hardware pass (cascade depth)
PEEL_MAX_PASSES = 32    # safety cap -> max 256 iterations

K_Q = gt.quant_kernels()
T1 = [gt.rom_t1(b) for b in gt.BETA_LIST]
T2 = gt.rom_t2()
RECIP = [0] + [int(round(65536.0 / k)) for k in range(1, 9)]


# ----------------------------------------------------------------- helpers
def erode_iter(mask, iters):
    """cv2.erode(3x3, iterations) with default border (outside = foreground)."""
    m = mask.copy()
    for _ in range(iters):
        p = np.pad(m, 1, constant_values=True)
        out = np.ones_like(m)
        for dy in range(3):
            for dx in range(3):
                out &= p[dy:dy + m.shape[0], dx:dx + m.shape[1]]
        m = out
    return m


def normalize(g):
    mn, mx = int(g.min()), int(g.max())
    if mx == mn:
        return np.zeros_like(g, dtype=np.int64)
    scale = (255 << 16) // (mx - mn)
    out = ((g.astype(np.int64) - mn) * scale + 32768) >> 16
    return np.minimum(out, 255)


def peel_iteration(val, known):
    """One Jacobi onion-peel step. Returns (val, known, changed)."""
    H, W = val.shape
    pv = np.pad(val, 1)
    pk = np.pad(known, 1)
    s = np.zeros((H, W), np.int64)
    k = np.zeros((H, W), np.int64)
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            kk = pk[dy:dy + H, dx:dx + W].astype(np.int64)
            s += kk * pv[dy:dy + H, dx:dx + W]
            k += kk
    upd = (~known) & (k > 0)
    rec = np.array(RECIP, np.int64)[k]
    newv = np.minimum((s * rec + 32768) >> 16, 255)
    val2 = np.where(upd, newv, val)
    known2 = known | upd
    return val2, known2, bool(upd.any())


def clahe_params(W, H):
    if W % 8 == 0 and H % 8 == 0:
        pw = ph = 0
    else:
        pw, ph = 8 - W % 8, 8 - H % 8
    TW, TH = (W + pw) // 8, (H + ph) // 8
    area = TW * TH
    clip = max((2 * area) // 256, 1)          # int(2.0*area/256)
    lutk = ((255 << 24) + area // 2) // area      # integer round, same as RTL
    invx = ((1 << 24) + TW // 2) // TW
    invy = ((1 << 24) + TH // 2) // TH
    return dict(pw=pw, ph=ph, TW=TW, TH=TH, area=area, clip=clip,
                lutk=lutk, invx=invx, invy=invy)


def clahe(img):
    H, W = img.shape
    P = clahe_params(W, H)
    TW, TH = P['TW'], P['TH']
    ext = np.pad(img, ((0, P['ph']), (0, P['pw'])), mode='reflect')  # numpy reflect == REFLECT_101
    lut = np.zeros((8, 8, 256), np.int64)
    for ty in range(8):
        for tx in range(8):
            tile = ext[ty * TH:(ty + 1) * TH, tx * TW:(tx + 1) * TW]
            h = np.bincount(tile.ravel(), minlength=256).astype(np.int64)
            clipped = int(np.maximum(h - P['clip'], 0).sum())
            h = np.minimum(h, P['clip'])
            batch = clipped // 256
            resid = clipped - batch * 256
            h += batch
            if resid:
                step = max(256 // resid, 1)
                idx = np.arange(0, 256, step)[:resid]
                h[idx] += 1
            cum = np.cumsum(h)
            lut[ty, tx] = np.minimum((cum * P['lutk'] + (1 << 23)) >> 24, 255)
    xs = np.arange(W, dtype=np.int64)
    ys = np.arange(H, dtype=np.int64)
    txf = xs * P['invx'] - (1 << 23)
    tyf = ys * P['invy'] - (1 << 23)
    tx1 = txf >> 24
    ty1 = tyf >> 24
    xa = (txf - (tx1 << 24)) >> 8
    ya = (tyf - (ty1 << 24)) >> 8
    tx2 = np.minimum(tx1 + 1, 7)
    ty2 = np.minimum(ty1 + 1, 7)
    tx1 = np.maximum(tx1, 0)
    ty1 = np.maximum(ty1, 0)
    v = img.astype(np.int64)
    Y1, X1 = np.meshgrid(ty1, tx1, indexing='ij')
    Y2, X2 = np.meshgrid(ty2, tx2, indexing='ij')
    XA = xa[None, :]
    YA = ya[:, None]
    l11 = lut[Y1, X1, v]
    l12 = lut[Y1, X2, v]
    l21 = lut[Y2, X1, v]
    l22 = lut[Y2, X2, v]
    top = l11 * (65536 - XA) + l12 * XA
    bot = l21 * (65536 - XA) + l22 * XA
    res = (top * (65536 - YA) + bot * YA + (1 << 31)) >> 32
    return np.minimum(res, 255)


def corr_reflect(img, w, axis):
    """out[i] = sum_t w[t] * img[reflect(i + t - R)] along axis (int64)."""
    R = gt.R
    pad = [(0, 0), (0, 0)]
    pad[axis] = (R, R)
    p = np.pad(img, pad, mode='symmetric')      # numpy symmetric == scipy reflect
    n = img.shape[axis]
    out = np.zeros(img.shape, np.int64)
    for t in range(2 * R + 1):
        if w[t] == 0:
            continue
        sl = [slice(None), slice(None)]
        sl[axis] = slice(t, t + n)
        out += int(w[t]) * p[tuple(sl)]
    return out


def hessian_fixed(E, si):
    K0, K1, K2 = K_Q[si]
    # H pass (along x / axis 1): lane0 K0, lane1 K2, lane2 K1 ; round >> 7
    T0 = (corr_reflect(E, K0, 1) + 64) >> 7
    T1_ = (corr_reflect(E, K2, 1) + 64) >> 7
    T2_ = (corr_reflect(E, K1, 1) + 64) >> 7
    for T in (T0, T1_, T2_):
        assert np.abs(T).max() < (1 << 23)
    # V pass (along y / axis 0): lane0 K2, lane1 K0, lane2 K1 ; round >> 15
    Hrr = (corr_reflect(T0, K2, 0) + (1 << 14)) >> 15
    Hcc = (corr_reflect(T1_, K0, 0) + (1 << 14)) >> 15
    Hrc = (corr_reflect(T2_, K1, 0) + (1 << 14)) >> 15
    for Hm in (Hrr, Hcc, Hrc):
        assert np.abs(Hm).max() < (1 << 23)
    return Hrr, Hcc, Hrc


def isqrt_arr(x):
    r = np.floor(np.sqrt(x.astype(np.float64))).astype(np.int64)
    for _ in range(2):
        r = np.where((r + 1) * (r + 1) <= x, r + 1, r)
        r = np.where(r * r > x, r - 1, r)
    return r


def norm_shift(maxs2):
    D = 4 * int(maxs2)
    sh = max(0, D.bit_length() - 24)
    Dn = D >> sh
    if Dn == 0:
        Dn = 1
    return sh, Dn


def vesselness(a, c, b, sh, Dn, beta_sel):
    S2 = a * a + c * c + 2 * b * b
    DIFF = a - c
    D2 = DIFF * DIFF + 4 * b * b
    SQ = isqrt_arr(D2)
    SUM = a + c
    E1 = SUM + SQ
    E2 = SUM - SQ
    sel = np.abs(E1) <= np.abs(E2)
    L1 = np.where(sel, E1, E2)
    L2 = np.where(sel, E2, E1)
    A1 = np.abs(L1)
    pos = L2 > 0
    L2s = np.where(pos, L2, 1)
    q = np.where(A1 >= L2s, 65535, (A1 << 16) // L2s)
    q = np.minimum(q, 65535)
    t1 = T1[beta_sel][q >> 4]
    Sn = S2 >> sh
    xq = np.where(Sn >= Dn, 4095, (Sn << 12) // Dn)
    t2 = T2[xq]
    V = (t1 * t2 + 32768) >> 16
    return np.where(pos, V, 0)


def frangi_fixed(E, sigma_mask, beta_sel, info=None):
    V = None
    sh = Dn = None
    for si in range(len(gt.SIGMA_LIST)):
        if not (sigma_mask >> si) & 1:
            continue
        a, c, b = hessian_fixed(E, si)
        if sh is None:
            maxs2 = int((a * a + c * c + 2 * b * b).max())
            sh, Dn = norm_shift(maxs2)
            if info is not None:
                info['maxs2'] = maxs2
                info['sh'] = sh
                info['Dn'] = Dn
        v = vesselness(a, c, b, sh, Dn, beta_sel)
        V = v if V is None else np.maximum(V, v)
    return V


def percentile_thr(V, fov, p):
    """Threshold in Q16.8 so that  (V<<8) > thr  ==  V > np.percentile(V[fov], p)."""
    vs = np.sort(V[fov].ravel())
    n = vs.size
    num = p * (n - 1)
    r = num // 100
    f = num % 100
    v0 = int(vs[r])
    v1 = int(vs[min(r + 1, n - 1)])
    return v0 * 256 + (f * (v1 - v0) * 256) // 100


def run(rgb, fov, gt_mask, cfg=TUNED, info=None):
    """rgb: HxWx3 uint8 (R,G,B order or B,G,R - only G used), fov/gt: bool."""
    if info is None:
        info = {}
    green = rgb[:, :, 1].astype(np.int64)
    g1 = normalize(green)
    info['g1'] = g1
    if cfg['baseline']:
        clean = g1
        pfov = fov.copy()
    else:
        inner = erode_iter(fov, BORDER_ERODE)
        pfov = erode_iter(inner, MASK_ERODE - BORDER_ERODE)
        cnt = int(inner.sum())
        mean = int(g1[inner].sum()) // cnt if cnt else 0
        val = np.where(fov, g1, mean)
        known = inner.copy()
        iters = 0
        for _ in range(PEEL_MAX_PASSES):
            changed_any = False
            for _ in range(PEEL_STAGES):
                val, known, ch = peel_iteration(val, known)
                iters += 1
                changed_any |= ch
            if not changed_any:
                break
        info.update(inner=inner, mean=mean, peel_iters=iters)
        clean = val
    info['pfov'] = pfov
    info['clean'] = clean
    E = clahe(clean)
    info['E'] = E
    V = frangi_fixed(E, cfg['sigma_mask'], cfg['beta_sel'], info)
    info['V'] = V
    thl = percentile_thr(V, fov, cfg['low_pct'])
    thh = percentile_thr(V, fov, cfg['high_pct'])
    info['thr_low'] = thl
    info['thr_high'] = thh
    V8 = V << 8
    if cfg['baseline']:
        pred = (V8 > thl) & fov
    else:
        low = V8 > thl
        high = V8 > thh
        lab, n = ndi.label(low)                               # 4-connectivity
        has = np.zeros(n + 1, bool)
        has[np.unique(lab[high])] = True
        has[0] = False
        p1 = has[lab] & pfov
        info['p1'] = p1
        pred = p1
        if cfg['min_size'] > 0:
            lab8, n8 = ndi.label(p1, structure=np.ones((3, 3)))  # 8-connectivity
            area = np.bincount(lab8.ravel(), minlength=n8 + 1)
            keep = area >= cfg['min_size']
            keep[0] = False
            pred = keep[lab8]
    info['pred'] = pred
    p = pred[fov]
    g = gt_mask[fov]
    tp = int(np.sum(p & g)); tn = int(np.sum(~p & ~g))
    fp = int(np.sum(p & ~g)); fn = int(np.sum(~p & g))
    info['counts'] = dict(TP=tp, TN=tn, FP=fp, FN=fn)
    return pred, V, info


def metrics_from_counts(TP, TN, FP, FN):
    sens = TP / (TP + FN + 1e-10)
    spec = TN / (TN + FP + 1e-10)
    acc = (TP + TN) / (TP + TN + FP + FN + 1e-10)
    prec = TP / (TP + FP + 1e-10)
    f1 = 2 * prec * sens / (prec + sens + 1e-10)
    return {'Sensitivity': sens, 'Specificity': spec, 'Accuracy': acc,
            'Precision': prec, 'F1 Score': f1}
