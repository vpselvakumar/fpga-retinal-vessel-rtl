"""
float_reference.py - the original Experiment 3 (and Experiment 1 baseline)
Python pipeline, unchanged, wrapped as functions. Used to compare the
FPGA results against the software results.
"""
import cv2
import numpy as np
from skimage.filters import frangi, apply_hysteresis_threshold

SIGMAS = [1, 1.5, 2, 2.5, 3]
BETA = 0.3
LOW_PCT = 74
HIGH_PCT = 96
MIN_OBJECT_SIZE = 60
MASK_ERODE_ITERS = 8

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def remove_small_components(binary, min_size):
    if min_size <= 0:
        return binary
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_size
    return keep[labels]


def fix_border(green_u8, fov):
    kernel = np.ones((3, 3), np.uint8)
    inner = cv2.erode(fov.astype(np.uint8), kernel, iterations=3) > 0
    g = green_u8.copy()
    g[~fov] = int(g[inner].mean())
    ring = (fov & ~inner).astype(np.uint8) * 255
    outside = (~fov).astype(np.uint8) * 255
    return cv2.inpaint(g, ring | outside, 5, cv2.INPAINT_TELEA)


def green_of(bgr):
    return cv2.normalize(bgr[:, :, 1], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def tuned(bgr, fov, info=None):
    green = green_of(bgr)
    clean = fix_border(green, fov)
    enhanced = clahe.apply(clean)
    response = frangi(enhanced.astype(np.float32) / 255.0, sigmas=SIGMAS, black_ridges=True, beta=BETA)
    low_t = np.percentile(response[fov], LOW_PCT)
    high_t = np.percentile(response[fov], HIGH_PCT)
    pred_fov = cv2.erode(fov.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=MASK_ERODE_ITERS) > 0
    prediction = apply_hysteresis_threshold(response, low_t, high_t) & pred_fov
    prediction = remove_small_components(prediction, MIN_OBJECT_SIZE)
    if info is not None:
        info.update(green=green, clean=clean, E=enhanced, V=response, low_t=low_t, high_t=high_t)
    return prediction


def baseline(bgr, fov, info=None):
    green = green_of(bgr)
    enh0 = clahe.apply(green)
    resp0 = frangi(enh0.astype(np.float32) / 255.0, sigmas=range(1, 5), black_ridges=True)
    thr0 = np.percentile(resp0[fov], 91)
    if info is not None:
        info.update(E=enh0, V=resp0, thr=thr0)
    return (resp0 > thr0) & fov


def evaluate(prediction, ground_truth, valid_mask):
    p = prediction[valid_mask]
    g = ground_truth[valid_mask]
    TP = np.sum(p & g); TN = np.sum(~p & ~g); FP = np.sum(p & ~g); FN = np.sum(~p & g)
    sens = TP / (TP + FN + 1e-10)
    spec = TN / (TN + FP + 1e-10)
    acc = (TP + TN) / (TP + TN + FP + FN + 1e-10)
    prec = TP / (TP + FP + 1e-10)
    f1 = 2 * prec * sens / (prec + sens + 1e-10)
    return {'Sensitivity': sens, 'Specificity': spec, 'Accuracy': acc, 'Precision': prec, 'F1 Score': f1}
