"""
synth_retina.py - DRIVE-like synthetic fundus image (RGB, FOV mask, vessel GT).
Only used to self-test the flow when the real DRIVE data is not at hand.
"""
import numpy as np
import cv2


def make(W=565, H=584, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy, r = W / 2 + rng.uniform(-5, 5), H / 2 + rng.uniform(-5, 5), min(W, H) * 0.47
    fov = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    # background: vignetting + optic disc + slow texture
    bg = 135 - 45 * (((xx - cx) ** 2 + (yy - cy) ** 2) / r ** 2)
    odx, ody = cx + 0.55 * r * (1 if seed % 2 else -1), cy + rng.uniform(-20, 20)
    bg += 70 * np.exp(-(((xx - odx) ** 2 + (yy - ody) ** 2) / (2 * 28.0 ** 2)))
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)), (0, 0), 12)
    bg += 25 * tex / (np.abs(tex).max() + 1e-9)
    gt = np.zeros((H, W), np.uint8)
    dark = np.zeros((H, W), np.float32)

    def branch(x, y, ang, width, depth):
        if depth == 0 or width < 0.8:
            return
        L = rng.uniform(60, 140)
        pts = []
        for _ in range(int(L / 4)):
            ang += rng.normal(0, 0.12)
            x += 4 * np.cos(ang); y += 4 * np.sin(ang)
            pts.append((x, y))
        pts = np.array(pts, np.int32).reshape(-1, 1, 2)
        t = max(1, int(round(width)))
        cv2.polylines(gt, [pts], False, 1, t)
        cv2.polylines(dark, [pts], False, 1.0, t)
        x, y = pts[-1, 0]
        for s in (-1, 1):
            branch(float(x), float(y), ang + s * rng.uniform(0.3, 0.8), width * 0.72, depth - 1)

    for k in range(8):
        a = 2 * np.pi * k / 8 + rng.uniform(-0.2, 0.2)
        branch(odx, ody, a, rng.uniform(5, 8), 5)
    dark = cv2.GaussianBlur(dark, (0, 0), 0.8)
    green = bg - 38 * dark + rng.normal(0, 3.0, (H, W))
    green = np.clip(green, 0, 255)
    green[~fov] = rng.uniform(0, 4, (~fov).sum())
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[:, :, 1] = green.astype(np.uint8)
    rgb[:, :, 2] = np.clip(green * 1.6 + 30, 0, 255).astype(np.uint8) * fov     # "red" (index 2 in BGR)
    rgb[:, :, 0] = np.clip(green * 0.4, 0, 255).astype(np.uint8)
    gt = (gt > 0) & fov
    return rgb, fov, gt
