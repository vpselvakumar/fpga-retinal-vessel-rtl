"""
prepare_drive.py - convert the DRIVE training set into Vivado-simulation input files.

  python prepare_drive.py --drive <DRIVE.zip | extracted folder> [--out ../data]
  python prepare_drive.py --drive <...> --split test --out ../data_test    # DRIVE test set 01-20
  python prepare_drive.py --stare <folder with the 2 STARE .tar files> --out ../data_stare
  python prepare_drive.py --synthetic 2 [--size 565x584]       # self-test without DRIVE

Writes to --out:
  image_list.txt            one image id per line (21..40 for DRIVE training)
  img_<id>_in.mem           W*H lines, 7 hex digits = {gt, fov, R, G, B}
  img_<id>_ref.npz          inputs as numpy arrays (used by compare_results.py)
Also regenerates ../rtl/frangi_rom.v from gen_tables.py.
"""
import argparse
import glob
import gzip
import io
import os
import re
import sys
import tarfile
import zipfile

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_tables  # noqa: E402


def find_training(root, split='training'):
    """Same search rule as Experiment 3 STEP 3 (split = 'training' or 'test')."""
    for r, dirs, files in os.walk(root):
        parent = os.path.dirname(r)
        if (os.path.basename(r) == 'images' and os.path.basename(parent) == split
                and os.path.isdir(os.path.join(parent, 'mask'))):
            if not os.path.isdir(os.path.join(parent, '1st_manual')):
                raise FileNotFoundError(
                    "Found %s/images but no %s/1st_manual (ground truth) folder. "
                    "This copy of DRIVE has no test-set manual segmentations." % (split, split))
            return r
    raise FileNotFoundError("Could not locate DRIVE/%s/images under %s" % (split, root))


def load_drive(src, workdir, split='training'):
    if os.path.isfile(src) and src.lower().endswith('.zip'):
        ex = os.path.join(workdir, 'drive_dataset')
        os.makedirs(ex, exist_ok=True)
        with zipfile.ZipFile(src) as zf:
            zf.extractall(ex)
        src = ex
    image_dir = find_training(src, split)
    base = os.path.dirname(image_dir)
    out = []
    for fn in sorted(f for f in os.listdir(image_dir) if f.lower().endswith('.tif')):
        iid = fn.split('_')[0]
        bgr = cv2.imread(os.path.join(image_dir, fn))
        if bgr is None:
            raise ValueError("Cannot read image: " + fn)
        gt = np.array(Image.open(os.path.join(base, '1st_manual', iid + '_manual1.gif')).convert('L')) > 0
        mdir = os.path.join(base, 'mask')
        mfile = [f for f in os.listdir(mdir) if f.startswith(iid + '_') and 'mask' in f.lower()]
        if not mfile:
            raise FileNotFoundError("no FOV mask for image " + iid + " in " + mdir)
        fov = np.array(Image.open(os.path.join(mdir, mfile[0])).convert('L')) > 0
        out.append((int(iid), bgr, fov, gt))
    return out


def _read_ppm(path):
    """Read a .ppm or .ppm.gz file as an RGB numpy array."""
    if path.lower().endswith('.gz'):
        with gzip.open(path, 'rb') as f:
            return np.array(Image.open(io.BytesIO(f.read())).convert('RGB'))
    return np.array(Image.open(path).convert('RGB'))


def stare_fov(rgb):
    """FOV mask for STARE (no official masks): red channel threshold,
    largest connected region, holes filled, 3-pixel erosion."""
    red = cv2.medianBlur(rgb[:, :, 0], 5)
    m = (red > 35).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    inv = (1 - m).astype(np.uint8)
    n2, lab2, _, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    border = set(np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]])))
    holes = np.isin(lab2, [k for k in range(1, n2) if k not in border])
    m = m.astype(bool) | holes
    return cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0


def load_stare(src, workdir):
    """STARE vessel set: images im0001.ppm(.gz) + labels im0001.ah.ppm(.gz).
    src may be a folder with the files or with the two downloaded .tar archives."""
    raw = os.path.join(workdir, 'stare_raw')
    os.makedirs(raw, exist_ok=True)
    tars = [src] if src.lower().endswith('.tar') else glob.glob(os.path.join(src, '*.tar'))
    for t in tars:
        with tarfile.open(t) as tf:
            try:
                tf.extractall(raw, filter='data')
            except TypeError:                      # older Python without the filter argument
                tf.extractall(raw)
    files = []
    for base in ([raw, src] if os.path.isdir(src) else [raw]):
        for r, _, fs in os.walk(base):
            files += [os.path.join(r, f) for f in fs]
    imgs, labs = {}, {}
    for p in files:
        n = os.path.basename(p).lower()
        m = re.match(r'im(\d{4})\.ah\.ppm(\.gz)?$', n)
        if m:
            labs[int(m.group(1))] = p
            continue
        m = re.match(r'im(\d{4})\.ppm(\.gz)?$', n)
        if m:
            imgs[int(m.group(1))] = p
    ids = sorted(set(imgs) & set(labs))
    if not ids:
        raise FileNotFoundError("No STARE image/label pairs (im0001.ppm + im0001.ah.ppm) found in " + src)
    out = []
    for iid in ids:
        rgb = _read_ppm(imgs[iid])
        gt = _read_ppm(labs[iid])[:, :, 0] > 127
        fov = stare_fov(rgb)
        out.append((iid, rgb[:, :, ::-1].copy(), fov, gt & fov))
    return out


def write_mem(path, bgr, fov, gt):
    R = bgr[:, :, 2].astype(np.uint32)
    G = bgr[:, :, 1].astype(np.uint32)
    B = bgr[:, :, 0].astype(np.uint32)
    word = (gt.astype(np.uint32) << 25) | (fov.astype(np.uint32) << 24) | (R << 16) | (G << 8) | B
    with open(path, 'w') as f:
        f.write("\n".join("%07x" % w for w in word.ravel()))
        f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--drive', help='DRIVE zip file or extracted folder')
    ap.add_argument('--split', default='training', choices=['training', 'test'],
                    help="DRIVE subset: 'training' (21-40) or 'test' (01-20)")
    ap.add_argument('--stare', help='STARE folder (or .tar) with im*.ppm(.gz) and im*.ah.ppm(.gz)')
    ap.add_argument('--synthetic', type=int, default=0, help='number of synthetic images instead of DRIVE')
    ap.add_argument('--size', default='565x584', help='synthetic image size WxH')
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'data'))
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)

    gen_tables.write_verilog(os.path.join(HERE, '..', 'rtl', 'frangi_rom.v'))

    if a.stare:
        items = load_stare(a.stare, out)
    elif a.synthetic:
        import synth_retina
        W, H = (int(v) for v in a.size.lower().split('x'))
        items = []
        for k in range(a.synthetic):
            bgr, fov, gt = synth_retina.make(W, H, seed=k)
            items.append((21 + k, bgr, fov, gt))
    else:
        if not a.drive:
            cands = glob.glob(os.path.join(HERE, '..', '*.zip')) + glob.glob('/content/*.zip')
            if not cands:
                ap.error('give --drive <DRIVE.zip or folder> (or --synthetic N)')
            a.drive = cands[0]
        items = load_drive(a.drive, out, a.split)

    with open(os.path.join(out, 'image_list.txt'), 'w') as f:
        for iid, bgr, fov, gt in items:
            f.write("%d\n" % iid)
            write_mem(os.path.join(out, 'img_%02d_in.mem' % iid), bgr, fov, gt)
            np.savez_compressed(os.path.join(out, 'img_%02d_ref.npz' % iid), bgr=bgr, fov=fov, gt=gt)
            print("prepared image %02d  (%dx%d)" % (iid, bgr.shape[1], bgr.shape[0]))
    H, W = items[0][1].shape[:2]
    print("\n%d image(s) written to %s" % (len(items), out))
    print("Image size W=%d H=%d  -> use the same W/H generics for the simulation." % (W, H))


if __name__ == '__main__':
    main()
