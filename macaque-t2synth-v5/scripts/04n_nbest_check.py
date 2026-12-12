#!/usr/bin/env python
"""04n_nbest_check.py — check nBEST brain masks before using them.

For every T1w in <nbest_dir>/data/ with a mask in <nbest_dir>/brain_mask/:
  - same grid as the T1w (shape + affine)?
  - brain volume (ml)
  - Dice with our old mask (derivatives/prep/<sub>/native/brain_mask.nii.gz, NMT-registration
    based), resampled onto the nBEST grid; meaningful for UC Davis, where the old masks passed QC
  - figure: T1w with the nBEST mask (green) and the old mask (red), 3 planes through the mask
    centre, plus 3 axial slices from bottom to top

Writes <nbest_dir>/qc/<sub>_nbest_mask.png and <nbest_dir>/qc/summary.csv.

Usage:
    source ganmat_env.sh
    "$VENV_PY" 04n_nbest_check.py --nbest-dir "$PROJECT_DIR/derivatives/nbest_test"
"""
import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402


def canon(path, dtype=np.float32):
    img = nib.as_closest_canonical(nib.load(path))
    return img, np.asarray(img.dataobj, dtype)


def outline(m):
    return m & ~ndimage.binary_erosion(m)


def old_mask_on(ref, old):
    """Old mask resampled onto the nBEST/T1w grid (nearest neighbour, physical space)."""
    from nibabel.processing import resample_from_to
    r = resample_from_to(nib.load(old), nib.as_closest_canonical(nib.load(ref)), order=0)
    return np.asarray(r.dataobj) > 0


def main():
    env = os.environ.get
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nbest-dir", required=True)
    ap.add_argument("--prep-root", default=os.path.join(env("PROJECT_DIR", "."), "derivatives", "prep"))
    a = ap.parse_args()
    qc = os.path.join(a.nbest_dir, "qc")
    os.makedirs(qc, exist_ok=True)
    rows = []
    print(f"{'subject':12s} {'same_grid':>9s} {'brain_ml':>9s} {'old_ml':>7s} {'dice_old':>8s}")
    for t1p in sorted(glob.glob(os.path.join(a.nbest_dir, "data", "*.nii.gz"))):
        name = os.path.basename(t1p)
        sub = name.split("_")[0]
        mp = os.path.join(a.nbest_dir, "brain_mask", name)
        if not os.path.exists(mp):
            print(f"{sub:12s} no nBEST mask")
            continue
        ri, rm = nib.load(t1p), nib.load(mp)
        same = ri.shape[:3] == rm.shape[:3] and np.allclose(ri.affine, rm.affine, atol=1e-3)
        ti, t = canon(t1p)
        _, m = canon(mp)
        m = m > 0
        vox_ml = float(np.prod(ti.header.get_zooms()[:3])) / 1000
        ml = m.sum() * vox_ml
        oldp = os.path.join(a.prep_root, sub, "native", "brain_mask.nii.gz")
        old = old_mask_on(mp, oldp) if os.path.exists(oldp) else None
        if old is not None and old.shape != m.shape:
            old = None
        dice = 2 * (m & old).sum() / max(m.sum() + old.sum(), 1) if old is not None else float("nan")
        old_ml = old.sum() * vox_ml if old is not None else float("nan")
        print(f"{sub:12s} {str(same):>9s} {ml:9.1f} {old_ml:7.1f} {dice:8.3f}")
        rows.append({"subject": sub, "same_grid": same, "brain_ml": round(ml, 1),
                     "old_mask_ml": round(old_ml, 1), "dice_with_old_mask": round(float(dice), 3)})

        c = np.round(ndimage.center_of_mass(m)).astype(int) if m.any() else np.array(t.shape) // 2
        zs = np.where(m.any((0, 1)))[0] if m.any() else np.array([0, t.shape[2] - 1])
        hi = np.percentile(t[t > 0], 99.5)
        views = [("sagittal", lambda d: d[c[0]].T), ("coronal", lambda d: d[:, c[1]].T),
                 ("axial", lambda d: d[:, :, c[2]].T)]
        for k, z in enumerate(np.linspace(zs.min() + 0.15 * np.ptp(zs), zs.max() - 0.1 * np.ptp(zs), 3).astype(int)):
            views.append((f"axial z={z}", lambda d, z=z: d[:, :, z].T))
        fig, ax = plt.subplots(2, 3, figsize=(13, 9))
        for aa, (title, g) in zip(ax.ravel(), views):
            aa.imshow(g(t), cmap="gray", vmin=0, vmax=hi, origin="lower")
            for msk, col in ((old, "red"), (m, "lime")):
                if msk is None:
                    continue
                o = outline(g(msk))
                aa.imshow(np.ma.masked_where(~o, o), cmap=matplotlib.colors.ListedColormap([col]),
                          origin="lower", interpolation="nearest")
            aa.set_title(title)
            aa.set_xticks([]); aa.set_yticks([])
        fig.suptitle(f"{sub}: nBEST mask (green) {ml:.0f} ml   old NMT-registration mask (red) "
                     f"{old_ml:.0f} ml   Dice {dice:.3f}")
        fig.tight_layout()
        fig.savefig(os.path.join(qc, f"{sub}_nbest_mask.png"), dpi=80)
        plt.close(fig)
    if rows:
        with open(os.path.join(qc, "summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("figures:", qc)


if __name__ == "__main__":
    main()
