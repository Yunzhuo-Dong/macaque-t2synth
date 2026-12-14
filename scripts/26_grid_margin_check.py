#!/usr/bin/env python
"""26_grid_margin_check.py — why does a subject's brain touch the edge of the 256^3 model grid?

For each subject (prep_nbest), reports:
  * native brain volume (nBEST mask) and the volume scale of the 12-DOF brain affine
    (det of the ANTs matrix, which maps animal -> NMT points: < 1 shrinks a large brain, > 1 enlarges a small one)
  * in the model grid: brain bounding box, the margin to each of the six faces, and how many brain
    voxels lie in the outermost 3 voxel planes of each face (few = a thin tail such as brainstem /
    spinal cord or a mask leak; many = the whole brain is too large or shifted)
  * one PNG per subject: mid slices of the grid T1w with the brain-mask outline and the grid border
Compare the failing subjects with a few that passed. Reads only; writes PNGs to --out.

Usage:
    source ganmat_env.sh
    "$VENV_PY" 26_grid_margin_check.py --subs sub-032144 sub-032145 sub-032125 sub-032155 sub-m07
"""
import argparse
import json
import os

import nibabel as nib
import numpy as np

FACES = [("R", 0, 0), ("L", 0, 1), ("P", 1, 0), ("A", 1, 1), ("I", 2, 0), ("S", 2, 1)]  # LAS grid


def parse_args():
    proj = os.environ.get("PROJECT_DIR", ".")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subs", nargs="+", required=True)
    ap.add_argument("--prep-root", default=os.path.join(proj, "derivatives", "prep_nbest"))
    ap.add_argument("--out", default=os.path.join(proj, "derivatives", "e5", "external", "grid_check"))
    return ap.parse_args()


def affine_det(mat):
    from scipy.io import loadmat
    d = loadmat(mat)
    k = next(k for k in d if k.startswith("AffineTransform"))
    return float(np.linalg.det(np.asarray(d[k]).ravel()[:9].reshape(3, 3)))


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    print(f"{'subject':12s} {'brain_ml':>8s} {'det':>6s} {'bbox (x,y,z vox)':>18s}  margin R L P A I S   "
          f"voxels in outer 3 planes R L P A I S")
    for s in a.subs:
        p = os.path.join(a.prep_root, s)
        try:
            mm = nib.load(os.path.join(p, "native", "brain_mask.nii.gz"))
            vol = float((np.asarray(mm.dataobj) > 0).sum() * abs(np.linalg.det(mm.affine[:3, :3])) / 1000)
            det = affine_det(os.path.join(p, "xfm", "brainaff_0GenericAffine.mat"))
            gm = np.asarray(nib.load(os.path.join(p, "grid", "brain_mask_grid.nii.gz")).dataobj) > 0
            t1 = np.asarray(nib.load(os.path.join(p, "grid", "T1w_grid.nii.gz")).dataobj, np.float32)
        except Exception as e:  # noqa: BLE001
            print(f"{s:12s} cannot read: {type(e).__name__}: {e}")
            continue
        N = gm.shape[0]
        idx = np.argwhere(gm)
        lo, hi = idx.min(0), idx.max(0)
        marg, outer = [], []
        for _, ax, side in FACES:
            marg.append(int(lo[ax]) if side == 0 else int(N - 1 - hi[ax]))
            sl = [slice(None)] * 3
            sl[ax] = slice(0, 3) if side == 0 else slice(N - 3, N)
            outer.append(int(gm[tuple(sl)].sum()))
        bb = tuple(int(v) for v in hi - lo + 1)
        print(f"{s:12s} {vol:8.1f} {det:6.2f} {str(bb):>18s}  {' '.join(f'{m:>1d}' for m in marg):>15s}   "
              f"{' '.join(str(v) for v in outer)}")
        man = os.path.join(p, "manifest.json")
        if os.path.exists(man):
            ac = json.load(open(man)).get("auto_checks", {})
            bad = [k for k, v in ac.items() if v is False]
            if bad:
                print(f"{'':12s} failed checks: {bad}")

        c = (lo + hi) // 2
        fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
        views = [("sagittal (x mid)", t1[c[0]].T, gm[c[0]].T), ("coronal (y mid)", t1[:, c[1]].T, gm[:, c[1]].T),
                 ("axial (z mid)", t1[:, :, c[2]].T, gm[:, :, c[2]].T)]
        for ax, (title, img, msk) in zip(axs, views):
            v = img[msk].max() if msk.any() else 1
            ax.imshow(img, cmap="gray", origin="lower", vmin=0, vmax=v)
            ax.contour(msk, levels=[0.5], colors="r", linewidths=0.6)
            ax.add_patch(plt.Rectangle((-0.5, -0.5), N, N, fill=False, ec="y", lw=2))
            ax.set_title(title, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{s}: model grid ({N}^3), brain mask (red), grid border (yellow); margins R L P A I S = {marg}",
                     fontsize=9)
        fig.tight_layout()
        f = os.path.join(a.out, f"grid_{s}.png")
        fig.savefig(f, dpi=110)
        plt.close(fig)
    print(f"\nPNG: {a.out}/grid_<subject>.png")


if __name__ == "__main__":
    main()
