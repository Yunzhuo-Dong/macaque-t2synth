#!/usr/bin/env python
"""04o_mask_effect.py — does the model change, or only the evaluation region? (UC Davis, old vs nBEST mask)

For a UC Davis subject evaluated twice with the same fold model:
  old = derivatives/prep        (NMT-registration mask)   + e3/<tag>/fold<k>/eval/<sub>/
  new = derivatives/prep_nbest  (nBEST mask)              + e3/nbest_check/<sub>/<sub>/
compares, with 05_e2_zeroshot.py's normalisation (P1-P99 inside the mask being scored):
  1. MAE as reported (each on its own mask)
  2. both predictions on the SAME voxels (old mask ∩ new mask), against the same reference
  3. the voxels only nBEST includes (rim) and only the old mask includes: size, mean normalised
     intensity of reference and prediction, and absolute error there
Writes e3/nbest_check/<sub>_mask_effect.png (error maps with both mask outlines).

Usage:
    source ganmat_env.sh
    "$VENV_PY" 04o_mask_effect.py --subs sub-032125 sub-032126
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

SYN = "synthT2w_fast_human_matched_native.nii.gz"


def arr(p, dtype=np.float32):
    return np.asarray(nib.load(p).dataobj, dtype)


def norm01(x, m):
    lo, hi = np.percentile(x[m], [1, 99])
    return np.clip((x - lo) / max(hi - lo, 1e-12), 0.0, 1.0)


def mae(pred, ref, m, norm_mask=None):
    nm = m if norm_mask is None else norm_mask
    return float(np.abs(norm01(pred, nm) - norm01(ref, nm))[m].mean())


def main():
    env = os.environ.get
    proj = env("PROJECT_DIR", ".")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subs", nargs="+", required=True)
    ap.add_argument("--old-prep", default=os.path.join(proj, "derivatives", "prep"))
    ap.add_argument("--new-prep", default=os.path.join(proj, "derivatives", "prep_nbest"))
    ap.add_argument("--e3-root", default=os.path.join(proj, "derivatives", "e3"))
    ap.add_argument("--tag", default="official_long200_sharedF")
    ap.add_argument("--target", default="T2w_brain_sharedF.nii.gz")
    a = ap.parse_args()
    sp = json.load(open(sorted(glob.glob(os.path.join(a.e3_root, "splits_*.json")))[0]))

    for s in a.subs:
        k = [i for i, f in enumerate(sp["folds"]) if s in f["test"]][0]
        po, pn = os.path.join(a.old_prep, s, "native"), os.path.join(a.new_prep, s, "native")
        so = os.path.join(a.e3_root, a.tag, f"fold{k}", "eval", s, SYN)
        sn = os.path.join(a.e3_root, "nbest_check", s, s, SYN)
        mi = nib.load(os.path.join(po, "brain_mask.nii.gz"))
        if not np.allclose(mi.affine, nib.load(os.path.join(pn, "brain_mask.nii.gz")).affine, atol=1e-3):
            print(f"{s}: old and new native grids differ, skipped")
            continue
        vml = float(np.prod(mi.header.get_zooms()[:3])) / 1000
        mo = (arr(os.path.join(po, "brain_mask.nii.gz")) > 0) & (arr(os.path.join(po, "T2w_fov.nii.gz")) > 0)
        mn = (arr(os.path.join(pn, "brain_mask.nii.gz")) > 0) & (arr(os.path.join(pn, "T2w_fov.nii.gz")) > 0)
        ro, rn = arr(os.path.join(po, a.target)), arr(os.path.join(pn, a.target))
        yo, yn = arr(so), arr(sn)
        common, only_new, only_old = mo & mn, mn & ~mo, mo & ~mn

        print(f"\n== {s} (fold{k} model)")
        print(f"   masks: old {mo.sum() * vml:.1f} ml, nBEST {mn.sum() * vml:.1f} ml, common {common.sum() * vml:.1f} ml, "
              f"only nBEST {only_new.sum() * vml:.1f} ml, only old {only_old.sum() * vml:.1f} ml")
        print(f"   1) as reported : old {mae(yo, ro, mo):.4f}   nBEST {mae(yn, rn, mn):.4f}")
        print(f"   2) same voxels (common mask), normalised inside the common mask:")
        print(f"        old pred vs old ref {mae(yo, ro, common):.4f}   nBEST pred vs nBEST ref {mae(yn, rn, common):.4f}   "
              f"nBEST pred vs old ref {mae(yn, ro, common):.4f}")
        print(f"        old vs nBEST prediction: r = {np.corrcoef(yo[common], yn[common])[0, 1]:.4f}, "
              f"MAE between them {mae(yn, yo, common):.4f};  old vs nBEST reference r = "
              f"{np.corrcoef(ro[common], rn[common])[0, 1]:.4f}")
        en = np.abs(norm01(yn, mn) - norm01(rn, mn))
        eo = np.abs(norm01(yo, mo) - norm01(ro, mo))
        for name, sel, e, y, r, m in (("only nBEST", only_new, en, yn, rn, mn), ("only old", only_old, eo, yo, ro, mo)):
            if sel.any():
                share = e[sel].sum() / e[m].sum()
                print(f"   3) {name:10s}: ref {norm01(r, m)[sel].mean():.3f}, pred {norm01(y, m)[sel].mean():.3f}, "
                      f"error {e[sel].mean():.3f} (rest of the mask {e[m & ~sel].mean():.3f}); "
                      f"{sel.sum() / m.sum():.1%} of the voxels carry {share:.1%} of the total error")

        c = np.round(ndimage.center_of_mass(common)).astype(int)
        cano = lambda x: np.asarray(nib.as_closest_canonical(nib.Nifti1Image(x.astype(np.float32), mi.affine)).dataobj)  # noqa: E731
        R, EO, EN, MO, MN = (cano(x) for x in (norm01(rn, mn) * mn, eo * mo, en * mn, mo, mn))
        cc = np.round(ndimage.center_of_mass(MN > 0)).astype(int)
        fig, ax = plt.subplots(3, 3, figsize=(12, 12))
        for j, g in enumerate((lambda d: d[cc[0]].T, lambda d: d[:, cc[1]].T, lambda d: d[:, :, cc[2]].T)):
            for i, (img, title, vmax, cm) in enumerate(((R, "nBEST reference (normalised)", 1, "gray"),
                                                       (EO, "|error| old mask", 0.5, "hot"),
                                                       (EN, "|error| nBEST mask", 0.5, "hot"))):
                ax[i, j].imshow(g(img), cmap=cm, vmin=0, vmax=vmax, origin="lower")
                for msk, col in ((MO, "cyan"), (MN, "lime")):
                    o = g(msk > 0) & ~ndimage.binary_erosion(g(msk > 0))
                    ax[i, j].imshow(np.ma.masked_where(~o, o), cmap=matplotlib.colors.ListedColormap([col]),
                                    origin="lower", interpolation="nearest")
                ax[i, j].set_title(title if j == 0 else "")
                ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        fig.suptitle(f"{s}: cyan = old mask, green = nBEST mask")
        fig.tight_layout()
        out = os.path.join(a.e3_root, "nbest_check", f"{s}_mask_effect.png")
        fig.savefig(out, dpi=80)
        plt.close(fig)
        print(f"   -> {out}")


if __name__ == "__main__":
    main()
