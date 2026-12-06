#!/usr/bin/env python
"""10d_surface_shift_check.py — why do the same UC Davis animals give a worse myelin map in the new
(nBEST) run than in the old one?

The T1w/T2w ratio itself is the same in both runs (raw T1w / raw T2w on the same raw T1w grid: the
N4 field cancels in the shared-field ratio). What changed is where the Yerkes19 surfaces land:
  A  Yerkes19 -> NMT: each run made its own NMT<->Yerkes19 registration (10_myelin.py --prepare).
     Compared directly: <old>/yerkes_surfaces_in_NMT.npz vs <new>/yerkes_surfaces_in_NMT.npz.
  B  NMT -> animal: old = 04_preprocess stage 03 (NMT head -> T1w head, SyN), new = 04r
     (skull-stripped NMT -> nBEST brain, SyN). Measured indirectly: both runs sampled the same ratio
     image at 14 depths, so for every new depth the old depth whose values match best (correlation
     over vertices) shows how far the new surfaces sit from the old ones, in depth steps
     (1 step = 1/15 of the cortical thickness; + = new sits deeper, toward white matter).
Also compares the cortical thickness of the warped surfaces (|pial - white| in native space).
Reads only.

Usage:
    cd $PROJECT_DIR/scripts
    source ganmat_env.sh
    "$VENV_PY" 10d_surface_shift_check.py
"""
import argparse
import os

import numpy as np
import pandas as pd

HEMIS = ("lh", "rh")


def surf_compare(old_npz, new_npz):
    o, n = np.load(old_npz), np.load(new_npz)
    rows = []
    for h in HEMIS:
        ow, op, nw, np_ = o[f"{h}_white"], o[f"{h}_pial"], n[f"{h}_white"], n[f"{h}_pial"]
        out = op - ow
        th = np.linalg.norm(out, axis=1)
        u = out / np.maximum(th[:, None], 1e-6)          # local outward direction (white -> pial)
        om, nm = (ow + op) / 2, (nw + np_) / 2
        d = nm - om
        signed = -(d * u).sum(1)                         # + = new mid-thickness deeper than old
        ok = th > 0.3
        rows.append({"hemi": h, "mid_shift_mm_median": np.median(np.linalg.norm(d, axis=1)),
                     "mid_shift_mm_p95": np.percentile(np.linalg.norm(d, axis=1), 95),
                     "deeper_mm_median": np.median(signed[ok]),
                     "deeper_in_thickness_fraction": np.median(signed[ok] / th[ok]),
                     "thickness_old_mm": np.median(th), "thickness_new_mm": np.median(np.linalg.norm(np_ - nw, axis=1))})
    return pd.DataFrame(rows)


def depth_match(old, new, meth="real"):
    """14 x 14 correlation (new depth i, old depth j) over cortical vertices of one subject."""
    A = np.concatenate([new[f"{h}_{meth}"] for h in HEMIS], 1).astype(float)
    B = np.concatenate([old[f"{h}_{meth}"] for h in HEMIS], 1).astype(float)
    ok = np.isfinite(A).all(0) & np.isfinite(B).all(0) & (A > 0).all(0) & (B > 0).all(0)
    A, B = A[:, ok], B[:, ok]
    A = (A - A.mean(1, keepdims=True)) / A.std(1, keepdims=True)
    B = (B - B.mean(1, keepdims=True)) / B.std(1, keepdims=True)
    return A @ B.T / A.shape[1], int(ok.sum())


def main():
    proj = os.environ.get("PROJECT_DIR", ".")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-root", default=os.path.join(proj, "derivatives", "myelin", "final"))
    ap.add_argument("--new-root", default=os.path.join(proj, "derivatives", "myelin_ms", "final"))
    a = ap.parse_args()

    print("== A: Yerkes19 surfaces in NMT space, new run vs old run ==")
    fo, fn = (os.path.join(r, "yerkes_surfaces_in_NMT.npz") for r in (a.old_root, a.new_root))
    if os.path.exists(fo) and os.path.exists(fn):
        with pd.option_context("display.width", 200, "display.precision", 3):
            print(surf_compare(fo, fn).to_string(index=False))
    else:
        print(f"   missing {fo if not os.path.exists(fo) else fn}")

    subs = sorted(s for s in os.listdir(a.new_root)
                  if os.path.exists(os.path.join(a.new_root, s, "profiles.npz"))
                  and os.path.exists(os.path.join(a.old_root, s, "profiles.npz")))
    print(f"\n== B: same animals in both runs: {len(subs)} ==")
    rows, mats = [], []
    for s in subs:
        o = np.load(os.path.join(a.old_root, s, "profiles.npz"))
        n = np.load(os.path.join(a.new_root, s, "profiles.npz"))
        C, nv = depth_match(o, n)
        mats.append(C)
        best = C.argmax(1)
        nd = C.shape[0]
        th_o = np.median(np.r_[o["lh_thickness"], o["rh_thickness"]]) if "lh_thickness" in o else np.nan
        th_n = np.median(np.r_[n["lh_thickness"], n["rh_thickness"]]) if "lh_thickness" in n else np.nan
        rows.append({"subject": s, "vertices": nv,
                     "r_same_depth_mean": float(np.mean(np.diag(C))),
                     "shift_steps_mid": float(np.mean(best[3:nd - 3] - np.arange(3, nd - 3))),
                     "thickness_old_mm": th_o, "thickness_new_mm": th_n})
    df = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(df.to_string(index=False))
    M = np.mean(mats, 0)
    print("\nmean over animals: for each NEW depth, the best-matching OLD depth (1 = pial, 14 = white):")
    print("   new: " + " ".join(f"{i + 1:5d}" for i in range(M.shape[0])))
    print("   old: " + " ".join(f"{j + 1:5d}" for j in M.argmax(1)))
    print("   r  : " + " ".join(f"{v:5.2f}" for v in M.max(1)))
    print(f"\nmedian shift (mid depths 4-11): {df['shift_steps_mid'].median():+.2f} steps "
          f"(+ = new surfaces sit deeper / toward white matter; 1 step = 1/15 thickness)")
    out = os.path.join(a.new_root, "surface_shift_check.csv")
    df.to_csv(out, index=False, float_format="%.4f")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
