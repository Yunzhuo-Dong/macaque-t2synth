#!/usr/bin/env python
"""10c_reference_check.py — is our group T1w/T2w map myelin, or a folding / surface-sampling pattern?

Why: the group maps of 10_myelin.py (real and synthetic alike) show thin high stripes that follow
the sulci, while the published Yerkes19 MyelinMap_BC (HCP pipeline, each animal's own surfaces)
shows broad areas (V1, MT, somatomotor high; prefrontal low) and is nearly unrelated to sulcal
depth (r = -0.07 over the cortex). Our surfaces are the Yerkes19 template surfaces warped to each
animal (NMT -> native), not the animal's own, so a sampling depth that drifts into white matter or
CSF along the sulci would draw exactly such stripes, in the real and in the synthetic map alike.

Reads <myelin-root>/<subject>/profiles.npz (10_myelin.py subject stage) and the Yerkes19 files.
Reports, for the group-mean maps (depth average, / subject cortical mean, same smoothing as 10_myelin):
  r_Yerkes19            r with the published Yerkes19 MyelinMap_BC (smoothed the same way)
  folding_R2            share of the map explained by Yerkes19 sulcal depth + curvature (linear)
  r_Yerkes19_corrected  r with Yerkes19 after sulc + curvature are regressed out of both
  r_real                r with our real-T2w group map, raw and folding-corrected
and the same per cortical depth (1 = next to pial, n = next to white matter, as 10_myelin.py
samples them), and per subject.
Writes <myelin-root>/reference_check_{group,depth,subject}.csv and reference_check.png.
Reads only.

Usage:
    cd $PROJECT_DIR/scripts
    source ganmat_env.sh
    Y=$(dirname "$(find $WORKSPACE -name 'MacaqueYerkes19_v1.2*32k_fs_LR*.surf.gii' -print -quit)")
    "$VENV_PY" 10c_reference_check.py --yerkes-dir "$Y"
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import sparse  # noqa: E402

PREFIX = "MacaqueYerkes19_v1.2"
HEMIS = ("lh", "rh")
HCP_CMAP = LinearSegmentedColormap.from_list("hcp_like", [
    (0.00, "#000000"), (0.12, "#3a1a46"), (0.30, "#8a87c6"), (0.45, "#9aa0c8"),
    (0.55, "#3ccf4f"), (0.68, "#c8e632"), (0.78, "#ffe040"), (0.88, "#ff9a1a"), (1.00, "#ff2a1a")])
VIEWS = {"lh lateral": ("lh", np.array([-1.0, 0, 0])), "rh lateral": ("rh", np.array([1.0, 0, 0])),
         "lh medial": ("lh", np.array([1.0, 0, 0])), "rh medial": ("rh", np.array([-1.0, 0, 0]))}


def yfile(d, kind, hemi=None):
    name = f"{PREFIX}.{hemi}.{kind}.32k_fs_LR.surf.gii" if hemi else f"{PREFIX}.{kind}.32k_fs_LR.dscalar.nii"
    p = os.path.join(d, name)
    if not os.path.exists(p):
        raise SystemExit(f"missing {p}")
    return p


def read_surf(p):
    g = nib.load(p)
    return (np.asarray(g.agg_data("NIFTI_INTENT_POINTSET"), float),
            np.asarray(g.agg_data("NIFTI_INTENT_TRIANGLE"), int))


def read_dscalar(p, n_vert=32492):
    c = nib.load(p)
    data = np.asarray(c.get_fdata())[0]
    out, mask = {}, {}
    for name, sl, bm in c.header.get_axis(1).iter_structures():
        h = "lh" if "LEFT" in name else "rh" if "RIGHT" in name else None
        if h:
            v = np.full(n_vert, np.nan)
            v[bm.vertex] = data[sl]
            m = np.zeros(n_vert, bool)
            m[bm.vertex] = True
            out[h], mask[h] = v, m
    return out, mask


def smoother(X, F, fwhm):
    n = len(X)
    A = sparse.coo_matrix((np.ones(6 * len(F)), (np.r_[F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]],
                                                 np.r_[F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])),
                          shape=(n, n)).tocsr()
    A.data[:] = 1.0
    e = np.linalg.norm(X[F[:, 0]] - X[F[:, 1]], axis=1)
    it = int(round((fwhm / 2.3548) ** 2 / (0.43 * float(np.mean(e ** 2)))))

    def smooth(v):  # same iteration as 10_myelin.py
        v = v.copy()
        for _ in range(it):
            ok = np.isfinite(v)
            num = A @ np.where(ok, v, 0) + np.where(ok, v, 0)
            den = A @ ok.astype(float) + ok
            v = np.where(ok, num / np.maximum(den, 1e-9), v)
        return v
    return smooth


def regress(y, X):
    """y ~ 1 + X on finite rows -> (residual + mean, R2)."""
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    D = np.c_[np.ones(ok.sum()), X[ok]]
    b, *_ = np.linalg.lstsq(D, y[ok], rcond=None)
    res = np.full_like(y, np.nan)
    res[ok] = y[ok] - D @ b + y[ok].mean()
    r2 = 1 - np.sum((y[ok] - D @ b) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2)
    return res, float(r2)


def r(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def render(ax, X, F, vals, d, vmin, vmax, cmap=HCP_CMAP):
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(-d, up)
    s2 = np.stack([X @ right, X @ up], 1)
    tri = X[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    shade = 0.35 + 0.65 * np.abs(nrm @ d)
    with np.errstate(invalid="ignore"):
        fv = np.nanmean(vals[F], axis=1)
    rgb = np.where(np.isfinite(fv)[:, None], cmap(np.clip((np.nan_to_num(fv) - vmin) / (vmax - vmin), 0, 1))[:, :3],
                   np.array([0.78, 0.78, 0.78]))
    o = np.argsort(tri.mean(1) @ d)
    ax.add_collection(PolyCollection(s2[F[o]], facecolors=np.clip(rgb[o] * shade[o, None], 0, 1),
                                     edgecolors="none", antialiased=False))
    ax.set_xlim(s2[:, 0].min(), s2[:, 0].max())
    ax.set_ylim(s2[:, 1].min(), s2[:, 1].max())
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    proj = os.environ.get("PROJECT_DIR", ".")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--myelin-root", default=os.path.join(proj, "derivatives", "myelin_ms", "final"))
    ap.add_argument("--yerkes-dir", required=True)
    ap.add_argument("--fwhm-mm", type=float, default=2.0)
    ap.add_argument("--wall-rings", type=int, default=2)
    ap.add_argument("--subjects", nargs="*", help="only these subjects (default: every profiles.npz)")
    ap.add_argument("--tag", default="", help="suffix of the output file names, e.g. _ucd")
    ap.add_argument("--compare-root", help="another myelin root already checked (its reference_check_subject.csv): "
                    "paired per-subject comparison on the common subjects")
    a = ap.parse_args()

    ref, ctx = read_dscalar(yfile(a.yerkes_dir, "MyelinMap_BC"))
    sulc, _ = read_dscalar(yfile(a.yerkes_dir, "sulc"))
    curv, _ = read_dscalar(yfile(a.yerkes_dir, "curvature"))
    geo = {h: read_surf(yfile(a.yerkes_dir, "midthickness", h[0].upper())) for h in HEMIS}
    disp = {h: read_surf(yfile(a.yerkes_dir, "very_inflated", h[0].upper())) for h in HEMIS}
    for h in HEMIS:  # as 10_myelin.py: drop vertex rings next to the medial wall
        F_ = geo[h][1]
        for _ in range(a.wall_rings):
            bad = np.zeros(len(ctx[h]), bool)
            bad[F_[(~ctx[h][F_]).any(1)].ravel()] = True
            ctx[h] &= ~bad
    sm = {h: smoother(*geo[h], a.fwhm_mm) for h in HEMIS}
    cat = lambda d: np.r_[d["lh"], d["rh"]]  # noqa: E731
    mask = lambda d: {h: np.where(ctx[h], d[h], np.nan) for h in HEMIS}  # noqa: E731
    smooth = lambda d: {h: sm[h](d[h]) for h in HEMIS}  # noqa: E731
    fold = np.c_[cat(mask(sulc)), cat(mask(curv))]
    yk = smooth(mask(ref))
    ykc, yk_r2 = regress(cat(yk), fold)

    subs = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(a.myelin_root, "*", "profiles.npz")))
    if a.subjects:
        subs = [x for x in subs if x in set(a.subjects)]
    if len(subs) < 3:
        raise SystemExit(f"fewer than 3 profiles.npz under {a.myelin_root}")
    meths = [m for m in ("real", "synthetic") if f"lh_{m}" in np.load(os.path.join(a.myelin_root, subs[0], "profiles.npz"))]
    print(f"{len(subs)} subjects, methods {meths}; Yerkes19 MyelinMap_BC folding R2 = {yk_r2:.3f}")

    nd = None
    acc = {m: None for m in meths}  # sum over subjects of normalised (depth, vertex) maps
    srows = []
    for s in subs:
        z = np.load(os.path.join(a.myelin_root, s, "profiles.npz"))
        for m in meths:
            P = {h: np.where(ctx[h][None], z[f"{h}_{m}"].astype(float), np.nan) for h in HEMIS}
            nd = P["lh"].shape[0]
            mu = np.nanmean(np.r_[P["lh"].mean(0), P["rh"].mean(0)])
            P = {h: P[h] / mu for h in HEMIS}
            acc[m] = P if acc[m] is None else {h: acc[m][h] + P[h] for h in HEMIS}
            v = smooth({h: P[h].mean(0) for h in HEMIS})
            vc, r2 = regress(cat(v), fold)
            srows.append({"subject": s, "method": m, "r_Yerkes19": r(cat(v), cat(yk)), "folding_R2": r2,
                          "r_Yerkes19_corrected": r(vc, ykc)})
    G = {m: {h: acc[m][h] / len(subs) for h in HEMIS} for m in meths}

    grows, drows = [], []
    gmap = {m: smooth({h: G[m][h].mean(0) for h in HEMIS}) for m in meths}
    gcor = {m: regress(cat(gmap[m]), fold) for m in meths}
    for m in meths:
        grows.append({"map": f"ours, {m} T2w (group mean)", "r_Yerkes19": r(cat(gmap[m]), cat(yk)),
                      "folding_R2": gcor[m][1], "r_Yerkes19_corrected": r(gcor[m][0], ykc),
                      "r_real": r(cat(gmap[m]), cat(gmap["real"])),
                      "r_real_corrected": r(gcor[m][0], gcor["real"][0])})
    grows.append({"map": "Yerkes19 MyelinMap_BC", "r_Yerkes19": 1.0, "folding_R2": yk_r2,
                  "r_Yerkes19_corrected": 1.0})
    for d in range(nd):
        for m in meths:
            v = smooth({h: G[m][h][d] for h in HEMIS})
            vc, r2 = regress(cat(v), fold)
            drows.append({"depth": d + 1, "method": m, "r_Yerkes19": r(cat(v), cat(yk)), "folding_R2": r2,
                          "r_Yerkes19_corrected": r(vc, ykc)})
    gdf, ddf, sdf = pd.DataFrame(grows), pd.DataFrame(drows), pd.DataFrame(srows)
    for name, df in (("group", gdf), ("depth", ddf), ("subject", sdf)):
        df.to_csv(os.path.join(a.myelin_root, f"reference_check_{name}{a.tag}.csv"), index=False, float_format="%.4f")

    with pd.option_context("display.width", 200, "display.precision", 3):
        print("\n== group-mean maps ==")
        print(gdf.to_string(index=False))
        print(f"\n== per cortical depth (1 = next to pial, {nd} = next to white matter), real T2w ==")
        print(ddf[ddf.method == "real"].drop(columns="method").to_string(index=False))
        print("\n== per subject (median [min, max]) ==")
        q = sdf.groupby("method")[["r_Yerkes19", "folding_R2", "r_Yerkes19_corrected"]]
        print(q.median().round(3).astype(str) + " [" + q.min().round(2).astype(str) + ", "
              + q.max().round(2).astype(str) + "]")

    # figure: our real group map, Yerkes19, our real map with folding regressed out
    half = len(geo["lh"][0])
    corr_real = {"lh": gcor["real"][0][:half], "rh": gcor["real"][0][half:]}
    rows = [(f"ours, real T2w\n{len(subs)} macaques", gmap["real"]),
            ("Yerkes19 MyelinMap_BC\n(published)", yk),
            ("ours, real T2w,\nsulc + curvature removed", corr_real)]
    fig, axes = plt.subplots(len(rows), 4, figsize=(15, 3.1 * len(rows) + 0.4))
    for i, (lab, vals) in enumerate(rows):
        lo, hi = np.nanpercentile(cat(vals), [2, 98])
        for c, (vn, (h, d)) in enumerate(VIEWS.items()):
            render(axes[i, c], *disp[h], vals[h], d, lo, hi)
            if i == 0:
                axes[i, c].set_title(vn)
        axes[i, 0].text(-0.08, 0.5, lab, transform=axes[i, 0].transAxes, rotation=90, ha="center", va="center",
                        fontsize=10)
    fig.suptitle("each row its own colour range (2nd-98th percentile), low = dark, high = red", fontsize=11)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.93, bottom=0.02, wspace=0.02, hspace=0.06)
    out = os.path.join(a.myelin_root, f"reference_check{a.tag}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    if a.compare_root:
        f = os.path.join(a.compare_root, "reference_check_subject.csv")
        if os.path.exists(f):
            old = pd.read_csv(f)
            m = sdf.merge(old, on=["subject", "method"], suffixes=("", "_other"))
            print(f"\n== paired, {m.subject.nunique()} common subjects: this root vs {a.compare_root} ==")
            for meth, g in m.groupby("method"):
                d = g["r_Yerkes19"] - g["r_Yerkes19_other"]
                print(f"   {meth:9s} r_Yerkes19 here {g['r_Yerkes19'].median():.3f}, other {g['r_Yerkes19_other'].median():.3f} "
                      f"(median); lower here in {int((d < 0).sum())}/{len(d)}; folding_R2 here "
                      f"{g['folding_R2'].median():.3f}, other {g['folding_R2_other'].median():.3f}")
        else:
            print(f"!! {f} missing: run this script on that root first")
    print(f"\n-> {a.myelin_root}/reference_check_*{a.tag}.csv, reference_check{a.tag}.png")


if __name__ == "__main__":
    main()
