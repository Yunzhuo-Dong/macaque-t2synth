#!/usr/bin/env python
"""11_yerkes_surface.py — group T1w/T2w maps on the MacaqueYerkes19 v1.2 32k_fs_LR surfaces
(the HCP-style macaque template, Donahue et al. 2016), with its HCP-pipeline group myelin map
(MyelinMap_BC) as an independent reference.

Steps
  1  rasterise the Yerkes19 white and pial surfaces into a cortical-ribbon volume (0.5 mm)
  2  register the NMT v2 cortical ribbon (GM_cortical_mask) to it with ANTs
     (rigid, affine, SyN; mean squares on smoothed ribbons; centre-of-mass initialisation)
  3  for every Yerkes19 vertex, points at 5 depths between white and pial (0.25 ... 0.75) are
     mapped into NMT space (antsApplyTransformsToPoints) and the group maps of
     10_myelin_surface.py's subject stage (myelin-style ms_* files) are read there
     (normalised: sum of ratio / sum of coverage over subjects and depths)
  4  smoothing on the midthickness surface (--fwhm-mm), medial wall from the CIFTI file
  5  statistics: vertex r with the real-T2w map (raw and with the template's sulc + curvature
     regressed out); r of every map with the Yerkes19 MyelinMap_BC; CHARM parcel means
  6  figures on the very inflated surface: per-method HCP-style panels, comparison grid incl.
     the Yerkes19 reference, difference maps, parcellated maps, registration QC

Prerequisite: 10_myelin_surface.py --subs ... has produced <out-root>/sub-*/ms_*_nmt.nii.gz.

Usage:
    source ganmat_env.sh
    "$VENV_PY" 11_yerkes_surface.py --yerkes-dir /path/to/fsaverage_LR32k
"""
import argparse
import glob
import importlib.util
import json
import os
import subprocess
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("surf10", os.path.join(HERE, "10_myelin_surface.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
plt = S.plt
PREFIX = "MacaqueYerkes19_v1.2"
S.LABEL.update({"realRaw": "real T2w, raw T1w/T2w\n(no separate N4, HCP-like)",
                "realWMN4": "real T2w, WM-only N4"})


def parse_args():
    env = os.environ.get
    proj = env("PROJECT_DIR", ".")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yerkes-dir", required=True, help="folder with MacaqueYerkes19_v1.2.*.32k_fs_LR files")
    p.add_argument("--out-root", default=os.path.join(proj, "derivatives", "myelin"))
    p.add_argument("--nmt-dir", default=env("NMT_DIR"))
    p.add_argument("--e3-root", default=os.path.join(proj, "derivatives", "e3"))
    p.add_argument("--splits")
    p.add_argument("--methods", nargs="+", default=["real", "E3", "LUT", "zeroshot"])
    p.add_argument("--show", nargs="+", default=["real", "E3", "LUT"], help="rows of the comparison figures")
    p.add_argument("--min-coverage", type=float, default=0.3)
    p.add_argument("--fwhm-mm", type=float, default=1.5)
    p.add_argument("--charm-level", type=int, default=5)
    p.add_argument("--min-parcel-vertices", type=int, default=30)
    p.add_argument("--display-surface", default="very_inflated", choices=["inflated", "very_inflated", "midthickness"])
    p.add_argument("--syn-iters", default="100x70x30")
    p.add_argument("--force-reg", action="store_true")
    p.add_argument("--threads", default=os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "8"))
    return p.parse_args()


# ============================================================ Yerkes19 files
def yfile(d, kind, hemi=None):
    name = f"{PREFIX}.{hemi}.{kind}.32k_fs_LR.surf.gii" if hemi else f"{PREFIX}.{kind}.32k_fs_LR.dscalar.nii"
    path = os.path.join(d, name)
    if not os.path.exists(path):
        sys.exit(f"missing {path}")
    return path


def read_surf(path):
    g = nib.load(path)
    return (np.asarray(g.agg_data("NIFTI_INTENT_POINTSET"), float),
            np.asarray(g.agg_data("NIFTI_INTENT_TRIANGLE"), int))


def read_dscalar(path, n_vert=32492):
    """CIFTI dscalar (first map) -> {hemi: full 32k vector, NaN on the medial wall}."""
    c = nib.load(path)
    data = np.asarray(c.get_fdata())[0]
    out = {}
    for name, sl, bm in c.header.get_axis(1).iter_structures():
        h = "lh" if "LEFT" in name else "rh" if "RIGHT" in name else None
        if h:
            v = np.full(n_vert, np.nan)
            v[bm.vertex] = data[sl]
            out[h] = v
    return out


# ============================================================ rasterisation
def rasterise(surfs, step=0.25, out_step=0.5, margin=3.0):
    """surfs: {hemi: (white X, pial X, F)} -> ribbon-fraction image (out_step mm) and its affine."""
    allx = np.vstack([s[1] for s in surfs.values()])
    lo, hi = allx.min(0) - margin, allx.max(0) + margin
    shape = np.ceil((hi - lo) / step).astype(int)
    k = 6
    bary = np.array([(i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)])

    def inside(X, F):
        a, b, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
        pts = (a[:, None] + bary[None, :, :1] * (b - a)[:, None] + bary[None, :, 1:] * (c - a)[:, None]).reshape(-1, 3)
        ijk = np.clip(np.floor((pts - lo) / step).astype(int), 0, shape - 1)
        shell = np.zeros(shape, bool)
        shell[tuple(ijk.T)] = True
        filled = ndimage.binary_fill_holes(ndimage.binary_dilation(shell))  # dilation closes pinholes
        return ndimage.binary_erosion(filled)  # undo the dilation
    rib = np.zeros(shape, np.float32)
    for wX, pX, F in surfs.values():
        rib += (inside(pX, F) & ~inside(wX, F)).astype(np.float32)
    f = int(round(out_step / step))
    shp = (shape // f) * f
    rib = rib[:shp[0], :shp[1], :shp[2]].reshape(shp[0] // f, f, shp[1] // f, f, shp[2] // f, f).mean((1, 3, 5))
    aff = np.diag([out_step] * 3 + [1.0])
    aff[:3, 3] = lo + out_step / 2.0 - step / 2.0
    return np.clip(rib, 0, 1), aff


# ============================================================ registration
def run(cmd, log):
    with open(log, "a") as fh:
        fh.write("\n$ " + " ".join(map(str, cmd)) + "\n")
        fh.flush()
        r = subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(f"command failed, see {log}")


def register(fixed, moving, prefix, a, log):
    env_threads = {"ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": str(a.threads)}
    os.environ.update(env_threads)
    lin = ["-c", "[1000x500x250,1e-7,10]", "-f", "4x2x1", "-s", "2x1x0vox"]
    run(["antsRegistration", "-d", 3, "-v", 1, "--float", 1, "-o", f"[{prefix},{prefix}Warped.nii.gz]",
         "-n", "Linear", "-r", f"[{fixed},{moving},1]",
         "-t", "Rigid[0.1]", "-m", f"MeanSquares[{fixed},{moving},1]", *lin,
         "-t", "Affine[0.1]", "-m", f"MeanSquares[{fixed},{moving},1]", *lin,
         "-t", "SyN[0.1,3,0]", "-m", f"MeanSquares[{fixed},{moving},1]",
         "-c", f"[{a.syn_iters},1e-7,10]", "-f", "4x2x1", "-s", "2x1x0vox"], log)


def map_points(X_ras, prefix, log):
    """Yerkes19 (fixed) RAS points -> NMT (moving) RAS points with the forward transform chain."""
    tmp_in, tmp_out = prefix + "pts_in.csv", prefix + "pts_out.csv"
    lps = X_ras * np.array([-1, -1, 1])
    pd.DataFrame({"x": lps[:, 0], "y": lps[:, 1], "z": lps[:, 2], "t": 0.0}).to_csv(tmp_in, index=False)
    run(["antsApplyTransformsToPoints", "-d", 3, "-i", tmp_in, "-o", tmp_out,
         "-t", prefix + "1Warp.nii.gz", "-t", prefix + "0GenericAffine.mat"], log)
    out = pd.read_csv(tmp_out)[["x", "y", "z"]].values * np.array([-1, -1, 1])
    os.remove(tmp_in)
    os.remove(tmp_out)
    return out


# ============================================================ main
def main():
    a = parse_args()
    ydir = a.yerkes_dir
    wdir = os.path.join(a.out_root, "yerkes19")
    os.makedirs(wdir, exist_ok=True)
    log = os.path.join(wdir, "registration.log")
    hemis = {"lh": "L", "rh": "R"}
    geo = {}
    for h, H in hemis.items():
        wX, F = read_surf(yfile(ydir, "white", H))
        pX, _ = read_surf(yfile(ydir, "pial", H))
        mX, _ = read_surf(yfile(ydir, "midthickness", H))
        dX, _ = read_surf(yfile(ydir, a.display_surface, H))
        geo[h] = {"white": wX, "pial": pX, "mid": mX, "disp": dX, "F": F}
    ref = {"myelin": read_dscalar(yfile(ydir, "MyelinMap_BC")),
           "sulc": read_dscalar(yfile(ydir, "sulc")), "curv": read_dscalar(yfile(ydir, "curvature"))}
    cortex = {h: np.isfinite(ref["myelin"][h]) for h in hemis}

    # ---- 1-2: ribbons and registration
    fixed = os.path.join(wdir, "yerkes19_ribbon.nii.gz")
    moving = os.path.join(wdir, "nmt_ribbon.nii.gz")
    prefix = os.path.join(wdir, "nmt2yerkes_")
    if a.force_reg or not os.path.exists(prefix + "1Warp.nii.gz"):
        rib, aff = rasterise({h: (geo[h]["white"], geo[h]["pial"], geo[h]["F"]) for h in hemis})
        nib.save(nib.Nifti1Image(ndimage.gaussian_filter(rib, 0.7).astype(np.float32), aff), fixed)
        gm = S.nmt_res_file(a.nmt_dir, "_GM_cortical_mask")
        g = nib.load(gm)
        nib.save(nib.Nifti1Image(ndimage.gaussian_filter(np.asarray(g.dataobj, np.float32), 0.7), g.affine), moving)
        print("registering NMT cortical ribbon -> Yerkes19 ribbon (a few minutes) ...", flush=True)
        register(fixed, moving, prefix, a, log)
    # QC: Dice of the two ribbons after registration
    fimg, wimg = nib.load(fixed), nib.load(prefix + "Warped.nii.gz")
    fa, wa = np.asarray(fimg.dataobj) > 0.3, np.asarray(wimg.dataobj) > 0.3
    dice = float(2 * (fa & wa).sum() / max(1, fa.sum() + wa.sum()))
    print(f"ribbon Dice after registration: {dice:.3f}")

    # ---- 3: map vertices at 5 depths into NMT space
    depths = (0.25, 0.375, 0.5, 0.625, 0.75)
    cache = os.path.join(wdir, "vertex_points_in_NMT.npz")
    if a.force_reg or not os.path.exists(cache):
        pts = {}
        for h in hemis:
            P = np.vstack([geo[h]["white"] + t * (geo[h]["pial"] - geo[h]["white"]) for t in depths])
            pts[h] = map_points(P, prefix, log).reshape(len(depths), -1, 3)
        np.savez_compressed(cache, **pts)
    pts = dict(np.load(cache))

    # ---- group sums / coverage in NMT space (from 10_myelin_surface.py subject outputs)
    splits = a.splits or (sorted(glob.glob(os.path.join(a.e3_root, "splits_*.json"))) or [None])[0]
    subs = json.load(open(splits))["subjects"] if splits else []
    fmt = lambda s_, kind, m: os.path.join(a.out_root, s_, f"ms_{kind}_{m}_nmt.nii.gz")  # noqa: E731
    subs = [s_ for s_ in subs if os.path.exists(fmt(s_, "mask", "real"))] or sorted(
        os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(a.out_root, "sub-*", "ms_mask_real_nmt.nii.gz")))
    if not subs:
        sys.exit("no ms_* subject maps; run 10_myelin_surface.py --subs ... first")
    methods = [m for m in a.methods if all(os.path.exists(fmt(s_, "ratio", m)) for s_ in subs)]
    gimg = nib.load(fmt(subs[0], "mask", "real"))
    vals = {m: {} for m in methods}
    for m in methods:
        cov = np.zeros(gimg.shape, np.float32)
        tot = np.zeros(gimg.shape, np.float32)
        for s_ in subs:
            cov += np.asarray(nib.load(fmt(s_, "mask", m)).dataobj, np.float32)
            tot += np.asarray(nib.load(fmt(s_, "ratio", m)).dataobj, np.float32)
        cov /= len(subs)
        tot /= len(subs)
        for h in hemis:
            c = np.stack([S.sample(cov, gimg, pts[h][k]) for k in range(len(depths))]).sum(0)
            t = np.stack([S.sample(tot, gimg, pts[h][k]) for k in range(len(depths))]).sum(0)
            v = t / np.maximum(c, 1e-6)
            v[(c / len(depths) < a.min_coverage) | ~cortex[h]] = np.nan
            vals[m][h] = v
    print(f"group maps of {len(subs)} subjects sampled at {len(depths)} depths: {', '.join(methods)}")
    covered = np.mean(np.r_[np.isfinite(vals["real"]["lh"])[cortex["lh"]], np.isfinite(vals["real"]["rh"])[cortex["rh"]]])
    print(f"cortical vertices with data: {covered:.1%}")

    # ---- 4: smoothing on midthickness (reference map smoothed identically)
    adj = {h: S.adjacency(len(geo[h]["mid"]), geo[h]["F"]) for h in hemis}
    n_it = {h: S.iters_for_fwhm(geo[h]["mid"], geo[h]["F"], a.fwhm_mm)[0] for h in hemis}
    for m in methods:
        for h in hemis:
            vals[m][h] = S.smooth_values(adj[h], vals[m][h], n_it[h])
    yk = {h: np.where(cortex[h], ref["myelin"][h], np.nan) for h in hemis}
    yk_s = {h: S.smooth_values(adj[h], yk[h], n_it[h]) for h in hemis}

    # ---- 5: statistics
    cat = lambda d: np.r_[d["lh"], d["rh"]]  # noqa: E731
    folding = np.c_[cat(ref["sulc"]), cat(ref["curv"])]

    def r(x, y):
        ok = np.isfinite(x) & np.isfinite(y)
        return float(np.corrcoef(x[ok], y[ok])[0, 1])
    corr = {m: S.regress_out(cat(vals[m]), folding)[0] for m in methods}
    ykc = S.regress_out(cat(yk_s), folding)[0]
    rows = []
    for m in methods:
        rows.append({"method": m,
                     "r_vs_real_raw": r(cat(vals["real"]), cat(vals[m])),
                     "r_vs_real_folding_corrected": r(corr["real"], corr[m]),
                     "r_vs_Yerkes19_raw": r(cat(yk_s), cat(vals[m])),
                     "r_vs_Yerkes19_folding_corrected": r(ykc, corr[m]),
                     "folding_R2": S.regress_out(cat(vals[m]), folding)[1]})
    rows.append({"method": "Yerkes19 MyelinMap_BC (reference)", "folding_R2": S.regress_out(cat(yk_s), folding)[1]})
    st = pd.DataFrame(rows)

    # CHARM parcels at the vertices (label of the nearest labelled voxel at the mid depth)
    charm = sorted(f for f in glob.glob(os.path.join(a.nmt_dir, "**", "CHARM_in_NMT_v*_sym*.nii.gz"), recursive=True))
    par = None
    if charm:
        cimg = nib.load(([c for c in charm if "_05mm" in c] or charm)[0])
        lab = np.asarray(cimg.dataobj)
        if lab.ndim > 3:
            lab = lab.reshape(lab.shape[:3] + (-1,))[..., a.charm_level - 1]
        lab = np.rint(lab).astype(np.int32)
        _, idx = ndimage.distance_transform_edt(lab == 0, return_indices=True)
        lab = lab[tuple(idx)]
        inv = np.linalg.inv(cimg.affine)
        vlab = {}
        for h in hemis:
            ijk = np.clip(np.rint((inv[:3, :3] @ pts[h][2].T).T + inv[:3, 3]).astype(int), 0, np.array(lab.shape) - 1)
            vlab[h] = np.where(cortex[h], lab[tuple(ijk.T)], 0)
        L = cat(vlab)
        labs, counts = np.unique(L[L > 0], return_counts=True)
        labs = labs[counts >= a.min_parcel_vertices]
        pm = {m: np.array([np.nanmean(cat(vals[m])[L == l]) for l in labs]) for m in methods}
        pm["Yerkes19"] = np.array([np.nanmean(cat(yk_s)[L == l]) for l in labs])
        par = pd.DataFrame([{"method": m, "n_parcels": len(labs), "parcel_r_vs_real": r(pm["real"], pm[m]),
                             "parcel_r_vs_Yerkes19": r(pm["Yerkes19"], pm[m])} for m in methods])
        st = st.merge(par, on="method", how="left")
    st.to_csv(os.path.join(wdir, "yerkes19_stats.csv"), index=False, float_format="%.4f")

    # ---- 6: figures
    views = ("lh_lateral", "rh_lateral", "lh_medial", "rh_medial")
    disp = {h: {"infl": geo[h]["disp"], "F": geo[h]["F"]} for h in hemis}

    def grid(rows_, title, path, bars):
        fig, axes = plt.subplots(len(rows_), 4, figsize=(16, 3.3 * len(rows_)), squeeze=False)
        for i, (lab_, v, lo, hi, cm) in enumerate(rows_):
            for c, view in enumerate(views):
                h, d = S.VIEWS[view]
                S.render(axes[i, c], disp[h]["infl"], disp[h]["F"], v[h], d, lo, hi, cm)
                if i == 0:
                    axes[i, c].set_title(view.replace("_", " "), fontsize=11)
            axes[i, 0].text(-0.08, 0.5, lab_, transform=axes[i, 0].transAxes, rotation=90, ha="center",
                            va="center", fontsize=10)
        fig.suptitle(title, fontsize=12)
        fig.subplots_adjust(left=0.05, right=0.99, top=0.92, bottom=0.08, wspace=0.02, hspace=0.06)
        for j, (lo, hi, cm, lab_) in enumerate(bars):
            cax = fig.add_axes([0.12 + 0.45 * j, 0.035, 0.3, 0.012])
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(lo, hi), cmap=cm), cax=cax,
                              orientation="horizontal")
            cb.set_label(lab_, fontsize=9)
        fig.savefig(path, dpi=130)
        plt.close(fig)

    lo, hi = np.nanpercentile(cat(vals["real"]), [2, 98])
    ylo, yhi = np.nanpercentile(cat(yk_s), [2, 98])
    S_ = st.set_index("method")
    lab = lambda m: S.LABEL.get(m, m) + ("" if m == "real" else  # noqa: E731
                                           f"\nr = {S_.loc[m, 'r_vs_real_raw']:.2f} vs real")
    show = [m for m in a.show if m in methods]
    grid([(lab(m), vals[m], lo, hi, S.HCP_CMAP) for m in show] +
         [("Yerkes19 MyelinMap_BC\n(HCP pipeline, other animals)", yk_s, ylo, yhi, S.HCP_CMAP)],
         f"Group T1w/T2w maps on the Yerkes19 macaque surface ({len(subs)} macaques); "
         "last row: independent reference (own colour range)",
         os.path.join(wdir, "yerkes19_myelin_compare.png"),
         [(lo, hi, S.HCP_CMAP, "T1w/T2w (ours)"), (ylo, yhi, S.HCP_CMAP, "Yerkes19 MyelinMap_BC")])
    diffs = [m for m in ("E3", "LUT") if m in methods]
    span = max(np.nanpercentile(np.abs(cat(vals[m]) - cat(vals["real"])), 98) for m in diffs)
    grid([(f"{S.LABEL.get(m, m)}\nminus real", {h: vals[m][h] - vals["real"][h] for h in hemis}, -span, span,
           plt.cm.RdBu_r) for m in diffs], "Difference from the real-T2w map",
         os.path.join(wdir, "yerkes19_myelin_difference.png"), [(-span, span, plt.cm.RdBu_r, "blue too low, red too high")])
    if par is not None:
        pv = {}
        for m in list(pm):
            d_ = dict(zip(labs.tolist(), pm[m]))
            pv[m] = {h: np.array([d_.get(int(l), np.nan) for l in vlab[h]], float) for h in hemis}
        span_p = max(np.nanmax(np.abs(pm[m] - pm["real"])) for m in diffs)
        prow = [(f"{S.LABEL.get(m, m)}" + ("" if m == "real" else f"\nparcel r = {S_.loc[m, 'parcel_r_vs_real']:.2f}"),
                 pv[m], *np.nanpercentile(pm["real"], [2, 98]), S.HCP_CMAP) for m in show]
        prow += [(f"{S.LABEL.get(m, m)}\nminus real", {h: pv[m][h] - pv["real"][h] for h in hemis}, -span_p, span_p,
                  plt.cm.RdBu_r) for m in diffs]
        plo, phi = np.nanpercentile(pm["real"], [2, 98])
        grid(prow, f"Parcellated group T1w/T2w (CHARM level {a.charm_level}, {len(labs)} parcels) on Yerkes19",
             os.path.join(wdir, "yerkes19_myelin_parcellated.png"),
             [(plo, phi, S.HCP_CMAP, "parcel mean T1w/T2w"), (-span_p, span_p, plt.cm.RdBu_r, "difference")])
    for m in show:
        from matplotlib.gridspec import GridSpec
        fig = plt.figure(figsize=(9, 7.6))
        gs = GridSpec(2, 2, figure=fig, left=0.02, right=0.98, top=0.9, bottom=0.12, wspace=0.02, hspace=0.04)
        S.hcp_panel(fig, gs, disp, vals[m], lo, hi, f"T1w/T2w myelin map, {S.LABEL.get(m, m)}\n{len(subs)} macaques")
        cax = fig.add_axes([0.25, 0.06, 0.5, 0.025])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=S.HCP_CMAP), cax=cax, orientation="horizontal", ticks=[0, 1])
        cb.ax.set_xticklabels(["Low", "High"])
        fig.savefig(os.path.join(wdir, f"yerkes19_myelin_{m}.png"), dpi=150)
        plt.close(fig)
    # registration QC: ribbons overlaid
    fi, wi = np.asarray(fimg.dataobj), np.asarray(wimg.dataobj)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for k, ax in enumerate(axes):
        c = fi.shape[k] // 2
        sl = [slice(None)] * 3
        sl[k] = c
        ax.imshow(fi[tuple(sl)].T, origin="lower", cmap="gray")
        ax.contour(wi[tuple(sl)].T, levels=[0.3], colors="r", linewidths=0.6)
        ax.axis("off")
    fig.suptitle(f"Registration QC: Yerkes19 ribbon (grey) vs warped NMT ribbon (red), Dice {dice:.2f}")
    fig.savefig(os.path.join(wdir, "yerkes19_registration_qc.png"), dpi=110)
    plt.close(fig)

    with pd.option_context("display.width", 220, "display.precision", 3):
        print(st.to_string(index=False))
    print(f"figures and tables in {wdir}")


if __name__ == "__main__":
    main()
