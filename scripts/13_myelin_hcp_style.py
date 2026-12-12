#!/usr/bin/env python
"""13_myelin_hcp_style.py — T1w/T2w myelin maps computed the way the literature does it
(Glasser & Van Essen 2011; HCP / HCP-NHP pipelines, Autio et al. 2020), on per-subject surfaces.

Surfaces: the MacaqueYerkes19 white and pial surfaces are carried into every subject's native
space through the existing registrations (Yerkes19 -> NMT from 11_yerkes_surface.py, NMT ->
subject from 04_preprocess.py). This is a template-warped approximation of the subject-specific
FreeSurfer surfaces used in the literature; all subjects share the 32k_fs_LR vertex
correspondence, so group averaging needs no further surface registration.

Myelin-style mapping, per subject, in native space (0.3 mm):
  * ribbon = voxels inside the subject's pial and outside its white surface, built SEPARATELY
    per hemisphere (prevents cross-hemisphere leakage across the medial wall)
  * each vertex takes its own hemisphere's ribbon voxels within one local cortical thickness
    (1-2.5 mm) of its mid-thickness point, Gaussian-weighted with FWHM --fwhm-vox-mm (2 mm, as Autio 2020)
  * within that neighbourhood, voxels deviating more than --outlier-sd weighted SDs are dropped
    (the +-1 SD outlier rule of Glasser & Van Essen 2011, applied locally)
  * each subject's map is divided by its own global cortical mean before group averaging
Ratio versions:
  real_hcp   raw T1w / raw T2w (no separate bias correction): the literature method
  real_n4    N4 T1w / N4 T2w (what 09-12 used), for comparison
  E3_rawT1   raw T1w / synthetic T2w (fine-tuned model of the subject's test fold)
  E3_n4T1    N4 T1w / synthetic T2w
  LUT        N4 T1w / LUT(T1w) (T1w-only control, LUT fitted on the fold's training subjects)
  zeroshot   N4 T1w / zero-shot synthetic T2w (if evaluated)

Usage:
    source ganmat_env.sh
    Y="$WORKSPACE/from_home/templates/fsaverage_LR32k"
    "$VENV_PY" 13_myelin_hcp_style.py --prepare --yerkes-dir "$Y"          # surfaces -> NMT (once)
    "$VENV_PY" 09_myelin.py --list-subs | xargs -P 4 -I{} "$VENV_PY" 13_myelin_hcp_style.py --yerkes-dir "$Y" --subs {}
    "$VENV_PY" 13_myelin_hcp_style.py --group --yerkes-dir "$Y"
"""
import argparse
import glob
import importlib.util
import json
import os
import subprocess
import sys
import time

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("yerkes11", os.path.join(HERE, "11_yerkes_surface.py"))
Y = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Y)
S = Y.S                      # 10_myelin_surface.py (rendering, mesh tools)
M, E2 = S.M, S.E2            # 09_myelin.py, 05_e2_zeroshot.py
plt = S.plt
VERSIONS = ["real_hcp", "real_n4", "E3_rawT1", "E3_n4T1", "LUT", "zeroshot"]
LABELS = {"real_hcp": "real T2w, raw T1w/T2w\n(literature method)", "real_n4": "real T2w, N4 T1w / N4 T2w",
          "E3_rawT1": "synthetic T2w,\nraw T1w / synthetic", "E3_n4T1": "synthetic T2w,\nN4 T1w / synthetic",
          "LUT": "T1w only (LUT)", "zeroshot": "zero-shot synthetic"}


def parse_args():
    env = os.environ.get
    proj = env("PROJECT_DIR", ".")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yerkes-dir", required=True)
    p.add_argument("--prepare", action="store_true", help="map the Yerkes19 surfaces into NMT space (once)")
    p.add_argument("--subs", nargs="*")
    p.add_argument("--group", action="store_true")
    p.add_argument("--prep-root", default=os.path.join(proj, "derivatives", "prep"))
    p.add_argument("--e3-root", default=os.path.join(proj, "derivatives", "e3"))
    p.add_argument("--out-root", default=os.path.join(proj, "derivatives", "myelin"))
    p.add_argument("--nmt-dir", default=env("NMT_DIR"))
    p.add_argument("--model-tag", default="official_long200")
    p.add_argument("--zeroshot-tag", default="zeroshot")
    p.add_argument("--splits")
    p.add_argument("--fwhm-vox-mm", type=float, default=2.0, help="Gaussian weighting of ribbon voxels (mm)")
    p.add_argument("--outlier-sd", type=float, default=1.0)
    p.add_argument("--radius-mm", type=float, nargs=2, default=[1.0, 2.5], help="clip of the thickness radius")
    p.add_argument("--eps", type=float, default=0.02)
    p.add_argument("--group-fwhm-mm", type=float, default=2.0)
    p.add_argument("--show", nargs="+", default=["real_hcp", "real_n4", "E3_n4T1", "LUT"])
    p.add_argument("--charm-level", type=int, default=5)
    p.add_argument("--force", action="store_true")
    # multi-site cross-validation (prep_nbest, e5/<tag>)
    p.add_argument("--synth-pattern", help="each subject's out-of-sample synthetic T2w, with {fold} and {sub}; "
                   "used for E3 (shared-field target: E3_n4T1 = N4 T1w / synthetic = raw T1w / raw T2w)")
    p.add_argument("--no-lut", action="store_true", help="leave out the T1w-only LUT control")
    p.add_argument("--reg-prefix", help="existing NMT->Yerkes19 registration (default <out-root>/yerkes19/nmt2yerkes_)")
    p.add_argument("--subjects", nargs="*", help="group stage: only these subjects")
    p.add_argument("--tag", default="", help="group stage: suffix of the output file names")
    return p.parse_args()


def splits_of(a):
    path = a.splits or (sorted(glob.glob(os.path.join(a.e3_root, "splits_*.json"))) or [None])[0]
    if not path:
        sys.exit(f"no split file in {a.e3_root}; did you `source ganmat_env.sh`?")
    return json.load(open(path))


def hcp_dir(a):
    d = os.path.join(a.out_root, "hcp_style")
    os.makedirs(d, exist_ok=True)
    return d


# ===================================================================== prepare
def prepare(a):
    reg = a.reg_prefix or os.path.join(a.out_root, "yerkes19", "nmt2yerkes_")
    if not os.path.exists(reg + "1Warp.nii.gz"):
        sys.exit(f"{reg}1Warp.nii.gz missing: give --reg-prefix (the validated old registration) or run 11_yerkes_surface.py")
    print(f"NMT <-> Yerkes19 registration: {reg}")
    out = os.path.join(hcp_dir(a), "yerkes_surfaces_in_NMT.npz")
    log = os.path.join(hcp_dir(a), "prepare.log")
    res = {}
    for h, H in (("lh", "L"), ("rh", "R")):
        w, F = Y.read_surf(Y.yfile(a.yerkes_dir, "white", H))
        p, _ = Y.read_surf(Y.yfile(a.yerkes_dir, "pial", H))
        both = Y.map_points(np.vstack([w, p]), reg, log)
        res[f"{h}_white"], res[f"{h}_pial"], res[f"{h}_F"] = both[:len(w)], both[len(w):], F
    np.savez_compressed(out, **res)
    print(f"Yerkes19 white/pial surfaces mapped to NMT space -> {out}")


# ===================================================================== subject
def points_nmt_to_native(X_ras, xfm, tmp_prefix, log):
    lps = X_ras * np.array([-1, -1, 1])
    fin, fout = tmp_prefix + "in.csv", tmp_prefix + "out.csv"
    pd.DataFrame({"x": lps[:, 0], "y": lps[:, 1], "z": lps[:, 2], "t": 0.0}).to_csv(fin, index=False)
    # same chain that warps native images into NMT space (pull NMT points into native space)
    Y.run(["antsApplyTransformsToPoints", "-d", 3, "-i", fin, "-o", fout,
           "-t", f"[{xfm}0GenericAffine.mat,1]", "-t", xfm + "1InverseWarp.nii.gz"], log)
    out = pd.read_csv(fout)[["x", "y", "z"]].values * np.array([-1, -1, 1])
    os.remove(fin)
    os.remove(fout)
    return out


def inside_surface(Xv, F, shape, k=8):
    """Closed mesh in voxel-index coordinates -> boolean 'inside' volume on the given grid.
    The mesh is rasterised on a grid padded to its own bounding box, so a surface that pokes out
    of the (cropped) image still closes and fills correctly."""
    lo = np.minimum(np.floor(Xv.min(0)).astype(int) - 3, 0)
    hi = np.maximum(np.ceil(Xv.max(0)).astype(int) + 4, np.array(shape))
    big = tuple(hi - lo)
    a_, b_, c_ = Xv[F[:, 0]] - lo, Xv[F[:, 1]] - lo, Xv[F[:, 2]] - lo
    shell = np.zeros(big, bool)
    for i in range(k + 1):
        for j in range(k + 1 - i):
            ijk = np.rint(a_ + (i / k) * (b_ - a_) + (j / k) * (c_ - a_)).astype(int)
            shell[tuple(ijk.T)] = True
    filled = ndimage.binary_erosion(ndimage.binary_fill_holes(ndimage.binary_dilation(shell)))
    return filled[tuple(slice(-l_, -l_ + s_) for l_, s_ in zip(lo, shape))]


def run_subject(sub, a, sp, surf_nmt):
    out = os.path.join(hcp_dir(a), sub)
    os.makedirs(out, exist_ok=True)
    res_path = os.path.join(out, "vertex_maps.npz")
    if os.path.exists(res_path) and not a.force:
        print(f"[{sub}] done already")
        return
    t0 = time.time()
    fold = next(i for i, f in enumerate(sp["folds"]) if sub in f["test"])
    prep = os.path.join(a.prep_root, sub)
    man = json.load(open(os.path.join(prep, "manifest.json")))
    xfm = os.path.join(prep, "xfm", "nmt2nat_")
    log = os.path.join(out, "subject.log")
    mimg, brain, sl, t2n4, t1n4 = E2.load_native(a.prep_root, sub)
    crop = lambda f: np.asarray(nib.load(f).dataobj, np.float32)[sl]  # noqa: E731
    fov = crop(os.path.join(prep, "native", "T2w_fov.nii.gz")) > 0
    t1raw = np.clip(crop(man["inputs"]["T1w"]), 0, None)
    t2raw = np.clip(crop(os.path.join(prep, "native", "T2w_on_T1w.nii.gz")), 0, None)
    aff = mimg.affine.copy()
    aff[:3, 3] = (mimg.affine @ np.r_[[s.start for s in sl], 1])[:3]
    inv = np.linalg.inv(aff)
    shape = brain.shape

    # T2w versions on one zero-preserving scale
    T2 = {"raw": M.zp(t2raw, brain), "n4": M.zp(t2n4, brain)}
    if a.synth_pattern:
        f = a.synth_pattern.format(fold=fold, sub=sub)
        if not os.path.exists(f):
            sys.exit(f"[{sub}] synthetic T2w missing: {f}")
        T2["E3"] = (crop(f) + 1.0) / 2.0
    else:
        for k, tag in (("E3", a.model_tag), ("zeroshot", a.zeroshot_tag)):
            f = os.path.join(a.e3_root, tag, f"fold{fold}", "eval", sub, M.SYNTH)
            if os.path.exists(f):
                T2[k] = (crop(f) + 1.0) / 2.0
    if not a.no_lut:
        T2["LUT"] = E2.lut_apply(M.get_lut(fold, sp["folds"][fold]["train"], a), E2.norm01(t1n4, brain)).astype(np.float32)
    T1 = {"raw": M.zp(t1raw, brain), "n4": M.zp(t1n4, brain)}
    combos = {"real_hcp": ("raw", "raw"), "real_n4": ("n4", "n4"), "E3_rawT1": ("raw", "E3"),
              "E3_n4T1": ("n4", "E3"), "LUT": ("n4", "LUT"), "zeroshot": ("n4", "zeroshot")}
    combos = {k: v for k, v in combos.items() if v[1] in T2}

    # Per-hemisphere ribbon and KD-tree so medial-wall vertices never sample the opposite hemisphere
    sigma = a.fwhm_vox_mm / 2.3548
    vox = lambda X: (inv[:3, :3] @ X.T).T + inv[:3, 3]  # noqa: E731
    result = {}
    total_ribbon_vox = 0
    eps_clip_counts = {k: 0 for k in T2}
    for h in ("lh", "rh"):
        w = points_nmt_to_native(surf_nmt[f"{h}_white"], xfm, os.path.join(out, f"_{h}_w_"), log)
        p = points_nmt_to_native(surf_nmt[f"{h}_pial"], xfm, os.path.join(out, f"_{h}_p_"), log)
        F = surf_nmt[f"{h}_F"]
        ribbon_h = inside_surface(vox(p), F, shape) & ~inside_surface(vox(w), F, shape) & brain & fov
        n_rib = int(ribbon_h.sum())
        total_ribbon_vox += n_rib
        mid = 0.5 * (w + p)
        rad = np.clip(np.linalg.norm(p - w, axis=1), *a.radius_mm)
        maps = {name: np.full(len(mid), np.nan, np.float32) for name in combos}
        nvox = np.zeros(len(mid), np.int32)

        if n_rib > 0:
            rib_idx = np.argwhere(ribbon_h)
            rib_xyz = (aff[:3, :3] @ rib_idx.T).T + aff[:3, 3]
            tree = cKDTree(rib_xyz)
            for k_t2, arr_t2 in T2.items():
                eps_clip_counts[k_t2] += int((arr_t2[ribbon_h] <= a.eps).sum())
            vals_vox = {}
            for name, (k1, k2) in combos.items():
                r = T1[k1][ribbon_h] / np.maximum(T2[k2][ribbon_h], a.eps)
                vals_vox[name] = r.astype(np.float32)

            for c0 in range(0, len(mid), 2000):
                c = slice(c0, min(c0 + 2000, len(mid)))
                lists = tree.query_ball_point(mid[c], r=rad[c])
                lens = np.array([len(l_) for l_ in lists])
                nvox[c] = lens
                if lens.sum() == 0:
                    continue
                flat = np.fromiter((i for l_ in lists for i in l_), dtype=np.int64, count=int(lens.sum()))
                gid = np.repeat(np.arange(len(lens)), lens)
                d2 = np.sum((rib_xyz[flat] - mid[c][gid]) ** 2, 1)
                wt = np.exp(-d2 / (2 * sigma ** 2))
                n = len(lens)
                for name, v in vals_vox.items():
                    x = v[flat]
                    sw = np.bincount(gid, wt, n)
                    mu = np.bincount(gid, wt * x, n) / np.maximum(sw, 1e-12)
                    sd = np.sqrt(np.bincount(gid, wt * (x - mu[gid]) ** 2, n) / np.maximum(sw, 1e-12))
                    keep = np.abs(x - mu[gid]) <= a.outlier_sd * np.maximum(sd[gid], 1e-9)
                    sk = np.bincount(gid, wt * keep, n)
                    m2 = np.bincount(gid, wt * x * keep, n) / np.maximum(sk, 1e-12)
                    m2[(lens == 0) | (sk <= 0)] = np.nan
                    maps[name][c] = m2

        for name, v in maps.items():
            result[f"{h}_{name}"] = v
        result[f"{h}_nvox"] = nvox
        result[f"{h}_thickness"] = np.linalg.norm(p - w, axis=1).astype(np.float32)

    np.savez_compressed(res_path, **result)
    clip_note = ""
    if total_ribbon_vox > 0:
        clipped = {k: round(v / total_ribbon_vox, 4) for k, v in eps_clip_counts.items() if v > 0}
        if clipped:
            clip_note = f", eps-clipped {clipped}"
    print(f"[{sub}] fold {fold}: ribbon {total_ribbon_vox} voxels (lh+rh separated), "
          f"median {int(np.median(result['lh_nvox']))} voxels/vertex, "
          f"median thickness {np.median(result['lh_thickness']):.2f} mm, versions {list(combos)}{clip_note} "
          f"({time.time() - t0:.0f} s)", flush=True)


# ===================================================================== group
def run_group(a, sp):
    hd = hcp_dir(a)
    subs = [s for s in sp["subjects"] if os.path.exists(os.path.join(hd, s, "vertex_maps.npz"))]
    if a.subjects:
        subs = [s for s in subs if s in set(a.subjects)]
    site_of = sp.get("site_of", {})
    T = a.tag
    if not subs:
        sys.exit("no subject finished; run the subject stage first")
    data = [dict(np.load(os.path.join(hd, s, "vertex_maps.npz"))) for s in subs]
    versions = [v for v in VERSIONS if all(f"lh_{v}" in d for d in data)]
    geo = {}
    for h, H in (("lh", "L"), ("rh", "R")):
        mX, F = Y.read_surf(Y.yfile(a.yerkes_dir, "midthickness", H))
        dX, _ = Y.read_surf(Y.yfile(a.yerkes_dir, "very_inflated", H))
        geo[h] = {"mid": mX, "disp": dX, "F": F, "A": S.adjacency(len(mX), F)}
    ref = {k: Y.read_dscalar(Y.yfile(a.yerkes_dir, k)) for k in ("MyelinMap_BC", "sulc", "curvature")}
    ctx = {h: np.isfinite(ref["MyelinMap_BC"][h]) for h in geo}
    n_it = {h: S.iters_for_fwhm(geo[h]["mid"], geo[h]["F"], a.group_fwhm_mm)[0] for h in geo}
    cat = lambda d: np.r_[d["lh"], d["rh"]]  # noqa: E731

    def subject_map(d, v):
        m = {h: np.where(ctx[h], d[f"{h}_{v}"].astype(float), np.nan) for h in geo}
        mean = np.nanmean(cat(m))
        return {h: m[h] / mean for h in geo}   # normalised to the subject's global mean (Glasser 2011)

    def smooth(m):
        return {h: S.smooth_values(geo[h]["A"], m[h], n_it[h]) for h in geo}

    indiv = {v: [smooth(subject_map(d, v)) for d in data] for v in versions}
    group = {v: {h: np.nanmean([x[h] for x in indiv[v]], 0) for h in geo} for v in versions}
    yk = smooth({h: np.where(ctx[h], ref["MyelinMap_BC"][h], np.nan) for h in geo})
    folding = np.c_[cat(ref["sulc"]), cat(ref["curvature"])]

    def wins(x):
        lo_, hi_ = np.percentile(x, [0.5, 99.5])
        return np.clip(x, lo_, hi_)

    def r(x, y):
        """Pearson r after winsorising both maps at the 0.5/99.5th percentiles: Yerkes19
        MyelinMap_BC has a handful of extreme vertices (up to 6x the median) that would otherwise
        dominate a vertex-wise Pearson correlation."""
        ok = np.isfinite(x) & np.isfinite(y)
        return float(np.corrcoef(wins(x[ok]), wins(y[ok]))[0, 1]) if ok.sum() > 10 else np.nan

    def rc(x, y):
        return r(S.regress_out(x, folding)[0], S.regress_out(y, folding)[0])

    # CHARM parcels at the vertices (NMT space)
    surf_nmt = dict(np.load(os.path.join(hd, "yerkes_surfaces_in_NMT.npz")))
    labs = None
    charm = sorted(glob.glob(os.path.join(a.nmt_dir, "**", "CHARM_in_NMT_v*_sym*.nii.gz"), recursive=True))
    if charm:
        cimg = nib.load(([c for c in charm if "_05mm" in c] or charm)[0])
        lab = np.asarray(cimg.dataobj)
        if lab.ndim > 3:
            lab = lab.reshape(lab.shape[:3] + (-1,))[..., a.charm_level - 1]
        lab = np.rint(lab).astype(np.int32)
        _, idx = ndimage.distance_transform_edt(lab == 0, return_indices=True)
        lab = lab[tuple(idx)]
        ci = np.linalg.inv(cimg.affine)
        vlab = {}
        for h in geo:
            mid = 0.5 * (surf_nmt[f"{h}_white"] + surf_nmt[f"{h}_pial"])
            ijk = np.clip(np.rint((ci[:3, :3] @ mid.T).T + ci[:3, 3]).astype(int), 0, np.array(lab.shape) - 1)
            vlab[h] = np.where(ctx[h], lab[tuple(ijk.T)], 0)
        L = cat(vlab)
        labs, cnt = np.unique(L[L > 0], return_counts=True)
        labs = labs[cnt >= 30]

    def parcel_means(m):
        x = cat(m)
        return np.array([np.nanmean(x[L == l_]) for l_ in labs])

    rows = []
    gref = group["real_hcp"]
    for v in versions:
        row = {"method": v, "r_vs_Yerkes19": r(cat(yk), cat(group[v])), "r_vs_Yerkes19_folding_corrected": rc(cat(yk), cat(group[v])),
               "r_vs_real_hcp": r(cat(gref), cat(group[v])), "r_vs_real_hcp_folding_corrected": rc(cat(gref), cat(group[v])),
               "folding_R2": S.regress_out(cat(group[v]), folding)[1],
               "indiv_r_vs_Yerkes19_mean": np.nanmean([r(cat(yk), cat(x)) for x in indiv[v]])}
        if labs is not None:
            row["parcel_r_vs_Yerkes19"] = r(parcel_means(yk), parcel_means(group[v]))
            row["parcel_r_vs_real_hcp"] = r(parcel_means(gref), parcel_means(group[v]))
        rows.append(row)
    grp = pd.DataFrame(rows)
    grp.to_csv(os.path.join(hd, f"hcp_style_group_stats{T}.csv"), index=False, float_format="%.4f")

    # per subject: each version vs the same subject's literature-method real map
    srows = []
    for i, s in enumerate(subs):
        base = cat(indiv["real_hcp"][i])
        for v in versions:
            if v == "real_hcp":
                continue
            x = cat(indiv[v][i])
            srows.append({"subject": s, "site": site_of.get(s, ""), "method": v, "r_vs_own_real_hcp": r(base, x),
                          "r_vs_Yerkes19": r(cat(yk), x),
                          "r_vs_own_real_hcp_folding_corrected": rc(base, x),
                          "parcel_r_vs_own_real_hcp": r(parcel_means(indiv["real_hcp"][i]), parcel_means(indiv[v][i]))
                          if labs is not None else np.nan})
    sub = pd.DataFrame(srows)
    yrows = [{"subject": s, "site": site_of.get(s, ""), "method": v, "r_vs_Yerkes19": r(cat(yk), cat(indiv[v][i])),
              "folding_R2": S.regress_out(cat(indiv[v][i]), folding)[1]}
             for i, s in enumerate(subs) for v in versions]
    ydf = pd.DataFrame(yrows)
    sub.to_csv(os.path.join(hd, f"hcp_style_subject_stats{T}.csv"), index=False, float_format="%.4f")
    ydf.to_csv(os.path.join(hd, f"hcp_style_subject_vs_yerkes{T}.csv"), index=False, float_format="%.4f")

    # ---------------- figures (very inflated Yerkes19 surface)
    views = ("lh_lateral", "rh_lateral", "lh_medial", "rh_medial")
    disp = {h: (geo[h]["disp"], geo[h]["F"]) for h in geo}

    def grid(rows_, title, path, bars):
        fig, axes = plt.subplots(len(rows_), 4, figsize=(16, 3.3 * len(rows_)), squeeze=False)
        for i, (lab_, m, lo, hi, cm) in enumerate(rows_):
            for c, view in enumerate(views):
                h, d = S.VIEWS[view]
                S.render(axes[i, c], disp[h][0], disp[h][1], m[h], d, lo, hi, cm)
                if i == 0:
                    axes[i, c].set_title(view.replace("_", " "), fontsize=11)
            axes[i, 0].text(-0.08, 0.5, lab_, transform=axes[i, 0].transAxes, rotation=90, ha="center",
                            va="center", fontsize=9)
        fig.suptitle(title, fontsize=12)
        fig.subplots_adjust(left=0.05, right=0.99, top=0.93, bottom=0.07, wspace=0.02, hspace=0.06)
        for j, (lo, hi, cm, cl) in enumerate(bars):
            cax = fig.add_axes([0.12 + 0.45 * j, 0.03, 0.3, 0.01])
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(lo, hi), cmap=cm), cax=cax, orientation="horizontal")
            cb.set_label(cl, fontsize=9)
        fig.savefig(path, dpi=130)
        plt.close(fig)

    G = grp.set_index("method")
    show = [v for v in a.show if v in versions]
    lo, hi = np.nanpercentile(cat(gref), [2, 98])
    ylo, yhi = np.nanpercentile(cat(yk), [2, 98])
    lab = lambda v: LABELS.get(v, v) + f"\nr = {G.loc[v, 'r_vs_Yerkes19']:.2f} vs Yerkes19"  # noqa: E731
    grid([(lab(v), group[v], lo, hi, S.HCP_CMAP) for v in show] +
         [("Yerkes19 MyelinMap_BC\n(independent reference)", yk, ylo, yhi, S.HCP_CMAP)],
         f"T1w/T2w myelin maps, literature-style surface mapping, {len(subs)} macaques "
         "(our rows share one colour range; reference has its own)", os.path.join(hd, f"hcp_style_compare{T}.png"),
         [(lo, hi, S.HCP_CMAP, "T1w/T2w / subject mean"), (ylo, yhi, S.HCP_CMAP, "Yerkes19 MyelinMap_BC")])
    diffs = [v for v in ("E3_n4T1", "E3_rawT1", "LUT") if v in versions]
    span = 0 if not diffs else max(np.nanpercentile(np.abs(cat(group[v]) - cat(gref)), 98) for v in diffs)
    if diffs:
        grid([(LABELS.get(v, v) + "\nminus real (literature)", {h: group[v][h] - gref[h] for h in geo}, -span, span,
               plt.cm.RdBu_r) for v in diffs], "Difference from the literature-method real-T2w map",
             os.path.join(hd, f"hcp_style_difference{T}.png"), [(-span, span, plt.cm.RdBu_r, "blue too low, red too high")])
    from matplotlib.gridspec import GridSpec
    for v in [x for x in ("real_hcp", "E3_n4T1", "E3_rawT1") if x in versions]:
        fig = plt.figure(figsize=(9, 7.6))
        gs = GridSpec(2, 2, figure=fig, left=0.02, right=0.98, top=0.9, bottom=0.12, wspace=0.02, hspace=0.04)
        S.hcp_panel(fig, gs, {h: {"infl": disp[h][0], "F": disp[h][1]} for h in geo}, group[v], lo, hi,
                    f"T1w/T2w myelin map, {LABELS.get(v, v).replace(chr(10), ' ')}\n{len(subs)} macaques")
        cax = fig.add_axes([0.25, 0.06, 0.5, 0.025])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=S.HCP_CMAP), cax=cax, orientation="horizontal", ticks=[0, 1])
        cb.ax.set_xticklabels(["Low", "High"])
        fig.savefig(os.path.join(hd, f"hcp_style_{v}{T}.png"), dpi=150)
        plt.close(fig)

    with pd.option_context("display.width", 230, "display.precision", 3, "display.max_columns", 20):
        print(f"\n== group maps ({len(subs)} subjects) ==")
        print(grp.to_string(index=False))
        if len(sub):
            print("\n== individual maps vs the same subject's literature-method real map (mean over subjects) ==")
            print(sub.groupby("method").mean(numeric_only=True).to_string())
        if site_of:
            print("\n== per site: individual maps vs Yerkes19 (mean over subjects) ==")
            print(ydf.pivot_table(index="site", columns="method", values="r_vs_Yerkes19", aggfunc="mean")
                  .assign(n=ydf[ydf.method == versions[0]].groupby("site").size()).to_string())
    print(f"\ntables and figures in {hd}")


def main():
    a = parse_args()
    sp = splits_of(a)
    if a.prepare:
        prepare(a)
        return
    if a.group:
        run_group(a, sp)
        return
    path = os.path.join(hcp_dir(a), "yerkes_surfaces_in_NMT.npz")
    if not os.path.exists(path):
        sys.exit("run with --prepare first")
    surf_nmt = dict(np.load(path))
    for sub in a.subs or [x for f in sp["folds"] for x in f["test"]]:
        run_subject(sub, a, sp, surf_nmt)


if __name__ == "__main__":
    main()
