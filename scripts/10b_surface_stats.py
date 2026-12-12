#!/usr/bin/env python
"""10b_surface_stats.py — quantitative comparison of surface T1w/T2w maps (after 10_myelin_surface.py).

1. Group level, at several spatial scales (surface smoothing FWHM): vertex-wise r with the
   real-T2w map (raw and with sulcal depth + curvature regressed out) and RMS difference.
   Larger FWHM suppresses the fine folding pattern and keeps the large-scale (areal) pattern.
2. Subject level: every subject's own maps sampled on the same surface; per subject, r with
   that subject's real-T2w map (folding regressed out) and RMS difference, for each method;
   paired Wilcoxon tests of the fine-tuned model against the T1w-only LUT.
3. Parcellated maps: CHARM parcels (NMT v2) projected to the surface vertices; each parcel is
   shown with its mean T1w/T2w (HCP-style parcellated map), and the across-parcel r with the
   real-T2w map is reported. This isolates the areal (between-parcel) pattern, which is only a
   small share of the vertex-wise variance.

Inputs: <out-root>/surface/surface_{lh,rh}.npz and <out-root>/sub-*/ms_{ratio,mask}_*_nmt.nii.gz.
Outputs: <out-root>/surface/surface_stats_group.csv, surface_stats_subject.csv (+ printed tables).

Usage:
    source ganmat_env.sh
    "$VENV_PY" 10b_surface_stats.py
"""
import argparse
import glob
import importlib.util
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("surf10", os.path.join(HERE, "10_myelin_surface.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out-root", default=os.path.join(os.environ.get("PROJECT_DIR", "."), "derivatives", "myelin"))
ap.add_argument("--fwhm", type=float, nargs="+", default=[0.0, 3.0, 6.0],
                help="extra smoothing on top of the saved maps (mm); 0 = as displayed")
ap.add_argument("--subject-fwhm", type=float, default=3.0, help="smoothing of individual maps (mm)")
ap.add_argument("--min-coverage", type=float, default=0.5)
ap.add_argument("--methods", nargs="+", default=["E3", "LUT", "zeroshot"])
ap.add_argument("--nmt-dir", default=os.environ.get("NMT_DIR"))
ap.add_argument("--charm-level", type=int, default=5)
ap.add_argument("--min-parcel-vertices", type=int, default=30)
a = ap.parse_args()

sdir = os.path.join(a.out_root, "surface")
surf = {h: dict(np.load(os.path.join(sdir, f"surface_{h}.npz"))) for h in ("lh", "rh")}
methods = [m for m in a.methods if f"val_{m}" in surf["lh"]]
adj = {h: S.adjacency(len(surf[h]["X"]), surf[h]["F"]) for h in surf}
folding = np.r_[np.c_[surf["lh"]["sulc"], surf["lh"]["curv"]], np.c_[surf["rh"]["sulc"], surf["rh"]["curv"]]]


def smooth(vals, fwhm):
    out = {}
    for h in surf:
        n, _ = S.iters_for_fwhm(surf[h]["X"], surf[h]["F"], fwhm) if fwhm > 0 else (0, 0)
        out[h] = S.smooth_values(adj[h], vals[h], n)
    return out


def cat(d):
    return np.r_[d["lh"], d["rh"]]


def compare(real, other):
    x, y = cat(real), cat(other)
    xc, _ = S.regress_out(x, folding)
    yc, _ = S.regress_out(y, folding)
    ok = np.isfinite(x) & np.isfinite(y)
    okc = np.isfinite(xc) & np.isfinite(yc)
    return {"r_raw": float(np.corrcoef(x[ok], y[ok])[0, 1]),
            "r_folding_corrected": float(np.corrcoef(xc[okc], yc[okc])[0, 1]),
            "rms_diff": float(np.sqrt(np.mean((y[ok] - x[ok]) ** 2)))}


# ----------------------------------------------------------------- group level
rows = []
for fw in a.fwhm:
    real = smooth({h: surf[h]["val_real"] for h in surf}, fw)
    for m in methods:
        rows.append({"fwhm_extra_mm": fw, "method": m,
                     **compare(real, smooth({h: surf[h][f"val_{m}"] for h in surf}, fw))})
grp = pd.DataFrame(rows)
grp.to_csv(os.path.join(sdir, "surface_stats_group.csv"), index=False, float_format="%.4f")

# --------------------------------------------------------------- subject level
subs = sorted(os.path.basename(os.path.dirname(f))
              for f in glob.glob(os.path.join(a.out_root, "sub-*", "ms_mask_real_nmt.nii.gz")))
srows = []
for s in subs:
    def load(kind, m):
        return os.path.join(a.out_root, s, f"ms_{kind}_{m}_nmt.nii.gz")
    have = ["real"] + [m for m in methods if os.path.exists(load("ratio", m))]
    img = nib.load(load("mask", "real"))
    maps = {}
    for m in have:
        r = np.asarray(nib.load(load("ratio", m)).dataobj, np.float32)
        k = np.asarray(nib.load(load("mask", m)).dataobj, np.float32)
        v = {}
        for h in surf:
            c = S.sample(k, img, surf[h]["X"])
            x = S.sample(r, img, surf[h]["X"]) / np.maximum(c, 1e-6)
            x[c < a.min_coverage] = np.nan
            v[h] = x
        maps[m] = smooth(v, a.subject_fwhm)
    for m in have[1:]:
        srows.append({"subject": s, "method": m, **compare(maps["real"], maps[m])})
    print(f"  {s}: " + ", ".join(f"{r['method']} r_fc {r['r_folding_corrected']:.3f}"
                                  for r in srows if r["subject"] == s), flush=True)
sub = pd.DataFrame(srows)
sub.to_csv(os.path.join(sdir, "surface_stats_subject.csv"), index=False, float_format="%.4f")

# ------------------------------------------------------------- parcellated maps
from scipy import ndimage  # noqa: E402

charm = [f for f in glob.glob(os.path.join(a.nmt_dir or "", "**", "CHARM_in_NMT_v*_sym.nii.gz"), recursive=True)
         if "_05mm" not in os.path.basename(f)]
charm = charm or glob.glob(os.path.join(a.nmt_dir or "", "**", "CHARM_in_NMT_v*_sym*.nii.gz"), recursive=True)
par = None
if charm:
    cimg = nib.load(sorted(charm)[0])
    lab = np.asarray(cimg.dataobj)
    if lab.ndim > 3:
        lab = lab.reshape(lab.shape[:3] + (-1,))[..., a.charm_level - 1]
    lab = np.rint(lab).astype(np.int32)
    # every voxel gets the label of its nearest labelled voxel (mid-surface vertices may sit on unlabelled voxels)
    _, idx = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    lab = lab[tuple(idx)]
    inv = np.linalg.inv(cimg.affine)
    vlab = {}
    for h in surf:
        ijk = np.rint((inv[:3, :3] @ surf[h]["X"].T).T + inv[:3, 3]).astype(int)
        ijk = np.clip(ijk, 0, np.array(lab.shape) - 1)
        vlab[h] = lab[tuple(ijk.T)]
        vlab[h][~np.isfinite(surf[h]["val_real"])] = 0  # medial wall / no data
    labs, counts = np.unique(cat(vlab), return_counts=True)
    labs = labs[(labs > 0) & (counts >= a.min_parcel_vertices)]
    pm = {}
    for m in ["real"] + methods:
        v = cat({h: surf[h][f"val_{m}"] for h in surf})
        L = cat(vlab)
        pm[m] = np.array([np.nanmean(v[L == l]) for l in labs])
    par = pd.DataFrame([{"method": m, "n_parcels": len(labs),
                         "parcel_r": float(np.corrcoef(pm["real"], pm[m])[0, 1]),
                         "parcel_rms_diff": float(np.sqrt(np.mean((pm[m] - pm["real"]) ** 2)))} for m in methods])
    par.to_csv(os.path.join(sdir, "surface_stats_parcels.csv"), index=False, float_format="%.4f")
    # figure: real / each method / difference, parcel means painted on the inflated surface
    pv = {m: {h: np.where(vlab[h] > 0, 0.0, np.nan) for h in surf} for m in pm}
    for m in pm:
        lut = dict(zip(labs.tolist(), pm[m]))
        for h in surf:
            pv[m][h] = np.array([lut.get(int(l), np.nan) for l in vlab[h]], float)
    lo, hi = np.nanpercentile(pm["real"], [2, 98])
    span = max(np.max(np.abs(pm[m] - pm["real"])) for m in methods)
    show = [m for m in ("E3", "LUT") if m in methods]
    rows = [("real T2w", pv["real"], lo, hi, S.HCP_CMAP)]
    rows += [(f"{S.LABEL.get(m, m)}\nparcel r = {par.set_index('method').loc[m, 'parcel_r']:.2f}", pv[m], lo, hi,
              S.HCP_CMAP) for m in show]
    rows += [(f"{S.LABEL.get(m, m)}\nminus real", {h: pv[m][h] - pv["real"][h] for h in surf}, -span, span,
              S.plt.cm.RdBu_r) for m in show]
    fig, axes = S.plt.subplots(len(rows), 4, figsize=(16, 3.4 * len(rows)), squeeze=False)
    for r, (lab_, v, vlo, vhi, cm) in enumerate(rows):
        for c, view in enumerate(("lh_lateral", "rh_lateral", "lh_medial", "rh_medial")):
            h, d = S.VIEWS[view]
            S.render(axes[r, c], surf[h]["infl"], surf[h]["F"], v[h], d, vlo, vhi, cm)
            if r == 0:
                axes[r, c].set_title(view.replace("_", " "), fontsize=11)
        axes[r, 0].text(-0.08, 0.5, lab_, transform=axes[r, 0].transAxes, rotation=90, ha="center",
                        va="center", fontsize=10)
    fig.suptitle(f"Parcellated group T1w/T2w maps (CHARM level {a.charm_level}, {len(labs)} parcels); "
                 "rows 1-3 share one colour range, difference rows another", fontsize=12)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.93, bottom=0.07, wspace=0.02, hspace=0.08)
    for i, (vlo, vhi, cm, cl) in enumerate(((lo, hi, S.HCP_CMAP, "parcel mean T1w/T2w"),
                                            (-span, span, S.plt.cm.RdBu_r, "difference (blue too low, red too high)"))):
        cax = fig.add_axes([0.12 + 0.45 * i, 0.03, 0.3, 0.01])
        cb = fig.colorbar(S.plt.cm.ScalarMappable(norm=S.plt.Normalize(vlo, vhi), cmap=cm), cax=cax,
                          orientation="horizontal")
        cb.set_label(cl, fontsize=9)
    fig.savefig(os.path.join(sdir, "myelin_surface_parcellated.png"), dpi=130)
    S.plt.close(fig)
else:
    print("CHARM atlas not found under --nmt-dir: parcellated maps skipped")

with pd.option_context("display.width", 200, "display.precision", 3):
    if par is not None:
        print("\n== parcellated group maps vs real-T2w (areal pattern only) ==")
        print(par.to_string(index=False))
    print("\n== group-average maps vs real-T2w map, by extra smoothing ==")
    print(grp.to_string(index=False))
    if len(sub):
        print(f"\n== individual maps vs the same subject's real-T2w map (n = {sub.subject.nunique()}, "
              f"FWHM {a.subject_fwhm} mm) ==")
        print(sub.groupby("method")[["r_raw", "r_folding_corrected", "rms_diff"]].agg(["mean", "std"]).to_string())
        if {"E3", "LUT"} <= set(sub.method):
            A_ = sub[sub.method == "E3"].set_index("subject")
            B_ = sub[sub.method == "LUT"].set_index("subject")
            c = A_.index.intersection(B_.index)
            print("\n== fine-tuned (E3) vs T1w-only (LUT), paired over subjects ==")
            for met, hb in (("r_raw", True), ("r_folding_corrected", True), ("rms_diff", False)):
                x, y = A_.loc[c, met].values, B_.loc[c, met].values
                w = int(((x > y) if hb else (x < y)).sum())
                p = wilcoxon(x, y).pvalue if len(c) >= 5 else float("nan")
                print(f"  {met:20s} E3 {x.mean():.3f}  LUT {y.mean():.3f}  E3 better in {w}/{len(c)}  p = {p:.2g}")
print(f"\ntables: {sdir}/surface_stats_group.csv, surface_stats_subject.csv, surface_stats_parcels.csv; "
      f"figure: {sdir}/myelin_surface_parcellated.png")
