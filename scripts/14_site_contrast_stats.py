#!/usr/bin/env python
"""14_site_contrast_stats.py — how do the sites differ in what the model sees?

Per subject of derivatives/prep_nbest (site from the raw T1w path in derivatives/nbest/inputs.tsv),
in the 0.3 mm model grid (the space the generator works in):
  raw resolution   t1_vox_mm, t2_vox_mm               (largest voxel edge of the raw images)
  segmentation     frac_csf / frac_gm / frac_wm       (FAST labels inside the brain mask)
  T1 contrast      t1_wm_gm_contrast = (WM-GM)/(WM+GM) on FAST labels
                   t1_cnr            = (WM-GM) / pooled SD   (labels eroded by 1 voxel)
                   t1_peak_ratio     = WM/GM peak ratio of the brain histogram above P20 (no labels needed)
  T2 contrast      t2_gm_wm_contrast, t2_cnr, t2_csf_over_gm   (sharedF T2w)
  noise            t1_snr, t2_snr = WM mean / noise SD (robust SD of the image minus its 1-voxel smoothing, in eroded WM)
  residual bias    t1_bias_cov, t2_bias_cov = CoV of the WM intensity after 3 mm smoothing
  T1 -> T2         t2_from_t1_r2 = R^2 of T2w predicted from T1w intensity alone (binned means)
Writes <out>/site_stats.csv (per subject), <out>/site_summary.csv (median and IQR per site)
and <out>/site_stats.png (one panel per measure, one column of dots per site).

Usage:
    source ganmat_env.sh
    "$VENV_PY" 14_site_contrast_stats.py
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

MEASURES = ["t1_vox_mm", "t2_vox_mm", "frac_csf", "frac_gm", "frac_wm",
            "t1_wm_gm_contrast", "t1_cnr", "t1_peak_ratio", "t1_snr", "t1_bias_cov",
            "t2_gm_wm_contrast", "t2_cnr", "t2_csf_over_gm", "t2_snr", "t2_bias_cov", "t2_from_t1_r2"]


def arr(p, dtype=np.float32):
    return np.asarray(nib.load(p).dataobj, dtype)


def site_of(path):
    m = re.search(r"site-([A-Za-z0-9]+(?:-[A-Za-z0-9]+)?)", path)
    if m:
        return m.group(1).lower()
    m = re.search(r"PRIME-DE_([A-Za-z0-9-]+)", path)
    return m.group(1).lower() if m else "unknown"


def robust_sd(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def peak_ratio(v):
    v = v[v > np.percentile(v, 20)]  # GM and WM peaks; leave the CSF tail out
    lo, hi = np.percentile(v, [0.5, 99.5])
    h, e = np.histogram(v, bins=200, range=(lo, hi))
    h = ndimage.gaussian_filter1d(h.astype(float), 3)
    pk, prop = find_peaks(h, prominence=0.02 * h.max())
    if len(pk) < 2:
        return float("nan")
    top = pk[np.argsort(prop["prominences"])[-2:]]
    c = (e[:-1] + e[1:]) / 2
    a, b = sorted(c[top])
    return float(b / a) if a > 0 else float("nan")


def r2_binned(t1, t2, bins=64):
    edges = np.unique(np.percentile(t1, np.linspace(0, 100, bins + 1)))
    idx = np.clip(np.searchsorted(edges, t1, side="right") - 1, 0, len(edges) - 2)
    means = np.bincount(idx, t2, minlength=len(edges) - 1) / np.maximum(np.bincount(idx, minlength=len(edges) - 1), 1)
    return float(1 - np.var(t2 - means[idx]) / np.var(t2))


def subject_stats(d, t1raw, t2raw):
    g = lambda f: os.path.join(d, "grid", f)  # noqa: E731
    t1, t2 = arr(g("T1w_grid.nii.gz")), arr(g("T2w_grid_sharedF.nii.gz"))
    lab = arr(g("T1w_grid_pveseg.nii.gz"), np.int16)
    brain = (arr(g("valid_grid.nii.gz")) > 0) & (lab > 0)
    vox = float(nib.load(g("T1w_grid.nii.gz")).header.get_zooms()[0])
    er = lambda m: ndimage.binary_erosion(m) & brain  # noqa: E731
    csf, gm, wm = (lab == 1) & brain, (lab == 2) & brain, (lab == 3) & brain
    ec, eg, ew = er(csf), er(gm), er(wm)
    r = {"t1_vox_mm": max(nib.load(t1raw).header.get_zooms()[:3]),
         "t2_vox_mm": max(nib.load(t2raw).header.get_zooms()[:3]),
         "frac_csf": csf.sum() / brain.sum(), "frac_gm": gm.sum() / brain.sum(), "frac_wm": wm.sum() / brain.sum()}
    for name, x in (("t1", t1), ("t2", t2)):
        mg, mw = x[eg].mean(), x[ew].mean()
        sd = np.sqrt((x[eg].var() + x[ew].var()) / 2)
        if name == "t1":
            r["t1_wm_gm_contrast"] = (mw - mg) / (mw + mg)
            r["t1_cnr"] = (mw - mg) / sd
            r["t1_peak_ratio"] = peak_ratio(x[brain])
        else:
            r["t2_gm_wm_contrast"] = (mg - mw) / (mg + mw)
            r["t2_cnr"] = (mg - mw) / sd
            r["t2_csf_over_gm"] = x[ec].mean() / mg if ec.any() else float("nan")
        hp = x - ndimage.gaussian_filter(x, 1.0)
        r[f"{name}_snr"] = mw / max(robust_sd(hp[ew]), 1e-9)
        w = ndimage.gaussian_filter(np.where(wm, x, 0), 3.0 / vox) / np.maximum(
            ndimage.gaussian_filter(wm.astype(np.float32), 3.0 / vox), 1e-3)
        r[f"{name}_bias_cov"] = float(w[ew].std() / w[ew].mean())
    r["t2_from_t1_r2"] = r2_binned(t1[brain], t2[brain])
    return {k: float(v) for k, v in r.items()}


def main():
    proj = os.environ.get("PROJECT_DIR", ".")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep-root", default=os.path.join(proj, "derivatives", "prep_nbest"))
    ap.add_argument("--inputs", default=os.path.join(proj, "derivatives", "nbest", "inputs.tsv"))
    ap.add_argument("--out", default=os.path.join(proj, "derivatives", "site_stats"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for line in open(a.inputs):
        if not line.strip():
            continue
        s, t1raw, t2raw = line.rstrip("\n").split("\t")
        d = os.path.join(a.prep_root, s)
        if not os.path.exists(os.path.join(d, "grid", "T2w_grid_sharedF.nii.gz")):
            print(f"{s}: not preprocessed (no grid/T2w_grid_sharedF.nii.gz), skipped")
            continue
        try:
            r = {"subject": s, "site": site_of(t1raw), **subject_stats(d, t1raw, t2raw)}
        except Exception as e:  # noqa: BLE001
            print(f"{s}: FAILED {type(e).__name__}: {e}")
            continue
        rows.append(r)
        print(f"{s:12s} {r['site']:14s} T1 contrast {r['t1_wm_gm_contrast']:.3f}  T1 CNR {r['t1_cnr']:.2f}  "
              f"T1 SNR {r['t1_snr']:.1f}  WM frac {r['frac_wm']:.2f}  T2 contrast {r['t2_gm_wm_contrast']:.3f}  "
              f"R2 {r['t2_from_t1_r2']:.2f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "site_stats.csv"), index=False, float_format="%.4f")
    q = lambda p: (lambda x: x.quantile(p))  # noqa: E731
    summ = df.groupby("site")[MEASURES].agg(["median", q(0.25), q(0.75)])
    summ.columns = [f"{m}_{s if isinstance(s, str) else ''}" for m, s in summ.columns]
    summ.columns = [c.replace("_<lambda_0>", "_q25").replace("_<lambda_1>", "_q75") for c in summ.columns]
    summ.insert(0, "n", df.groupby("site").size())
    summ.to_csv(os.path.join(a.out, "site_summary.csv"), float_format="%.4f")
    print("\nmedian per site:")
    print(df.groupby("site")[MEASURES].median().T.round(3).to_string())

    sites = sorted(df["site"].unique(), key=lambda x: (x != "ucdavis", x))
    n = len(MEASURES)
    fig, ax = plt.subplots(4, 4, figsize=(16, 14))
    for aa, m in zip(ax.ravel(), MEASURES):
        for i, st in enumerate(sites):
            v = df.loc[df.site == st, m].values
            aa.scatter(np.full(len(v), i) + np.random.default_rng(0).uniform(-0.12, 0.12, len(v)), v, s=18)
            if len(v):
                aa.hlines(np.median(v), i - 0.25, i + 0.25, color="k")
        aa.set_xticks(range(len(sites)))
        aa.set_xticklabels(sites, fontsize=8)
        aa.set_title(m, fontsize=10)
    for aa in ax.ravel()[n:]:
        aa.axis("off")
    fig.suptitle("Site differences in the model grid (nBEST preprocessing); black bar = median")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "site_stats.png"), dpi=90)
    print(f"\n-> {a.out}/site_stats.csv, site_summary.csv, site_stats.png")


if __name__ == "__main__":
    main()
