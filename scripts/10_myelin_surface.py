#!/usr/bin/env python
"""10_myelin_surface.py — HCP-style cortical-surface figures of group T1w/T2w maps (macaque).

Stage 1, per subject (--subs; CPU): the T1w/T2w ratio maps of 09_myelin.py (real, E3, LUT and,
  if evaluated, zero-shot T2w) are computed as there and sampled "myelin-style" (after Glasser &
  Van Essen 2011): only voxels at mid cortical depth (--depth-band, default 0.2-0.8 of the
  pial->WM distance) are kept, which removes most CSF and white-matter partial volume, and voxels
  deviating more than --outlier-sd local SDs from a Gaussian neighbourhood mean (--outlier-mm) are
  rejected, separately for each map (each map is treated as if it were the only one available).
  Ratio x mask and mask are warped to the NMT v2 template (inverse SyN).
Stage 2, group (--group): maps are averaged across subjects inside the cortex (normalised
  convolution: sum of ratio / sum of cortex coverage), sampled at the vertices of a mid-cortical
  surface, smoothed on the mesh (--fwhm-mm) and rendered on an inflated version of that surface in
  lateral and medial views, with an HCP-like palette.
  Diagnostics: sulcal depth and mean curvature of the folded surface; R^2 of each map explained by them (how
  much of the map is folding pattern); vertex-wise r with the real-T2w map both raw and after
  regressing sulcal depth and curvature out of every map ("folding-corrected"); difference maps vs real T2w.

Surfaces: GIFTI surfaces of the NMT v2 download are used when found under $NMT_DIR (or given with
  --surf-lh/--surf-rh); otherwise a mid-cortical surface (relative depth 0.5) is extracted from the
  NMT segmentation with marching cubes. Inflation = Laplacian smoothing of vertex positions.

Prerequisite: 09_myelin.py has run for the subjects (it writes the native cortex/segmentation/
CHARM masks reused here) and the synthetic T2w of 08_eval_cv.py exist.

Usage:
    source ganmat_env.sh
    "$VENV_PY" 09_myelin.py --list-subs | xargs -P 4 -I{} "$VENV_PY" 10_myelin_surface.py --subs {}
    "$VENV_PY" 10_myelin_surface.py --group
"""
import argparse
import glob
import warnings
import importlib.util
import json
import os
import re
import subprocess
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage, sparse

warnings.filterwarnings("ignore", message="Mean of empty slice")

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("myelin09", os.path.join(HERE, "09_myelin.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
E2, P = M.E2, M.P
plt = P.plt
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# HCP-like "videen" palette: black - purple - lavender - green - yellow - orange - red
HCP_CMAP = LinearSegmentedColormap.from_list("hcp_like", [
    (0.00, "#000000"), (0.12, "#3a1a46"), (0.30, "#8a87c6"), (0.45, "#9aa0c8"),
    (0.55, "#3ccf4f"), (0.68, "#c8e632"), (0.78, "#ffe040"), (0.88, "#ff9a1a"), (1.00, "#ff2a1a")])
LABEL = {"real": "real T2w", "E3": "synthetic T2w (fine-tuned)", "LUT": "T1w only (LUT)",
         "zeroshot": "synthetic T2w (zero-shot)"}


def parse_args():
    proj = os.environ.get("PROJECT_DIR", ".")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subs", nargs="*")
    p.add_argument("--group", action="store_true")
    p.add_argument("--prep-root", default=os.path.join(proj, "derivatives", "prep"))
    p.add_argument("--e3-root", default=os.path.join(proj, "derivatives", "e3"))
    p.add_argument("--out-root", default=os.path.join(proj, "derivatives", "myelin"))
    p.add_argument("--nmt-dir", default=os.environ.get("NMT_DIR"))
    p.add_argument("--model-tag", default="official_long200")
    p.add_argument("--zeroshot-tag", default="zeroshot")
    p.add_argument("--splits")
    p.add_argument("--eps", type=float, default=0.02)
    p.add_argument("--surf-lh", help="GIFTI mid-cortical surface, left hemisphere (NMT space)")
    p.add_argument("--surf-rh", help="GIFTI mid-cortical surface, right hemisphere (NMT space)")
    p.add_argument("--min-coverage", type=float, default=0.3, help="min. share of subjects with cortex at a vertex")
    p.add_argument("--depth-band", type=float, nargs=2, default=[0.2, 0.8],
                   help="relative cortical depths kept (0 pial, 1 WM)")
    p.add_argument("--outlier-mm", type=float, default=1.0, help="Gaussian SD of the outlier neighbourhood (mm)")
    p.add_argument("--outlier-sd", type=float, default=2.0, help="reject voxels beyond this many local SDs")
    p.add_argument("--fwhm-mm", type=float, default=1.5, help="smoothing on the surface (graph diffusion), mm")
    p.add_argument("--inflate-iter", type=int, default=300)
    p.add_argument("--methods", nargs="+", default=["real", "E3", "LUT"])
    p.add_argument("--force", action="store_true")
    return p.parse_args()


# ================================================================== subject stage
def run_subject(sub, a, sp, ref_nmt):
    fold = next(i for i, f in enumerate(sp["folds"]) if sub in f["test"])
    out = os.path.join(a.out_root, sub)
    done = os.path.join(out, "ms_mask_real_nmt.nii.gz")
    if os.path.exists(done) and not a.force:
        print(f"[{sub}] done already")
        return
    need = [os.path.join(out, f) for f in ("cortex_prob.nii.gz", "nmtseg.nii.gz", "charm.nii.gz")]
    if not all(os.path.exists(f) for f in need):
        sys.exit(f"[{sub}] run 09_myelin.py for this subject first (missing {need})")
    prep = os.path.join(a.prep_root, sub)
    xfm = os.path.join(prep, "xfm", "nmt2nat_")

    # ratio maps exactly as in 09_myelin.py
    mimg, brain, sl, t2, t1 = E2.load_native(a.prep_root, sub)
    crop = lambda f, dt=np.float32: np.asarray(nib.load(f).dataobj, dtype=dt)[sl]  # noqa: E731
    seg, charm = crop(need[1], np.int16), crop(need[2], np.int32)
    wm = brain & (seg == 4)
    cortex = brain & (crop(need[0]) > 0.5) & ~wm & (charm > 0)
    t1s = M.zp(t1, brain)
    T2 = {"real": M.zp(t2, brain)}
    for k, tag in (("E3", a.model_tag), ("zeroshot", a.zeroshot_tag)):
        f = os.path.join(a.e3_root, tag, f"fold{fold}", "eval", sub, M.SYNTH)
        if os.path.exists(f):
            T2[k] = (crop(f) + 1.0) / 2.0
    T2["LUT"] = E2.lut_apply(M.get_lut(fold, sp["folds"][fold]["train"], a), E2.norm01(t1, brain)).astype(np.float32)

    aff = mimg.affine.copy()
    aff[:3, 3] = (mimg.affine @ np.r_[[s.start for s in sl], 1])[:3]
    tmp = os.path.join(out, "_surf_tmp")
    os.makedirs(tmp, exist_ok=True)

    def to_nmt(arr, name, interp="Linear"):
        src = os.path.join(tmp, name + "_native.nii.gz")
        nib.save(nib.Nifti1Image(np.asarray(arr, np.float32), aff), src)
        subprocess.run(["antsApplyTransforms", "-d", "3", "-i", src, "-r", ref_nmt, "-n", interp,
                        "-o", os.path.join(out, name + "_nmt.nii.gz"),
                        "-t", f"[{xfm}0GenericAffine.mat,1]", "-t", xfm + "1InverseWarp.nii.gz"],
                       check=True, capture_output=True)
        os.remove(src)

    zooms = tuple(float(z) for z in mimg.header.get_zooms()[:3])
    ribbon = mid_depth_ribbon(brain, seg, cortex, zooms, a.depth_band)
    kept = {}
    for k, v in T2.items():
        r = np.where(cortex, t1s / np.maximum(v, a.eps), 0).astype(np.float32)
        r = r / float(np.median(r[cortex]))
        keep = reject_outliers(r, ribbon, a.outlier_mm / np.array(zooms), a.outlier_sd)
        kept[k] = round(float(keep.sum() / max(cortex.sum(), 1)), 3)
        to_nmt(np.where(keep, r, 0), f"ms_ratio_{k}")
        to_nmt(keep.astype(np.float32), f"ms_mask_{k}")
    os.rmdir(tmp)
    print(f"[{sub}] myelin-style maps -> NMT; share of cortex voxels kept: {kept}", flush=True)


def mid_depth_ribbon(brain, seg, cortex, zooms, band):
    """Cortex voxels at relative depth band[0]..band[1] (0 = pial/CSF side, 1 = white matter)."""
    wm = brain & (seg == 4)
    outside = (~brain) | (seg == 1)
    d_out = ndimage.distance_transform_edt(~outside, sampling=zooms)
    d_wm = ndimage.distance_transform_edt(~wm, sampling=zooms)
    depth = d_out / np.maximum(d_out + d_wm, 1e-6)
    return cortex & (depth >= band[0]) & (depth <= band[1])


def reject_outliers(r, ribbon, sigma_vox, n_sd):
    """Keep ribbon voxels within n_sd local SDs of the local mean (normalised Gaussian convolution)."""
    w = ribbon.astype(np.float32)
    g = lambda x: ndimage.gaussian_filter(x, sigma_vox, truncate=3.0)  # noqa: E731
    den = np.maximum(g(w), 1e-6)
    mu = g(r * w) / den
    sd = np.sqrt(np.maximum(g(r * r * w) / den - mu ** 2, 0))
    return ribbon & (np.abs(r - mu) <= n_sd * np.maximum(sd, 1e-6))


# ===================================================================== mesh utils
def adjacency(n, faces):
    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    A = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    return A


def smooth_values(A, v, iters):
    v = v.copy()
    for _ in range(iters):
        ok = np.isfinite(v)
        num = A @ np.where(ok, v, 0) + np.where(ok, v, 0)
        den = A @ ok.astype(float) + ok
        new = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
        v = np.where(ok, new, v)  # vertices without data stay empty (medial wall)
    return v


def iters_for_fwhm(X, F, fwhm_mm):
    """Iterations of 1-ring averaging (self + neighbours) giving roughly the requested FWHM:
    each iteration adds a variance of about 0.43 * mean squared edge length (deg ~ 6)."""
    e = np.concatenate([np.linalg.norm(X[F[:, i]] - X[F[:, (i + 1) % 3]], axis=1) for i in range(3)])
    sigma = fwhm_mm / 2.3548
    return max(0, int(round(sigma ** 2 / (0.43 * float(np.mean(e ** 2)))))), float(np.mean(e))


def vertex_normals(X, F):
    fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])  # area-weighted
    n = np.zeros_like(X)
    for i in range(3):
        np.add.at(n, F[:, i], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    if np.mean(np.sum(n * (X - X.mean(0)), 1)) < 0:  # point outwards
        n = -n
    return n


def mean_curvature(A, X, F):
    """Umbrella-operator curvature along the outward normal: > 0 on gyral crowns, < 0 in sulci."""
    deg = np.asarray(A.sum(1)).ravel()
    lap = (A @ X) / np.maximum(deg, 1)[:, None] - X
    return -np.sum(lap * vertex_normals(X, F), 1)


def sulcal_depth(A, X, F, iters=150):
    """FreeSurfer-like 'sulc': displacement along the outward normal from a smoothed copy of the
    surface (> 0 on gyral crowns, < 0 in sulcal fundi)."""
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
    Y = X.copy()
    for _ in range(iters):
        Y = Y + 0.5 * ((A @ Y) / deg - Y)
    return np.sum((X - Y) * vertex_normals(X, F), 1)


def regress_out(v, C):
    """Residual of v after a linear fit on the columns of C (finite vertices), mean kept; also R^2."""
    C = np.atleast_2d(C.T).T if C.ndim == 1 else C
    ok = np.isfinite(v) & np.all(np.isfinite(C), 1)
    D = np.c_[np.ones(ok.sum()), C[ok]]
    beta = np.linalg.lstsq(D, v[ok], rcond=None)[0]
    out = np.full_like(v, np.nan)
    out[ok] = v[ok] - D[:, 1:] @ beta[1:]
    r2 = 1 - np.var(v[ok] - D @ beta) / max(np.var(v[ok]), 1e-12)
    return out, float(r2)


def inflate(A, X, iters, lam=0.5):
    deg = np.asarray(A.sum(1)).ravel()
    Y = X.copy()
    ext0 = np.ptp(X, 0)
    for _ in range(iters):
        Y = Y + lam * ((A @ Y) / np.maximum(deg, 1)[:, None] - Y)
    c = Y.mean(0)
    return c + (Y - c) * (ext0 / np.maximum(np.ptp(Y, 0), 1e-9))  # keep the original extent


def read_gifti(path):
    g = nib.load(path)
    return (np.asarray(g.agg_data("NIFTI_INTENT_POINTSET"), float),
            np.asarray(g.agg_data("NIFTI_INTENT_TRIANGLE"), int))


def find_gifti(nmt_dir):
    files = glob.glob(os.path.join(nmt_dir or "", "**", "*.gii"), recursive=True)
    hemi = {"lh": r"(^|[._-])(lh|l|left)([._-]|$)", "rh": r"(^|[._-])(rh|r|right)([._-]|$)"}
    found = {}
    for h, pat in hemi.items():
        cand = [f for f in files if re.search(pat, os.path.basename(f).lower())]
        mid = [f for f in cand if "mid" in os.path.basename(f).lower() and "inflat" not in os.path.basename(f).lower()]
        if mid:
            found[h] = sorted(mid, key=len)[0]
    return found


def nmt_res_file(nmt_dir, suffix):
    """NMT file with this suffix, preferring the 0.5 mm version."""
    files = glob.glob(os.path.join(nmt_dir, "**", "*.nii.gz"), recursive=True)
    for pat in (rf"^NMT_v[\d.]+_sym_05mm{suffix}\.nii\.gz$", rf"^NMT_v[\d.]+_sym{suffix}\.nii\.gz$"):
        hit = sorted(f for f in files if re.match(pat, os.path.basename(f)))
        if hit:
            return hit[0]
    sys.exit(f"NMT file *{suffix}.nii.gz not found under {nmt_dir}")


def mc_surfaces(seg_path, gm_path, mask_path):
    """Mid-cortical surface (relative depth 0.5) from the NMT segmentation, split into hemispheres."""
    from skimage import measure
    simg = nib.load(seg_path)
    seg = np.asarray(simg.dataobj).astype(int)
    gm = np.asarray(nib.load(gm_path).dataobj) > 0
    brain = np.asarray(nib.load(mask_path).dataobj) > 0
    if gm.shape != seg.shape:
        sys.exit("NMT segmentation and cortical GM mask have different grids")
    z = tuple(float(v) for v in simg.header.get_zooms()[:3])
    wm = brain & (seg == 4)
    outside = (~brain) | (seg == 1)
    d_out = ndimage.distance_transform_edt(~outside, sampling=z)
    d_wm = ndimage.distance_transform_edt(~wm, sampling=z)
    f = np.where(wm, 1.0, np.where(outside, 0.0, d_out / np.maximum(d_out + d_wm, 1e-6)))
    f = np.where(gm | wm | outside, f, 1.0)  # non-cortical brain (deep GM) on the WM side
    verts, faces, _, _ = measure.marching_cubes(ndimage.gaussian_filter(f, 0.7), 0.5, spacing=z)
    world = (simg.affine[:3, :3] @ (verts / np.array(z)).T).T + simg.affine[:3, 3]
    mid_x = float((simg.affine @ np.r_[(np.array(seg.shape) - 1) / 2.0, 1])[0])
    cx = world[brain[tuple(np.clip(np.rint(verts / np.array(z)).astype(int).T, 0, np.array(seg.shape)[:, None] - 1))]]
    mid_x = float(np.median(cx[:, 0])) if len(cx) else mid_x
    out = {}
    for h, side in (("lh", world[:, 0] < mid_x), ("rh", world[:, 0] >= mid_x)):
        keep = side[faces].all(1)
        fi = faces[keep]
        used = np.unique(fi)
        remap = -np.ones(len(world), int)
        remap[used] = np.arange(len(used))
        out[h] = (world[used], remap[fi])
    return out, mid_x


def orient(X, cov_img, cov):
    """Pick the coordinate convention (RAS or RAI) that puts most vertices inside the cortex."""
    inv = np.linalg.inv(cov_img.affine)
    dil = ndimage.binary_dilation(cov > 0, iterations=2)
    best = None
    for name, s in (("RAS", np.array([1, 1, 1])), ("RAI(-x,-y)", np.array([-1, -1, 1]))):
        Y = X * s
        ijk = np.rint((inv[:3, :3] @ Y.T).T + inv[:3, 3]).astype(int)
        ok = np.all((ijk >= 0) & (ijk < np.array(cov.shape)), 1)
        frac = float(dil[tuple(ijk[ok].T)].sum() / len(Y))
        if best is None or frac > best[2]:
            best = (name, Y, frac)
    return best


def sample(vol, img, X):
    inv = np.linalg.inv(img.affine)
    ijk = (inv[:3, :3] @ X.T).T + inv[:3, 3]
    return ndimage.map_coordinates(vol, ijk.T, order=1, mode="constant", cval=0.0)


# ======================================================================= render
VIEWS = {"lh_lateral": ("lh", np.array([-1.0, 0, 0])), "rh_lateral": ("rh", np.array([1.0, 0, 0])),
         "lh_medial": ("lh", np.array([1.0, 0, 0])), "rh_medial": ("rh", np.array([-1.0, 0, 0]))}


def render(ax, X, F, vals, d, vmin, vmax, cmap=None):
    cmap = cmap or HCP_CMAP
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(-d, up)
    s2 = np.stack([X @ right, X @ up], 1)
    tri = X[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    shade = 0.35 + 0.65 * np.abs(n @ d)
    fv = np.nanmean(np.where(np.isfinite(vals[F]), vals[F], np.nan), axis=1)
    rgb = np.where(np.isfinite(fv)[:, None],
                   cmap(np.clip((np.nan_to_num(fv) - vmin) / (vmax - vmin), 0, 1))[:, :3],
                   np.array([0.78, 0.78, 0.78]))
    order = np.argsort(tri.mean(1) @ d)  # far faces first (painter's algorithm)
    pc = PolyCollection(s2[F[order]], facecolors=np.clip(rgb[order] * shade[order, None], 0, 1),
                        edgecolors="none", antialiased=False)
    ax.add_collection(pc)
    ax.set_xlim(s2[:, 0].min(), s2[:, 0].max())
    ax.set_ylim(s2[:, 1].min(), s2[:, 1].max())
    ax.set_aspect("equal")
    ax.axis("off")


def hcp_panel(fig, gs, surfs, vals, vmin, vmax, title):
    for i, view in enumerate(("lh_lateral", "rh_lateral", "lh_medial", "rh_medial")):
        h, d = VIEWS[view]
        ax = fig.add_subplot(gs[i // 2, i % 2])
        render(ax, surfs[h]["infl"], surfs[h]["F"], vals[h], d, vmin, vmax)
    fig.suptitle(title, fontsize=13)


# ======================================================================== group
def run_group(a, sp):
    sdir = os.path.join(a.out_root, "surface")
    os.makedirs(sdir, exist_ok=True)
    fmt = lambda s_, kind, m: os.path.join(a.out_root, s_, f"ms_{kind}_{m}_nmt.nii.gz")  # noqa: E731
    subs = [s_ for s_ in sp["subjects"] if os.path.exists(fmt(s_, "mask", "real"))]
    if not subs:
        sys.exit("no subject with myelin-style maps yet; run the subject stage first (add --force if an "
                 "earlier version of this script already ran)")
    methods = [m for m in a.methods if all(os.path.exists(fmt(s_, "ratio", m)) for s_ in subs)]
    ref = nib.load(fmt(subs[0], "mask", "real"))
    cov = {m: np.zeros(ref.shape, np.float32) for m in methods}
    sums = {m: np.zeros(ref.shape, np.float32) for m in methods}
    for s_ in subs:
        for m in methods:
            cov[m] += np.asarray(nib.load(fmt(s_, "mask", m)).dataobj, np.float32)
            sums[m] += np.asarray(nib.load(fmt(s_, "ratio", m)).dataobj, np.float32)
    for m in methods:
        cov[m] /= len(subs)
        sums[m] /= len(subs)
        g = np.where(cov[m] >= a.min_coverage, sums[m] / np.maximum(cov[m], 1e-6), 0)
        nib.save(nib.Nifti1Image(g.astype(np.float32), ref.affine), os.path.join(sdir, f"group_T1wT2w_{m}_NMT.nii.gz"))
    print(f"group maps from {len(subs)} subjects: {', '.join(methods)}")

    # surfaces
    if a.surf_lh and a.surf_rh:
        raw = {"lh": read_gifti(a.surf_lh), "rh": read_gifti(a.surf_rh)}
        src = "user GIFTI"
    else:
        g = find_gifti(a.nmt_dir)
        if "lh" in g and "rh" in g:
            raw = {h: read_gifti(f) for h, f in g.items()}
            src = f"NMT GIFTI ({os.path.basename(g['lh'])}, {os.path.basename(g['rh'])})"
        else:
            pick = lambda suf: nmt_res_file(a.nmt_dir, suf)  # noqa: E731
            raw, _ = mc_surfaces(pick("_segmentation"), pick("_GM_cortical_mask"), pick("_brainmask"))
            src = "marching cubes on the NMT segmentation (relative depth 0.5)"
    print(f"surfaces: {src}")
    surfs, vals, curv, sulc = {}, {m: {} for m in methods}, {}, {}
    for h, (X, F) in raw.items():
        name, X, frac = orient(X, ref, cov["real"])
        A = adjacency(len(X), F)
        n_it, edge = iters_for_fwhm(X, F, a.fwhm_mm)
        print(f"  {h}: {len(X)} vertices, mean edge {edge:.2f} mm, convention {name}, "
              f"{frac:.0%} of vertices in cortex, {n_it} smoothing iterations for FWHM {a.fwhm_mm} mm")
        if frac < 0.5:
            print(f"  WARNING: {h} surface does not overlap the cortex well; check --surf-{h} / coordinates")
        for m in methods:
            c = sample(cov[m], ref, X)
            v = sample(sums[m], ref, X) / np.maximum(c, 1e-6)
            v[c < a.min_coverage] = np.nan
            vals[m][h] = smooth_values(A, v, n_it)
        curv[h] = smooth_values(A, mean_curvature(A, X, F), n_it)
        sulc[h] = sulcal_depth(A, X, F)
        surfs[h] = {"X": X, "F": F, "infl": inflate(A, X, a.inflate_iter)}

    cat = lambda d: np.concatenate([d[h] for h in ("lh", "rh")])  # noqa: E731
    c_all = cat(curv)
    folding = np.c_[cat(sulc), c_all]
    corr_vals, r2 = {}, {}
    for m in methods:
        v_all, r2[m] = regress_out(cat(vals[m]), folding)
        n_lh = len(vals[m]["lh"])
        corr_vals[m] = {"lh": v_all[:n_lh], "rh": v_all[n_lh:]}

    def vr(d, m):
        x, y = cat(d["real"]), cat(d[m])
        ok = np.isfinite(x) & np.isfinite(y)
        return float(np.corrcoef(x[ok], y[ok])[0, 1])
    stats = {m: {"r_raw": vr(vals, m), "r_folding_corrected": vr(corr_vals, m), "folding_R2": r2[m]}
             for m in methods}
    for h in surfs:
        np.savez_compressed(os.path.join(sdir, f"surface_{h}.npz"), X=surfs[h]["X"], F=surfs[h]["F"],
                            infl=surfs[h]["infl"], curv=curv[h], sulc=sulc[h], **{f"val_{m}": vals[m][h] for m in methods},
                            **{f"valcorr_{m}": corr_vals[m][h] for m in methods})
    json.dump({"n_subjects": len(subs), "surface_source": src, "fwhm_mm": a.fwhm_mm, "depth_band": a.depth_band,
               "per_method": stats}, open(os.path.join(sdir, "surface_stats.json"), "w"), indent=2)

    from matplotlib.gridspec import GridSpec
    views = ("lh_lateral", "rh_lateral", "lh_medial", "rh_medial")

    def grid_fig(rows, title, path):
        """rows: (label, values per hemi, vmin, vmax, cmap, colorbar label)"""
        fig, axes = plt.subplots(len(rows), 4, figsize=(16, 3.5 * len(rows)), squeeze=False)
        for r, (lab, v, lo, hi, cm, _) in enumerate(rows):
            for c, view in enumerate(views):
                h, d = VIEWS[view]
                render(axes[r, c], surfs[h]["infl"], surfs[h]["F"], v[h], d, lo, hi, cm)
                if r == 0:
                    axes[r, c].set_title(view.replace("_", " "), fontsize=11)
            axes[r, 0].text(-0.08, 0.5, lab, transform=axes[r, 0].transAxes, rotation=90,
                            ha="center", va="center", fontsize=10)
        fig.suptitle(title, fontsize=13)
        fig.subplots_adjust(left=0.05, right=0.99, top=0.92, bottom=0.07, wspace=0.02, hspace=0.08)
        bars = {}
        for lab, v, lo, hi, cm, cbl in rows:
            bars.setdefault(cbl, (lo, hi, cm))
        for i, (cbl, (lo, hi, cm)) in enumerate(bars.items()):
            cax = fig.add_axes([0.12 + 0.45 * i, 0.03, 0.3, 0.01])
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(lo, hi), cmap=cm), cax=cax,
                              orientation="horizontal")
            cb.set_label(cbl, fontsize=9)
        fig.savefig(path, dpi=130)
        plt.close(fig)

    lo, hi = np.nanpercentile(cat(vals["real"]), [2, 98])
    cl, chh = np.nanpercentile(cat(corr_vals["real"]), [2, 98])
    lab = lambda m, key: LABEL.get(m, m) + ("" if m == "real" else f"\nr = {stats[m][key]:.2f} vs real")  # noqa: E731
    grid_fig([(lab(m, "r_raw"), vals[m], lo, hi, HCP_CMAP, "T1w/T2w (low - high)") for m in methods],
             f"Group T1w/T2w maps, {len(subs)} macaques, myelin-style sampling (same colour range per row)",
             os.path.join(sdir, "myelin_surface_compare.png"))
    grid_fig([(lab(m, "r_folding_corrected"), corr_vals[m], cl, chh, HCP_CMAP, "T1w/T2w, folding regressed out")
              for m in methods],
             "Same maps after regressing out sulcal depth and curvature (areal pattern)",
             os.path.join(sdir, "myelin_surface_compare_folding_corrected.png"))
    diffs = [m for m in methods if m != "real"]
    span = max(np.nanpercentile(np.abs(cat(vals[m]) - cat(vals["real"])), 98) for m in diffs)
    grid_fig([(f"{LABEL.get(m, m)}\nminus real T2w", {h: vals[m][h] - vals["real"][h] for h in surfs},
               -span, span, plt.cm.RdBu_r, "difference (blue: too low, red: too high)") for m in diffs],
             "Where the maps differ from the real-T2w map", os.path.join(sdir, "myelin_surface_difference.png"))
    ss = np.nanpercentile(np.abs(cat(sulc)), 95)
    grid_fig([("sulcal depth\n(red gyri, blue sulci)", sulc, -ss, ss, plt.cm.RdBu_r, "sulcal depth (mm)")],
             "Cortical folding on the same views", os.path.join(sdir, "surface_sulc.png"))
    for m in methods:
        fig = plt.figure(figsize=(9, 7.6))
        gs = GridSpec(2, 2, figure=fig, left=0.02, right=0.98, top=0.9, bottom=0.12, wspace=0.02, hspace=0.04)
        hcp_panel(fig, gs, surfs, vals[m], lo, hi, f"T1w/T2w myelin map, {LABEL.get(m, m)}\n{len(subs)} macaques")
        cax = fig.add_axes([0.25, 0.06, 0.5, 0.025])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=HCP_CMAP), cax=cax, orientation="horizontal", ticks=[0, 1])
        cb.ax.set_xticklabels(["Low", "High"])
        fig.savefig(os.path.join(sdir, f"myelin_surface_{m}.png"), dpi=150)
        plt.close(fig)
    print("\nmethod      r_raw  r_folding_corrected  folding_R2 (share of the map explained by folding)")
    for m in methods:
        st = stats[m]
        print(f"{m:10s}  {st['r_raw']:5.3f}  {st['r_folding_corrected']:19.3f}  {st['folding_R2']:10.3f}")
    print(f"figures in {sdir}")


def main():
    a = parse_args()
    splits = a.splits or (sorted(glob.glob(os.path.join(a.e3_root, "splits_*.json"))) or [None])[0]
    if not splits:
        sys.exit(f"no split file in {a.e3_root}; did you `source ganmat_env.sh`?")
    sp = json.load(open(splits))
    if a.group:
        run_group(a, sp)
        return
    ref_nmt = P.find_nmt(a.nmt_dir)["mask_reg"]  # 0.5 mm NMT grid
    for sub in a.subs or sp["subjects"]:
        run_subject(sub, a, sp, ref_nmt)


if __name__ == "__main__":
    main()
