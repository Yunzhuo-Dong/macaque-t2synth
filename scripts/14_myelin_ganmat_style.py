#!/usr/bin/env python
"""14_myelin_ganmat_style.py — the GAN-MAT myelin analysis (Park et al., NeuroImage 2024), for macaques.

Follows the official GAN-MAT code (functions/preprocessing.sh, MPC.sh, build_mpc.py,
preprocessing.py) with the macaque changes listed below.

  GAN-MAT (human)                              here (macaque)
  ratio = minmax(N4 T1w) / minmax(T2w),        same; "actual" T2w = T2w corrected with the T1w's own
  clamp 0-100                                  N4 field (04b_shared_bias_target.py), so the actual
                                               ratio equals raw T1w / raw T2w, as in HCP restore data
  FreeSurfer white / pial surfaces             Yerkes19 white / pial warped into each subject
                                               (13_myelin_hcp_style.py --prepare)
  16 equivolumetric surfaces, ends dropped     same (Waehnert/Wagstyl beta, unsmoothed vertex areas)
  -> 14 intracortical depths, trilinear        same
  fsaverage5 + Schaefer-300                    Yerkes19 32k_fs_LR + CHARM level --charm-level, split
                                               by hemisphere
  parcel profile = mean of vertices after      same
  removing vertices > 3 scaled MAD
  moments: mean, SD, skewness, kurtosis        same
  MPC: correlation of residual profiles given  same (09_myelin.mpc), Fisher z
  the mean profile, Fisher z
  gradient: diffusion map, normalised angle,   same (09_myelin.gradient1); sign aligned to the
  sparsity 0.9, alpha 0.5, Procrustes          group real-T2w gradient (Procrustes for one component)
  actual vs synthetic: MAE, r of moments and   same, per subject and for group means; spin test by
  gradients, 1000 spins                        rotating parcel centroids on the Yerkes19 sphere

Versions (all ratios = N4 T1w / some T2w, as GAN-MAT computes them):
  real          actual T2w (T1w-field corrected)         <- the reference for everything
  real_n4       separately N4-corrected T2w (old target)
  E3            fine-tuned model, old target           (--model-tag)
  E3_sharedF    fine-tuned model, shared-field target  (--sharedf-tag)
  LUT, LUT_sharedF  T1w-only lookup-table controls fitted on the fold's training subjects
  zeroshot      official human model
  train_mean    no subject information: the mean real profiles of the fold's other subjects
Usage:
    source ganmat_env.sh
    Y="$WORKSPACE/from_home/templates/fsaverage_LR32k"
    "$VENV_PY" 09_myelin.py --list-subs | xargs -P 4 -I{} "$VENV_PY" 14_myelin_ganmat_style.py --yerkes-dir "$Y" --subs {}
    "$VENV_PY" 14_myelin_ganmat_style.py --group --yerkes-dir "$Y"
"""
import argparse
import glob
import importlib.util
import json
import os
import sys
import time

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage, special, stats
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("hcp13", os.path.join(HERE, "13_myelin_hcp_style.py"))
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)
Y, S, M, E2 = H.Y, H.S, H.M, H.E2
plt = S.plt
VERSIONS = ["real", "real_n4", "E3", "E3_sharedF", "LUT", "LUT_sharedF", "zeroshot"]
COMPARE = ["E3_sharedF", "E3", "LUT_sharedF", "LUT", "zeroshot", "real_n4", "train_mean"]
LABELS = {"real": "real T2w (reference)", "real_n4": "real T2w, separate N4", "E3": "synthetic, old target",
          "E3_sharedF": "synthetic, shared-field target", "LUT": "T1w-only LUT, old target",
          "LUT_sharedF": "T1w-only LUT, shared-field", "zeroshot": "zero-shot human model",
          "train_mean": "other subjects' mean (no subject info)"}
FEATURES = ["mean", "sd", "skew", "kurt", "G1"]


def parse_args():
    env = os.environ.get
    proj = env("PROJECT_DIR", ".")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yerkes-dir", required=True)
    p.add_argument("--subs", nargs="*")
    p.add_argument("--group", action="store_true")
    p.add_argument("--prep-root", default=os.path.join(proj, "derivatives", "prep"))
    p.add_argument("--e3-root", default=os.path.join(proj, "derivatives", "e3"))
    p.add_argument("--out-root", default=os.path.join(proj, "derivatives", "myelin"))
    p.add_argument("--nmt-dir", default=env("NMT_DIR"))
    p.add_argument("--model-tag", default="official_long200")
    p.add_argument("--sharedf-tag", default="official_long200_sharedF")
    p.add_argument("--zeroshot-tag", default="zeroshot")
    p.add_argument("--splits")
    p.add_argument("--n-surfs", type=int, default=14)
    p.add_argument("--charm-level", type=int, default=5)
    p.add_argument("--min-vertices", type=int, default=30, help="drop smaller parcels")
    p.add_argument("--n-spins", type=int, default=1000)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def gdir(a):
    d = os.path.join(a.out_root, "ganmat_style")
    os.makedirs(d, exist_ok=True)
    return d


# ===================================================================== subject
def vertex_areas(X, F):
    A = 0.5 * np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1)
    return np.bincount(F.ravel(), np.repeat(A / 3.0, 3), len(X))


def equivolumetric(white, pial, F, n_surfs):
    """GAN-MAT generate_equivolumetric_surfaces.py: n_surfs + 2 surfaces from pial (alpha 0) to
    white (alpha 1), ends dropped. Returns (n_surfs, n_vertices, 3), ordered pial -> white."""
    aw, ap = vertex_areas(white, F), vertex_areas(pial, F)
    out = []
    for k in range(1, n_surfs + 1):
        alpha = k / (n_surfs + 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            beta = 1 - (1 / (ap - aw) * (-aw + np.sqrt((1 - alpha) * ap ** 2 + alpha * aw ** 2)))
        beta = np.where(np.isfinite(beta), beta, alpha)  # equal areas: equidistant = equivolumetric
        out.append(pial + (white - pial) * np.clip(beta, 0, 1)[:, None])
    return np.stack(out)


def ganmat_ratio(t1, t2, brain):
    """preprocessing.sh 'myelin': min-max both brain images (min = 0 background), clamp(T1/T2, 0, 100)."""
    n1 = np.where(brain, t1, 0) / max(float(t1[brain].max()), 1e-12)
    n2 = np.where(brain, t2, 0) / max(float(t2[brain].max()), 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.clip(n1 / n2, 0, 100)
    return np.where(brain & np.isfinite(r), r, 0).astype(np.float32)


def lut_sharedf(fold, train, a):
    path = os.path.join(a.out_root, "_lut", f"fold{fold}_lut_sharedF.npy")
    if os.path.exists(path) and not a.force:
        return np.load(path)
    lut = E2.fit_lut(a.prep_root, train, "sharedF")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path[:-4]}.{os.getpid()}.tmp.npy"
    np.save(tmp, lut)
    os.replace(tmp, path)
    return lut


def run_subject(sub, a, sp, surf_nmt):
    out = os.path.join(gdir(a), sub)
    os.makedirs(out, exist_ok=True)
    res_path = os.path.join(out, "profiles.npz")
    if os.path.exists(res_path) and not a.force:
        print(f"[{sub}] done already")
        return
    t0 = time.time()
    fold = next(i for i, f in enumerate(sp["folds"]) if sub in f["test"])
    train = sp["folds"][fold]["train"]
    prep = os.path.join(a.prep_root, sub)
    mimg, brain, sl, t2n4, t1n4 = E2.load_native(a.prep_root, sub)
    crop = lambda f: np.asarray(nib.load(f).dataobj, np.float32)[sl]  # noqa: E731
    sf = os.path.join(prep, "native", "T2w_brain_sharedF.nii.gz")
    if not os.path.exists(sf):
        sys.exit(f"[{sub}] {sf} missing: run 04b_shared_bias_target.py")
    T2 = {"real": crop(sf), "real_n4": t2n4}
    for k, tag in (("E3", a.model_tag), ("E3_sharedF", a.sharedf_tag), ("zeroshot", a.zeroshot_tag)):
        f = os.path.join(a.e3_root, tag, f"fold{fold}", "eval", sub, M.SYNTH)
        if os.path.exists(f):
            T2[k] = (crop(f) + 1.0) / 2.0  # [-1, 1] -> [0, 1], background 0
    t1u = E2.norm01(t1n4, brain)
    T2["LUT"] = E2.lut_apply(M.get_lut(fold, train, a), t1u).astype(np.float32)
    T2["LUT_sharedF"] = E2.lut_apply(lut_sharedf(fold, train, a), t1u).astype(np.float32)
    ratio = {k: ganmat_ratio(t1n4, v, brain) for k, v in T2.items()}

    aff = mimg.affine.copy()
    aff[:3, 3] = (mimg.affine @ np.r_[[s.start for s in sl], 1])[:3]
    inv = np.linalg.inv(aff)
    log = os.path.join(out, "subject.log")
    res = {}
    for h in ("lh", "rh"):
        w = H.points_nmt_to_native(surf_nmt[f"{h}_white"], os.path.join(prep, "xfm", "nmt2nat_"),
                                   os.path.join(out, f"_{h}_w_"), log)
        p = H.points_nmt_to_native(surf_nmt[f"{h}_pial"], os.path.join(prep, "xfm", "nmt2nat_"),
                                   os.path.join(out, f"_{h}_p_"), log)
        surfs = equivolumetric(w, p, surf_nmt[f"{h}_F"], a.n_surfs)  # (14, V, 3)
        vox = (inv[:3, :3] @ surfs.reshape(-1, 3).T) + inv[:3, 3:4]
        for k, r in ratio.items():  # mri_vol2surf --interp trilinear
            res[f"{h}_{k}"] = ndimage.map_coordinates(r, vox, order=1, mode="constant", cval=0.0).reshape(
                surfs.shape[:2]).astype(np.float32)
    np.savez_compressed(res_path, **res)
    print(f"[{sub}] fold {fold}: {a.n_surfs} depths x {res['lh_real'].shape[1]} vertices, versions {list(ratio)} "
          f"({time.time() - t0:.0f} s)", flush=True)


# ===================================================================== group
def parcellate(prof, labs, L):
    """build_mpc.py: drop vertices whose mean exceeds median + 3 scaled MAD, average the rest."""
    c = -1 / (np.sqrt(2) * special.erfcinv(1.5))
    out = np.full((prof.shape[0], len(labs)), np.nan)
    for i, l_ in enumerate(labs):
        d = prof[:, L == l_]
        d = d[:, np.all(np.isfinite(d), 0)]
        if d.shape[1] == 0:
            continue
        m = d.mean(0)
        med = np.median(m)
        keep = ~(m > med + 3 * c * np.median(np.abs(m - med)))
        out[:, i] = d[:, keep].mean(1)
    return out


def features(P, g1_ref=None):
    mom = M.moments(P.T)  # rows = parcels
    Z = M.mpc(P.T)
    g1 = M.gradient1(Z)
    if g1_ref is not None and np.corrcoef(g1, g1_ref)[0, 1] < 0:
        g1 = -g1
    f = {k: np.asarray(v, float) for k, v in mom.items()}
    f["G1"] = g1
    return f, Z


def spin_perms(sphere, labs, L, hemi_of, n, seed=0):
    """Parcel-centroid spin permutations (Alexander-Bloch / Vasa): rotate the sphere, reflect the
    rotation for the right hemisphere, re-assign each rotated centroid to the nearest centroid."""
    rng = np.random.default_rng(seed)
    cen = np.zeros((len(labs), 3))
    for i, l_ in enumerate(labs):
        h = hemi_of[i]
        c = sphere[h][L[h] == l_].mean(0)
        cen[i] = c / np.linalg.norm(c)
    perms = np.zeros((n, len(labs)), int)
    R = Rotation.random(n, random_state=rng).as_matrix()
    refl = np.diag([-1.0, 1, 1])
    for h in ("lh", "rh"):
        idx = np.where(hemi_of == h)[0]
        tree = cKDTree(cen[idx])
        for s in range(n):
            Rs = R[s] if h == "lh" else refl @ R[s] @ refl
            _, nn = tree.query(cen[idx] @ Rs.T)
            perms[s, idx] = idx[nn]
    return perms


def r_spin(x, y, perms):
    ok = np.isfinite(x) & np.isfinite(y)
    r = np.corrcoef(x[ok], y[ok])[0, 1]
    xp = x[perms]                                    # (n_spins, P)
    rn = np.array([np.corrcoef(xp[s][ok], y[ok])[0, 1] for s in range(len(perms))])
    p = (1 + np.sum(np.abs(rn) >= abs(r))) / (1 + len(perms))
    return float(r), float(p)


def run_group(a, sp):
    gd = gdir(a)
    subs = [s for s in sp["subjects"] if os.path.exists(os.path.join(gd, s, "profiles.npz"))]
    if len(subs) < 2:
        sys.exit("need at least two finished subjects")
    data = {s: dict(np.load(os.path.join(gd, s, "profiles.npz"))) for s in subs}
    versions = [v for v in VERSIONS if all(f"lh_{v}" in d for d in data.values())]
    ctx = {h: np.isfinite(Y.read_dscalar(Y.yfile(a.yerkes_dir, "MyelinMap_BC"))[h]) for h in ("lh", "rh")}

    # CHARM labels at the mid-thickness vertices (NMT space), split by hemisphere
    surf_nmt = dict(np.load(os.path.join(H.hcp_dir(a), "yerkes_surfaces_in_NMT.npz")))
    charm = sorted(glob.glob(os.path.join(a.nmt_dir, "**", "CHARM_in_NMT_v*_sym*.nii.gz"), recursive=True))
    if not charm:
        sys.exit(f"no CHARM atlas under {a.nmt_dir}")
    cimg = nib.load(([c for c in charm if "_05mm" in c] or charm)[0])
    lab = np.asarray(cimg.dataobj)
    if lab.ndim > 3:
        lab = lab.reshape(lab.shape[:3] + (-1,))[..., a.charm_level - 1]
    lab = np.rint(lab).astype(np.int32)
    _, idx = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    lab = lab[tuple(idx)]
    ci = np.linalg.inv(cimg.affine)
    Lh, labs, hemi_of = {}, [], []
    for hi, h in enumerate(("lh", "rh")):
        mid = 0.5 * (surf_nmt[f"{h}_white"] + surf_nmt[f"{h}_pial"])
        ijk = np.clip(np.rint((ci[:3, :3] @ mid.T).T + ci[:3, 3]).astype(int), 0, np.array(lab.shape) - 1)
        Lh[h] = np.where(ctx[h], lab[tuple(ijk.T)] + 10000 * (hi + 1), 0)
        u, cnt = np.unique(Lh[h][Lh[h] > 0], return_counts=True)
        labs += list(u[cnt >= a.min_vertices])
        hemi_of += [h] * int((cnt >= a.min_vertices).sum())
    labs, hemi_of = np.array(labs), np.array(hemi_of)
    sphere = {h: Y.read_surf(Y.yfile(a.yerkes_dir, "sphere", h[0].upper()))[0] for h in ("lh", "rh")}
    perms = spin_perms(sphere, labs, Lh, hemi_of, a.n_spins)
    print(f"{len(subs)} subjects, {len(labs)} parcels (CHARM level {a.charm_level}, both hemispheres), "
          f"{a.n_spins} spins", flush=True)

    def parcels(d, v):
        return np.concatenate([parcellate(np.where(ctx[h][None], d[f"{h}_{v}"], np.nan),
                                          labs[hemi_of == h], Lh[h]) for h in ("lh", "rh")], 1)

    P = {v: {s: parcels(data[s], v) for s in subs} for v in versions}
    fold_of = {s: next(i for i, f in enumerate(sp["folds"]) if s in f["test"]) for s in subs}
    P["train_mean"] = {s: np.nanmean([P["real"][o] for o in subs if fold_of[o] != fold_of[s]], 0) for s in subs}
    allv = versions + ["train_mean"]
    _, Zg = features(np.nanmean([P["real"][s] for s in subs], 0))
    g1_ref = M.gradient1(Zg)
    F, Z = {}, {}
    for v in allv:
        F[v], Z[v] = {}, {}
        for s in subs:
            F[v][s], Z[v][s] = features(P[v][s], g1_ref)
    iu = np.triu_indices(len(labs), 1)

    # vertex-wise proxy MAE (all depths, cortex vertices)
    def mae(s, v):
        if v == "train_mean":
            return np.nan
        e = [np.abs(data[s][f"{h}_{v}"] - data[s][f"{h}_real"])[:, ctx[h]] for h in ("lh", "rh")]
        return float(np.nanmean(np.concatenate(e, 1)))

    rows = []
    for v in [x for x in COMPARE if x in allv]:
        for s in subs:
            row = {"subject": s, "method": v, "proxy_MAE": mae(s, v),
                   "MPC_r": float(np.corrcoef(Z[v][s][iu], Z["real"][s][iu])[0, 1])}
            for k in FEATURES:
                row[f"{k}_r"], row[f"{k}_p_spin"] = r_spin(F[v][s][k], F["real"][s][k], perms)
            if v != "train_mean":
                # individual information: does the version reproduce how THIS subject deviates from
                # the other subjects' mean (train_mean)? A group template scores 0 here by construction.
                tm = F["train_mean"][s]
                for k in FEATURES:
                    row[f"{k}_dev_r"], row[f"{k}_dev_p_spin"] = r_spin(F[v][s][k] - tm[k], F["real"][s][k] - tm[k], perms)
                row["MPC_dev_r"] = float(np.corrcoef((Z[v][s] - Z["train_mean"][s])[iu],
                                                     (Z["real"][s] - Z["train_mean"][s])[iu])[0, 1])
            rows.append(row)
    ind = pd.DataFrame(rows)
    ind.to_csv(os.path.join(gd, "ganmat_subject_metrics.csv"), index=False, float_format="%.4f")

    # group-mean features (Fig. 2B of the paper)
    grows = []
    gmean = {v: {k: np.nanmean([F[v][s][k] for s in subs], 0) for k in FEATURES} for v in allv}
    gZ = {v: np.nanmean([Z[v][s] for s in subs], 0) for v in allv}
    for v in [x for x in COMPARE if x in allv]:
        row = {"method": v, "MPC_r": float(np.corrcoef(gZ[v][iu], gZ["real"][iu])[0, 1])}
        for k in FEATURES:
            row[f"{k}_r"], row[f"{k}_p_spin"] = r_spin(gmean[v][k], gmean["real"][k], perms)
        grows.append(row)
    grp = pd.DataFrame(grows)
    grp.to_csv(os.path.join(gd, "ganmat_group_metrics.csv"), index=False, float_format="%.4f")

    # summary: individual mean +- SD, fraction of subjects with p_spin < 0.05, paired tests
    srows = []
    for v, g in ind.groupby("method", sort=False):
        row = {"method": v, "n": len(g), "proxy_MAE": f"{g['proxy_MAE'].mean():.4f} ± {g['proxy_MAE'].std():.4f}",
               "MPC_r": f"{g['MPC_r'].mean():.3f} ± {g['MPC_r'].std():.3f}"}
        for k in FEATURES:
            row[f"{k}_r"] = f"{g[f'{k}_r'].mean():.3f} ± {g[f'{k}_r'].std():.3f}"
            row[f"{k}_sig"] = f"{(g[f'{k}_p_spin'] < 0.05).mean():.0%}"
        srows.append(row)
    summ = pd.DataFrame(srows)
    drows = []
    for v, g in ind[ind.method != "train_mean"].groupby("method", sort=False):
        row = {"method": v, "MPC_dev_r": f"{g['MPC_dev_r'].mean():.3f} ± {g['MPC_dev_r'].std():.3f}"}
        for k in FEATURES:
            row[f"{k}_dev_r"] = f"{g[f'{k}_dev_r'].mean():.3f} ± {g[f'{k}_dev_r'].std():.3f}"
            row[f"{k}_dev_sig"] = f"{(g[f'{k}_dev_p_spin'] < 0.05).mean():.0%}"
        drows.append(row)
    dev = pd.DataFrame(drows)
    dev.to_csv(os.path.join(gd, "ganmat_individual_deviation.csv"), index=False)
    summ.to_csv(os.path.join(gd, "ganmat_summary.csv"), index=False)
    trows = []
    pairs = [("E3_sharedF", "LUT_sharedF", "r"), ("E3_sharedF", "train_mean", "r"), ("E3_sharedF", "E3", "r"),
             ("E3_sharedF", "LUT_sharedF", "dev_r"), ("E3_sharedF", "E3", "dev_r")]
    for x, y, kind in pairs:
        if x not in allv or y not in allv:
            continue
        gx, gy = ind[ind.method == x].set_index("subject"), ind[ind.method == y].set_index("subject")
        for k in [f"{f}_{kind}" for f in FEATURES] + [f"MPC_{kind}"]:
            d = gx[k] - gy.loc[gx.index, k]
            p = stats.wilcoxon(gx[k], gy.loc[gx.index, k]).pvalue if len(d) > 5 and np.any(d != 0) else np.nan
            trows.append({"comparison": f"{x} vs {y}", "metric": k, "mean_diff": d.mean(), "n_better": int((d > 0).sum()),
                          "n": len(d), "wilcoxon_p": p})
    tests = pd.DataFrame(trows)
    tests.to_csv(os.path.join(gd, "ganmat_paired_tests.csv"), index=False, float_format="%.4g")

    # ---------------- figures
    disp = {h: Y.read_surf(Y.yfile(a.yerkes_dir, "very_inflated", h[0].upper())) for h in ("lh", "rh")}
    views = ("lh_lateral", "rh_lateral", "lh_medial", "rh_medial")
    show = [v for v in ("real", "E3_sharedF", "E3", "LUT_sharedF", "train_mean") if v in allv]

    def paint(vals):
        out = {}
        for h in ("lh", "rh"):
            m = np.full(len(Lh[h]), np.nan)
            for i in np.where(hemi_of == h)[0]:
                m[Lh[h] == labs[i]] = vals[i]
            out[h] = m
        return out

    G = grp.set_index("method")
    for k, title in (("mean", "intracortical mean T1w/T2w (myelin map)"), ("G1", "MPC gradient 1")):
        fig, axes = plt.subplots(len(show), 4, figsize=(15, 3.1 * len(show)), squeeze=False)
        for i, v in enumerate(show):
            pv = paint(gmean[v][k])
            lo, hi = np.nanpercentile(gmean[v][k], [2, 98])  # min-max scaling makes absolute levels arbitrary
            for c, view in enumerate(views):
                h, d = S.VIEWS[view]
                S.render(axes[i, c], disp[h][0], disp[h][1], pv[h], d, lo, hi, S.HCP_CMAP if k == "mean" else plt.cm.viridis)
                if i == 0:
                    axes[i, c].set_title(view.replace("_", " "))
            extra = "" if v == "real" else f"\nr = {G.loc[v, f'{k}_r']:.2f} (p_spin {G.loc[v, f'{k}_p_spin']:.3f})"
            axes[i, 0].text(-0.08, 0.5, LABELS[v] + extra, transform=axes[i, 0].transAxes, rotation=90,
                            ha="center", va="center", fontsize=9)
        fig.suptitle(f"GAN-MAT-style {title}, group mean of {len(subs)} macaques, CHARM parcels "
                     "(each row its own 2-98% colour range)", fontsize=12)
        fig.subplots_adjust(left=0.05, right=0.99, top=0.93, bottom=0.02, wspace=0.02, hspace=0.05)
        fig.savefig(os.path.join(gd, f"ganmat_{k}_maps.png"), dpi=130)
        plt.close(fig)
    order = np.argsort(g1_ref)
    mshow = [v for v in ("real", "E3_sharedF", "E3", "LUT_sharedF") if v in allv]
    fig, axes = plt.subplots(1, len(mshow), figsize=(4.2 * len(mshow), 4.2))
    vmax = np.nanpercentile(np.abs(gZ["real"][iu]), 98)
    for ax, v in zip(np.atleast_1d(axes), mshow):
        m = gZ[v] + gZ[v].T
        ax.imshow(m[np.ix_(order, order)], cmap=plt.cm.RdBu_r, vmin=-vmax, vmax=vmax)
        ax.set_title(LABELS[v] + ("" if v == "real" else f"\nr = {G.loc[v, 'MPC_r']:.2f}"), fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("group-mean MPC (parcels ordered by real-T2w gradient 1)")
    fig.tight_layout()
    fig.savefig(os.path.join(gd, "ganmat_mpc.png"), dpi=130)
    plt.close(fig)
    meths = [v for v in COMPARE if v in allv]
    fig, axes = plt.subplots(1, len(FEATURES) + 1, figsize=(3.2 * (len(FEATURES) + 1), 4), sharey=True)
    for ax, k in zip(axes, [f"{f}_r" for f in FEATURES] + ["MPC_r"]):
        vals = [ind[ind.method == v][k].values for v in meths]
        ax.boxplot(vals, vert=True, widths=0.6, showfliers=False)
        for j, x in enumerate(vals):
            ax.plot(np.full(len(x), j + 1) + np.random.default_rng(j).uniform(-0.15, 0.15, len(x)), x, ".", ms=4, alpha=0.7)
        ax.set_xticks(range(1, len(meths) + 1))
        ax.set_xticklabels(meths, rotation=60, ha="right", fontsize=8)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(k.replace("_r", ""))
    axes[0].set_ylabel("r with the same subject's real-T2w feature")
    fig.suptitle("individual level: synthetic vs real, per subject")
    fig.tight_layout()
    fig.savefig(os.path.join(gd, "ganmat_individual_r.png"), dpi=130)
    plt.close(fig)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\n== individual level (mean ± SD over subjects; *_sig = share of subjects with p_spin < 0.05) ==")
        print(summ.to_string(index=False))
        print("\n== individual deviations from the other subjects' mean: r(version - train_mean, real - train_mean) ==")
        print(dev.to_string(index=False))
        print("\n== group-mean features vs group-mean real ==")
        print(grp.round(3).to_string(index=False))
        if len(tests):
            print("\n== paired tests (individual r) ==")
            print(tests.round(4).to_string(index=False))
    print(f"\ntables and figures in {gd}")


def main():
    a = parse_args()
    sp = H.splits_of(a)
    if a.group:
        run_group(a, sp)
        return
    path = os.path.join(H.hcp_dir(a), "yerkes_surfaces_in_NMT.npz")
    if not os.path.exists(path):
        sys.exit("run 13_myelin_hcp_style.py --prepare first")
    surf_nmt = dict(np.load(path))
    for sub in a.subs or sp["subjects"]:
        run_subject(sub, a, sp, surf_nmt)


if __name__ == "__main__":
    main()
