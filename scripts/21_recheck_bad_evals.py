#!/usr/bin/env python
"""21_recheck_bad_evals.py — look at the failed / implausible test syntheses of the CV evaluation,
and make each of them again (into a separate folder) to see whether the failure repeats.

Reads <cv-root>/cv_summary/eval_check.csv (20_check_cv_eval.py). An item is a (subject, method) with
brain MAE > --bad-mae or no result. For every item it reports, without changing anything:
  the original synthetic T2w: file size, time, full read OK, shape/affine vs a reference image,
  NaN count, percentiles and zero fraction in the brain, Pearson r with the reference;
  the same for the grid-space output (before antsApplyTransforms), to tell a model failure
  from a resampling failure;
  output percentiles stored by 05 in e2_info.json.
Reference: MS307 for a bad MS, MS for a bad MS307 or BENCH (same subject, same space).

With --redo it then runs 05_e2_zeroshot.py once per item, one after the other, with the same
checkpoint and options as 19_eval_multisite.py, into <cv-root>/redo_check/<method>_<subject>/,
and compares new vs original (MAE, mean |new - original| in the brain).
Original files are never touched.

Writes <cv-root>/redo_check/recheck.csv and recheck_<method>_<subject>.png (mid slices).

Usage:
    cd $PROJECT_DIR/scripts
    source ganmat_env.sh
    "$VENV_PY" 21_recheck_bad_evals.py --redo
"""
import argparse
import gzip
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SYN = "synthT2w_fast_human_matched_native.nii.gz"
GRID = "synthT2w_fast_human_matched_grid.nii.gz"
SUBDIR = {"MS": "ms", "MS307": "ms_te307"}


def read_ok(p):
    try:
        with gzip.open(p, "rb") as fh:
            while fh.read(1 << 24):
                pass
        return True
    except Exception as e:  # noqa: BLE001
        return f"READ ERROR: {e}"


def load(p):
    import nibabel as nib
    im = nib.load(p)
    return np.asarray(im.dataobj, np.float32), im.affine


def stats(p, ref_p=None, mask=None):
    d = {"exists": os.path.exists(p)}
    if not d["exists"]:
        return d
    d["size_kb"] = round(os.path.getsize(p) / 1024)
    d["read"] = read_ok(p)
    if d["read"] is not True:
        return d
    x, aff = load(p)
    d["shape"] = "x".join(map(str, x.shape))
    m = mask if (mask is not None and mask.shape == x.shape) else np.ones(x.shape, bool)
    v = x[m]
    d["nan"] = int(np.isnan(v).sum())
    v = v[np.isfinite(v)]
    d["p1_p50_p99"] = np.round(np.percentile(v, [1, 50, 99]), 3).tolist() if v.size else None
    d["zero_frac"] = round(float((v == 0).mean()), 3) if v.size else None
    if ref_p and os.path.exists(ref_p) and read_ok(ref_p) is True:
        r, raff = load(ref_p)
        d["same_affine"] = bool(np.allclose(aff, raff, atol=1e-3))
        if r.shape == x.shape:
            ok = m & np.isfinite(x) & np.isfinite(r)
            d["r_with_ref"] = round(float(np.corrcoef(x[ok], r[ok])[0, 1]), 3) if ok.sum() > 10 else None
            d["mad_vs_ref"] = round(float(np.abs(x[ok] - r[ok]).mean()), 4) if ok.any() else None
        else:
            d["r_with_ref"] = f"shape {r.shape}"
    return d


def run05(sub, ckpt, label, out, prep_root, extra=()):
    cmd = [sys.executable, os.path.join(HERE, "05_e2_zeroshot.py"), "--subs", sub, "--checkpoint", ckpt,
           "--label", label, "--segs", "fast", "--variants", "human_matched", "--target", "sharedF",
           "--prep-root", prep_root, "--out-root", out, "--allow-unreviewed", *extra]
    print("   $ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    f = os.path.join(out, f"{label.lower()}_metrics.csv")
    mae = np.nan
    if os.path.exists(f):
        d = pd.read_csv(f)
        d = d[(d["mask"] == "brain") & (d["method"] == f"{label}_fast_human_matched")]
        if len(d):
            mae = float(d["MAE"].iloc[0])
    return r.returncode, mae


def montage(png, panels, mask):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return
    have = [(t, p) for t, p in panels if p and os.path.exists(p) and read_ok(p) is True]
    if not have:
        return
    fig, ax = plt.subplots(len(have), 3, figsize=(9, 3 * len(have)), squeeze=False)
    for i, (t, p) in enumerate(have):
        x, _ = load(p)
        c = np.array(x.shape) // 2
        if mask is not None and mask.shape == x.shape and mask.any():
            c = np.round(np.argwhere(mask).mean(0)).astype(int)
        lo, hi = np.nanpercentile(x[x != 0], [1, 99]) if (x != 0).any() else (0, 1)
        for j, sl in enumerate((x[c[0]], x[:, c[1]], x[:, :, c[2]])):
            ax[i, j].imshow(np.rot90(sl), cmap="gray", vmin=lo, vmax=hi)
            ax[i, j].axis("off")
        ax[i, 0].set_title(t, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(png, dpi=80)
    plt.close(fig)


def main():
    proj = os.environ.get("PROJECT_DIR", ".")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cv-root", default=os.path.join(proj, "derivatives", "e5", "ms_cv"))
    ap.add_argument("--stem", default="split_ms_cv5")
    ap.add_argument("--bench-root", default=os.path.join(proj, "derivatives", "e3"))
    ap.add_argument("--bench-tag", default="official_long200_sharedF")
    ap.add_argument("--prep-root", default=os.path.join(proj, "derivatives", "prep_nbest"))
    ap.add_argument("--bad-mae", type=float, default=0.3)
    ap.add_argument("--redo", action="store_true", help="make every item again into redo_check/ and compare")
    a = ap.parse_args()

    chk = pd.read_csv(os.path.join(a.cv_root, "cv_summary", "eval_check.csv"))
    items = []
    for r in chk.itertuples():
        for meth in ("MS", "MS307", "BENCH"):
            v = getattr(r, f"MAE_{meth}")
            if pd.isna(v) or v > a.bad_mae:
                items.append((r, meth, v))
    print(f"{len(items)} items (brain MAE > {a.bad_mae} or missing):")
    for r, meth, v in items:
        print(f"   fold {r.fold}  {r.subject:12s} {meth:6s} MAE {v}")

    rdir = os.path.join(a.cv_root, "redo_check")
    os.makedirs(rdir, exist_ok=True)
    rows = []
    import nibabel as nib
    for r, meth, v in items:
        s = r.subject
        te = os.path.join(a.cv_root, f"{a.stem}_fold{r.fold}", "test_eval")
        if meth == "BENCH":
            bf = r.bench_fold_used if isinstance(r.bench_fold_used, str) and r.bench_fold_used else r.bench_fold_expected
            odir = os.path.join(te, "bench", bf, s)
            ckpt = os.path.join(a.bench_root, a.bench_tag, bf, "ckpt_best.pth")
            ref = os.path.join(te, "ms", s, SYN)
            extra = ()
        else:
            odir = os.path.join(te, SUBDIR[meth], s)
            ckpt = os.path.join(a.cv_root, f"{a.stem}_fold{r.fold}", "ckpt_best.pth")
            ref = os.path.join(te, SUBDIR["MS307" if meth == "MS" else "MS"], s, SYN)
            extra = ("--te-ms", "307") if meth == "MS307" else ()
        mpath = os.path.join(a.prep_root, s, "native", "brain_mask.nii.gz")
        mask = np.asarray(nib.load(mpath).dataobj) > 0 if os.path.exists(mpath) else None
        print(f"\n== fold {r.fold} {s} {meth}  (original MAE {v})\n   original: {odir}\n   checkpoint: {ckpt}")
        row = {"fold": r.fold, "subject": s, "method": meth, "MAE_original": v, "dir": odir}
        info_f = os.path.join(odir, "e2_info.json")
        if os.path.exists(info_f):
            info = json.load(open(info_f))
            row["info_te"] = info.get("te_ms_requested")
            row["info_grid_out_p1_50_99"] = (info.get("variants", {}).get("fast_human_matched", {})
                                             .get("output_percentiles_1_50_99"))
        else:
            row["info_te"] = "no e2_info.json"
        st = stats(os.path.join(odir, SYN), ref, mask)
        row.update({f"native_{k}": x for k, x in st.items()})
        gst = stats(os.path.join(odir, GRID))
        row.update({f"grid_{k}": x for k, x in gst.items() if k in ("exists", "read", "nan", "p1_p50_p99")})
        print("   original native:", st)
        print("   original grid  :", {k: x for k, x in gst.items() if k in ("exists", "read", "nan", "p1_p50_p99")})
        print("   e2_info        :", row.get("info_te"), row.get("info_grid_out_p1_50_99"))
        new = None
        if a.redo:
            out = os.path.join(rdir, f"{meth}_{s}")
            label = meth if meth != "MS307" else "MS307"
            rc, mae_new = run05(s, ckpt, label, out, a.prep_root, extra)
            new = os.path.join(out, s, SYN)
            row["redo_returncode"] = rc
            row["MAE_redo"] = mae_new
            nst = stats(new, os.path.join(odir, SYN), mask)
            row["redo_vs_original_mad"] = nst.get("mad_vs_ref")
            row["redo_vs_original_r"] = nst.get("r_with_ref")
            rref = stats(new, ref, mask)
            row["redo_r_with_ref"] = rref.get("r_with_ref")
            print(f"   REDO: return code {rc}, MAE {mae_new}, |redo - original| {nst.get('mad_vs_ref')}, "
                  f"r(redo, original) {nst.get('r_with_ref')}, r(redo, reference) {rref.get('r_with_ref')}")
        montage(os.path.join(rdir, f"recheck_{meth}_{s}.png"),
                [(f"original {meth} (MAE {v})", os.path.join(odir, SYN)),
                 (f"redo {meth} (MAE {row.get('MAE_redo')})", new),
                 ("reference " + ("MS307" if meth == "MS" else "MS"), ref)], mask)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(rdir, "recheck.csv"), index=False)
    cols = [c for c in ("fold", "subject", "method", "MAE_original", "MAE_redo", "redo_vs_original_mad",
                        "native_r_with_ref", "redo_r_with_ref", "native_nan", "grid_p1_p50_p99") if c in df]
    with pd.option_context("display.width", 250, "display.max_colwidth", 40):
        print("\n" + df[cols].to_string(index=False))
    print(f"\n-> {os.path.join(rdir, 'recheck.csv')} and recheck_*.png")


if __name__ == "__main__":
    main()
