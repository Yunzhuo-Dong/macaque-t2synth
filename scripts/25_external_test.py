#!/usr/bin/env python
"""25_external_test.py — test the cross-validated multi-site model on a site it never saw.

For the given subjects (already preprocessed by 13_nbest_pipeline.sh into prep_nbest), runs
05_e2_zeroshot.py once per CV fold model (e5/ms_cv5/split_ms_cv5_fold<k>/ckpt_best.pth; none of
the five saw this site) and once with the UC Davis benchmark (fold 0), one call at a time, and
summarises brain-mask MAE / PSNR / r / SSIM per subject and model, next to the CV results per site.
The five synthetic images per subject are also averaged (ms_mean/<sub>/...) for the later myelin
analysis; the average itself is not scored here.

Outputs in <out-root> (default derivatives/e5/external/<site>):
  ms_fold<k>/, bench/            05 outputs (synthetic T2w in native space, metrics, QC)
  ms_mean/<sub>/synthT2w_fast_human_matched_native.nii.gz
  external_per_subject.csv       one row per subject, model and mask

Usage (in tmux):
    source ganmat_env.sh
    export CUDA_VISIBLE_DEVICES=0
    "$VENV_PY" 25_external_test.py --site princeton --subs sub-032144 --folds 0     # quick test
    "$VENV_PY" 25_external_test.py --site princeton --subs sub-032144 sub-032145   # all
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import nibabel as nib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SYN = "synthT2w_fast_human_matched_native.nii.gz"
METRICS = ["MAE", "PSNR", "pearson_r", "SSIM"]


def parse_args():
    proj = os.environ.get("PROJECT_DIR", ".")
    d = os.path.join(proj, "derivatives")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True)
    ap.add_argument("--subs", nargs="+", required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--cv-root", default=os.path.join(d, "e5", "ms_cv5"))
    ap.add_argument("--split", default=os.path.join(d, "e5", "split_ms_cv5.json"))
    ap.add_argument("--bench", default=os.path.join(d, "e3", "official_long200_sharedF", "fold0", "ckpt_best.pth"))
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--prep-root", default=os.path.join(d, "prep_nbest"))
    ap.add_argument("--out-root")
    ap.add_argument("--summary-only", action="store_true", help="do not run 05, only summarise")
    return ap.parse_args()


def run05(a, ckpt, label, out):
    cmd = [sys.executable, os.path.join(HERE, "05_e2_zeroshot.py"), "--subs", *a.subs, "--checkpoint", ckpt,
           "--label", label, "--segs", "fast", "--variants", "human_matched", "--target", "sharedF",
           "--prep-root", a.prep_root, "--out-root", out, "--allow-unreviewed"]
    print(f"\n== {label}: {ckpt}\n   -> {out}", flush=True)
    r = subprocess.run(cmd)
    if r.returncode:
        print(f"!! 05_e2_zeroshot.py returned {r.returncode} for {label}")


def read(out, label):
    f = os.path.join(out, f"{label.lower()}_metrics.csv")
    if not os.path.exists(f):
        return pd.DataFrame()
    d = pd.read_csv(f)
    d = d[d["method"].str.startswith(label + "_")].copy()
    d["model"] = label
    return d


def main():
    a = parse_args()
    proj_d = os.path.dirname(os.path.dirname(os.path.abspath(a.cv_root)))
    out = a.out_root or os.path.join(proj_d, "e5", "external", a.site)
    stem = os.path.splitext(os.path.basename(a.split))[0]
    folds = [int(k) for k in a.folds.split(",")]
    sp = json.load(open(a.split))
    known = set(sp.get("site_of", {}))
    seen = sorted(set(a.subs) & known)
    if seen:
        sys.exit(f"{seen} are in the training split: not an external test")
    for s in a.subs:
        f = os.path.join(a.prep_root, s, "native", "T2w_brain_sharedF.nii.gz")
        if not os.path.exists(f):
            sys.exit(f"{s}: {f} missing; run 13_nbest_pipeline.sh first")
    ckpts = {k: os.path.join(a.cv_root, f"{stem}_fold{k}", "ckpt_best.pth") for k in folds}
    for k, c in ckpts.items():
        if not os.path.exists(c):
            sys.exit(f"missing {c}")
    if not a.no_bench and not os.path.exists(a.bench):
        sys.exit(f"missing benchmark {a.bench} (or use --no-bench)")

    if not a.summary_only:
        for k, c in ckpts.items():
            run05(a, c, f"MSF{k}", os.path.join(out, f"ms_fold{k}"))
        if not a.no_bench:
            run05(a, a.bench, "BENCH", os.path.join(out, "bench"))

    frames = [read(os.path.join(out, f"ms_fold{k}"), f"MSF{k}") for k in folds]
    if not a.no_bench:
        frames.append(read(os.path.join(out, "bench"), "BENCH"))
    frames = [f for f in frames if len(f)]
    if not frames:
        sys.exit("no results: every 05 call failed (see the messages above)")
    df = pd.concat(frames, ignore_index=True)
    df = df[["subject", "model", "mask", *METRICS]]
    df.to_csv(os.path.join(out, "external_per_subject.csv"), index=False, float_format="%.4f")

    b = df[df["mask"] == "brain"]
    t = b.pivot_table(index="subject", columns="model", values="MAE")
    msc = [c for c in t.columns if c.startswith("MSF")]
    t["MS mean"], t["MS sd"] = t[msc].mean(axis=1), t[msc].std(axis=1)
    print(f"\n== {a.site}: brain MAE per subject (MSF<k> = CV fold-k model, none saw this site) ==")
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(t.to_string())
        o = b.assign(model=np.where(b["model"].str.startswith("MSF"), "MS (5 folds)", b["model"]))
        print("\n== mean over subjects (MS: also over the 5 fold models) ==")
        print(o.groupby("model")[METRICS].mean().to_string())

    cv = []
    for f in glob.glob(os.path.join(a.cv_root, f"{stem}_fold*", "test_eval", "per_subject.csv")):
        x = pd.read_csv(f)
        cv.append(x[(x["mask"] == "brain") & (x["method"] == "MS")])
    if cv:
        cv = pd.concat(cv)
        cv["site"] = cv["subject"].map(sp["site_of"])
        print("\n== for comparison: CV test animals (sites seen in training), brain MAE of the same models ==")
        print(cv.groupby("site")["MAE"].agg(["mean", "min", "max", "count"]).round(4).to_string())

    for s in a.subs:
        imgs = [os.path.join(out, f"ms_fold{k}", s, SYN) for k in folds]
        imgs = [f for f in imgs if os.path.exists(f)]
        if len(imgs) == len(folds):
            ref = nib.load(imgs[0])
            m = np.mean([np.asarray(nib.load(f).dataobj, np.float32) for f in imgs], 0)
            o = os.path.join(out, "ms_mean", s)
            os.makedirs(o, exist_ok=True)
            img = nib.Nifti1Image(m.astype(np.float32), ref.affine)
            img.set_qform(ref.affine, int(ref.header["qform_code"]))
            img.set_sform(ref.affine, int(ref.header["sform_code"]))
            nib.save(img, os.path.join(o, SYN))
    print(f"\n-> {out}/external_per_subject.csv; averaged synthetic T2w in {out}/ms_mean/")


if __name__ == "__main__":
    main()
