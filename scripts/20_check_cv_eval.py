#!/usr/bin/env python
"""20_check_cv_eval.py — check the 5-fold CV test evaluation before it is used.

Why: in the merged per_site.csv, UC Davis (TE 307 ms) and AMU (TE ~305 ms) have MS != MS307,
although asking the model for the subject's own TE or for 307 ms must give (almost) the same image.
This script looks, subject by subject, at what 19_eval_multisite.py actually used:

  te_tsv       echo time of the subject in derivatives/nbest/subjects.tsv
  te_ms/te_307 echo time 05_e2_zeroshot.py asked for (e2_info.json) in test_eval/ms and test_eval/ms_te307
  ms_vs_307    mean |MS synth - MS307 synth| over the brain (raw model output, native space);
               ~0 when both came from the same checkpoint and the same TE
  stale_ms / stale_307
               1 if the synthetic T2w is OLDER than ckpt_best.pth of that fold: 05 skips subjects whose
               output exists (no --force), so such an image came from an earlier checkpoint
  bench_fold   benchmark fold used for BENCH, and whether that fold trained on the subject
  MAE_*        brain-mask MAE from the fold's per_subject.csv

Writes <cv-root>/cv_summary/eval_check.csv and prints a summary. Reads only; changes nothing.

Usage:
    cd $PROJECT_DIR/scripts
    source ganmat_env.sh
    "$VENV_PY" 20_check_cv_eval.py
"""
import argparse
import csv
import datetime as dt
import glob
import json
import os

import numpy as np
import pandas as pd

SYN = "synthT2w_fast_human_matched_native.nii.gz"


def mtime(p):
    return os.path.getmtime(p) if os.path.exists(p) else np.nan


def stamp(t):
    return "" if np.isnan(t) else dt.datetime.fromtimestamp(t).strftime("%m-%d %H:%M")


def te_requested(d):
    f = os.path.join(d, "e2_info.json")
    if not os.path.exists(f):
        return np.nan
    return json.load(open(f)).get("te_ms_requested", np.nan)


def synth_diff(a_path, b_path, mask_path):
    if not (os.path.exists(a_path) and os.path.exists(b_path)):
        return np.nan
    import nibabel as nib
    a = np.asarray(nib.load(a_path).dataobj, np.float32)
    b = np.asarray(nib.load(b_path).dataobj, np.float32)
    if a.shape != b.shape:
        return np.inf
    m = None
    if mask_path and os.path.exists(mask_path):
        m = np.asarray(nib.load(mask_path).dataobj) > 0
        if m.shape != a.shape:
            m = None
    if m is None:
        m = (a != 0) | (b != 0)
    return float(np.abs(a[m] - b[m]).mean()) if m.any() else np.nan


def find_mask(prep_root, sub):
    f = os.path.join(prep_root, sub, "native", "brain_mask.nii.gz")
    return f if os.path.exists(f) else None


def main():
    proj = os.environ.get("PROJECT_DIR", ".")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default=os.path.join(proj, "derivatives", "e5", "split_ms_cv5.json"))
    ap.add_argument("--cv-root", default=os.path.join(proj, "derivatives", "e5", "ms_cv"))
    ap.add_argument("--bench-root", default=os.path.join(proj, "derivatives", "e3"))
    ap.add_argument("--bench-tag", default="official_long200_sharedF")
    ap.add_argument("--prep-root", default=os.path.join(proj, "derivatives", "prep_nbest"))
    ap.add_argument("--subjects-table", default=os.path.join(proj, "derivatives", "nbest", "subjects.tsv"))
    a = ap.parse_args()

    sp = json.load(open(a.split))
    stem = os.path.splitext(os.path.basename(a.split))[0]
    site_of = sp["site_of"]
    te_tsv = {}
    if os.path.exists(a.subjects_table):
        for r in csv.DictReader(open(a.subjects_table), delimiter="\t"):
            te_tsv[r["subject"]] = float(r["te_ms"]) if r.get("te_ms") else np.nan

    # ---- benchmark splits: which fold did 19_eval_multisite.py use, and did it train on the subject?
    bsp = sorted(glob.glob(os.path.join(a.bench_root, "splits_k*_seed*.json")))
    print("benchmark split files (19_eval_multisite.py takes the FIRST one):")
    for f in bsp:
        print("   ", f)
    bfolds = json.load(open(bsp[0]))["folds"] if bsp else []
    if bfolds:
        print(f"    keys of a fold: {sorted(bfolds[0].keys())}; e.g. test of fold 0: {bfolds[0]['test'][:4]}")
    for k in range(len(bfolds)):
        ck = os.path.join(a.bench_root, a.bench_tag, f"fold{k}", "ckpt_best.pth")
        print(f"    bench fold{k}: ckpt_best {'exists' if os.path.exists(ck) else 'MISSING'} {stamp(mtime(ck))}")

    # ---- per fold
    rows = []
    try:
        import torch
    except Exception:  # noqa: BLE001
        torch = None
    for k, fold in enumerate(sp["folds"]):
        fdir = os.path.join(a.cv_root, f"{stem}_fold{k}")
        ck = os.path.join(fdir, "ckpt_best.pth")
        ck_t = mtime(ck)
        info = ""
        if torch is not None and os.path.exists(ck):
            try:
                c = torch.load(ck, map_location="cpu", weights_only=False)
                meta = c.get("meta", {})
                scal = {kk: v for kk, v in c.items() if isinstance(v, (int, float, str)) and len(str(v)) < 40}
                info = f"te_channel={meta.get('te_channel')} {scal}"
                del c
            except Exception as e:  # noqa: BLE001
                info = f"(cannot read checkpoint: {e})"
        last = os.path.join(fdir, "ckpt_last.pth")
        print(f"\nfold {k}: ckpt_best {stamp(ck_t)}  ckpt_last {stamp(mtime(last))}  {info}")
        ps = os.path.join(fdir, "test_eval", "per_subject.csv")
        mae = {}
        if os.path.exists(ps):
            d = pd.read_csv(ps)
            d = d[d["mask"] == "brain"]
            mae = {(r.subject, r.method): r.MAE for r in d.itertuples()}
            print(f"    per_subject.csv {stamp(mtime(ps))}, {d['subject'].nunique()} subjects")
        else:
            print("    per_subject.csv MISSING")
        for s in fold["test"]:
            ms_d = os.path.join(fdir, "test_eval", "ms", s)
            te_d = os.path.join(fdir, "test_eval", "ms_te307", s)
            ms_t, te_t = mtime(os.path.join(ms_d, SYN)), mtime(os.path.join(te_d, SYN))
            bhits = sorted(glob.glob(os.path.join(fdir, "test_eval", "bench", "fold*", s, SYN)))
            bfold_used = ",".join(h.split(os.sep)[-3] for h in bhits)
            bk = next((i for i, f in enumerate(bfolds) if s in f["test"]), None)
            b_trained = ""
            if bk is None and bfolds:
                b_trained = "not in any bench test fold; fold0 " + ("TRAINED ON IT" if s in bfolds[0].get("train", []) + bfolds[0].get("val", [])
                                         else "not in its train/val")
            rows.append({
                "fold": k, "subject": s, "site": site_of.get(s, "?"),
                "te_tsv": te_tsv.get(s, np.nan),
                "te_ms": te_requested(ms_d), "te_307": te_requested(te_d),
                "ms_vs_307": synth_diff(os.path.join(ms_d, SYN), os.path.join(te_d, SYN), find_mask(a.prep_root, s)),
                "stale_ms": int(ms_t < ck_t) if not np.isnan(ms_t) else -1,
                "stale_307": int(te_t < ck_t) if not np.isnan(te_t) else -1,
                "ms_made": stamp(ms_t), "ms307_made": stamp(te_t),
                "bench_fold_expected": f"fold{0 if bk is None else bk}",
                "bench_fold_used": bfold_used, "bench_note": b_trained,
                "MAE_MS": mae.get((s, "MS"), np.nan), "MAE_MS307": mae.get((s, "MS307"), np.nan),
                "MAE_BENCH": mae.get((s, "BENCH"), np.nan), "MAE_invT1": mae.get((s, "inverted_T1w"), np.nan),
            })

    df = pd.DataFrame(rows)
    df["MS_minus_307"] = df["MAE_MS"] - df["MAE_MS307"]
    out = os.path.join(a.cv_root, "cv_summary")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "eval_check.csv"), index=False, float_format="%.4f")

    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.precision", 4):
        cols = ["fold", "subject", "site", "te_tsv", "te_ms", "te_307", "ms_vs_307", "stale_ms", "stale_307",
                "ms_made", "ms307_made", "MAE_MS", "MAE_MS307", "MAE_BENCH", "bench_fold_expected",
                "bench_fold_used"]
        print("\n== per subject (brain MAE), sorted by MS - MS307 ==")
        print(df.sort_values("MS_minus_307", ascending=False)[cols].to_string(index=False))

    near = df[(df["te_tsv"] - 307).abs() <= 10]
    print(f"\n== subjects with TE within 10 ms of 307 (MS and MS307 should match): {len(near)} ==")
    print(f"   te_ms requested != te_tsv: {int(((near['te_ms'] - near['te_tsv']).abs() > 0.5).sum())}")
    print(f"   synth differs (ms_vs_307 > 0.01): {int((near['ms_vs_307'] > 0.01).sum())}")
    print(f"   MS image older than ckpt_best (stale_ms=1): {int((near['stale_ms'] == 1).sum())}, "
          f"MS307 stale: {int((near['stale_307'] == 1).sum())}")
    print("   by fold, mean |MAE_MS - MAE_MS307|:")
    print(near.groupby("fold")["MS_minus_307"].apply(lambda x: x.abs().mean()).round(4).to_string())
    print(f"\nall folds: stale MS {int((df['stale_ms'] == 1).sum())}, stale MS307 {int((df['stale_307'] == 1).sum())}, "
          f"BENCH fold used != expected {int((df['bench_fold_used'] != df['bench_fold_expected']).sum())}")
    print(f"-> {os.path.join(out, 'eval_check.csv')}")


if __name__ == "__main__":
    main()
