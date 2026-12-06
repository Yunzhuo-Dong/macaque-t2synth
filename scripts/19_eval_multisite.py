#!/usr/bin/env python
"""19_eval_multisite.py — test-set results per site: multi-site model vs the UC Davis benchmark.

For the test subjects of a split from 18_make_split.py, runs 05_e2_zeroshot.py (native space,
brain mask and 'core' mask, sharedF target) with
  MS      the multi-site model, asked for each subject's own T2w echo time
  MS307   the same model asked for TE 307 ms (UC Davis-like output; shows what the TE channel does)
  BENCH   the UC Davis-only benchmark (e3/<bench-tag>): for a UC Davis subject the fold whose test
          set held it (never trained on it), for every other subject fold 0
and summarises MAE / PSNR / Pearson r / SSIM per site and over sites (each site weighted once).
Writes <out-root>/per_subject.csv, per_site.csv.

Usage:
    source ganmat_env.sh
    "$VENV_PY" 19_eval_multisite.py --split $PROJECT_DIR/derivatives/e5/split_ms_v1.json \\
        --checkpoint $PROJECT_DIR/derivatives/e5/<tag>/split_ms_v1/ckpt_best.pth
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = ["MAE", "PSNR", "pearson_r", "SSIM"]


def run05(a, subs, ckpt, label, out, extra=()):
    cmd = [sys.executable, os.path.join(HERE, "05_e2_zeroshot.py"), "--subs", *subs, "--checkpoint", ckpt,
           "--label", label, "--segs", "fast", "--variants", "human_matched", "--target", a.target,
           "--prep-root", a.prep_root, "--out-root", out, "--allow-unreviewed", *extra]
    if a.device:
        cmd += ["--device", a.device]
    print(f"\n== {label}: {len(subs)} subjects -> {out}", flush=True)
    r = subprocess.run(cmd)
    if r.returncode:
        print(f"!! 05_e2_zeroshot.py returned {r.returncode} for {label} (some subjects failed?)")
    f = os.path.join(out, f"{label.lower()}_metrics.csv")
    return pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()


def main():
    proj = os.environ.get("PROJECT_DIR", ".")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--checkpoint", help="multi-site model (ckpt_best.pth)")
    ap.add_argument("--prep-root", default=os.path.join(proj, "derivatives", "prep_nbest"))
    ap.add_argument("--bench-root", default=os.path.join(proj, "derivatives", "e3"))
    ap.add_argument("--bench-tag", default="official_long200_sharedF")
    ap.add_argument("--target", default="sharedF", choices=["sharedF", "n4"])
    ap.add_argument("--canonical-te", type=float, default=307.0)
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--out-root", help="default: <checkpoint folder>/test_eval")
    ap.add_argument("--device")
    ap.add_argument("--fold", type=int, help="cross-validation split: evaluate this fold's test subjects")
    ap.add_argument("--collect", help="glob of the folds' per_subject.csv: merge them and summarise only "
                    "(needs --out-root)")
    ap.add_argument("--exclude", nargs="*", default=[], help="subjects left out of the summary tables "
                    "(e.g. unreliable reference T2w)")
    a = ap.parse_args()
    sp = json.load(open(a.split))
    site_of = sp["site_of"]
    if a.collect:
        files = sorted(glob.glob(a.collect))
        if not files or not a.out_root:
            sys.exit("--collect matched no file, or --out-root missing")
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        print(f"{len(files)} folds, {df['subject'].nunique()} subjects")
        summarise(df, a, site_of, a.out_root)
        return
    if "folds" in sp:
        if a.fold is None:
            sys.exit("cross-validation split: give --fold (or --collect)")
        test = sp["folds"][a.fold]["test"]
    else:
        test = sp["test"]
    if not a.checkpoint:
        sys.exit("--checkpoint is required")
    out = a.out_root or os.path.join(os.path.dirname(os.path.abspath(a.checkpoint)), "test_eval")
    os.makedirs(out, exist_ok=True)

    frames = [run05(a, test, a.checkpoint, "MS", os.path.join(out, "ms"))]
    meta = {}
    try:
        import torch
        meta = torch.load(a.checkpoint, map_location="cpu", weights_only=False).get("meta", {})
    except Exception:  # noqa: BLE001
        pass
    if meta.get("te_channel"):
        frames.append(run05(a, test, a.checkpoint, "MS307", os.path.join(out, "ms_te307"),
                            ["--te-ms", str(a.canonical_te)]))
    if not a.no_bench:
        bsp = sorted(glob.glob(os.path.join(a.bench_root, "splits_k*_seed*.json")))
        folds = json.load(open(bsp[0]))["folds"] if bsp else []
        by_fold = {}
        for s in test:
            k = next((i for i, f in enumerate(folds) if s in f["test"]), 0)
            by_fold.setdefault(k, []).append(s)
        for k, subs in sorted(by_fold.items()):
            ck = os.path.join(a.bench_root, a.bench_tag, f"fold{k}", "ckpt_best.pth")
            frames.append(run05(a, subs, ck, "BENCH", os.path.join(out, "bench", f"fold{k}")))

    df = pd.concat([f for f in frames if len(f)], ignore_index=True)
    keep = df["method"].str.match(r"^(MS|MS307|BENCH)_") | df["method"].str.startswith("E0_T1w_inverted")
    df = df[keep].copy()
    df["method"] = df["method"].str.replace(r"_fast_human_matched$", "", regex=True)
    df.loc[df["method"].str.startswith("E0_T1w_inverted"), "method"] = "inverted_T1w"
    df = df.drop_duplicates(["subject", "method", "mask"])
    df["site"] = df["subject"].map(site_of)
    df.to_csv(os.path.join(out, "per_subject.csv"), index=False, float_format="%.5f")
    summarise(df, a, site_of, out)


def summarise(df, a, site_of, out):
    df = df.copy()
    df["site"] = df["subject"].map(site_of)
    if a.exclude:
        print(f"left out of the tables: {', '.join(a.exclude)}")
        df = df[~df["subject"].isin(a.exclude)]
    os.makedirs(out, exist_ok=True)
    site = df.groupby(["mask", "site", "method"])[METRICS].mean().reset_index()
    n = df[df["method"] == "MS"].groupby(["mask", "site"])["subject"].nunique().rename("n").reset_index()
    site = site.merge(n, on=["mask", "site"], how="left")
    overall = site.groupby(["mask", "method"])[METRICS].mean().reset_index()
    overall["site"] = "ALL (sites equal)"
    subj = df.groupby(["mask", "method"])[METRICS].mean().reset_index()
    subj["site"] = "ALL (subjects equal)"
    table = pd.concat([site, overall, subj], ignore_index=True)
    table.to_csv(os.path.join(out, "per_site.csv"), index=False, float_format="%.4f")
    order = {"MS": 0, "MS307": 1, "BENCH": 2, "inverted_T1w": 3}
    for mask in ("brain", "core"):
        t = table[table["mask"] == mask].copy()
        t["o"] = t["method"].map(order)
        t = t.sort_values(["site", "o"]).drop(columns=["o", "mask"])
        print(f"\n== test set, {mask} mask, target {a.target} (mean per site) ==")
        with pd.option_context("display.width", 200, "display.precision", 4):
            print(t.to_string(index=False))
    # paired comparison per subject: MS vs BENCH (brain mask)
    b = df[df["mask"] == "brain"].pivot_table(index="subject", columns="method", values="MAE")
    if {"MS", "BENCH"} <= set(b.columns):
        bb = b[["MS", "BENCH"]].dropna()
        if len(bb) >= 5:
            from scipy import stats
            p = stats.wilcoxon(bb["MS"], bb["BENCH"]).pvalue
            print(f"\nMS better than BENCH (brain MAE) in {int((bb['MS'] < bb['BENCH']).sum())}/{len(bb)} subjects, "
                  f"Wilcoxon p = {p:.3g}")
    print(f"\n-> {out}/per_site.csv")


if __name__ == "__main__":
    main()
