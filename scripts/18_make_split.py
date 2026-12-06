#!/usr/bin/env python
"""18_make_split.py — one fixed train / val / test split over all sites, for multi-site training.

Reads derivatives/nbest/subjects.tsv (17_add_site.py) and keeps the included subjects whose
derivatives/prep_nbest/<sub>/manifest.json passed the automatic checks. Per site (random, --seed):
  test  2 subjects if the site has >= 8, else 1
  val   2 if >= 15, 1 if >= 5, else 0
  train the rest
--force-test puts given subjects into test (e.g. AMU's sub-032214, whose T2w protocol matches
UC Davis). --holdout-site puts a whole site into test: never trained on, never validated on
= the real "unseen site" question.
Writes <out-root>/split_<name>.json with the lists, each subject's site and T2w echo time.

Subjects that failed only the T2w-coverage or grid-margin check are kept for training (never
val / test) when the T2w still covers >= --min-t2-coverage of the brain and the brain stays
>= --min-margin voxels from the grid edge; the rest are listed as not used.

Cross-validation (--kfold K): every subject that is not training-only is tested exactly once;
folds are filled site by site, so every fold mixes sites. Writes "folds" and "subjects" (the
format 10_myelin.py also reads).

Usage:
    source ganmat_env.sh
    "$VENV_PY" 18_make_split.py --name ms_cv5 --kfold 5 --exclude sub-032207 sub-m03
    "$VENV_PY" 18_make_split.py --name ms_v1 --force-test sub-032214
    "$VENV_PY" 18_make_split.py --name ms_v1_holdout_mcgill --force-test sub-032214 --holdout-site mcgill
"""
import argparse
import csv
import json
import os
import sys

import numpy as np


def kfold(a, site_of, te_of, flagged, skipped, rng):
    K = a.kfold
    folds = [{"train": [], "val": [], "test": []} for _ in range(K)]
    counter = 0  # continues across sites, so small sites do not all land in fold 0
    print(f"{'site':14s} {'n':>3s} {'CV':>3s}  test subjects per fold")
    for site in sorted(set(site_of.values())):
        subs = sorted(s for s in site_of if site_of[s] == site)
        clean = [str(x) for x in rng.permutation([s for s in subs if s not in flagged])]
        test_of = {}
        for s in clean:
            test_of[s] = counter % K
            counter += 1
        n_val = 2 if len(subs) >= 15 else (1 if len(subs) >= 5 else 0)
        for k in range(K):
            test = [s for s in clean if test_of[s] == k]
            pool = [s for s in clean if test_of[s] != k]
            # validation: the next clean subjects after this fold's test subjects, rotating with k
            val = [pool[(k * n_val + j) % len(pool)] for j in range(n_val)] if pool and n_val else []
            val = list(dict.fromkeys(val))
            folds[k]["test"] += test
            folds[k]["val"] += val
            folds[k]["train"] += [s for s in subs if s not in test and s not in val]
        print(f"{site:14s} {len(subs):3d} {len(clean):3d}  " +
              " | ".join(" ".join(sorted(s for s in clean if test_of[s] == k)) or "-" for k in range(K)))
    for f in folds:
        for key in f:
            f[key] = sorted(f[key])
    for k, f in enumerate(folds):
        print(f"fold {k}: train {len(f['train'])}, val {len(f['val'])}, test {len(f['test'])}")
    for s, why in sorted(flagged.items()):
        print(f"  training only (never tested): {s} ({why})")
    for s, why in sorted(skipped.items()):
        print(f"  not used: {s} ({why})")
    os.makedirs(a.out_root, exist_ok=True)
    out = os.path.join(a.out_root, f"split_{a.name}.json")
    if os.path.exists(out):
        sys.exit(f"{out} exists: choose another --name (models trained on it would no longer match)")
    subjects = sorted(s for f in folds for s in f["test"])
    json.dump({"name": a.name, "seed": a.seed, "k": K, "folds": folds, "subjects": subjects,
               "training_only": sorted(flagged), "excluded": sorted(skipped),
               "site_of": site_of, "te_ms_of": te_of}, open(out, "w"), indent=2)
    print(f"{len(subjects)} subjects get an out-of-sample prediction -> {out}")


def main():
    proj = os.environ.get("PROJECT_DIR", ".")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--subjects", default=os.path.join(proj, "derivatives", "nbest", "subjects.tsv"))
    ap.add_argument("--prep-root", default=os.path.join(proj, "derivatives", "prep_nbest"))
    ap.add_argument("--out-root", default=os.path.join(proj, "derivatives", "e5"))
    ap.add_argument("--force-test", nargs="*", default=[])
    ap.add_argument("--holdout-site", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kfold", type=int, default=0,
                    help="site-stratified k-fold cross-validation: every usable (not training-only) subject is a "
                         "test subject in exactly one fold; writes 'folds' (train/val/test each) and 'subjects'")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="subjects left out completely (e.g. a broken T1w/T2w pair)")
    ap.add_argument("--min-t2-coverage", type=float, default=0.95,
                    help="a subject that failed only the T2w field-of-view check is still used (for training "
                         "only; the loss ignores voxels without T2w) if this fraction of its brain is covered")
    ap.add_argument("--min-brain-ml", type=float, default=45.0,
                    help="same for the brain-volume check (60-130 ml, set for rhesus): cynomolgus brains are smaller")
    ap.add_argument("--min-margin", type=int, default=1,
                    help="same for the grid-margin check: smallest accepted distance (voxels) brain -> grid edge")
    a = ap.parse_args()

    site_of, te_of, skipped, flagged = {}, {}, {}, {}
    for r in csv.DictReader(open(a.subjects), delimiter="\t"):
        if r["include"] != "1":
            continue
        s = r["subject"]
        if s in a.exclude:
            skipped[s] = "--exclude"
            continue
        mp = os.path.join(a.prep_root, s, "manifest.json")
        if not os.path.exists(mp):
            skipped[s] = "not preprocessed"
            continue
        m = json.load(open(mp))
        if not m.get("auto_checks_passed"):
            bad = [k for k, v in m.get("auto_checks", {}).items() if not v]
            st = m.get("stages", {})
            cov = st.get("05_t2", {}).get("t2_fov_coverage_of_brain", 0) or 0
            mar = st.get("06_grid", {}).get("grid_min_margin_vox", -1)
            mar = -1 if mar is None else mar
            vol = st.get("04_mask", {}).get("brain_volume_ml", 0) or 0
            ok = all((k.startswith("t2_fov_covers") and cov >= a.min_t2_coverage) or
                     (k.startswith("grid_margin") and mar >= a.min_margin) or
                     (k.startswith("brain_volume") and a.min_brain_ml <= vol <= 130) for k in bad)
            if not ok:
                skipped[s] = f"failed {bad} (T2 coverage {cov:.3f}, grid margin {mar}, brain {vol:.1f} ml)"
                continue
            flagged[s] = f"T2 coverage {cov:.3f}, grid margin {mar}, brain {vol:.1f} ml"  # training only
        site_of[s], te_of[s] = r["site"], float(r["te_ms"])
    unknown = [s for s in a.force_test if s not in site_of]
    if unknown:
        sys.exit(f"--force-test subjects not available: {unknown}")

    rng = np.random.default_rng(a.seed)
    if a.kfold:
        return kfold(a, site_of, te_of, flagged, skipped, rng)
    split = {"train": [], "val": [], "test": []}
    print(f"{'site':14s} {'n':>3s} {'train':>5s} {'val':>4s} {'test':>4s}  test subjects")
    for site in sorted(set(site_of.values())):
        subs = sorted(s for s in site_of if site_of[s] == site)
        if site in a.holdout_site:
            test, val = subs, []
        else:
            forced = [s for s in subs if s in a.force_test]
            rest = [str(x) for x in rng.permutation([s for s in subs if s not in forced and s not in flagged])]
            rest += sorted(s for s in subs if s in flagged and s not in forced)  # flagged: training only
            n = len(subs)
            n_test = max(2 if n >= 8 else 1, len(forced))
            n_val = 2 if n >= 15 else (1 if n >= 5 else 0)
            if n - n_test - n_val < 1:
                n_val = max(0, n - n_test - 1)
            test = forced + rest[:n_test - len(forced)]
            val = rest[n_test - len(forced):n_test - len(forced) + n_val]
        train = [s for s in subs if s not in test and s not in val]
        split["train"] += train
        split["val"] += val
        split["test"] += test
        print(f"{site:14s} {len(subs):3d} {len(train):5d} {len(val):4d} {len(test):4d}  {' '.join(sorted(test))}"
              + ("   (whole site held out)" if site in a.holdout_site else ""))
    for k in split:
        split[k] = sorted(split[k])
    print(f"{'total':14s} {len(site_of):3d} {len(split['train']):5d} {len(split['val']):4d} {len(split['test']):4d}")
    for s, why in sorted(flagged.items()):
        print(f"  training only: {s} ({why})")
    for s, why in sorted(skipped.items()):
        print(f"  not used: {s} ({why})")
    os.makedirs(a.out_root, exist_ok=True)
    out = os.path.join(a.out_root, f"split_{a.name}.json")
    if os.path.exists(out):
        sys.exit(f"{out} exists: choose another --name (models trained on it would no longer match)")
    json.dump({"name": a.name, "seed": a.seed, "holdout_sites": a.holdout_site, **split,
               "site_of": site_of, "te_ms_of": te_of}, open(out, "w"), indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
