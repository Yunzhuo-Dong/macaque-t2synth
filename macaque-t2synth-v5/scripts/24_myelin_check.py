#!/usr/bin/env python
"""24_myelin_check.py — checks around the myelin analysis of the cross-validated model
(13_myelin_hcp_style.py and 10_myelin.py, run stage by stage by 24b_run_myelin.sh).

What can go wrong, and the check for it:
  1. A recomputed Yerkes19 -> NMT registration can move the surfaces (here once 0.24 mm deeper,
     which turned the myelin map into sulcal stripes).
     -> `pre` requires the fixed registration (--reg-prefix) to exist, so 10/13 reuse it and never
        register again; `surfaces` fails if a new registration appeared in the output folder and,
        with --validated, requires the Yerkes19-in-NMT surfaces to be IDENTICAL to that earlier run.
  2. Parallel jobs under memory pressure can leave corrupt NIfTI files.
     -> `pre` reads every synthetic T2w in full and checks it (finite, in [-1, 1], brain not empty).
  3. An older copy of 10/13 may lack the options used.
     -> `pre` checks that both scripts accept every option used.
  4. Results of different runs must not mix.
     -> `pre` requires an empty output folder; with --validated, `post` checks that the REAL-T2w maps
        and profiles, which do not depend on the model, are identical to that earlier run.

Modes, in order:
  pre       before anything: inputs, options, registration, output folder; writes <out>/subs.txt
  surfaces  after both --prepare steps
  post      after both subject stages: every subject done (and real == --validated run)

Reads only (except subs.txt).
"""
import argparse
import json
import os
import subprocess
import sys

import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SYN = "synthT2w_fast_human_matched_native.nii.gz"
PREFIX = "MacaqueYerkes19_v1.2"
OPTS = {"10_myelin.py": ["--splits", "--prep-root", "--out-root", "--no-lut", "--yerkes-dir", "--reg-prefix",
                         "--synth-pattern", "--subs", "--prepare", "--group"],
        "13_myelin_hcp_style.py": ["--splits", "--prep-root", "--out-root", "--no-lut", "--yerkes-dir",
                                   "--reg-prefix", "--synth-pattern", "--subs", "--prepare", "--group",
                                   "--subjects", "--tag"]}


def parse_args():
    proj = os.environ.get("PROJECT_DIR", ".")
    d = os.path.join(proj, "derivatives")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["pre", "surfaces", "post"])
    ap.add_argument("--split", default=os.path.join(d, "e5", "split_ms_cv5.json"))
    ap.add_argument("--run", default=os.path.join(d, "e5", "ms_cv5"), help="the cross-validated model's folder")
    ap.add_argument("--prep-root", default=os.path.join(d, "prep_nbest"))
    ap.add_argument("--reg-prefix", default=os.path.join(d, "myelin", "yerkes19", "nmt2yerkes_"))
    ap.add_argument("--yerkes-dir", default=os.environ.get("YERKES_DIR", ""))
    ap.add_argument("--out", default=os.path.join(d, "myelin_cv5"))
    ap.add_argument("--validated", help="optional: an earlier, checked myelin run with the same surfaces")
    return ap.parse_args()


def test_subjects(a):
    sp = json.load(open(a.split))
    stem = os.path.splitext(os.path.basename(a.split))[0]
    return [(s, k) for k, f in enumerate(sp["folds"]) for s in f["test"]], stem


def load(f):
    return np.asarray(nib.load(f).dataobj, np.float32)


class Report:
    def __init__(self):
        self.bad = []

    def ok(self, msg):
        print(f"  ok    {msg}")

    def fail(self, msg):
        print(f"  FAIL  {msg}")
        self.bad.append(msg)

    def check(self, cond, msg):
        (self.ok if cond else self.fail)(msg)

    def end(self, what):
        if self.bad:
            print(f"\n{len(self.bad)} problem(s): do NOT continue.")
            sys.exit(1)
        print(f"\nALL OK: {what}")


def pre(a):
    R = Report()
    subs, stem = test_subjects(a)
    print(f"[1] split {a.split}: {len(subs)} test animals")
    R.check(len(subs) > 0 and len({s for s, _ in subs}) == len(subs), f"{len(subs)} distinct test animals")

    print("\n[2] script options")
    for script, opts in OPTS.items():
        p = os.path.join(HERE, script)
        if not os.path.exists(p):
            R.fail(f"{script} not found next to this script")
            continue
        h = subprocess.run([sys.executable, p, "--help"], capture_output=True, text=True).stdout
        miss = [o for o in opts if o not in h]
        R.check(not miss, f"{script} accepts {' '.join(opts)}" + (f"; MISSING {miss}" if miss else ""))

    print("\n[3] fixed registration and template surfaces")
    for f in (a.reg_prefix + "1Warp.nii.gz", a.reg_prefix + "0GenericAffine.mat"):
        R.check(os.path.exists(f), f"exists: {f}")
    missing = []
    for kind in ("white", "pial", "midthickness", "very_inflated"):
        for H in ("L", "R"):
            f = os.path.join(a.yerkes_dir, f"{PREFIX}.{H}.{kind}.32k_fs_LR.surf.gii")
            if not os.path.exists(f):
                missing.append(f)
    for kind in ("MyelinMap_BC", "sulc", "curvature"):
        f = os.path.join(a.yerkes_dir, f"{PREFIX}.{kind}.32k_fs_LR.dscalar.nii")
        if not os.path.exists(f):
            missing.append(f)
    R.check(not missing, f"Yerkes19 files in '{a.yerkes_dir}'" + (f"; missing {missing}" if missing else ""))
    if a.validated:
        for f in ("final/yerkes_surfaces_in_NMT.npz", "hcp_style/yerkes_surfaces_in_NMT.npz"):
            R.check(os.path.exists(os.path.join(a.validated, f)), f"validated run has {f}")

    print("\n[4] per-subject inputs and synthetic T2w, read in full")
    need = ["xfm/nmt2nat_0GenericAffine.mat", "xfm/nmt2nat_1InverseWarp.nii.gz", "native/T2w_brain_sharedF.nii.gz",
            "native/T2w_on_T1w.nii.gz", "native/T2w_fov.nii.gz", "native/brain_mask.nii.gz",
            "native/T1w_brain.nii.gz", "native/T2w_brain.nii.gz", "manifest.json"]
    good = 0
    for s, k in subs:
        prep = os.path.join(a.prep_root, s)
        miss = [n for n in need if not os.path.exists(os.path.join(prep, n))]
        if miss:
            R.fail(f"{s}: missing {miss}")
            continue
        f = os.path.join(a.run, f"{stem}_fold{k}", "test_eval", "ms", s, SYN)
        if not os.path.exists(f):
            R.fail(f"{s}: no synthetic T2w {f}")
            continue
        try:
            y = load(f)
            m = load(os.path.join(prep, "native", "brain_mask.nii.gz")) > 0
        except Exception as e:  # noqa: BLE001
            R.fail(f"{s}: cannot read {f}: {type(e).__name__}: {e}")
            continue
        if y.shape != m.shape:
            R.fail(f"{s}: synthetic {y.shape} vs brain mask {m.shape}")
            continue
        yb = y[m]
        problems = []
        if not np.isfinite(yb).all():
            problems.append("non-finite values")
        if yb.min() < -1.01 or yb.max() > 1.01:
            problems.append(f"range {yb.min():.2f}..{yb.max():.2f}")
        if np.mean(yb == 0) > 0.05:
            problems.append(f"{100 * np.mean(yb == 0):.0f}% of brain exactly 0")
        if problems:
            R.fail(f"{s}: {', '.join(problems)}")
            continue
        good += 1
    R.check(good == len(subs), f"{good}/{len(subs)} synthetic T2w readable and plausible")

    print("\n[5] output folder")
    busy = [x for x in ("final", "hcp_style") if os.path.exists(os.path.join(a.out, x))
            and os.listdir(os.path.join(a.out, x))]
    R.check(not busy, f"{a.out} has no earlier results" + (f" (found {busy}: move them away first)" if busy else ""))
    if a.validated:
        R.check(os.path.abspath(a.out) != os.path.abspath(a.validated), "output folder is not the validated run")
    if not R.bad:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "subs.txt"), "w") as fh:
            fh.write("\n".join(s for s, _ in subs) + "\n")
        print(f"  wrote {os.path.join(a.out, 'subs.txt')} ({len(subs)} animals)")
    R.end("inputs ready; next: the two --prepare steps")


def surfaces(a):
    R = Report()
    for sub in ("hcp_style", "final"):
        fn = os.path.join(a.out, sub, "yerkes_surfaces_in_NMT.npz")
        if not os.path.exists(fn):
            R.fail(f"{fn} missing (prepare not run?)")
            continue
        R.ok(f"{sub}: Yerkes19 surfaces in NMT written")
        if a.validated:
            n, o = np.load(fn), np.load(os.path.join(a.validated, sub, "yerkes_surfaces_in_NMT.npz"))
            keys = sorted(o.files)
            if sorted(n.files) != keys:
                R.fail(f"{sub}: different contents {sorted(n.files)} vs {keys}")
                continue
            md = max(float(np.max(np.abs(n[k].astype(float) - o[k].astype(float)))) for k in keys)
            R.check(md < 1e-6, f"{sub}: identical to the validated run (max diff {md:.2e} mm)")
    for p in (os.path.join(a.out, "final", "nmt2yerkes_1Warp.nii.gz"),
              os.path.join(a.out, "yerkes19", "nmt2yerkes_1Warp.nii.gz")):
        if os.path.exists(p):
            R.fail(f"a NEW registration was computed ({p}): the fixed one was not reused")
    R.end("surfaces ready; next: the subject stages")


def post(a):
    R = Report()
    subs, _ = test_subjects(a)
    names = [s for s, _ in subs]
    plan = (("13 maps", "hcp_style", "vertex_maps.npz",
             [f"{h}_{v}" for h in ("lh", "rh") for v in ("real_hcp", "real_n4")]),
            ("10 profiles", "final", "profiles.npz", ["lh_real", "rh_real"]))
    for label, sub, fname, real_keys in plan:
        print(f"\n[{label}] {os.path.join(a.out, sub)}")
        done = [s for s in names if os.path.exists(os.path.join(a.out, sub, s, fname))]
        missing = sorted(set(names) - set(done))
        R.check(not missing, f"{len(done)}/{len(names)} animals finished" + (f"; missing {missing}" if missing else ""))
        if not a.validated:
            continue
        diffs, nan_bad, no_old = [], [], []
        for s in done:
            fo = os.path.join(a.validated, sub, s, fname)
            if not os.path.exists(fo):
                no_old.append(s)
                continue
            n, o = np.load(os.path.join(a.out, sub, s, fname)), np.load(fo)
            worst = 0.0
            for k in real_keys:
                if k not in n.files or k not in o.files:
                    R.fail(f"{label} {s}: {k} missing")
                    worst = np.inf
                    break
                x, y = n[k].astype(float), o[k].astype(float)
                ok = np.isfinite(x) & np.isfinite(y)
                worst = max(worst, float(np.max(np.abs(x[ok] - y[ok]))) if ok.any() else np.inf)
                if not np.array_equal(np.isfinite(x), np.isfinite(y)):
                    nan_bad.append(s)
            diffs.append((s, worst))
        if no_old:
            R.fail(f"no validated result to compare for {no_old}")
        top = max(diffs, key=lambda t: t[1]) if diffs else ("-", np.nan)
        R.check(diffs and top[1] < 1e-4 and not nan_bad,
                f"real-T2w results identical to the validated run in {sum(d < 1e-4 for _, d in diffs)}/{len(diffs)} "
                f"animals (largest diff {top[1]:.2e}, {top[0]})"
                + (f"; different cortex coverage in {sorted(set(nan_bad))}" if nan_bad else ""))
    R.end("subject stages complete; next: the group stages")


def main():
    a = parse_args()
    {"pre": pre, "surfaces": surfaces, "post": post}[a.mode](a)


if __name__ == "__main__":
    main()
