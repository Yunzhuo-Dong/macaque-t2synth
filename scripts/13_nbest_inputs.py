#!/usr/bin/env python
"""13_nbest_inputs.py — helper of 13_nbest_pipeline.sh.

  13_nbest_inputs.py <prep_root> <nbest_dir> [subs...]
      raw T1w/T2w paths of every known subject -> <nbest_dir>/inputs.tsv (sub, T1w, T2w);
      paths come from an earlier inputs.tsv and from <prep_root>/<sub>/manifest.json while those
      exist (AMU: the uncropped T1w). Copies the raw T1w of this run's subjects to
      <nbest_dir>/data/<sub>_T1w.nii.gz and lists them in <nbest_dir>/run_subjects.txt.
  13_nbest_inputs.py --summary <out_root> subs...
      one line per subject: brain volume, grid margin, failed automatic checks.
"""
import glob
import json
import os
import shutil
import sys


def inputs(prep, nb, subs):
    known = {}
    tsv = os.path.join(nb, "inputs.tsv")
    if os.path.exists(tsv):
        for line in open(tsv):
            if line.strip():
                s, t1, t2 = line.rstrip("\n").split("\t")
                known[s] = (t1, t2)
    for m in glob.glob(os.path.join(prep, "sub-*", "manifest.json")):
        i = json.load(open(m))["inputs"]
        known[os.path.basename(os.path.dirname(m))] = (i.get("T1w_uncropped", i["T1w"]), i["T2w"])
    subs = subs or sorted(known)
    missing = [s for s in subs if s not in known]
    if missing:
        sys.exit(f"no raw T1w/T2w paths known for {missing}")
    os.makedirs(os.path.join(nb, "data"), exist_ok=True)
    for s in subs:
        dst = os.path.join(nb, "data", f"{s}_T1w.nii.gz")
        if not os.path.exists(dst):
            shutil.copy(known[s][0], dst)
    with open(tsv, "w") as fh:  # every known subject, not only this run's
        for s in sorted(known):
            fh.write(f"{s}\t{known[s][0]}\t{known[s][1]}\n")
    with open(os.path.join(nb, "run_subjects.txt"), "w") as fh:
        fh.write("\n".join(subs) + "\n")
    print(f"[1] {len(subs)} subjects in this run; raw paths of {len(known)} subjects kept in {tsv}")


def summary(out, subs):
    print(f"{'subject':12s} {'brain_ml':>8s} {'margin':>6s}  checks")
    for s in subs:
        p = os.path.join(out, s, "manifest.json")
        if not os.path.exists(p):
            print(f"{s:12s} no manifest")
            continue
        m = json.load(open(p))
        st, ac = m.get("stages", {}), m.get("auto_checks", {})
        bad = [k for k, v in ac.items() if not v]
        print(f"{s:12s} {st.get('04_mask', {}).get('brain_volume_ml', float('nan')):8.1f} "
              f"{str(st.get('06_grid', {}).get('grid_min_margin_vox')):>6s}  "
              f"{'all passed' if ac and not bad else (bad or 'not finished')}")


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        summary(sys.argv[2], sys.argv[3:])
    else:
        inputs(sys.argv[1], sys.argv[2], sys.argv[3:])
