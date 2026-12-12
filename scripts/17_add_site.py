#!/usr/bin/env python
"""17_add_site.py — register one site's macaques for multi-site training.

Scans a PRIME-DE site folder (BIDS: sub-*/[ses-*/]anat/), picks each subject's T1w and T2w
(first session, run-1 first), reads the T2w json sidecar and decides whether the T2w can be a
training target:
  excluded  FLAIR / inversion recovery (InversionTime set, 'ir' in SequenceName, IR in ScanningSequence,
            FLAIR in the description), echo time < 50 ms (gradient echo / proton density, not T2w),
            echo time unknown and no --te-ms given, missing T1w or T2w, or listed in --exclude
  TE        EchoTime from the json (s -> ms); --te-ms fills it where the json has none
            (UC Davis 307, Mount Sinai-S 539: PRIME-DE site pages)
Writes / updates
  derivatives/nbest/subjects.tsv   subject, site, te_ms, include, reason, t1, t2, t1_vox, t2_vox, t2_sequence
  derivatives/nbest/inputs.tsv     subject, T1w, T2w of the included subjects (read by 13_nbest_pipeline.sh)
Re-running a site replaces that site's rows. Prints the table; nothing else is changed.

Usage:
    source ganmat_env.sh
    D=$WORKSPACE/data
    "$VENV_PY" 17_add_site.py --site ucdavis  --root $D/PRIME-DE_UCDavis_full/site-ucdavis --te-ms 307
    "$VENV_PY" 17_add_site.py --site mssm2    --root $D/PRIME-DE_mountsinai-s/site-mountsinai-S --te-ms 539
    "$VENV_PY" 17_add_site.py --site amu      --root $D/PRIME-DE_amu/site-amu
    "$VENV_PY" 17_add_site.py --site mssm1    --root <downloaded folder> --te-ms 366
    then: bash 13_nbest_pipeline.sh <the newly included subjects>   (printed at the end)
"""
import argparse
import csv
import glob
import json
import os
import re

import nibabel as nib

COLS = ["subject", "site", "te_ms", "include", "reason", "t1", "t2", "t1_vox", "t2_vox", "t2_sequence"]


def pick(files):
    """First session, then run-1, then the shortest name."""
    def key(f):
        ses = re.search(r"ses-([^_/]+)", f)
        run = re.search(r"run[-_](\d+)", os.path.basename(f))
        return (ses.group(1) if ses else "", int(run.group(1)) if run else 0, len(os.path.basename(f)), f)
    return sorted(files, key=key)[0] if files else None


def sidecar(nii):
    j = re.sub(r"\.nii(\.gz)?$", ".json", nii)
    return json.load(open(j)) if os.path.exists(j) else {}


def vox(p):
    try:
        return "x".join(f"{z:.2f}" for z in nib.load(p).header.get_zooms()[:3])
    except Exception:  # noqa: BLE001
        return "?"


def judge_t2(js, te_default):
    seq = " ".join(str(js.get(k, "")) for k in ("SequenceName", "ScanningSequence", "PulseSequenceDetails",
                                                 "SeriesDescription", "ProtocolName")).strip()
    ti = js.get("InversionTime")
    low = seq.lower()
    scan = js.get("ScanningSequence", "")
    scan = set(scan) if isinstance(scan, list) else set(str(scan).replace("\\", "_").split("_"))
    if (ti not in (None, 0)) or re.search(r"(^|_)[a-z]*ir(_|\d|$)", str(js.get("SequenceName", "")).lower()) \
            or "IR" in scan or "flair" in low:
        return None, f"FLAIR / inversion recovery (TI={ti}, {seq[:60]})", seq
    te = js.get("EchoTime")
    te_ms = float(te) * 1000 if te not in (None, "") else te_default
    if te_ms is None:
        return None, "echo time unknown (give --te-ms)", seq
    if te_ms < 50:
        return te_ms, f"echo time {te_ms:.1f} ms: not a T2w spin echo", seq
    return te_ms, "", seq


def main():
    proj = os.environ.get("PROJECT_DIR", ".")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, help="short site name used in tables and splits")
    ap.add_argument("--root", required=True, help="the site's BIDS folder (contains sub-*)")
    ap.add_argument("--te-ms", type=float, help="T2w echo time where the json has none")
    ap.add_argument("--exclude", nargs="*", default=[], help="subjects to leave out (e.g. failed QC)")
    ap.add_argument("--nbest-dir", default=os.path.join(proj, "derivatives", "nbest"))
    a = ap.parse_args()
    a.root = os.path.abspath(a.root)
    os.makedirs(a.nbest_dir, exist_ok=True)

    rows = []
    for sd in sorted(glob.glob(os.path.join(a.root, "sub-*"))):
        if not os.path.isdir(sd):
            continue
        s = os.path.basename(sd)
        # "*T1w*" / "*T2w*": also names like sub-x_ses-002_acq-SPACE_T2w_run_1.nii.gz (McGill)
        t1s = [f for f in glob.glob(os.path.join(sd, "**", "anat", "*T1w*.nii*"), recursive=True)
               if not re.search(r"inv-?\d|_inv", os.path.basename(f), re.I)]
        if not t1s:
            t1s = glob.glob(os.path.join(sd, "**", "anat", "*UNIT1.nii*"), recursive=True)
        t2s = glob.glob(os.path.join(sd, "**", "anat", "*T2w*.nii*"), recursive=True)
        t1 = pick(t1s)
        ses = re.search(r"ses-([^_/]+)", t1 or "")
        same = [f for f in t2s if ses and f"ses-{ses.group(1)}" in f]  # prefer a T2w of the T1w's session
        t2 = pick(same or t2s)
        r = {"subject": s, "site": a.site, "te_ms": "", "include": 0, "reason": "", "t1": t1 or "", "t2": t2 or "",
             "t1_vox": vox(t1) if t1 else "", "t2_vox": vox(t2) if t2 else "", "t2_sequence": ""}
        if not t1 or not t2:
            r["reason"] = "no T1w" if not t1 else "no T2w"
        else:
            te, why, seq = judge_t2(sidecar(t2), a.te_ms)
            r.update(te_ms=f"{te:.1f}" if te else "", reason=why, t2_sequence=seq[:80])
            if s in a.exclude:
                r["reason"] = "excluded by hand"
            r["include"] = int(not r["reason"])
        rows.append(r)
    if not rows:
        raise SystemExit(f"no sub-* folders in {a.root}")

    tsv = os.path.join(a.nbest_dir, "subjects.tsv")
    old = [r for r in csv.DictReader(open(tsv), delimiter="\t")] if os.path.exists(tsv) else []
    keep = [r for r in old if r["site"] != a.site and r["subject"] not in {x["subject"] for x in rows}]
    allrows = sorted(keep + rows, key=lambda r: (r["site"], r["subject"]))
    with open(tsv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t")
        w.writeheader()
        w.writerows(allrows)

    inp = os.path.join(a.nbest_dir, "inputs.tsv")
    known = {}
    if os.path.exists(inp):
        for line in open(inp):
            if line.strip():
                s, t1, t2 = line.rstrip("\n").split("\t")
                known[s] = (t1, t2)
    for r in rows:
        if r["include"]:
            known[r["subject"]] = (r["t1"], r["t2"])
        else:
            known.pop(r["subject"], None)
    with open(inp, "w") as fh:
        for s in sorted(known):
            fh.write(f"{s}\t{known[s][0]}\t{known[s][1]}\n")

    print(f"{'subject':12s} {'inc':3s} {'TE ms':>6s} {'T1 voxel':>15s} {'T2 voxel':>15s}  reason / T2 sequence")
    for r in rows:
        print(f"{r['subject']:12s} {('yes' if r['include'] else 'NO'):3s} {r['te_ms']:>6s} {r['t1_vox']:>15s} "
              f"{r['t2_vox']:>15s}  {r['reason'] or r['t2_sequence']}")
    inc = [r["subject"] for r in rows if r["include"]]
    print(f"\n{a.site}: {len(inc)}/{len(rows)} included -> {tsv}, {inp}")
    if inc:
        print(f"preprocess them with:\n  JOBS=4 GPU=1 bash 13_nbest_pipeline.sh {' '.join(inc)}")


if __name__ == "__main__":
    main()
