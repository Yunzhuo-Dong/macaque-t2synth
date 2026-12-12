#!/usr/bin/env python
"""04r_nmt_register.py — NMT v2.1 -> native nonlinear registration on skull-stripped brains.

The nBEST preprocessing (04_preprocess.py --mask-from) skips stage 03, the whole-head NMT
registration that failed at other sites. The myelin analysis (10_myelin.py) still needs
NMT -> native warps to bring the Yerkes19 cortical surfaces onto every subject. Here they are
computed brain to brain:
  fixed   native/T1w_brain_reg.nii.gz   (nBEST mask, N4, 0.6 mm)
  moving  NMT_v2.1_sym_05mm_SS
  start   xfm/brainaff_0GenericAffine.mat (stage 06: rigid + affine NMT brain -> T1w brain)
  then    SyN, CC radius 3, inside the dilated brain mask
Writes xfm/nmt2nat_0GenericAffine.mat, nmt2nat_1Warp.nii.gz, nmt2nat_1InverseWarp.nii.gz
(the names 10_myelin.py reads) and QC per subject:
  dice     warped NMT brain mask vs the nBEST mask
  r, r_hp  correlation of warped NMT brain with the subject's T1w inside the mask,
           raw and after removing 3 mm smooth trends (insensitive to residual bias)
  qc/qc_nmt2nat.png  three planes, warped NMT GM/WM boundary on the subject's T1w
-> <prep-root>/nmt2nat_qc.csv

Usage (tmux):
    source ganmat_env.sh
    "$VENV_PY" 04r_nmt_register.py --subs sub-032127 --jobs 1          # look at one first
    "$VENV_PY" 04r_nmt_register.py --jobs 6                              # every preprocessed subject
"""
import argparse
import csv
import glob
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import nibabel as nib
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))


def prep_module():
    spec = importlib.util.spec_from_file_location("prep04", os.path.join(HERE, "04_preprocess.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run(cmd, log):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    log.write("$ " + " ".join(map(str, cmd)) + "\n" + r.stdout[-3000:] + r.stderr[-3000:] + "\n")
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} failed (see {log.name})")


def hp(x, m, sig):
    w = ndimage.gaussian_filter(m.astype(np.float32), sig)
    lo = ndimage.gaussian_filter(np.where(m, x, 0).astype(np.float32), sig) / np.maximum(w, 1e-3)
    return x - lo


def register(sub, a, nmt, threads):
    d = os.path.join(a.prep_root, sub)
    x = os.path.join(d, "xfm", "nmt2nat_")
    fixed = os.path.join(d, "native", "T1w_brain_reg.nii.gz")
    init = os.path.join(d, "xfm", "brainaff_0GenericAffine.mat")
    mask = os.path.join(d, "native", "brain_mask.nii.gz")
    for f in (fixed, init, mask):
        if not os.path.exists(f):
            raise RuntimeError(f"missing {f} (run 04_preprocess.py first)")
    t0 = time.time()
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(threads)
    with open(os.path.join(d, "nmt2nat.log"), "w") as log, tempfile.TemporaryDirectory(dir=d) as td:
        if a.force or not os.path.exists(x + "1InverseWarp.nii.gz"):
            # registration mask on the fixed (0.6 mm) grid: nBEST mask dilated by ~2 mm
            fi = nib.load(fixed)
            run(["antsApplyTransforms", "-d", 3, "-i", mask, "-r", fixed, "-o", f"{td}/m.nii.gz",
                 "-n", "NearestNeighbor"], log)
            m = np.asarray(nib.load(f"{td}/m.nii.gz").dataobj) > 0
            vox = float(min(fi.header.get_zooms()[:3]))
            md = ndimage.binary_dilation(m, iterations=max(1, int(round(2.0 / vox))))
            nib.save(nib.Nifti1Image(md.astype(np.uint8), fi.affine), f"{td}/mdil.nii.gz")
            run(["antsRegistration", "-d", 3, "-v", 1, "--float", 1, "-o", f"[{x}]", "-n", "Linear",
                 "-w", "[0.005,0.995]", "-r", init, "-x", f"[{td}/mdil.nii.gz,NULL]",
                 "-t", "SyN[0.1,3,0]", "-m", f"CC[{fixed},{nmt['ss_reg']},1,3]",
                 "-c", "[100x70x30,1e-7,10]", "-f", "4x2x1", "-s", "2x1x0vox"], log)
        # ---- QC on the native grid
        ref = mask
        chain = ["-t", x + "1Warp.nii.gz", "-t", x + "0GenericAffine.mat"]
        run(["antsApplyTransforms", "-d", 3, "-i", nmt["ss_reg"], "-r", ref, "-o", f"{td}/w.nii.gz", "-n", "Linear", *chain], log)
        run(["antsApplyTransforms", "-d", 3, "-i", nmt["mask_reg"], "-r", ref, "-o", f"{td}/wm.nii.gz",
             "-n", "NearestNeighbor", *chain], log)
        seg = nmt.get("seg")
        if seg:
            run(["antsApplyTransforms", "-d", 3, "-i", seg, "-r", ref, "-o", f"{td}/ws.nii.gz",
                 "-n", "NearestNeighbor", *chain], log)
        mi = nib.load(mask)
        m = np.asarray(mi.dataobj) > 0
        wm_ = np.asarray(nib.load(f"{td}/wm.nii.gz").dataobj) > 0
        w = np.asarray(nib.load(f"{td}/w.nii.gz").dataobj, np.float32)
        t1 = np.asarray(nib.load(os.path.join(d, "native", "T1w_brain.nii.gz")).dataobj, np.float32)
        sig = 3.0 / float(min(mi.header.get_zooms()[:3]))
        both = m & wm_
        r = float(np.corrcoef(t1[both], w[both])[0, 1])
        r_hp = float(np.corrcoef(hp(t1, both, sig)[both], hp(w, both, sig)[both])[0, 1])
        dice = float(2 * (m & wm_).sum() / max(m.sum() + wm_.sum(), 1))
        segw = np.asarray(nib.load(f"{td}/ws.nii.gz").dataobj) if seg else None
        qc_figure(sub, d, mi, t1, m, segw)
    return {"subject": sub, "dice_mask": round(dice, 4), "r": round(r, 4), "r_highpass": round(r_hp, 4),
            "seconds": round(time.time() - t0, 1)}


def qc_figure(sub, d, mi, t1, m, segw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    can = lambda arr: np.asarray(nib.as_closest_canonical(nib.Nifti1Image(arr, mi.affine)).dataobj)  # noqa: E731
    T, M = can(t1), can(m.astype(np.uint8)) > 0
    c = np.round(ndimage.center_of_mass(M)).astype(int)
    hi = np.percentile(T[M], 99.5)
    # warped NMT tissue boundaries (segmentation: 1 CSF, 2 GM, 3 WM, ...; WM >= 3 gives the GM/WM edge)
    B = None
    if segw is not None:
        S = can(segw.astype(np.int16))
        wmask = S >= 3
        B = wmask ^ ndimage.binary_erosion(wmask)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
    for k, g in enumerate((lambda v: v[c[0]].T, lambda v: v[:, c[1]].T, lambda v: v[:, :, c[2]].T)):
        ax[k].imshow(g(T), cmap="gray", vmin=0, vmax=hi, origin="lower")
        o = g(M) ^ ndimage.binary_erosion(g(M))
        ax[k].imshow(np.ma.masked_where(~o, o), cmap=matplotlib.colors.ListedColormap(["red"]), origin="lower",
                     interpolation="nearest")
        if B is not None:
            ax[k].imshow(np.ma.masked_where(~g(B), g(B)), cmap=matplotlib.colors.ListedColormap(["cyan"]),
                         origin="lower", interpolation="nearest")
        ax[k].axis("off")
    fig.suptitle(f"{sub}: NMT -> native (SyN on brains). red = nBEST mask, cyan = warped NMT WM boundary")
    fig.tight_layout()
    os.makedirs(os.path.join(d, "qc"), exist_ok=True)
    fig.savefig(os.path.join(d, "qc", "qc_nmt2nat.png"), dpi=80)
    plt.close(fig)


def main():
    proj = os.environ.get("PROJECT_DIR", ".")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep-root", default=os.path.join(proj, "derivatives", "prep_nbest"))
    ap.add_argument("--nmt-dir", default=os.environ.get("NMT_DIR"))
    ap.add_argument("--subs", nargs="*")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0, help="ITK threads per job (default: cores / jobs)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    P = prep_module()
    nmt = P.find_nmt(a.nmt_dir)
    segs = sorted(glob.glob(os.path.join(os.path.dirname(nmt["ss_reg"]), "*_segmentation.nii.gz")))
    if segs:
        nmt["seg"] = segs[0]
    subs = a.subs or sorted(os.path.basename(os.path.dirname(m)) for m in
                            glob.glob(os.path.join(a.prep_root, "sub-*", "manifest.json"))
                            if "auto_checks" in json.load(open(m)))
    threads = a.threads or max(1, (os.cpu_count() or 4) // a.jobs)
    print(f"{len(subs)} subjects, {a.jobs} at a time, {threads} threads each", flush=True)
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(register, s, a, nmt, threads): s for s in subs}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                r = fut.result()
                rows.append(r)
                flag = "" if (r["dice_mask"] >= 0.9 and r["r_highpass"] >= 0.3) else "   <- check qc/qc_nmt2nat.png"
                print(f"{s:12s} dice {r['dice_mask']:.3f}  r {r['r']:.3f}  r_highpass {r['r_highpass']:.3f}  "
                      f"({r['seconds']:.0f} s){flag}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"{s:12s} FAILED {e}", flush=True)
    if rows:
        out = os.path.join(a.prep_root, "nmt2nat_qc.csv")
        old = {}
        if os.path.exists(out):
            old = {r["subject"]: r for r in csv.DictReader(open(out))}
        old.update({r["subject"]: r for r in rows})
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(sorted(old.values(), key=lambda r: r["subject"]))
        print(f"-> {out}")


if __name__ == "__main__":
    main()
