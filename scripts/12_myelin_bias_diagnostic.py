#!/usr/bin/env python
"""12_myelin_bias_diagnostic.py — does separate N4 bias correction remove the myelin pattern?

Our ratio maps so far use T1w and T2w that were each N4-corrected (04_preprocess.py). N4
removes smooth intensity variation, which can include genuine large-scale myelin contrast
(e.g. heavily myelinated V1 or motor cortex). The HCP approach instead divides the images
without separate bias correction: the shared receive field cancels in the ratio.

For every subject this writes two extra versions of the REAL-T2w ratio map, sampled exactly
like 10_myelin_surface.py (mid-depth ribbon, outlier rejection, warp to NMT):
  realRaw   raw T1w / raw T2w (T2w only resampled onto the T1w grid): HCP-equivalent
  realWMN4  T1w and T2w each corrected with an N4 field estimated in white matter only and
            with a smooth B-spline (--spline-mm), which spares cortical contrast
Then run 11_yerkes_surface.py with --methods real realRaw realWMN4 to compare each version
with the Yerkes19 HCP myelin map.

Usage:
    source ganmat_env.sh
    "$VENV_PY" 09_myelin.py --list-subs | xargs -P 4 -I{} "$VENV_PY" 12_myelin_bias_diagnostic.py --subs {}
    "$VENV_PY" 11_yerkes_surface.py --yerkes-dir <dir> --methods real realRaw realWMN4 E3 LUT \\
        --show real realRaw realWMN4
"""
import argparse
import glob
import importlib.util
import json
import os
import subprocess
import sys

import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("surf10", os.path.join(HERE, "10_myelin_surface.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
E2, P = S.E2, S.P


def parse_args():
    proj = os.environ.get("PROJECT_DIR", ".")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subs", nargs="+", required=True)
    p.add_argument("--prep-root", default=os.path.join(proj, "derivatives", "prep"))
    p.add_argument("--out-root", default=os.path.join(proj, "derivatives", "myelin"))
    p.add_argument("--nmt-dir", default=os.environ.get("NMT_DIR"))
    p.add_argument("--depth-band", type=float, nargs=2, default=[0.2, 0.8])
    p.add_argument("--outlier-mm", type=float, default=1.0)
    p.add_argument("--outlier-sd", type=float, default=2.0)
    p.add_argument("--spline-mm", type=float, default=60.0, help="N4 B-spline distance for realWMN4")
    p.add_argument("--eps", type=float, default=0.02)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def n4_wm_field(img_path, wm_path, out_prefix, spline_mm, log):
    field = out_prefix + "_field.nii.gz"
    cmd = ["N4BiasFieldCorrection", "-d", "3", "-i", img_path, "-x", wm_path, "-s", "2",
           "-b", f"[{spline_mm}]", "-c", "[50x50x50,1e-6]", "-o", f"[{out_prefix}_corr.nii.gz,{field}]"]
    with open(log, "a") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode:
        sys.exit(f"N4 failed, see {log}")
    f = np.asarray(nib.load(field).dataobj, np.float32)
    os.remove(field)
    os.remove(out_prefix + "_corr.nii.gz")
    return f


def run_subject(sub, a, ref_nmt):
    out = os.path.join(a.out_root, sub)
    if os.path.exists(os.path.join(out, "ms_mask_realWMN4_nmt.nii.gz")) and not a.force:
        print(f"[{sub}] done already")
        return
    need = [os.path.join(out, f) for f in ("cortex_prob.nii.gz", "nmtseg.nii.gz", "charm.nii.gz")]
    if not all(os.path.exists(f) for f in need):
        sys.exit(f"[{sub}] run 09_myelin.py for this subject first")
    prep = os.path.join(a.prep_root, sub)
    man = json.load(open(os.path.join(prep, "manifest.json")))
    xfm = os.path.join(prep, "xfm", "nmt2nat_")
    mimg, brain, sl, _, _ = E2.load_native(a.prep_root, sub)
    crop = lambda f, dt=np.float32: np.asarray(nib.load(f).dataobj, dtype=dt)[sl]  # noqa: E731
    seg, charm = crop(need[1], np.int16), crop(need[2], np.int32)
    fov = crop(os.path.join(prep, "native", "T2w_fov.nii.gz")) > 0
    t1raw = np.clip(crop(man["inputs"]["T1w"]), 0, None)
    t2raw = np.clip(crop(os.path.join(prep, "native", "T2w_on_T1w.nii.gz")), 0, None)
    wm = brain & (seg == 4) & fov
    cortex = brain & (crop(need[0]) > 0.5) & ~wm & (charm > 0) & fov
    zooms = tuple(float(z) for z in mimg.header.get_zooms()[:3])
    ribbon = S.mid_depth_ribbon(brain, seg, cortex, zooms, a.depth_band)

    aff = mimg.affine.copy()
    aff[:3, 3] = (mimg.affine @ np.r_[[s.start for s in sl], 1])[:3]
    tmp = os.path.join(out, "_bias_tmp")
    os.makedirs(tmp, exist_ok=True)
    log = os.path.join(out, "bias_diagnostic.log")

    def save(arr, name):
        path = os.path.join(tmp, name)
        nib.save(nib.Nifti1Image(np.asarray(arr, np.float32), aff), path)
        return path

    def to_nmt(arr, name):
        src = save(arr, name + "_native.nii.gz")
        subprocess.run(["antsApplyTransforms", "-d", "3", "-i", src, "-r", ref_nmt, "-n", "Linear",
                        "-o", os.path.join(out, name + "_nmt.nii.gz"),
                        "-t", f"[{xfm}0GenericAffine.mat,1]", "-t", xfm + "1InverseWarp.nii.gz"],
                       check=True, capture_output=True)
        os.remove(src)

    wm_path = save(wm.astype(np.float32), "wm.nii.gz")
    f1 = n4_wm_field(save(t1raw, "t1raw.nii.gz"), wm_path, os.path.join(tmp, "t1"), a.spline_mm, log)
    f2 = n4_wm_field(save(t2raw, "t2raw.nii.gz"), wm_path, os.path.join(tmp, "t2"), a.spline_mm, log)
    bad = float(np.mean((f1[cortex] <= 0) | (f2[cortex] <= 0)))
    if bad > 0.01:
        print(f"[{sub}] WARNING: N4 field not positive in {bad:.1%} of cortex voxels")
    versions = {"realRaw": (t1raw, t2raw),
                "realWMN4": (t1raw / np.maximum(f1, 1e-6), t2raw / np.maximum(f2, 1e-6))}
    kept = {}
    for name, (t1v, t2v) in versions.items():
        t1s, t2s = S.M.zp(t1v, brain), S.M.zp(t2v, brain)
        r = np.where(cortex, t1s / np.maximum(t2s, a.eps), 0).astype(np.float32)
        r = r / float(np.median(r[cortex]))
        keep = S.reject_outliers(r, ribbon, a.outlier_mm / np.array(zooms), a.outlier_sd)
        kept[name] = round(float(keep.sum() / max(cortex.sum(), 1)), 3)
        to_nmt(np.where(keep, r, 0), f"ms_ratio_{name}")
        to_nmt(keep.astype(np.float32), f"ms_mask_{name}")
    for f in glob.glob(os.path.join(tmp, "*")):
        os.remove(f)
    os.rmdir(tmp)
    # how much large-scale contrast did separate N4 remove? spread of the N4 fields across cortex
    spread = {k: round(float(np.percentile(f[cortex], 95) / np.percentile(f[cortex], 5)), 3) for k, f in (("T1", f1), ("T2", f2))}
    print(f"[{sub}] realRaw/realWMN4 -> NMT; kept {kept}; WM-N4 field 95/5 percentile ratio in cortex {spread}", flush=True)


def main():
    a = parse_args()
    ref_nmt = P.find_nmt(a.nmt_dir)["mask_reg"]
    for sub in a.subs:
        run_subject(sub, a, ref_nmt)


if __name__ == "__main__":
    main()
