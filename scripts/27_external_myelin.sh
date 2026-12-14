#!/usr/bin/env bash
# 27_external_myelin.sh — HCP-style myelin maps (13_myelin_hcp_style.py) for an external site.
#
# Question it answers: is the site's REAL T2w usable for T1w/T2w myelin mapping at all (real map vs
# Yerkes19), and how close is the synthetic map (mean of the five CV fold models, from
# 25_external_test.py) to the real one and to Yerkes19?
#
#   1. split file = split_ms_cv5.json + one extra "fold" whose test set is the external subjects
#      (13 looks up each subject's fold; nothing is trained or changed)
#   2. 13 --prepare with the validated Yerkes19 -> NMT registration; the surfaces must be identical
#      to those of the validated cross-validation run ($VALIDATED, default derivatives/myelin_cv5), else stop
#   3. 13 per subject, synthetic = <e5>/external/<site>/ms_mean/<sub>/...
#   4. 13 --group for these subjects only (per-subject table: r with own real map, r with Yerkes19)
# Output: derivatives/myelin_external/<site>/hcp_style/
#
# Environment (as in 24b_run_myelin.sh):
#   YERKES_DIR    folder with the MacaqueYerkes19_v1.2.*.32k_fs_LR files
#   YERKES_REG    fixed NMT -> Yerkes19 registration prefix (never recomputed)
#   VALIDATED     the cross-validation myelin run whose surfaces must be reproduced (default derivatives/myelin_cv5)
#
# Usage (from the scripts folder, in tmux):
#   bash 27_external_myelin.sh princeton sub-032144 sub-032145
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export GANMAT_ENV_QUIET=1
source "${SCRIPT_DIR}/ganmat_env.sh" || true
for v in PROJECT_DIR WORKSPACE VENV_PY; do [ -n "${!v:-}" ] || { echo "ganmat_env.sh did not set $v"; exit 1; }; done
set -e
[ $# -ge 2 ] || { echo "usage: bash 27_external_myelin.sh <site> <sub> [<sub> ...]"; exit 2; }
SITE=$1; shift; SUBS=("$@")

D=$PROJECT_DIR/derivatives
Y="${YERKES_DIR:-$WORKSPACE/templates/fsaverage_LR32k}"
REG="${YERKES_REG:-$D/myelin/yerkes19/nmt2yerkes_}"
EXT=$D/e5/external/$SITE
OUT=$D/myelin_external/$SITE
VALID="${VALIDATED:-$D/myelin_cv5}/hcp_style/yerkes_surfaces_in_NMT.npz"
S=$EXT/split_with_${SITE}.json
PAT="$EXT/ms_mean/{sub}/synthT2w_fast_human_matched_native.nii.gz"

[ -f "${REG}1Warp.nii.gz" ] && [ -f "${REG}0GenericAffine.mat" ] || { echo "validated registration ${REG}* missing"; exit 1; }
for s in "${SUBS[@]}"; do
  f=${PAT/\{sub\}/$s}
  [ -f "$f" ] || { echo "$s: no averaged synthetic T2w ($f): run 25_external_test.py first"; exit 1; }
  for x in nmt2nat_0GenericAffine.mat nmt2nat_1InverseWarp.nii.gz; do
    [ -f "$D/prep_nbest/$s/xfm/$x" ] || { echo "$s: no $x (NMT -> animal warp): run 04r_nmt_register.py --subs $s first"; exit 1; }
  done
done
[ -f "$VALID" ] || { echo "no surfaces of the validated run ($VALID): set VALIDATED"; exit 1; }
mkdir -p "$OUT"

"$VENV_PY" - "$D/e5/split_ms_cv5.json" "$S" "${SUBS[@]}" <<'EOF'
import json, sys
src, dst, subs = sys.argv[1], sys.argv[2], sys.argv[3:]
sp = json.load(open(src))
seen = [s for f in sp["folds"] for s in f["test"] + f.get("train", []) + f.get("val", []) if s in subs]
if seen:
    sys.exit(f"{seen} are in the CV split: not external")
sp["folds"].append({"train": [], "val": [], "test": subs})
sp["subjects"] = list(sp.get("subjects", [])) + [s for s in subs if s not in sp.get("subjects", [])]
site = dst.split("split_with_")[-1].rsplit(".json", 1)[0]
sp.setdefault("site_of", {}).update({s: site for s in subs})
json.dump(sp, open(dst, "w"), indent=1)
print(f"split for 13: {dst} (CV folds + external test set {subs})")
EOF

COMMON=(--splits "$S" --prep-root "$D/prep_nbest" --out-root "$OUT" --no-lut --yerkes-dir "$Y" --reg-prefix "$REG")
"$VENV_PY" 13_myelin_hcp_style.py "${COMMON[@]}" --prepare
"$VENV_PY" - "$OUT/hcp_style/yerkes_surfaces_in_NMT.npz" "$VALID" <<'EOF'
import sys, numpy as np
n, o = np.load(sys.argv[1]), np.load(sys.argv[2])
if sorted(n.files) != sorted(o.files):
    sys.exit("surfaces: different contents: stop")
md = max(float(np.abs(n[k].astype(float) - o[k].astype(float)).max()) for k in o.files)
print(f"surfaces vs validated run: max diff {md:.2e} mm")
if md > 1e-6:
    sys.exit("surfaces differ from the validated run: stop")
EOF
for s in "${SUBS[@]}"; do
  "$VENV_PY" 13_myelin_hcp_style.py "${COMMON[@]}" --synth-pattern "$PAT" --subs "$s"
done
"$VENV_PY" 13_myelin_hcp_style.py "${COMMON[@]}" --group --subjects "${SUBS[@]}" --tag "_$SITE" 2>&1 | tee "$OUT/group_13.log"
echo "-> $OUT/hcp_style (per-subject table: hcp_style_subject_stats*.csv)"
