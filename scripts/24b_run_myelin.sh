#!/usr/bin/env bash
# 24b_run_myelin.sh — myelin analysis of the cross-validated model, in five stages.
# Paths come from ganmat_env.sh and the variables below (each can be set in the environment).
# Each stage ends with a check from 24_myelin_check.py and stops at the first problem.
#
#   MODEL_TAG     folder of the trained folds under derivatives/e5        (default ms_cv5)
#   MYELIN_OUT    output folder                                           (default derivatives/myelin_cv5)
#   YERKES_DIR    folder with the MacaqueYerkes19_v1.2.*.32k_fs_LR files
#   YERKES_REG    fixed NMT -> Yerkes19 registration prefix (never recomputed)
#   VALIDATED     optional: an earlier checked myelin run to compare surfaces and real-T2w results with
#
# Usage (from the scripts folder), one stage after the other:
#   bash 24b_run_myelin.sh pre        # inputs, script options, registration, empty output folder
#   bash 24b_run_myelin.sh prepare    # Yerkes19 surfaces -> NMT with the fixed registration
#   bash 24b_run_myelin.sh test       # one animal, both scripts
#   bash 24b_run_myelin.sh subjects   # all test animals (3 in parallel), then the consistency check
#   bash 24b_run_myelin.sh group      # group statistics: 13 (all, UC Davis) and 10
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export GANMAT_ENV_QUIET=1
[ -f "${SCRIPT_DIR}/ganmat_env.sh" ] || { echo "ganmat_env.sh not found in ${SCRIPT_DIR}"; exit 1; }
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/ganmat_env.sh" || true   # its exit status is not used; the variables are checked below
for v in PROJECT_DIR WORKSPACE VENV_PY; do
  [ -n "${!v:-}" ] || { echo "ganmat_env.sh did not set $v"; exit 1; }
done
set -e

TAG="${MODEL_TAG:-ms_cv5}"
Y="${YERKES_DIR:-$WORKSPACE/templates/fsaverage_LR32k}"
S="$PROJECT_DIR/derivatives/e5/split_ms_cv5.json"
REG="${YERKES_REG:-$PROJECT_DIR/derivatives/myelin/yerkes19/nmt2yerkes_}"
OUT="${MYELIN_OUT:-$PROJECT_DIR/derivatives/myelin_cv5}"
PAT="$PROJECT_DIR/derivatives/e5/$TAG/split_ms_cv5_fold{fold}/test_eval/ms/{sub}/synthT2w_fast_human_matched_native.nii.gz"
COMMON=(--splits "$S" --prep-root "$PROJECT_DIR/derivatives/prep_nbest" --out-root "$OUT" --no-lut
        --yerkes-dir "$Y" --reg-prefix "$REG")
CHECK=("$VENV_PY" "$SCRIPT_DIR/24_myelin_check.py" --split "$S" --run "$PROJECT_DIR/derivatives/e5/$TAG"
       --reg-prefix "$REG" --yerkes-dir "$Y" --out "$OUT")
if [ -n "${VALIDATED:-}" ]; then CHECK+=(--validated "$VALIDATED"); fi

need_subs() { [ -s "$OUT/subs.txt" ] || { echo "$OUT/subs.txt missing: run the 'pre' stage first"; exit 1; }; }
need_reg()  { [ -f "${REG}1Warp.nii.gz" ] && [ -f "${REG}0GenericAffine.mat" ] || \
                { echo "fixed registration ${REG}* missing: stop"; exit 1; }; }

echo "model: $TAG   output: $OUT"
case "${1:-}" in
  pre)
    "${CHECK[@]}" pre
    ;;
  prepare)
    need_subs; need_reg
    "$VENV_PY" 13_myelin_hcp_style.py "${COMMON[@]}" --prepare
    "$VENV_PY" 10_myelin.py "${COMMON[@]}" --prepare 2>&1 | tee "$OUT/prepare_10.log"
    if grep -q "registering NMT" "$OUT/prepare_10.log"; then
      echo "!! 10_myelin.py registered again instead of reusing $REG: stop"; exit 1
    fi
    "${CHECK[@]}" surfaces
    ;;
  test)
    need_subs
    SUB="$(head -1 "$OUT/subs.txt")"
    echo "test animal: $SUB"
    "$VENV_PY" 13_myelin_hcp_style.py "${COMMON[@]}" --synth-pattern "$PAT" --subs "$SUB"
    "$VENV_PY" 10_myelin.py "${COMMON[@]}" --synth-pattern "$PAT" --subs "$SUB"
    echo "test animal done; next: bash 24b_run_myelin.sh subjects"
    ;;
  subjects)
    need_subs
    # a failed animal does not stop the others; the check below lists what is missing
    xargs -P 3 -I{} "$VENV_PY" 13_myelin_hcp_style.py "${COMMON[@]}" --synth-pattern "$PAT" --subs {} \
      < "$OUT/subs.txt" 2>&1 | tee "$OUT/subjects_13.log" || true
    xargs -P 3 -I{} "$VENV_PY" 10_myelin.py "${COMMON[@]}" --synth-pattern "$PAT" --subs {} \
      < "$OUT/subs.txt" 2>&1 | tee "$OUT/subjects_10.log" || true
    "${CHECK[@]}" post
    ;;
  group)
    need_subs
    "${CHECK[@]}" post > /dev/null || { echo "subject stages not complete: run 'subjects' first"; exit 1; }
    UCD=$(awk -F'\t' '$2=="ucdavis"{print $1}' "$PROJECT_DIR/derivatives/nbest/subjects.tsv")
    "$VENV_PY" 13_myelin_hcp_style.py "${COMMON[@]}" --group 2>&1 | tee "$OUT/group_13_all.log"
    # shellcheck disable=SC2086
    "$VENV_PY" 13_myelin_hcp_style.py "${COMMON[@]}" --group --subjects $UCD --tag _ucd 2>&1 | tee "$OUT/group_13_ucd.log"
    "$VENV_PY" 10_myelin.py "${COMMON[@]}" --group 2>&1 | tee "$OUT/group_10.log"
    echo "logs: $OUT/group_13_all.log, group_13_ucd.log, group_10.log"
    ;;
  *)
    echo "usage: bash 24b_run_myelin.sh pre|prepare|test|subjects|group"; exit 2
    ;;
esac
