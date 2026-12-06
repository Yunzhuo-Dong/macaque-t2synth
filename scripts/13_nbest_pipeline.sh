#!/usr/bin/env bash
# 13_nbest_pipeline.sh — preprocessing with nBEST brain masks, for many subjects.
#
#   1. copies each subject's raw whole-head T1w into derivatives/nbest/data/
#      (raw paths from derivatives/prep/<sub>/manifest.json, AMU: the uncropped T1w; they are
#      saved in derivatives/nbest/inputs.tsv, which is used once the old prep folder is gone)
#   2. nBEST brain extraction only (model_be), in the singularity sandbox; already
#      predicted subjects are skipped by nnU-Net
#   3. 04_preprocess.py --mask-from <nBEST mask>   -> derivatives/prep_nbest/<sub>/   (JOBS in parallel)
#   4. 04b_shared_bias_target.py (sharedF target)
#   5. one line per subject: brain volume, grid margin, automatic checks
#
# Needs 13_nbest_inputs.py next to it.
# Usage (in tmux):
#   cd .../macaque_t2synth/scripts
#   bash 13_nbest_pipeline.sh                      # every known subject
#   bash 13_nbest_pipeline.sh sub-032125 sub-032213
#   JOBS=4 GPU=1 FORCE=1 bash 13_nbest_pipeline.sh ...   # FORCE=1 redoes steps 3-4
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
set +u; source "$HERE/ganmat_env.sh"; set -u

JOBS=${JOBS:-4}
GPU=${GPU:-1}
FORCE=${FORCE:-0}
SB=${NBEST_SB:-$PROJECT_DIR/nbest_sb}
PREP=$PROJECT_DIR/derivatives/prep
NB=$PROJECT_DIR/derivatives/nbest
OUT=$PROJECT_DIR/derivatives/prep_nbest
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$(( $(nproc) / JOBS > 0 ? $(nproc) / JOBS : 1 ))
mkdir -p "$NB/data" "$OUT/logs"
[ -d "$SB" ] || { echo "nBEST sandbox not found: $SB (singularity build --sandbox nbest_sb nbest_1.3.sif)"; exit 1; }

# ---- 1. inputs
"$VENV_PY" "$HERE/13_nbest_inputs.py" "$PREP" "$NB" "$@"

# ---- 2. nBEST brain extraction
echo "[2] nBEST brain extraction on GPU $GPU (log: $NB/nbest_be.log)"
CUDA_VISIBLE_DEVICES=$GPU singularity exec --nv --writable --pwd /workspace -B "$NB":/workspace/demo "$SB" \
  bash -c "cd demo && nnUNet_predict -i data/ -o brain_mask/ -t 509 -m 3d_fullres -chk model_be \
           -tr nnUNetTrainerV2_DA3_BN_UNeXt_axial_attn -f 1 -p nnUNetPlans_pretrained_IDENTIFIER" \
  > "$NB/nbest_be.log" 2>&1 || { echo "nBEST failed, see $NB/nbest_be.log"; tail -n 20 "$NB/nbest_be.log"; exit 1; }

# ---- 3. 04_preprocess.py with the nBEST mask
echo "[3] 04_preprocess.py --mask-from, $JOBS in parallel (logs: $OUT/logs)"
F=""; [ "$FORCE" = 1 ] && F="--force"
: > "$OUT/logs/commands.txt"
while IFS=$'\t' read -r s t1 t2; do
  m="$NB/brain_mask/${s}_T1w.nii.gz"
  [ -f "$m" ] || { echo "   $s: no nBEST mask, skipped"; continue; }
  if [ "$FORCE" != 1 ] && grep -q '"auto_checks"' "$OUT/$s/manifest.json" 2>/dev/null; then continue; fi
  echo "\"$VENV_PY\" \"$HERE/04_preprocess.py\" --sub $s --t1 \"$t1\" --t2 \"$t2\" --out-root \"$OUT\" --mask-from \"$m\" $F > \"$OUT/logs/$s.log\" 2>&1 || echo \"   $s FAILED (see $OUT/logs/$s.log)\"" >> "$OUT/logs/commands.txt"
done < <(grep -wFf "$NB/run_subjects.txt" "$NB/inputs.tsv")
xargs -d '\n' -P "$JOBS" -I{} bash -c '{}' < "$OUT/logs/commands.txt"

# ---- 4. sharedF target
echo "[4] 04b_shared_bias_target.py"
"$VENV_PY" "$HERE/04b_shared_bias_target.py" --subs $(cat "$NB/run_subjects.txt") --prep-root "$OUT" $F \
  > "$OUT/logs/04b.log" 2>&1
grep -E "FAILED|without a sharedF" "$OUT/logs/04b.log" | sed 's/^/   /' || true

# ---- 5. summary
echo "[5] summary"
"$VENV_PY" "$HERE/13_nbest_inputs.py" --summary "$OUT" $(cat "$NB/run_subjects.txt")
