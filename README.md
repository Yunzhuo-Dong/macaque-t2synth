# Synthetic T2w for macaque MRI: multi-site GAN-MAT for T1w/T2w myelin mapping

This repository adapts **GAN-MAT** (Park et al., *NeuroImage* 2024), a 3D pix2pix generator that synthesises T2w from T1w, from human to **rhesus macaque**, and tests whether the synthetic T2w is good enough for **T1w/T2w myelin mapping** when only a T1w was acquired. The model is fine-tuned from the human weights on several PRIME-DE sites at once; the earlier UC Davis-only model is kept as a benchmark.

**Main findings** (39 macaques, 6 sites, site-stratified 5-fold cross-validation; every animal is predicted by a model that never saw it):

1. **Synthetic T2w.** The multi-site model beats the UC Davis benchmark in 31/39 animals (brain MAE 0.101 vs 0.118, Wilcoxon p = 2.7·10⁻⁴), most clearly at UC Davis (18/18) and at mssm2, whose T2w uses a different echo time (0.101 vs 0.184).
2. **Myelin maps.** The group myelin map from synthetic T2w matches the one from real T2w (r = 0.955 vertex-wise, 0.969 parcel-wise) and the independent published Yerkes19 map (0.853; real T2w 0.873).
3. **Single animals.** Synthetic vs own real map: median r 0.77 (10–90 % range 0.53–0.85); stable at UC Davis (0.80 ± 0.03) and mssm2 (0.86 ± 0.04), lowest at MADI (0.56 ± 0.13), whose T1w is noisy.
4. **The ratio needs a shared bias field.** Correcting T1w and T2w with separate N4 fields removes the myelin pattern (r 0.08 with Yerkes19); the training target is therefore the T2w divided by the T1w's own N4 field.

Model weights and imaging data are not included.

## Data

PRIME-DE, 45 usable animals: UC Davis 19, MADI@700 8, Mount Sinai Philips (mssm1) 5, Mount Sinai Siemens (mssm2) 5, AMU 3, SBRI 3, McGill 2. Excluded: one FLAIR "T2w" (AMU 032213) and one animal with no grid margin (m06); for the cross-validation also 032207 (T1w and T2w from different sessions) and m03 (residual bias in the reference T2w). McGill is used for training only.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| Add a site | `17_add_site.py` | scans a BIDS folder, reads each T2w's TE, writes `derivatives/nbest/subjects.tsv` |
| Preprocess | `13_nbest_pipeline.sh` | nBEST brain extraction → `04_preprocess.py --mask-from` (N4, FAST, 0.3 mm grid) → `04b_shared_bias_target.py` (target = T2w / T1w's N4 field) |
| NMT registration | `04r_nmt_register.py` | NMT → animal SyN, used to bring the Yerkes19 surfaces into each animal |
| Split | `18_make_split.py --kfold 5` | site-stratified folds; every animal is tested once |
| Fine-tune | `07_finetune.py --te-channel --site-balance sqrt` | FAST 3-class input + constant TE channel (TE − 400)/150; site-balanced sampling |
| Evaluate | `19_eval_multisite.py`, `20_check_cv_eval.py` | native-space MAE vs the benchmark and inverted T1w; consistency checks |
| Myelin maps | `13_myelin_hcp_style.py` | Glasser & Van Essen 2011 style: Gaussian-weighted ribbon voxels, ±1 SD outlier rejection, raw T1w / raw T2w |
| Profile features | `10_myelin.py` | GAN-MAT style: 14 equivolumetric depths, moments, MPC, gradient 1; CHARM level 5 (159 parcels), 1000 spins |
| QC | `10c_reference_check.py`, `10d_surface_shift_check.py` | agreement with Yerkes19 MyelinMap_BC; depth shift of the warped surfaces |

Myelin maps for all cross-validation animals (`$YERKES_DIR` = Yerkes19 v1.2 32k_fs_LR folder):

```bash
source scripts/ganmat_env.sh
S=$PROJECT_DIR/derivatives/e5/split_ms_cv5.json
PAT="$PROJECT_DIR/derivatives/e5/ms_cv/split_ms_cv5_fold{fold}/test_eval/ms/{sub}/synthT2w_fast_human_matched_native.nii.gz"
H="--yerkes-dir $YERKES_DIR --splits $S --prep-root $PROJECT_DIR/derivatives/prep_nbest \
   --out-root $PROJECT_DIR/derivatives/myelin_ms --no-lut \
   --reg-prefix $PROJECT_DIR/derivatives/myelin/yerkes19/nmt2yerkes_ --synth-pattern $PAT"
python scripts/13_myelin_hcp_style.py $H --prepare
python -c "import json; sp=json.load(open('$S')); print('\n'.join(s for f in sp['folds'] for s in f['test']))" \
  | xargs -P 2 -I{} python scripts/13_myelin_hcp_style.py $H --subs {}
python scripts/13_myelin_hcp_style.py $H --group --show real_hcp E3_n4T1
```

## Results

### Synthetic T2w

![T2w error per site](docs/figures/ms_t2w_mae_by_site.png)

Brain MAE (native space, P1–P99 normalised), mean per site:

| Site (n) | Multi-site model | UC Davis benchmark | Inverted T1w |
|---|---|---|---|
| UC Davis (18) | **0.082** | 0.099 | 0.142 |
| mssm2 (5, TE 539 ms) | **0.101** | 0.184 | 0.186 |
| mssm1 (4) | **0.119** | 0.131 | 0.184 |
| SBRI (3) | 0.115 | 0.113 | 0.199 |
| MADI (6) | 0.124 | 0.117 | 0.164 |
| AMU (3) | 0.128 | 0.113 | 0.162 |
| All animals | **0.101** | 0.118 | 0.161 |

### Myelin maps

![Myelin maps](docs/figures/ms_myelin_maps.png)

Rows: real T2w, synthetic T2w, published Yerkes19 MyelinMap_BC (independent reference).

| Pearson r | UC Davis (18) | All (39) |
|---|---|---|
| Real map vs Yerkes19 (group) | 0.853 | 0.873 |
| Synthetic map vs Yerkes19 (group) | 0.842 | 0.853 |
| Synthetic vs real (group, vertex / parcel) | 0.914 / 0.938 | 0.955 / 0.969 |
| Synthetic vs real (single animal, vertex) | 0.795 | 0.716 |

### Single animals and profile features

![Per-animal agreement](docs/figures/ms_myelin_r_per_animal.png)

(a) Synthetic vs own real map per animal, by site. (b) Profile features over 159 parcels. Open markers: animals whose real reference is itself suspect: 032309 (its real map also disagrees with the other animals' mean, while its synthetic map has r 0.80 with Yerkes19) and, for gradient 1, 032159.

Group-level r of the profile features: mean 0.97, SD 0.97, kurtosis 0.90, gradient 1 0.89, MPC 0.85, skewness 0.81 (all p_spin = 0.001). Per animal: mean 0.81 ± 0.16, SD 0.85 ± 0.12, skewness 0.74 ± 0.15, kurtosis 0.70 ± 0.13, gradient 1 0.69 ± 0.28, MPC 0.65 ± 0.13.

### Comparison with GAN-MAT (Park et al. 2024)

| Synthetic vs real, r | GAN-MAT, HCP holdout | GAN-MAT, independent site (SMC) | This work (39 animals) |
|---|---|---|---|
| Group: mean / SD | 0.98 / 0.94 | 0.57 / 0.77 | 0.97 / 0.97 |
| Group: skewness / kurtosis | 0.96 / 0.93 | 0.92 / 0.87 | 0.81 / 0.90 |
| Group: gradient | 0.96 | 0.96 | 0.89 |
| Single subject: gradient | 0.87 ± 0.02 | — | 0.69 ± 0.28 (UC Davis 0.80) |

Mean, SD and kurtosis match GAN-MAT's same-site test; skewness and the gradient are lower. All our test sites were also seen in training, so this corresponds to GAN-MAT's same-site test; unseen sites are not yet tested.

## Lessons

- **Shared bias field.** Use raw T1w / raw T2w (or N4 T1w / T2w corrected with the T1w's field); separate N4 corrections destroy the myelin pattern.
- **Keep the Yerkes19 → NMT registration fixed.** Recomputing it moved the surfaces 0.24 mm deeper and turned the myelin map into sulcal stripes (UC Davis real map vs Yerkes19: 0.77 → 0.59 in the 14-depth map).
- **Maps with the HCP method, profiles with the GAN-MAT method.** The 14-depth average is more sensitive to surface placement.
- **Run evaluations one at a time.** Parallel evaluations under memory pressure once wrote corrupt files; `05_e2_zeroshot.py` now reads back every image it writes.

## Open items

- Test on sites not used for training (e.g. KIZ, Yerkes19).
- Individual deviations against a same-site template.
- AMU animals at TE 561 ms are synthesised better when the model is asked for 307 ms.
- Individual cortical surfaces (e.g. PREEMACS, NHP-FreeSurfer) instead of warped Yerkes19 surfaces.

## References

- Park Y. et al. (2024) GAN-MAT: Generative adversarial network-based microstructural profile covariance analysis toolbox. *NeuroImage* 291:120595. https://doi.org/10.1016/j.neuroimage.2024.120595 — code: https://github.com/CAMIN-neuro/GAN-MAT
- Glasser M.F., Van Essen D.C. (2011) Mapping human cortical areas in vivo based on myelin content as revealed by T1- and T2-weighted MRI. *J Neurosci* 31:11597. https://doi.org/10.1523/JNEUROSCI.2180-11.2011
