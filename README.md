# Synthetic T2w for macaque MRI: multi-site GAN-MAT for T1w/T2w myelin mapping

This repository adapts **GAN-MAT** (Park et al., *NeuroImage* 2024), a 3D pix2pix generator that synthesises T2w from T1w, from human to **rhesus macaque**, and tests whether the synthetic T2w is good enough for **T1w/T2w myelin mapping** when only a T1w was acquired. The human model is fine-tuned on several PRIME-DE sites at once; the input is the T1w alone. The earlier UC Davis-only model (`official_long200_sharedF`) is the benchmark.

**Main findings** (39 macaques, 6 sites, site-stratified 5-fold cross-validation; every animal is predicted by a model that never saw it):

1. **Synthetic T2w.** The multi-site model beats the UC Davis benchmark in 31/39 animals (brain MAE 0.097 vs 0.118, Wilcoxon p = 3.3·10⁻⁶), both at UC Davis (15/18, p = 5·10⁻⁴) and at the other sites (16/21, p = 0.002); at mssm2, whose T2w uses a different echo time, 0.101 vs 0.184.
2. **Myelin maps.** The group myelin map from synthetic T2w matches the one from real T2w (r = 0.959 vertex-wise, 0.971 parcel-wise) and the independent published Yerkes19 map (0.849; real T2w 0.873).
3. **Single animals.** Synthetic vs own real map: median r 0.76 (10–90 % range 0.64–0.84); UC Davis 0.79 ± 0.03, mssm2 0.87 ± 0.04, lowest at MADI (0.61 ± 0.15), whose T1w is noisy.
4. **The ratio needs a shared bias field.** Correcting T1w and T2w with separate N4 fields removes the myelin pattern (r 0.08 with Yerkes19); the training target is therefore the T2w divided by the T1w's own N4 field.
5. **Unseen site (Princeton, 2 animals, a T2w contrast unlike every training site).** The synthetic T2w does not reproduce that site's contrast (brain MAE 0.26, benchmark 0.22, cross-validation 0.09–0.12), but its myelin map keeps the canonical pattern: r with Yerkes19 0.62 per animal, close to the real map's 0.65. Agreement with the animal's own real map drops to 0.48 (cross-validation median 0.76): on an unseen protocol most of the animal-specific information is lost.

Model weights, imaging data and the nBEST code are not included.

## Data

PRIME-DE, 45 usable animals: UC Davis 19, MADI@700 8, Mount Sinai Philips (mssm1) 5, Mount Sinai Siemens (mssm2) 5, AMU 3, SBRI 3, McGill 2. T2w echo times range from 305 to 561 ms. Excluded: one FLAIR "T2w" (AMU 032213) and one animal with no grid margin (m06); for the cross-validation also 032207 (T1w and T2w from different sessions) and m03 (residual bias in the reference T2w). McGill is used for training only.

**External test site**, never used for training or model selection: PRIME-DE Princeton, 2 rhesus (sub-032144, sub-032145), Siemens Prisma 3T, session 1: T1w MPRAGE 0.5 mm and T2w SPACE 0.5 mm (TE 398 ms).

## Pipeline

All scripts are in `scripts/`; copy `ganmat_env.example.sh` to `ganmat_env.sh`, set the paths and `source` it first. External tools: ANTs, FSL (FAST), the NMT v2.1 template, GAN-MAT's released `model.pth`, and nBEST run through Singularity.

### 1. Collect the subjects — `17_add_site.py`

For each site's BIDS folder: finds the T1w and the T2w of the same session, reads the T2w echo time from its json (or `--te-ms`), drops FLAIR / short-TE images, and adds the animals to `derivatives/nbest/subjects.tsv` (subject, site, TE, include flag).

```bash
python scripts/17_add_site.py --site mssm2 --root $SITE_BIDS_DIR      # the site's BIDS folder (contains sub-*)
```

### 2. Brain extraction with nBEST — `13_nbest_pipeline.sh` (steps 1–2)

The raw whole-head T1w of every animal is passed to **nBEST** (nnU-Net, brain-extraction model only, task 509, `3d_fullres`), which returns a brain mask. nBEST replaces our earlier mask from a warped NMT template, which failed on sites whose head position or field of view differs from UC Davis. Only the mask is used; nBEST is not trained further.

### 3. Preprocessing — `04_preprocess.py --mask-from <nBEST mask>`

Per animal, in its own T1w voxel grid ("native"):

1. **N4** bias correction of the whole-head T1w.
2. **Brain mask** = the nBEST mask (largest component, holes filled); a second N4 of the T1w inside it.
3. **T2w → T1w**: the T2w is placed on the T1w grid (rigid ANTs check; when the headers cover less than 90 % of the brain, a whole-head rigid registration is used as the start).
4. **Model grid**: a 12-DOF brain-to-brain affine to the NMT template, then resampling to **256³ voxels of 0.30 mm** (LAS), the size at which a macaque brain fills the grid like a human brain fills GAN-MAT's 0.8 mm MNI grid.
5. **FAST** (FSL, 3 classes, no extra bias correction) on the T1w in that grid gives CSF, GM and WM masks. The network input is **three channels**, each holding the T1w intensity of its own tissue and zero elsewhere, exactly as GAN-MAT builds its input. Each channel is then z-scored with the tissue fractions of a human brain ("human-matched"), so that the smaller macaque white matter does not shift the values.
6. **QC** figures and automatic checks (brain volume, T2w coverage, grid margin, FAST label order) in `manifest.json`.

### 4. Training target — `04b_shared_bias_target.py`

N4 corrects T1w and T2w with two different fields (F1, F2), and their ratio then carries the smooth field F2/F1, which erases the cortical myelin pattern. The target is therefore the **raw T2w divided by the T1w's own N4 field F1** (as in HCP's shared-field `T1w_restore`/`T2w_restore`), so that N4 T1w / target = raw T1w / raw T2w. It is resampled to the model grid and scaled to [−1, 1] as `2·T2/P99.9 − 1` (background −1, the generator's tanh range).

### 5. Split — `18_make_split.py`

Site-stratified 5-fold cross-validation: each fold holds out about one fifth of every site, so every animal is a test animal exactly once; the rest of each fold is split into training and validation animals.

```bash
python scripts/18_make_split.py --name ms_cv5 --kfold 5 --exclude sub-032207 sub-m03
```

### 6. Fine-tuning — `07_finetune.py`

| Setting | Value |
|---|---|
| Network | GAN-MAT generator (3D U-Net, 8 levels), initialised from the human weights |
| Input | the 3 FAST channels of step 3 |
| Target | shared-field T2w (step 4) |
| Loss | L1 inside brain ∩ T2w field of view + 0.1 × L1 outside the brain (brain voxels outside the T2w field of view are left out of both terms); generator only, no adversarial term |
| Sampling | **site-balanced**: a site is drawn with probability ∝ √(its training animals), then an animal of that site |
| Optimiser | Adam (β 0.5, 0.999), lr 8·10⁻⁵ with cosine decay to 5 % |
| Batch | 8 volumes by gradient accumulation (one 256³ volume in memory) |
| Length | 200 epochs |
| BatchNorm | frozen (human running statistics; affine weights trainable) |
| Augmentation | left–right flip, integer shifts up to ±4 voxels |
| Model selection | best mean validation MAE over sites |

Training is deterministic for a given seed. `07_run_cv.sh` runs the folds one per GPU.

```bash
for k in 0 1 2 3 4; do
  python scripts/07_finetune.py --split $PROJECT_DIR/derivatives/e5/split_ms_cv5.json --fold $k \
    --prep-root $PROJECT_DIR/derivatives/prep_nbest --target sharedF \
    --lr 8e-5 --batch-size 8 --epochs 200 --out-root $PROJECT_DIR/derivatives/e5 --tag ms_cv5 --resume
done
```

### 7. Synthesis and evaluation — `05_e2_zeroshot.py`, `19_eval_multisite.py`

The generator output is mapped from the model grid back to the animal's native T1w grid (inverse of the affine of step 3.4). Every written image is read back and checked. Each test animal is scored in native space against its shared-field T2w (MAE inside brain ∩ T2w field of view, each image P1–P99 normalised) and compared with the UC Davis benchmark. Evaluate one fold at a time.

```bash
for k in 0 1 2 3 4; do
  python scripts/19_eval_multisite.py --split $PROJECT_DIR/derivatives/e5/split_ms_cv5.json --fold $k \
    --checkpoint $PROJECT_DIR/derivatives/e5/ms_cv5/split_ms_cv5_fold$k/ckpt_best.pth
done
python scripts/19_eval_multisite.py --split $PROJECT_DIR/derivatives/e5/split_ms_cv5.json \
  --collect "$PROJECT_DIR/derivatives/e5/ms_cv5/split_ms_cv5_fold*/test_eval/per_subject.csv" \
  --out-root $PROJECT_DIR/derivatives/e5/ms_cv5/cv_summary
```

### 8. Myelin analysis — `13_myelin_hcp_style.py`, `10_myelin.py`, run by `24b_run_myelin.sh`

* **Surfaces**: Yerkes19 white and pial surfaces are carried into each animal through Yerkes19 → NMT (one fixed, validated registration, reused for every run) and NMT → animal (`04r_nmt_register.py`).
* **Myelin maps** (`13_myelin_hcp_style.py`, after Glasser & Van Essen 2011): ratio = raw T1w / raw T2w (real) or N4 T1w / synthetic T2w; per hemisphere, each vertex averages the cortical-ribbon voxels around it with a Gaussian weight (FWHM 2 mm) after rejecting voxels beyond ±1 SD; each map is divided by its cortical mean, smoothed (2 mm) and averaged.
* **Profile features** (`10_myelin.py`, as GAN-MAT): 14 equivolumetric depths; per CHARM level-5 parcel (159) the profile mean, SD, skewness, kurtosis; microstructural profile covariance (MPC) and its first diffusion-map gradient; 1000 spin permutations.
* **Checks** (`24_myelin_check.py`, at the end of every stage): every synthetic T2w readable and plausible; the fixed registration present and reused (no new registration may appear); with `VALIDATED=<earlier run>`, Yerkes19-in-NMT surfaces and real-T2w maps and profiles (which do not depend on the model) identical to that run.

```bash
export YERKES_DIR=/path/to/fsaverage_LR32k            # MacaqueYerkes19_v1.2.*.32k_fs_LR files
bash scripts/24b_run_myelin.sh pre        # inputs, script options, registration, empty output folder
bash scripts/24b_run_myelin.sh prepare    # surfaces -> NMT with the fixed registration
bash scripts/24b_run_myelin.sh test       # one animal
bash scripts/24b_run_myelin.sh subjects   # all animals, then the consistency check
bash scripts/24b_run_myelin.sh group      # group statistics (all animals; UC Davis only)
```

### 9. External site — `25_external_test.py`, `27_external_myelin.sh`

The external animals go through steps 1–3 unchanged (`17_add_site.py`, `13_nbest_pipeline.sh`, `04r_nmt_register.py`). Each animal is then synthesised by all five cross-validation models (none saw the site) and by the UC Davis benchmark; the five synthetic images are averaged for the myelin maps. `25_external_test.py` refuses any animal that is in the split. `27_external_myelin.sh` runs step 8's `13_myelin_hcp_style.py` for these animals with the same fixed registration, and stops unless the Yerkes19 surfaces in NMT space are identical to those of the cross-validation run.

```bash
python scripts/17_add_site.py --site princeton --root $SITE_BIDS_DIR --te-ms 398   # jsons give "TE" instead of "EchoTime"
bash scripts/13_nbest_pipeline.sh sub-032144 sub-032145
python scripts/04r_nmt_register.py --subs sub-032144 sub-032145
python scripts/25_external_test.py --site princeton --subs sub-032144 sub-032145
VALIDATED=$PROJECT_DIR/derivatives/myelin_cv5 bash scripts/27_external_myelin.sh princeton sub-032144 sub-032145
```

Both Princeton brains (105 and 101 ml) are longer than the NMT shape after the 12-DOF affine and touched the front and back of the 0.30 mm grid (margin 0–1 voxel; the cross-validation animals already use 237–244 of the 256 voxels front to back). For these two, step 3 was re-run with `--grid-spacing 0.31 --force` (the command line from `prep_nbest/logs/commands.txt` plus that option), then `04b_shared_bias_target.py --force`. `26_grid_margin_check.py` reports brain volume, affine scale and grid margins per animal. Scores and myelin maps are computed in native space, at the animal's own resolution.

## Results

### Synthetic T2w

![T2w error per site](docs/figures/ms_t2w_mae_by_site.png)

Brain MAE (native space, P1–P99 normalised), mean per site:

| Site (n) | Multi-site model | UC Davis benchmark | Multi-site better |
|---|---|---|---|
| UC Davis (18) | **0.086** | 0.099 | 15/18 |
| mssm2 (5, TE 539 ms) | **0.101** | 0.184 | 5/5 |
| mssm1 (4) | **0.105** | 0.131 | 4/4 |
| AMU (3) | **0.093** | 0.113 | 3/3 |
| MADI (6) | 0.119 | 0.117 | 3/6 |
| SBRI (3) | 0.113 | 0.113 | 1/3 |
| All animals | **0.097** | 0.118 | 31/39 |

### Myelin maps

![Myelin maps](docs/figures/ms_myelin_maps.png)

Rows: real T2w (raw T1w / raw T2w, the literature method); real T2w with separate N4 corrections (why a shared bias field is needed); synthetic T2w; published Yerkes19 MyelinMap_BC (independent reference).

| Pearson r | UC Davis (18) | All (39) |
|---|---|---|
| Real map vs Yerkes19 (group) | 0.853 | 0.873 |
| Synthetic map vs Yerkes19 (group) | 0.833 | 0.849 |
| Synthetic vs real (group, vertex / parcel) | 0.920 / 0.938 | 0.959 / 0.971 |
| Synthetic vs real (single animal, vertex) | 0.794 | 0.737 |

### Single animals and profile features

![Per-animal agreement](docs/figures/ms_myelin_r_per_animal.png)

(a) Synthetic vs own real map per animal, by site. (b) Profile features over 159 parcels. Open markers: animals whose real reference is itself suspect: 032309 (its real map also disagrees with the other animals' mean, while its synthetic map has r 0.80 with Yerkes19) and, for gradient 1, 032159.

Group-level r of the profile features: mean 0.97, SD 0.97, kurtosis 0.90, gradient 1 0.88, MPC 0.85, skewness 0.80 (all p_spin = 0.001). Per animal: mean 0.83 ± 0.16, SD 0.85 ± 0.12, skewness 0.74 ± 0.15, kurtosis 0.69 ± 0.14, gradient 1 0.69 ± 0.28, MPC 0.64 ± 0.12. Against a template that carries no information about the animal (the other folds' mean real profile), the synthetic profile is closer to the animal's own for skewness (37/39 animals), MPC (36/39) and gradient 1 (33/39), but not for the profile mean (5/39).

### Comparison with GAN-MAT (Park et al. 2024)

| Synthetic vs real, r | GAN-MAT, HCP holdout | GAN-MAT, independent site (SMC) | This work (39 animals) |
|---|---|---|---|
| Group: mean / SD | 0.98 / 0.94 | 0.57 / 0.77 | 0.97 / 0.97 |
| Group: skewness / kurtosis | 0.96 / 0.93 | 0.92 / 0.87 | 0.80 / 0.90 |
| Group: gradient | 0.96 | 0.96 | 0.88 |
| Single subject: gradient | 0.87 ± 0.02 | — | 0.69 ± 0.28 (UC Davis 0.79 ± 0.06) |

Mean, SD and kurtosis match GAN-MAT's same-site test; skewness and the gradient are lower. All cross-validation test sites were also seen in training, so these numbers correspond to GAN-MAT's same-site test; the unseen site follows.

### Unseen site: Princeton

**Its T2w contrast is unlike every training site** (`14_site_contrast_stats.py`, medians): T2w intensity is hardly predictable from T1w intensity (R² 0.03; training sites 0.08–0.28), grey–white contrast is weak (0.05, as at MADI) and CSF is barely brighter than grey matter (CSF/GM 1.04). The T2w is well aligned with the T1w (rigid check, 95th percentile displacement 0.12 and 0.17 mm), and the NMT → animal registration is good (Dice 0.986).

**Synthetic T2w** (brain, native space, P1–P99 normalised):

| | sub-032144 | sub-032145 | Cross-validation, mean per site |
|---|---|---|---|
| MAE, multi-site (mean of 5 fold models; range) | 0.238 (0.223–0.245) | 0.283 (0.269–0.298) | 0.086–0.119 |
| MAE, UC Davis benchmark | 0.220 | 0.227 | 0.099–0.184 |
| Pearson r, multi-site / benchmark | 0.51 / 0.46 | 0.51 / 0.46 | |

The model returns a T2w in the contrast of the training sites, not Princeton's; that contrast cannot be inferred from the T1w, and the single-site benchmark is just as far off. The image error therefore measures the contrast mismatch more than anatomical error.

**Myelin maps** (`27_external_myelin.sh`; synthetic = N4 T1w / mean synthetic T2w, the pre-specified method):

| Pearson r | Princeton (2) | Cross-validation (39) |
|---|---|---|
| Real map vs Yerkes19, per animal (group) | 0.65 (0.71) | 0.56–0.78 per site (group 0.87) |
| Synthetic map vs Yerkes19, per animal (group) | 0.62 (0.68) | group 0.85 |
| Synthetic vs own real map, per animal, vertex / parcel | 0.48 / 0.63 | 0.74 / 0.79 |
| Synthetic vs real, group of the animals | 0.55 | 0.96 |
| Folding R² of the map, synthetic / real | 0.12 / 0.02 | synthetic 0.06 |

The real Princeton T2w gives a valid myelin map (its agreement with Yerkes19 lies within the cross-validation sites' range). The synthetic map recovers nearly as much of the canonical pattern (0.62 vs 0.65), but less of what is specific to each animal (0.48 with its own map), and it follows cortical folding more than the real map does. With two animals these numbers describe the site, not a population estimate.

## Lessons

- **Shared bias field.** Use raw T1w / raw T2w (or N4 T1w / T2w corrected with the T1w's field); separate N4 corrections destroy the myelin pattern.
- **Keep the Yerkes19 → NMT registration fixed.** Recomputing it moved the surfaces 0.24 mm deeper and turned the myelin map into sulcal stripes (UC Davis real map vs Yerkes19: 0.77 → 0.59 in the 14-depth map). `24b_run_myelin.sh` refuses to run without the fixed registration and stops if a new one appears.
- **Maps with the HCP method, profiles with the GAN-MAT method.** The 14-depth average is more sensitive to surface placement.
- **Run evaluations one at a time.** Parallel evaluations under memory pressure once wrote corrupt files; `05_e2_zeroshot.py` now reads back every image it writes.
- **Check a new site's T2w contrast before reading its image error.** `14_site_contrast_stats.py` (T2w-from-T1w R², grey–white contrast, CSF/GM) shows whether a site is within the training range; outside it, judge the synthetic T2w by its myelin map rather than its MAE.
- **Large brains can exceed the 256³ grid.** The automatic grid-margin check catches it; a slightly larger spacing (0.31 mm) for those animals only is enough.

## Open items

- More unseen sites: Princeton has only 2 animals. The largest candidate is PRIME-DE Vanderbilt (21 rhesus, 0.5 mm T1w and T2w, data use agreement needed).
- Reference points for single-animal agreement: a template that knows nothing about the animal (mean real map of the cross-validation animals), and a noise ceiling from repeated T1w scans (Princeton has 6 T1w per animal, 1 T2w).
- MADI and SBRI are only on par with the benchmark.
- Individual deviations against a same-site template.
- Individual cortical surfaces (e.g. PREEMACS, NHP-FreeSurfer) instead of warped Yerkes19 surfaces.

## References

- Park Y. et al. (2024) GAN-MAT: Generative adversarial network-based microstructural profile covariance analysis toolbox. *NeuroImage* 291:120595. https://doi.org/10.1016/j.neuroimage.2024.120595 — code: https://github.com/CAMIN-neuro/GAN-MAT
- Glasser M.F., Van Essen D.C. (2011) Mapping human cortical areas in vivo based on myelin content as revealed by T1- and T2-weighted MRI. *J Neurosci* 31:11597. https://doi.org/10.1523/JNEUROSCI.2180-11.2011
