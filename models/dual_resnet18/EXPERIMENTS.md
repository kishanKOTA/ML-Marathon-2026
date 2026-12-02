# DualResNet18 experiments

Results log for `models/dual_resnet18` (owner: Lucas). Raw outputs (checkpoints, per-epoch logs, predictions,
evaluation tables) are in `logs/runs/dual_resnet18/` (gitignored). Each run is named after its config file.

## How every run was produced

```bash
uv run python -m models.dual_resnet18.train --config <name>.toml                      # -> <name>_best.pt, <name>_log.csv
uv run python -m models.dual_resnet18.inference --config <name>.toml --split val      # -> <name>_val_predictions.csv
uv run python -m models.dual_resnet18.evaluate logs/runs/dual_resnet18/<name>_val_predictions.csv --config <name>.toml
```

Comparison tables and bootstrap intervals below come from `scripts/compare_dual_runs.py` (first run = baseline):

```bash
uv run python -m scripts.compare_dual_runs default seed_2 no_month equalize gray_0.6 wd_0.05 lr_backbone_3e-4
uv run python -m scripts.compare_dual_runs default wd_0.05 --split test
```

- **Data**: shared split (`data/processed/split_tagged.csv`): 3481 train, 703 val images, ground-truth box crops.
- **Selection**: best epoch = highest mean val macro-F1 across the two heads (early stop after 5 epochs without
  improvement, max 30). Because the epoch (and later the best config) is picked on val, val scores are slightly
  optimistic; the final comparison uses the untouched `test` split once (see the end).
- **Metric that matters for the challenge**: F1 on class 1 per head (young, antlered). Macro-F1 (average of
  both classes' F1) is used only to choose the epoch.
- **One change per experiment** vs `default.toml` (team rule), so any difference can be attributed to that change.

## Run 0: `default` (baseline)

Pretrained ResNet18 + month MLP, two heads, `L = L_age + 1.0 * L_antler` with inverse-frequency class weights,
AdamW (backbone 1e-4, heads 1e-3, weight decay 1e-4), cosine schedule, backbone frozen for epochs 1-3, 30 epochs.

**Sanity check** (`--subset 20 --epochs 30`): train loss 1.64 -> 0.04 in 6 epochs; the loop, loss and both heads
learn. Val F1 stayed at constant-guess levels (expected from 20 images).

**Training curve**: train loss 1.27 -> 0.04; val loss lowest at epoch 8 (0.81), then drifts up to ~1.0. Val
mean macro-F1 keeps rising slowly: 0.80 (epoch 8), 0.815 (epoch 12), best 0.827 (epoch 26). Early stopping
never triggered. ~28 s/epoch, ~14 min total on an RTX 3050 Ti laptop GPU.

- The model overfits (train loss ~0) but still generalizes: val F1 improves while val loss rises. Rising val loss
  with stable/rising F1 means the model becomes over-confident on the images it gets wrong (cross-entropy punishes
  confident mistakes heavily), not that it classifies worse.
- Most of the gain is in by epoch 12; epochs 12-30 add ~0.01 F1, likely within run-to-run noise.

**Val results (best epoch 26)**

| Head | Accuracy | F1 (class 1) | Macro-F1 | ECE |
|---|---|---|---|---|
| Age (young) | 0.909 | 0.748 | 0.846 | 0.075 |
| Antler (antlered) | 0.835 | 0.736 | 0.808 | 0.095 |

**Findings**

1. **The antlered + young constraint never fired.** Raw and constrained predictions are identical and
   `needs_review` is 0%. The heads already avoid that combination (shared features + month), so the constraint is
   a safety net here, not a source of F1.
2. **Main errors**: 44 of 141 young (31%) predicted adult (missed spots); 50 antlerless predicted antlered and 42
   antlered predicted antlerless; 4.4% of images get "antler undetermined" (antler head < 0.6 confident).
3. **Night hurts age the most**: young F1 0.86 (day) vs 0.57 (night). Spots are a color/contrast cue and night
   images are grayscale IR.
4. **F1 depends on class prevalence, so compare subsets carefully.** Antler F1 looks better at night (0.77 vs
   0.64) but antler *accuracy* is worse at night (0.81 vs 0.87). Day has only 46 antlered of 288 images, so each
   false positive costs more F1. Report accuracy and positive counts alongside F1 for subgroups.
5. **Month**: Jan-Apr have (almost) no young or antlered deer and accuracy 0.90-1.00 (F1 = 0 there only means no
   positives exist). The model still predicted 4 young in April, so it doesn't fully rely on month. Age accuracy is
   lowest in Jul-Aug (0.83, 0.78: spots fading); antler accuracy is lowest in October (0.71, unexpected during the
   rut; worth inspecting) and December (0.75, possibly antler shedding).
6. **Head cut off by the frame** (`bbox_touches_edge`): antler F1 0.76 -> 0.71, as expected. Age F1 goes the other
   way, but with ~70 young per group that is likely noise.
7. **Calibration**: ECE 0.075 (age) and 0.095 (antler), moderately over-confident, consistent with rising val loss.
   Only matters if probabilities or thresholds are used downstream.

## Experiments (round 1, 2026-11-28)

Six configs, each one change vs `default.toml` (see the header line of each config in `configs/`). Same data,
same selection rule, run back to back on the same GPU.

| Config | Change | Question |
|---|---|---|
| `seed_2` | seed 42 -> 2 | How much do results move from randomness alone? (noise floor) |
| `no_month` | `use_month = false` | Does the month input help? |
| `equalize` | histogram-equalize every crop, train + inference | Does contrast boosting close the night gap for age? |
| `gray_0.6` | `grayscale_p` 0.3 -> 0.6 | Does learning spots without color help on IR night images? |
| `wd_0.05` | weight decay 1e-4 -> 0.05 | Does stronger regularization reduce overfitting? |
| `lr_backbone_3e-4` | backbone lr 1e-4 -> 3e-4 | Fine-tuning: should the pretrained backbone adapt faster? |

### Val results

F1 = class-1 F1 (young / antlered), after the constraint. Mean = average of the two.

| Run | Age F1 | Antler F1 | Mean | Age F1 night / day | Antler acc night | ECE age / antler | Best / run epochs | Train min |
|---|---|---|---|---|---|---|---|---|
| default | 0.748 | 0.736 | 0.742 | 0.574 / 0.863 | 0.812 | 0.075 / 0.095 | 26 / 30 | 14.0 |
| seed_2 | 0.741 | **0.747** | **0.744** | 0.655 / 0.800 | 0.814 | 0.048 / 0.088 | 13 / 18 | 8.4 |
| no_month | 0.717 | 0.718 | 0.717 | 0.558 / 0.827 | 0.800 | 0.067 / 0.082 | 12 / 17 | 7.6 |
| equalize | 0.735 | 0.658 | 0.696 | 0.623 / 0.817 | 0.749 | 0.056 / 0.106 | 11 / 16 | 7.6 |
| gray_0.6 | 0.752 | 0.672 | 0.712 | 0.636 / 0.829 | 0.798 | 0.065 / 0.102 | 18 / 23 | 10.3 |
| wd_0.05 | **0.769** | 0.712 | 0.740 | **0.678** / 0.836 | 0.795 | **0.045** / 0.097 | 13 / 18 | 7.9 |
| lr_backbone_3e-4 | 0.735 | 0.731 | 0.733 | 0.627 / 0.830 | 0.798 | 0.059 / 0.093 | 12 / 17 | 7.7 |

**Is a difference real?** Paired bootstrap: resample the 703 val images with replacement 2000 times, recompute
each run's F1 minus default's F1 on the same images, and take the middle 95%. If the interval contains 0, the
difference is not distinguishable from val-set sampling luck.

| Run | Age F1 diff vs default (95% CI) | Antler F1 diff vs default (95% CI) |
|---|---|---|
| seed_2 | [-0.058, +0.044] | [-0.028, +0.051] |
| no_month | [-0.074, +0.008] | [-0.051, +0.012] |
| equalize | [-0.068, +0.040] | **[-0.128, -0.034]** worse |
| gray_0.6 | [-0.033, +0.046] | **[-0.113, -0.014]** worse |
| wd_0.05 | [-0.022, +0.066] | [-0.057, +0.006] |
| lr_backbone_3e-4 | [-0.075, +0.044] | [-0.048, +0.038] |

### What each experiment showed

- **seed_2 (noise floor)**: identical config, mean F1 0.744 vs 0.742, but night age F1 0.655 vs 0.574 and day age
  F1 0.800 vs 0.863. Overall F1 moves ~0.01 between seeds; **subgroup F1 (e.g. night young, only 66 images)
  moves ~0.08 from randomness alone.** Any single-run subgroup difference smaller than that is not evidence.
  Default happened to keep creeping up and ran all 30 epochs; seed_2 peaked at epoch 13 and stopped at 18.
- **no_month**: both heads lower (-0.03 age, -0.02 antler) and more "antler undetermined" (7.0% vs 4.4%). Both
  intervals lean negative but include 0: month likely helps a little, not proven at this val size. Keep it.
- **equalize**: antler F1 clearly worse (-0.08, interval excludes 0), especially at night (antler acc 0.81 ->
  0.75). Night age F1 0.62 is inside the seed noise range, so no evidence it closed the night gap. Plausible
  reason: global per-channel equalization also amplifies background texture/noise and shifts day colors, which can
  drown thin structures like antlers. A local method (CLAHE, needs OpenCV) or night-only equalization would be the
  fairer test of the idea. **Rejected.**
- **gray_0.6**: age unchanged, antler F1 clearly worse (-0.06, excludes 0). The antler head became conservative:
  only 115 of 211 antlered deer found (default 157). Hypothesis, not tested: antler color against the background is
  a useful cue on day images, and removing color more often weakens it. **Rejected; keep 0.3.**
- **wd_0.05**: best val age F1 (0.769), best night age F1 (0.678), best age calibration (ECE 0.045), slightly lower
  antler F1; mean F1 equal to default. Neither interval excludes 0. Chosen as the candidate for the test check
  because it was the only change with a consistent (if small) plus on the weak spot (age).
- **lr_backbone_3e-4**: indistinguishable from default on everything. The backbone learning rate isn't the
  bottleneck.

### Test check (run once, after all choices were made on val)

| Run | Age F1 | Antler F1 | Age acc | Antler acc | Age F1 night / day | ECE age / antler |
|---|---|---|---|---|---|---|
| default | **0.815** | **0.730** | 0.929 | 0.842 | 0.562 / 0.896 | 0.049 / 0.096 |
| wd_0.05 | 0.774 | 0.723 | 0.905 | 0.840 | 0.523 / 0.882 | 0.057 / 0.075 |

Paired bootstrap on test, wd_0.05 minus default: age [-0.077, -0.007], antler [-0.041, +0.026]. **wd_0.05's val
advantage on age did not replicate; on test it is worse on age.** That is the expected signature of picking a
"winner" from noise on val.

### Conclusions

1. **Keep `default.toml`.** No change beat it beyond noise; its test scores are age F1 0.815, antler F1 0.730
   (test has 695 images; 138 young, 209 antlered).
2. **Two changes clearly hurt the antler head**: histogram equalization and heavier grayscale augmentation. Both
   remove or distort information the antler head relies on.
3. **Month helps a little** (consistent direction on both heads), not significant at this val size.
4. **Noise is large relative to the effects tested.** Seed-to-seed swing is ~0.01 overall F1 and ~0.08 for night
   young F1. Conclusions from single runs on ~700 images need bootstrap intervals or multiple seeds.
5. **Night age is still the weak spot** (test night young F1 0.56 vs 0.90 day, but only 37 night young in test),
   and none of the tested image-level changes fixed it.
6. **Training length**: all runs except default peaked at epochs 11-18 and early-stopped. ~15-20 epochs (7-9 min)
   is enough; full 30 epochs mostly adds overconfidence.
7. **Constraint**: changed 1 of 695 test predictions (antler acc 0.840 -> 0.842); a safety net, not a gain.
8. **Inference speed**: 2.8-4.3 ms per crop on the RTX 3050 Ti (model forward only, batch 64).

## Experiments (round 2, 2026-11-29)

Runs the round-1 "ideas not run" list, except the qualitative error review (skipped). Same data, selection rule
and GPU as round 1. Test split **not** used (it was spent once in round 1).

| Config | Change vs `default.toml` | Question |
|---|---|---|
| `clahe` | `equalize = "clahe"`: CLAHE on every crop (L channel of LAB for color crops) | Is a local, contrast-limited equalization the fair version of `equalize`? |
| `clahe_night` | `equalize = "clahe_night"`: CLAHE on grayscale (night IR) crops only | Does contrast help night age if day crops are left alone? |
| `equalize_night` | `equalize = "global_night"`: round-1 global equalization, night crops only | Was round 1's antler damage caused by touching day colors? |
| `res_320` | `image_size` 224 -> 320 (batch 64 still fits: 2.8 GiB peak) | Do more pixels help with small spots? |
| `seed_3` | seed 42 -> 3 | Third default seed (with `default`, `seed_2`) |
| `res_320_seed_2`, `res_320_seed_3` | `res_320` with seed 2 / 3 | Is `res_320`'s gain real or seed luck? |

**Night detection** for the `_night` modes is computed from pixels (`dataset.is_grayscale`: >= 80% of non-padding
pixels have R = G = B), so it also works on unseen images without the split CSV's `day_night` tag. On all 4184
train + val crops it matches the tag exactly (night crops >= 0.96 gray pixels, day crops <= 0.63). Padding pixels
must be excluded because `cropping.py` pads edge boxes with the ImageNet mean color, which is not gray.

**CLAHE** (Contrast Limited Adaptive Histogram Equalization, Zuiderveld 1994): equalizes each of 8 x 8 tiles
separately (28 px tiles on a 224 px crop) and caps contrast stretching (clip limit 2.0, OpenCV's default), so
flat background noise is boosted less than with global equalization. Neither parameter was tuned.

### Val results

| Run | Age F1 | Antler F1 | Mean | Age F1 night / day | Antler acc night | ECE age / antler | Best / run epochs | Train min |
|---|---|---|---|---|---|---|---|---|
| default | 0.748 | 0.736 | 0.742 | 0.574 / 0.863 | 0.812 | 0.075 / 0.095 | 26 / 30 | 14.0 |
| seed_2 | 0.741 | 0.747 | 0.744 | 0.655 / 0.800 | 0.814 | 0.048 / 0.088 | 13 / 18 | 8.4 |
| seed_3 | 0.768 | 0.713 | 0.740 | 0.604 / 0.879 | 0.795 | 0.054 / 0.093 | 15 / 20 | 8.7 |
| clahe | 0.745 | 0.740 | 0.743 | 0.598 / 0.846 | 0.810 | 0.058 / 0.084 | 20 / 25 | 13.6 |
| clahe_night | 0.757 | 0.727 | 0.742 | 0.590 / 0.870 | 0.810 | 0.058 / 0.103 | 29 / 30 | 14.6 |
| equalize_night | 0.722 | 0.712 | 0.717 | 0.532 / 0.857 | 0.776 | 0.070 / 0.112 | 30 / 30 | 14.0 |
| res_320 | 0.780 | **0.760** | **0.770** | **0.694** / 0.855 | **0.831** | **0.043** / **0.053** | 12 / 17 | 20.7 |
| res_320_seed_2 | **0.784** | 0.756 | **0.770** | 0.661 / 0.876 | 0.829 | 0.048 / 0.086 | 25 / 30 | 38.2 |
| res_320_seed_3 | 0.775 | 0.746 | 0.760 | 0.636 / 0.877 | 0.822 | 0.063 / 0.097 | 20 / 25 | 31.4 |

**3-seed summary** (mean, range in brackets):

| | Age F1 | Antler F1 | Mean F1 | Night age F1 |
|---|---|---|---|---|
| default x3 | 0.752 [0.741-0.768] | 0.732 [0.713-0.747] | 0.742 [0.740-0.744] | 0.611 [0.574-0.655] |
| res_320 x3 | 0.780 [0.775-0.784] | 0.754 [0.746-0.760] | 0.767 [0.760-0.770] | 0.664 [0.636-0.694] |

**Bootstrap** (paired, 2000 resamples of the 703 val images):

| Comparison | Age F1 diff (95% CI) | Antler F1 diff (95% CI) |
|---|---|---|
| clahe vs default | [-0.046, +0.039] | [-0.040, +0.049] |
| clahe_night vs default | [-0.036, +0.055] | [-0.051, +0.032] |
| equalize_night vs default | [-0.076, +0.022] | [-0.065, +0.014] |
| res_320 vs default (seed 42) | [-0.021, +0.088] | [-0.020, +0.068] |
| res_320_seed_2 vs seed_2 | [-0.005, +0.089] | [-0.036, +0.058] |
| res_320_seed_3 vs seed_3 | [-0.045, +0.055] | [-0.010, +0.078] |
| **res_320 x3 vs default x3** (seed-pooled) | **+0.027 [-0.007, +0.062]** | **+0.022 [-0.009, +0.056]** |

Seed-pooled = in each resample, average F1 over the 3 seeds of each config, then subtract. This includes
both image-sampling and seed noise, so it is the fairest single test here.

### What each experiment showed

- **clahe**: indistinguishable from default on both heads (mean 0.743 vs 0.742). Unlike round-1 global
  equalization, it **no longer hurts antlers** (0.740 vs 0.658), which supports the round-1 guess that global
  equalization's noise and color amplification caused that damage. It also doesn't help: night age F1 0.598 is
  inside the default seed range (0.574-0.655).
- **clahe_night**: same picture: no harm, no gain (night age 0.590).
- **equalize_night**: lowest of round 2 (mean 0.717, night antler acc 0.776); both intervals lean negative but
  include 0. Global equalization seems to hurt night crops themselves, not only day colors. **Rejected.**
- **seed_3**: mean F1 0.740, so default's three seeds span only 0.740-0.744 on mean F1 but 0.741-0.768 on age and
  0.713-0.747 on antler: the two heads trade off between seeds while their average stays steady.
- **res_320**: **the only change that moved every seed.** All three 320 px seeds beat all three 224 px seeds on
  mean F1 (lowest 0.760 vs highest 0.744) and on age F1 (lowest 0.775 vs highest 0.768); night age F1 rises about
  +0.05 on average. The seed-pooled bootstrap puts the gain at about +0.02-0.03 F1 per head, with intervals that
  just include 0. That is consistent with a real but small effect that 703 val images can't confirm at 95%.
  Plausible mechanism: fawn spots are a few pixels wide on small/distant deer, and 224 px downsampling blurs them.

### Costs of `res_320`

- **Training**: ~1.2 min/epoch vs ~0.47; 21-38 min per run on the RTX 3050 Ti. **Correction (final round):** most
  of this is GPU memory overflow, not pixels. Batch 64 at 320 px fills the 4 GiB card and spills into system RAM
  once the backbone unfreezes (see "GPU memory benchmark" below); without spilling, 320 px costs ~1.9x 224 px.
- **Inference**: measured model time 3.1-3.5 ms/crop vs 2.9-4.3 ms at 224. Run-to-run timing noise is larger than
  the difference, so this measurement can't show the expected ~2x compute increase. Worth re-measuring properly
  (warm-up, several repeats) before it counts toward the speed score.

### Conclusions (round 2)

1. **Recommended candidate: `res_320`.** It is the only change that beat default consistently across seeds
   (+0.025 mean F1), although the 95% interval still just includes 0. Whether to adopt it, and whether to spend a
   second look at test, is the owner's call. A second test check makes test results slightly optimistic, so report
   it as such if done.
2. **Contrast preprocessing is a dead end for this model.** CLAHE removes round 1's antler damage but does not help
   night age. Night-only global equalization is harmful.
3. **Night age is still the weak spot.** The only thing that helped it was resolution, not contrast.
4. **Noise floor, updated**: with 3 default seeds, mean F1 varies by ~0.005 and per-head F1 by ~0.03. Night young
   F1 varies by ~0.08.

### Ideas not run (if there's ever time)

- Look at the misclassified night fawns and October antler errors directly (skipped in round 2 so images don't
  leave the machine; a local contact-sheet script would do it).
- ~~If `res_320` is adopted: re-measure inference time properly, and try 384 px.~~ Done in the final round.

## Final round (2026-12-01): 384 px, final pick, box-free test check

### `res_384` (one seed)

Config `res_384.toml`: `image_size` 384 **and train batch 64 -> 32** (two changes vs default). Batch 64 did not
raise an out-of-memory error, but on WSL it overflowed the 4 GiB GPU into shared system RAM and ran ~7x slower
(~10 s/batch), so it was restarted at batch 32 with learning rates unchanged.

| Run | Age F1 | Antler F1 | Mean | Age F1 night / day | Antler acc night | ECE age / antler | Best / run epochs | Train min |
|---|---|---|---|---|---|---|---|---|
| res_320 | 0.780 | 0.760 | 0.770 | 0.694 / 0.855 | 0.831 | 0.043 / 0.053 | 12 / 17 | 20.7 |
| res_384 | 0.719 | 0.735 | 0.727 | 0.594 / 0.813 | 0.841 | 0.039 / 0.040 | 5 / 10 | 7.4 |

Paired bootstrap vs res_320 (val): age [-0.125, +0.004], antler [-0.076, +0.029].

- **Worse than every res_320 seed** on age F1 (and below all three default seeds), best calibration of any run.
  Both intervals include 0, so "384 hurts" is not proven, but there is no sign the 224 -> 320 gain keeps growing.
- **Confounded**: one seed, and batch 32 makes the val curve noisier (mean macro-F1 swung 0.77 -> 0.82 -> 0.77
  between epochs), so early stopping fired at epoch 10 off a lucky epoch-5 peak. A fair 384 test would need
  batch 64 (mixed precision or a bigger GPU) and 3 seeds. **Not adopted.**
- **Train time** (7.4 min) is short because early stopping fired at epoch 10, and because batch 32 does not spill
  GPU memory: its unfrozen epochs took 45 s, vs 81 s for res_320 at batch 64 (next section).

### GPU memory benchmark: batch 64 spills at 320 px too

Why were res_384's unfrozen epochs faster than res_320's? Synthetic-data benchmark (no JPEG decode), backbone
unfrozen, full AdamW train steps, 5 warm-up + 20 timed steps, one fresh process per setting. "Device used" is
`nvidia-smi` total (includes the CUDA context and the Windows display, ~0.9 GiB beyond PyTorch's own peak).

| Image size / batch | ms per image | PyTorch peak | Device used (of 4.00 GiB) | Spills to system RAM? |
|---|---|---|---|---|
| 224 / 64 | 3.0 | 1.51 GiB | 2.96 GiB | no |
| 320 / 32 | 5.7 | 1.54 GiB | 3.00 GiB | no |
| **320 / 64 (res_320, final model)** | **41.7** | 2.90 GiB | 3.82 GiB | **yes: 7.3x slower per image** |
| 384 / 32 (res_384) | 9.7 | 2.13 GiB | 3.79 GiB | no (near the limit) |
| 384 / 64 | 152.9 | 4.17 GiB | 3.83 GiB | yes: 16x slower |

- The "2.8 GiB peak, batch 64 still fits" note in `res_320.toml` counted only PyTorch's allocations; the CUDA
  context and display push the card to its limit. WSL then silently pages GPU memory to system RAM instead of
  raising an out-of-memory error.
- Without spilling, cost scales with pixels: 320 px is ~1.9x 224 px per image ((320/224)^2 = 2.04).
- Real epochs are slower than this benchmark (data loading, validation, partial spills), but the ordering holds:
  res_320's unfrozen epochs (81 s) vs frozen (34 s) is the spill signature; res_384 at batch 32 shows none (45 vs 44 s).
- **Implication for compute efficiency**: on a 4 GiB GPU, 320 px should be trained at batch 32 (~2x+ faster
  epochs). That is a different training setup (batch size changes the optimization), so it would need its own
  val check; the final model was not retrained.

### Final pick and test check

**Final model: `res_320` (seed 42)**, the best mean val F1 among the candidates (default x3, res_320 x3,
res_384). Test was used a second time here (first in round 1), so these test numbers are slightly optimistic.

| Run (test, 695 images) | Age F1 | Antler F1 | Age acc | Antler acc | Age F1 night / day | ECE age / antler |
|---|---|---|---|---|---|---|
| default (GT boxes) | 0.815 | 0.730 | 0.929 | 0.842 | 0.562 / 0.896 | 0.049 / 0.096 |
| **res_320 (GT boxes)** | **0.825** | **0.742** | 0.932 | 0.849 | 0.625 / 0.910 | 0.026 / 0.066 |
| **res_320 (MegaDetector boxes)** | **0.825** | **0.739** | | | | |

Paired bootstrap on test, res_320 minus default: age [-0.036, +0.058], antler [-0.031, +0.053]. Same direction as
val (+0.01 per head, larger on night age), not significant on its own.

**Box-free check** (how the evaluation set will be run): the 695 test images were symlinked under new names so
`inference.py --images` found no GT rows and ran MegaDetector v5a (threshold 0.2) on all of them. Image-level
answer = `detection_rank == 0`. Every image got an animal detection (26 got more than one); top boxes match the GT
boxes within 0.0016 (rounding), all 695 age and 694/695 antler predictions are identical to the GT-box run. **The
CSV boxes are MDv5a output, so MegaDetector at inference loses nothing.**

### Inference speed (res_320, RTX 3050 Ti laptop, batch 64)

| Stage | Time |
|---|---|
| MegaDetector v5a (1280 px input) | ~0.19 s/image on GPU (695 images in 146 s, of which ~11 s model load); ~5 s/image on CPU |
| Classifier forward pass (warm-up batch excluded) | 2.0-2.4 ms/crop |
| Classifier end-to-end (JPEG decode + crop + forward) | 21-26 ms/crop (decode-bound; the inference DataLoader uses no worker processes) |

MegaDetector is ~90% of total inference time.

## Official competition metric (added 2026-12-01)

The Kaggle score (Kaggle Evaluation page, implemented in `metrics/competition.py`) is **not** the per-head
class-1 F1 used above: age and antler status are joined into one label per image and F1 is macro-averaged over
ADULT_ANTLERED, ADULT_ANTLERLESS, YOUNG_ANTLERLESS. A YOUNG_ANTLERED prediction is always wrong, so the joint
constraint now matters by design (it never fired in practice). All runs rescored from their saved predictions:

| Run | Val | Test |
|---|---|---|
| default / seed_2 / seed_3 | 0.754 / 0.758 / 0.761 | 0.781 (default) |
| no_month | 0.735 | |
| equalize / equalize_night | 0.704 / 0.735 | |
| gray_0.6 | 0.733 | |
| wd_0.05 | 0.749 | |
| lr_backbone_3e-4 | 0.746 | |
| clahe / clahe_night | 0.757 / 0.761 | |
| **res_320** / seed_2 / seed_3 | **0.785** / 0.782 / 0.772 | **0.789** (GT boxes), **0.788** (MegaDetector boxes) |
| res_384 | 0.755 | |

The ranking is unchanged: every res_320 seed beats every default seed, and `res_320` stays the final model.
Epochs were selected on mean per-head macro-F1, not on this metric; selecting on it directly might pick
different epochs (not re-run). **Expected leaderboard score: ~0.79.**

### Submission run on test, timed (self-reported speed and compute)

The full box-free pipeline, as the evaluation set will be run: `inference --config res_320.toml --images
<695 renamed test images> --submission submission.csv` (MegaDetector + crop + classify + write CSV), 3 runs, each
including Python start-up and model loading. The 3 submission files are byte-identical.

| | Run 1 (cold cache) | Run 2 | Run 3 | Mean |
|---|---|---|---|---|
| Wall time, 695 images | 190.2 s | 172.0 s | 173.2 s | **178.5 s (0.26 s/image)** |
| of which MegaDetector (incl. ~11 s load) | 165.8 s | 147.0 s | 146.7 s | 153.2 s |

- **Score of the generated submission file** (`metrics.competition`): **0.7881**.
- **Compute**: laptop RTX 3050 Ti (4 GiB) peak **1.85 GiB** GPU memory (0.27 GiB idle baseline); AMD Ryzen 7 5800H
  (8 cores / 16 threads), ~1.9 cores busy on average; peak RAM **1.85 GiB** (largest process); WSL2 Ubuntu.
- **Extra prediction `day_night`** (`dataset.is_grayscale` on each crop: night = camera in infrared mode). Checked
  against the EXIF capture hour on the 695 test images: in unambiguous hours (0-4, 9-15, 21-23 h) 370/375
  (98.7%) agree; mixed labels at 6-7 h and 17-19 h are dawn/dusk, when cameras switch modes. Agreement with the
  split's `day_night` tag is 100%, but that tag comes from the same kind of pixel rule, so it isn't independent.

## Final submission (2026-12-01): competition evaluation set

1410 images (`data/submission_eval/Deer`) with the competition's `Snapshot_WI-Oh_Deer_test-v1u.csv`, which
**does include boxes and months** (MegaDetector-style, confidence 0.950-0.989), one row per image. No labels.

**How it was made** (`res_320`, the provided boxes, so MegaDetector is skipped):

```bash
uv run python -m models.dual_resnet18.inference --config res_320.toml --images data/submission_eval/Deer \
    --boxes data/submission_eval/Snapshot_WI-Oh_Deer_test-v1u.csv --submission submission.csv
```

Output: `logs/runs/dual_resnet18/final_eval/submission.csv` (also attached to GitHub release v1.1), SHA-256
`5b3bf4f7227ca1d9db72fc9a60b73cc77b1d87ba26e3c7b77ca65a771bb9ad8c`.

**Checks**
- 1410 rows, unique filenames, exactly the evaluation CSV's file list, no missing values; columns follow
  `sample_submission.csv` (`filename, antler_status, age_status`) plus `day_night`. No YOUNG_ANTLERED rows.
- The extra `day_night` column does not change the score: on the labeled test split the official metric gives
  0.788065 with it, without it, with a clashing `day_night` column in the solution, and with shuffled columns.
- `--boxes` reproduces the GT-box result on the labeled test split (0.7895) without running MegaDetector.
- **Cross-check with MegaDetector** instead of the provided boxes: all 1410 age predictions and 1404/1410 (99.6%)
  antler predictions identical; MegaDetector also found more than one animal in 58 images.
- `day_night` vs EXIF capture hour, unambiguous hours: 817/828 (98.7%) agree (same rate as on test).
- Predicted mix: 54.5% ADULT_ANTLERLESS, 29.9% ADULT_ANTLERED, 15.7% YOUNG_ANTLERLESS (labeled data: 50 / 30 / 20),
  consistent with the known under-detection of young deer (mostly night fawns).

**Self-reported speed and compute** (3 runs, byte-identical outputs; wall time measured by `/usr/bin/time`
around the whole `uv run` command, so it includes Python start-up, loading, decoding, cropping, writing):

| | Run 1 | Run 2 | Run 3 | Mean |
|---|---|---|---|---|
| Wall time, 1410 images (provided boxes) | 41.8 s | 39.8 s | 38.0 s | **39.9 s (0.028 s/image)** |
| Peak GPU memory (RTX 3050 Ti laptop, 4 GiB) | 1.35 GiB | 1.35 GiB | 1.35 GiB | |
| Peak RAM (largest process) / CPU | 1.49 GiB / 5.6 cores | 1.45 GiB / 5.6 | 1.44 GiB / 5.7 | |

Box-free alternative (MegaDetector on all 1410 images, 1 run): 5 min 23 s wall (0.23 s/image), 1.83 GiB peak GPU,
1.86 GiB peak RAM. The classifier itself is ~2.1 ms/crop; JPEG decoding and cropping (~22 ms/crop on CPU) dominate
the provided-box run.

---
AI use disclaimer: Claude Code ran these experiments (configs, training, inference, evaluation) and drafted this
summary from the generated logs; the owner reviewed the results.
