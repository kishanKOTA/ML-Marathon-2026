# Writeup draft (Claude's version, for the team to rewrite)

Source material for the Kaggle writeup. Team Rocket will write the actual writeup. This file collects the timeline,
key decisions, assumptions, and numbers in one place, with pointers to where each comes from. Figures come later.

Final numbers as of 2026-12-01.

## 1. Problem and constraints

- **Task**: from Snapshot Wisconsin trail-cam images, classify each deer's **age** (young = visible fawn spots;
  adult otherwise) and **antler status** (antlered = antlers >= 3 in, longer than the ear). 4880 images with one
  bounding box each (`Snapshot_WI-Oh_Deer_data-v2.csv`), county-level locations.
- **Scoring** (Kaggle Evaluation page, 150 pts): F1 x 100; additional predictions (15), ease of use (15), speed
  (10), efficiency (10), all self-reported and judged subjectively. **F1 is one macro F1 over three combined
  classes** (ADULT_ANTLERED, ADULT_ANTLERLESS, YOUNG_ANTLERLESS), per image, merged on `filename`;
  YOUNG_ANTLERED is never correct. The evaluation set (1410 images) **comes with a CSV of boxes and months**
  (MegaDetector-style, one per image), but real-world use would not. `docs/PLAN.md` lists slightly
  different point splits (speed 15, ease 10); the Kaggle rubric is the one that counts.
- **Our per-head numbers vs the official metric**: sections 2b and 4 report class-1 F1 per head (young,
  antlered), which is what we optimized. The official score of the final model is **0.789 on test** (0.788
  box-free); the ranking of all runs is the same under both (`models/dual_resnet18/EXPERIMENTS.md`).
- **Team**: 4 ML/CV beginners, ~3-5 h/week each, 2026-09-09 to 12-02. One laptop GPU (RTX 3050 Ti, 4 GiB).
- **Data quirks** (EDA, `notebooks/`, `scripts/tag_images.py`): day images are color, night images are
  grayscale IR; motion blur and uneven lighting are common; 52.6% of boxes touch the image edge (head may be cut
  off); one corrupt image (`SSWI000000025575326A.jpg`) excluded, leaving 4879.

## 2. Timeline

| When | What | Why / outcome |
|---|---|---|
| 09-18 to 09-20 | Repo, uv environment, `CONTRIBUTING.md` (branches, PR size, review, agent rules) | 4 people with coding agents on one repo; keep `main` reviewable |
| 09-20 to 09-23 | AI Use Agreement (`docs/PLAN.md`) | Use AI for planning, explanations, debugging; not for the training pipeline |
| 09-23 | Bounding-box cropping scripts (Amanda) | First idea: classify the deer crop, not the full frame |
| late Sept | **Decision: no off-the-shelf detectors/classifiers (YOLO, MegaDetector); hand-built PyTorch CNNs**, one tinkering axis per member | Maximize learning over leaderboard score |
| 09-27 to 09-30 | Repo restructure, shared fetch/split scripts, dataset loading | Fixed official split (`configs/split.toml`, fingerprint `9172c7a9`): 3481 train / 703 val / 695 test |
| 10-03 to 10-04 | Simple CNN from scratch (Lucas): 3 conv blocks + adaptive pool + linear | First end-to-end baseline |
| ~10-12 | Simple CNN best F1 **0.48** (epoch 82) | Too weak; advice (Ryan): adapt a proven architecture |
| 10-18 | Updated plan: day/night + visibility tags, proven architecture, preprocessing, one-at-a-time augmentation | `models/simple_cnn/README.md` |
| 10-25 | **Decision: adapt ResNet-18**; concern that downsampling full frames to 224 px erases spots, so crop first | Raises the inference-time question: crops need a detector when no box is given |
| 10-26 | Repo reorganized from per-member workspaces to per-model folders | Experiments are compared by model, not person |
| 10-28 to 11-11 | Shared transforms, augmentation preview, image-size benchmark (Kishan) | |
| 11-02 to 11-15 | Day/night tagging from pixel statistics + bbox visibility tags (Lucas) | Needed for error breakdowns: night and cut-off heads drive variance |
| 11-03 to 11-14 | Hand-built ResNet-18 from scratch, with bbox cropping, augmentation, young class weights (Amanda) | `models/resnet18/` |
| 11-22 | Dual-head ResNet-18 scaffold (Lucas; plumbing by Claude, model by Lucas) | One backbone, two heads, month input, antlered-young constraint |
| late Nov | **Team waived the "no AI model code" rule** for training loops near the deadline | Finish on time; model class still hand-written |
| 11-28 | dual_resnet18 baseline + round 1 (6 one-change experiments) + one test check | See section 4 |
| 11-29 | Round 2: CLAHE variants, 320 px x 3 seeds, third default seed | 320 px is the only consistent gain |
| 12-01 | 384 px run; MegaDetector wired into inference for box-free images; submission prep | See sections 4-5 |

## 2b. Model comparison (val, 703 images, same split)

| Model | Owner | Input | Val F1 young | Val F1 antlered | Test F1 |
|---|---|---|---|---|---|
| Simple CNN (3 conv blocks, from scratch) | Lucas | full frame, age only | 0.485 | - | not run |
| ResNet-18, two separate models (`run4_cropaug`) | Amanda | bbox crop, 224 px | **0.786** | 0.736 | not run (`evaluate.py` is a stub) |
| Dual-head ResNet-18 baseline (`default`, 3 seeds) | Lucas | square bbox crop + month, 224 px | 0.752 | 0.732 | 0.815 / 0.730 |
| **Dual-head ResNet-18 final (`res_320`)** | Lucas | square bbox crop + month, 320 px | 0.780 | **0.760** | **0.825 / 0.742** |

Sources: `logs/runs/simple_cnn/default_2026-10-04_2201/metrics_default.csv`, `logs/runs/resnet18/*_run4_cropaug_log.csv`,
`models/dual_resnet18/EXPERIMENTS.md`. Caveats for a fair comparison:

- **Both ResNet-18 models use torchvision's ImageNet-pretrained ResNet-18** (`models/resnet18/model.py:76`,
  `models/dual_resnet18/model.py`), not a from-scratch network. "Hand-built" means the heads, wiring, and training
  setup are ours; the backbone architecture and starting weights are torchvision's. (`models/resnet18/README.md`
  says "trained from scratch (no pretrained weights)", which doesn't match `run4`'s config: `pretrained = true`.)
- Amanda's numbers pick each attribute's best epoch separately on val F1 (one run each); the dual model picks one
  epoch for both heads by mean macro-F1. Both are optimistic on val, hers slightly more so. With seed noise of
  ~0.03 per head, **separate models and the dual model are not distinguishable on val**.
- **Why the dual model is the submission anyway**: the competition scores the *combined* label per image. Two
  independent models can output YOUNG + ANTLERED, which is always wrong under the official metric; the dual
  model's joint constraint rules it out by construction. It is also one checkpoint and one forward pass. Speed is
  *not* the deciding factor: two 224 px passes cost about the same as one 320 px pass (similar pixel counts), and
  the classifier is ~1% of total time next to MegaDetector.
- Only the dual model has test and box-free (MegaDetector) numbers. A test run for `run4` needs its
  `evaluate.py` written (Amanda's call).

## 3. Final pipeline (dual_resnet18)

1. **Find the deer**: use the box from a provided CSV when there is one (training data, and the competition's
   evaluation CSV via `--boxes`); otherwise run MegaDetector v5a (`MDV5A`, animal boxes with confidence >= 0.2).
2. **Crop**: square window around the box (longer side x 1.15), shifted inward at image edges, padded with the
   ImageNet mean if needed; resized to **320 px** (no aspect distortion).
3. **Month**: from the CSV, or EXIF `DateTimeOriginal` for unseen images, encoded as `[sin, cos]`.
4. **Model** (hand-written by Lucas): ImageNet-pretrained ResNet-18 backbone + small month MLP, two linear heads
   (age, antler), loss `L_age + L_antler` with inverse-frequency class weights.
5. **Constraint**: head probabilities multiplied into a joint table; the impossible *antlered + young* cell is
   zeroed and the rest renormalized. Antler head < 0.6 confident -> antler "undetermined".
6. **Output**: one row per detected deer; `detection_rank == 0` is the image-level answer.

Training: AdamW (backbone lr 1e-4, heads 1e-3, wd 1e-4), cosine schedule, backbone frozen for epochs 1-3, early
stop on mean val macro-F1 (patience 5, max 30). Augmentation: box jitter (+/-10% shift, +/-15% scale), mild affine,
brightness/contrast jitter 0.2, grayscale p = 0.3.

## 4. What we tried (dual_resnet18) and what it showed

Metric: F1 on the positive class (young, antlered). Selection on val (703 images); test (695) touched once in
round 1 and once for the final model. Significance: paired bootstrap over images (2000 resamples) and 3 seeds
where noted. Full tables: `models/dual_resnet18/EXPERIMENTS.md`.

| Experiment | Val F1 young / antlered | Verdict |
|---|---|---|
| Baseline (224 px) | 0.748 / 0.736 (test 0.815 / 0.730) | Baseline |
| Seed changes (x3) | mean F1 0.740-0.744 | Noise floor: ~0.01 overall, ~0.08 on night young |
| No month input | 0.717 / 0.718 | Month helps a little (not significant) |
| Global histogram equalization | 0.735 / 0.658 | Hurts antlers (significant). Rejected |
| Grayscale aug 0.3 -> 0.6 | 0.752 / 0.672 | Hurts antlers (significant). Rejected |
| Weight decay 0.05 | 0.769 / 0.712 (test 0.774 / 0.723) | Val gain did not replicate on test |
| Backbone lr 3e-4 | 0.735 / 0.731 | No difference |
| CLAHE (all / night only) | 0.745 / 0.740; 0.757 / 0.727 | No harm, no gain |
| Global equalization, night only | 0.722 / 0.712 | Leans worse. Rejected |
| **320 px (x3 seeds)** | **0.780 / 0.754 (mean)** | Every seed beats every 224 px seed; +0.02-0.03 per head, CI just includes 0 |
| 384 px (batch 32 to fit GPU) | 0.719 / 0.735 | Worse than every 320 px seed (CI includes 0); confounded by batch size, 1 seed. Not adopted |
| **Final: 320 px, test** | **test 0.825 / 0.742** (GT boxes); **0.825 / 0.739** (MegaDetector boxes) | +0.01 per head vs baseline on test (CI includes 0); second look at test |

**Lessons worth stating in the writeup**

- Single runs on ~700 val images can't separate effects of ~0.02 F1 from noise; the weight-decay "win" that
  vanished on test is the concrete example.
- Contrast preprocessing did not fix the main weakness (night fawns, young F1 ~0.57-0.69 at night vs ~0.85 by
  day). Resolution was the only lever that helped it.
- F1 depends on class prevalence: antler F1 looked better at night while antler accuracy was worse. Report
  accuracy and positive counts for subgroups.
- The antlered-young constraint almost never fires (1 of 695 test predictions): a safety net, not a gain.

## 5. Inference without ground-truth boxes

- We first assumed the evaluation set had no boxes (it turned out to ship with them). For images without boxes,
  which is the normal case for a field tool, the model still needs a detector because it is trained on box crops.
  The team's "no off-the-shelf detectors" decision is kept for the **classifier**; MegaDetector is used only to
  locate the deer, the same role the provided CSV boxes play in training.
- **The CSV boxes are MegaDetector v5a output**: on 20 test images, MDv5a's top animal box matched the GT box with
  IoU 1.00 and identical confidence. So MegaDetector at inference reproduces the training-time crops (no
  train/deploy mismatch). Confirmed on the full test split: running the box-free path on all 695 test images
  gives F1 0.825 / 0.739 vs 0.825 / 0.742 with GT boxes (694/695 antler and all age predictions identical; every
  image got a detection, 26 got more than one).
- Engineering note: MDv5 weights import a top-level `models` package that our repo's `models/` folder shadows, so
  MegaDetector runs as a subprocess outside the repo and writes its standard batch JSON.
- Images with no animal detection fall back to the full frame (`no_detection = True`).
- **On the 1410 evaluation images**, the provided boxes and MegaDetector boxes give the same answers: all age and
  1404/1410 (99.6%) antler predictions identical. The submission uses the provided boxes (~8x faster).

## 6. Speed and compute

**Self-reported (as the rubric asks: total seconds for the whole final dataset, all processing included).**
The submission run on the 1410 evaluation images, 3 runs, wall time of the whole command (Python start-up,
loading, decoding, cropping, classifying, writing):

| | Submission (provided boxes) | Box-free (MegaDetector), 1 run |
|---|---|---|
| Total wall time, 1410 images | **39.9 s** (41.8 / 39.8 / 38.0) = **0.028 s/image** | 323 s = 0.23 s/image |
| GPU (laptop RTX 3050 Ti, 4 GiB) | peak **1.35 GiB** | peak 1.83 GiB |
| CPU / RAM (AMD Ryzen 7 5800H, 8 cores) | ~5.6 cores busy; peak RAM **1.5 GiB** | peak RAM 1.86 GiB |
| OS | Windows + WSL2 Ubuntu, Python via uv | |

Outputs were byte-identical across the 3 runs. In the provided-box run, JPEG decoding and cropping on the CPU take
~22 ms/image and the classifier ~2 ms; in the box-free run MegaDetector is ~86% of the time. Test-split equivalent
(695 images, box-free): 178.5 s mean of 3 runs.

Other numbers:

- Training: ~14 min (224 px), 21-38 min (320 px, batch 64; final model 20.7 min, inflated by memory spill, see below) on an RTX 3050 Ti laptop GPU (4 GiB).
- Classifier: 2.0-2.4 ms/crop forward pass (warm-up excluded); 21-26 ms/crop end-to-end (decode + crop + model,
  decode-bound).
- MegaDetector: ~0.19 s/image on GPU (runs at 1280 px; ~90% of total inference time), ~5 s/image on CPU.
- GPU memory was the real compute limit. On WSL, overflowing the 4 GiB GPU doesn't raise an error; it silently pages
  to system RAM. Benchmark (unfrozen train steps, synthetic data): 320 px costs 5.7 ms/image at batch 32 but
  41.7 ms/image at batch 64 (spilling), and 384 px at batch 64 is 16x slower. So the final model's 20.7 min training
  was inflated by spilling; without it, 320 px costs ~1.9x 224 px. Lesson: measure total device memory
  (`nvidia-smi`), not just PyTorch's peak. Details: `models/dual_resnet18/EXPERIMENTS.md`.

## 7. Assumptions and limitations

- One deer per image in the labels; MegaDetector may find several, and we report the top one as the image answer.
- `md_threshold = 0.2` is untuned (no labeled data without boxes to tune it on).
- No "head visible" label: `bbox_touches_edge` is a weak proxy for a cut-off head.
- Month is a strong cue (Jan-Apr have almost no fawns or antlered deer); it may not transfer to a test set with
  a different seasonal mix.
- Test was used twice (round 1 and the final model), so final test numbers are slightly optimistic.
- Pretrained backbone: see section 2b; state it explicitly given the "no off-the-shelf" framing.
- **Extra prediction: `day_night`**, for every image (night = camera in infrared mode, from the crop's pixels:
  >= 80% of pixels have R = G = B). Ecological use: diel (day vs night) activity patterns of deer by age/antler
  class. Accuracy check against the EXIF capture hour (independent of pixels): 370/375 (98.7%) agree in
  unambiguous hours (0-4, 9-15, 21-23 h); dawn/dusk hours are mixed because cameras switch modes with light, not
  clock time. It reports the camera's mode, not sun position. Cheap additions not done: deer count per image
  (MegaDetector detections) and capture hour/date from EXIF.

## 8. AI use

Per the team's AI Use Agreement (`docs/PLAN.md`) and its late-November update: Claude Code generated data
plumbing, cropping, inference, evaluation, training loops, experiment configs, and ran experiments; model classes
were written by members. Each README states who wrote which file.

---
AI use disclaimer: Claude Code drafted this file from the repo's docs, logs, and git history. The team writes the
actual Kaggle writeup.
