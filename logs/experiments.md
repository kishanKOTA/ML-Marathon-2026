# Experiments

One row per run, newest at the bottom. Outputs (checkpoints, curves, predictions) go in `logs/runs/<name>/` (gitignored).

| Date | Who | Attribute | What changed | Val F1 | Takeaway |
|---|---|---|---|---|---|
| 2026-11-28 | Lucas (run by Claude) | age + antler | dual_resnet18 `default`: shared ResNet18 + month, two heads, summed loss | val young 0.748 / antlered 0.736; test 0.815 / 0.730 | Baseline. Overfits (val loss rises after epoch 8) but F1 keeps improving; night young is the weak spot. See `models/dual_resnet18/EXPERIMENTS.md` |
| 2026-11-28 | Lucas (run by Claude) | age + antler | dual_resnet18 `seed_2`: seed 42 -> 2 | val 0.741 / 0.747 | Noise floor: ~0.01 overall F1, ~0.08 on night young F1 |
| 2026-11-28 | Lucas (run by Claude) | age + antler | dual_resnet18 `no_month`: month input off | val 0.717 / 0.718 | Month helps a little, not significant |
| 2026-11-28 | Lucas (run by Claude) | age + antler | dual_resnet18 `equalize`: histogram equalization train + inference | val 0.735 / 0.658 | Antler clearly worse; no night age gain. Rejected |
| 2026-11-28 | Lucas (run by Claude) | age + antler | dual_resnet18 `gray_0.6`: grayscale aug 0.3 -> 0.6 | val 0.752 / 0.672 | Antler clearly worse (misses antlers). Rejected |
| 2026-11-28 | Lucas (run by Claude) | age + antler | dual_resnet18 `wd_0.05`: weight decay 1e-4 -> 0.05 | val 0.769 / 0.712; test 0.774 / 0.723 | Val age gain did not replicate on test. Keep default |
| 2026-11-28 | Lucas (run by Claude) | age + antler | dual_resnet18 `lr_backbone_3e-4`: backbone lr 1e-4 -> 3e-4 | val 0.735 / 0.731 | No difference |
| 2026-11-29 | Lucas (run by Claude) | age + antler | dual_resnet18 `clahe`: CLAHE (OpenCV) on every crop | val 0.745 / 0.740 | No antler damage (unlike global equalize), no night age gain. No difference |
| 2026-11-29 | Lucas (run by Claude) | age + antler | dual_resnet18 `clahe_night`: CLAHE on night crops only | val 0.757 / 0.727 | No difference |
| 2026-11-29 | Lucas (run by Claude) | age + antler | dual_resnet18 `equalize_night`: global equalization on night crops only | val 0.722 / 0.712 | Leans worse. Rejected |
| 2026-11-29 | Lucas (run by Claude) | age + antler | dual_resnet18 `seed_3`: seed 42 -> 3 | val 0.768 / 0.713 | Third default seed; mean F1 0.740-0.744 across 3 seeds |
| 2026-11-29 | Lucas (run by Claude) | age + antler | dual_resnet18 `res_320` (+ `_seed_2`, `_seed_3`): crop 224 -> 320 px | val 0.780 / 0.760 (3-seed mean 0.780 / 0.754) | All 3 seeds beat all 3 default seeds on mean F1 (+0.025); pooled CI just includes 0. Candidate; ~2x train time |
| 2026-12-01 | Lucas (run by Claude) | age + antler | dual_resnet18 `res_384`: crop 224 -> 384 px + train batch 64 -> 32 (64 overflowed 4 GiB GPU) | val 0.719 / 0.735 | Worse than all res_320 seeds (CI includes 0); confounded by batch 32, 1 seed. Not adopted |
| 2026-12-01 | Lucas (run by Claude) | age + antler | **Final: dual_resnet18 `res_320`** test check, GT boxes and MegaDetector v5a boxes (box-free path) | test 0.825 / 0.742 (GT); 0.825 / 0.739 (MegaDetector) | Final model. MD boxes = GT boxes (CSV boxes are MDv5a output). Second test look: slightly optimistic |
| 2026-10-04 | Lucas | age | simple_cnn `default`: 3 conv blocks from scratch, full frame (added 12-01 from local logs) | val young 0.485 (epoch 82 of 100) | First baseline; too weak, moved to ResNet-18 |
| ~2026-11-14 | Amanda (added 12-01 from Lucas's local logs) | age, antler (separate models) | resnet18 `run4_cropaug`: ResNet-18, bbox crop + augmentation, class weights, 224 px | val young 0.786 (epoch 12) / antlered 0.736 (epoch 8) | Comparable to dual_resnet18 res_320 (0.780 / 0.760). Best epoch picked per attribute on val F1; no test run (`evaluate.py` not implemented) |
| 2026-12-01 | Lucas (run by Claude) | age + antler | **Competition submission**: dual_resnet18 `res_320` on the 1410 evaluation images, provided boxes (`--boxes`) | no labels (test-split official score 0.789) | `final_eval/submission.csv`, release v1.1. 39.9 s / 1410 images; 99.6% agreement with MegaDetector-box run |
