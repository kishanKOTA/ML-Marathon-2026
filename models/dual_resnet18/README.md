# Dual-head ResNet-18

**Owner**: Lucas

Shared step-by-step guide, label rule, and resources: `models/README.md`. Design rationale: `Handoff Dual-Head ResNet18 for Deer Age & Antler Classification.md`.

**Architecture**: one ResNet-18 backbone (ImageNet-pretrained) plus a small month MLP, with two heads: age (adult/young) and antler (antlerless/antlered). Both labels come from one forward pass, trained with one summed loss. At inference, the impossible antlered + young combination is removed from the joint probability table.

**What I'm exploring**: whether sharing one backbone across both tasks, adding the capture month, and enforcing the antlered-young constraint beat the two separate ResNet-18 classifiers.

## Files

| File | What | Who |
|---|---|---|
| `constants.py` | Fixed class order (team rule: age 0 adult / 1 young; antler 0 antlerless / 1 antlered) | Claude |
| `cropping.py` | Square crop around a box, shifted inward at edges, padded with the ImageNet mean when larger than the image | Claude |
| `dataset.py` | `DualDeerDataset`: GT-box crop + `[sin, cos]` month + both labels + metadata; `encode_month`, `month_from_exif` | Claude |
| `detect.py` | Box per image: GT box if known, else MegaDetector (run as a subprocess) or full frame | Claude |
| `model.py` | `DualResNet18`: **skeleton with TODOs** | **Lucas** |
| `losses.py` | Class weights (Claude) and `dual_loss`, `L = L_age + lam * L_antler` (**Lucas**) | Claude + **Lucas** |
| `train.py` | Training loop: two-lr AdamW, cosine, backbone warmup freeze, early stop on mean val macro-F1, per-epoch CSV log | Claude (team waived the rule near the deadline, see `docs/CONTRIBUTING.md`) |
| `inference.py` | Joint table + hard constraint + review flag -> predictions CSV | Claude |
| `evaluate.py` | Scores a predictions CSV: per-head F1, confusion, breakdowns, calibration | Claude |
| `configs/default.toml` | All settings, including `[train]` values for your `train.py` | Claude |
| `configs/<experiment>.toml` | Round-1 experiments, one change each vs `default.toml` (header line says what) | Claude |
| `EXPERIMENTS.md` | Results and conclusions of the default run and round-1 experiments | Claude |

Tests: `tests/test_dual_resnet18.py` (model interface; fails until `model.py` is done) and `tests/test_dual_resnet18_pipeline.py` (cropping, month, constraint, data).

## Interface the rest of the code relies on

- `DualResNet18(n_age=2, n_antler=2, month_dim=2, month_hidden=16, pretrained=True)` (built from the config's `[model]` table)
- `forward(image (B, 3, 224, 224), month (B, 2)) -> (age_logits (B, 2), antler_logits (B, n_antler))`, raw logits
- Run naming: `load_config(name="default.toml")` sets `config['run_name'] = 'default'` (the file stem) and `config['run_dir']`. Save the best model with `torch.save(model.state_dict(), checkpoint_path(config=config))` (-> `logs/runs/dual_resnet18/default_best.pt`); inference loads from the same path
- A dataset batch is a dict: `batch['image']`, `batch['month']`, `batch['age_label']`, `batch['antler_label']`, `batch['meta']`
- For class weights: `DualDeerDataset.class_counts()` gives per-head counts

## How to run (from the repo root)

```bash
uv run python -m models.dual_resnet18.dataset                       # sanity check: shapes, counts
uv run pytest tests/test_dual_resnet18.py                            # after writing model.py
uv run python -m models.dual_resnet18.train --subset 20 --epochs 30  # sanity check: train loss should drop to ~0
uv run python -m models.dual_resnet18.train                          # full training
uv run python -m models.dual_resnet18.inference --split val          # -> logs/runs/dual_resnet18/default_val_predictions.csv
uv run python -m models.dual_resnet18.evaluate logs/runs/dual_resnet18/default_val_predictions.csv
uv run python -m models.dual_resnet18.inference --images some/folder # unseen images: GT box if known, else [detect] fallback
uv run python -m models.dual_resnet18.inference --images some/folder --detections md.json  # reuse saved MegaDetector boxes
```

For `--images`, MegaDetector's boxes are saved to `logs/runs/dual_resnet18/megadetector_<folder>.json`. The predictions CSV has one row per detected deer; `detection_rank == 0` is the image-level answer. The split CSV is optional here: without it, every image is treated as unseen.

Ablations are just separate configs: copy `default.toml` to e.g. `no_month.toml`, set `use_month = false`, train, and evaluate both. The copy's outputs are automatically named `no_month_*`, so nothing is overwritten. Compare against the separate models by passing their predictions (`filename, age_pred` / `filename, antler_pred`, team label order) as `--baseline`.

## Cropping: refinement of the `resnet18` bbox crop

Amanda's `models/resnet18` (`crop = true`) introduced training on the GT-box crop instead of the full frame. This model keeps that idea and changes how the crop is shaped, so the deer is never stretched and the head/antlers aren't randomly cut away:

| | `resnet18` (`run4_cropaug`) | `dual_resnet18` (`cropping.py`) |
|---|---|---|
| Window | Box + 10% of box w/h on each side; keeps the box's aspect ratio | Square, side = longer box side x 1.15, centered on the box |
| At image edges | Clipped (window shrinks) | Shifted inward to keep the full square; padded with the ImageNet mean only if the square is larger than the image |
| To 224x224 | `Resize((224, 224))`: squashes non-square crops (a wide deer gets narrower) | Square already, so the resize keeps proportions |
| Train-time randomness | `RandomResizedCrop(scale 0.7-1.0)` after cropping: can drop up to 30% of the crop, incl. head/antlers | Box jitter before cropping (center +/-10%, size +/-15%), then a mild `RandomAffine` (shift 5%, scale 0.95-1.05) |
| Color augmentation | `ColorJitter` brightness/contrast 0.3, saturation 0.2; `RandomGrayscale(p=0.3)` | `ColorJitter` brightness/contrast 0.2, no saturation (does nothing on gray night images, unrealistic on day ones); `RandomGrayscale(p=0.3)` kept from `resnet18` |

Comparisons against the separate `resnet18` models therefore measure the whole pipeline (crop + augmentation + shared heads + month + constraint), not the dual-head architecture alone.

## Assumptions and deviations from the handoff

- **Training crops come from the GT boxes; inference crops from MegaDetector v5a.** The CSV boxes are MDv5a output: on 20 test images MDv5a's top animal box matched the GT box with IoU 1.00 and identical confidence, so inference crops match training crops. MegaDetector is used only for images without a GT row (the box-free evaluation set). It runs as a subprocess (`detect.run_megadetector`) because MDv5 weights import a top-level `models` package that this repo's `models/` folder shadows. `md_threshold = 0.2` is untuned. Several detections per image give several rows (`detection_rank` 0 = highest confidence).
- **Antler head is 2-class.** No `not_visible` labels exist, so the handoff's third class was dropped. Headless images are handled only at inference: a low-confidence antler head gives `adult_undetermined`.
- **No masked (-1) antler labels.** Every image is ANTLERED or ANTLERLESS, so the handoff's `ignore_index` masking was removed; the antler loss is plain cross-entropy over all images.
- **No head-visible label.** Breakdowns use `bbox_touches_edge` as a weak proxy (52.6% of images).
- **Month** comes from the CSV `month` column (0  missing). Unseen images use EXIF (Exchangeable Image File Format) `DateTimeOriginal`, or `[0, 0]` if absent. In val, months 1-4 contain no fawns or antlered deer, so month is a strong signal; the `use_month = false` ablation shows how much the model leans on it.
- **Config is TOML** (repo convention), not YAML.

## What I've tried / what I learned

_(Short notes as you go.)_

---
AI use disclaimer: Claude Code was used to plan and generate the data, cropping, inference, and evaluation plumbing and tests in this folder. The training loop (`train.py`) and loss helpers were also generated by Claude Code after the team waived the model-code rule near the deadline. The model (`model.py`) and the combined loss (`dual_loss`) are written by the owner. All code was reviewed.
