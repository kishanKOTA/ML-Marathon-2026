# ML-Marathon-2026

Team Rocket's entry in the [Wisconsin ML Marathon 2026](https://ml-marathon.wisc.edu/schedule/), tackling the Kaggle [Snapshot WI - Oh Deer](https://www.kaggle.com/competitions/snapshot-wi-oh-deer) challenge: detecting deer age and antler status from Snapshot Wisconsin trail-camera images.

- `docs/PLAN.md`: challenge, scoring, AI Use Agreement
- `docs/CONTRIBUTING.md`: repo structure, PR workflow, experiment logging
- `docs/DATA_SETUP.md`: data download and preprocessing
- `docs/KICKOFF.md`: decisions to agree on as a team before building

## Approach

No off-the-shelf classifiers. We hand-build PyTorch CNNs that classify trail-cam images for age and antler status, then each member tinkers with one part (e.g. preprocessing, bounding-box cropping, augmentation, architecture). Slower, but the point is to learn. **Model classes are written by us, not AI** (training loops were AI-assisted after the team waived that rule near the deadline; see `docs/CONTRIBUTING.md`).

The only off-the-shelf model is [MegaDetector](https://github.com/agentmorris/MegaDetector) v5a, used at inference to find the deer in images without a bounding box (the provided CSV boxes are MegaDetector v5a output, so this reproduces the training crops). The final model is `models/dual_resnet18/`.

Shared code: `scripts/` (data pipeline) and `metrics/`. Models: `models/<model>/`, one folder per architecture with a named owner (see `models/README.md`). EDA notebooks: `notebooks/`, prefixed with the author's name. Runs: `logs/experiments.md`.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for package management.

1. Install uv (if not already installed):

   ```bash
   # macOS / Linux / WSL
   curl -LsSf https://astral.sh/uv/install.sh | sh
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Sync the environment (creates a `.venv` and installs dependencies from `uv.lock`):

   ```bash
   uv sync
   ```

3. Set up Kaggle credentials (once):
   - Accept the competition rules on the [competition page](https://www.kaggle.com/competitions/snapshot-wi-oh-deer) (downloads fail otherwise).
   - Kaggle -> Settings -> API -> "Create New Token", and save the downloaded `kaggle.json` to `~/.kaggle/kaggle.json` (Windows: `C:\Users\<you>\.kaggle\kaggle.json`). Never commit this file.

4. Download the data into `data/raw/` (safe to rerun; skips if already set up). All commands in this repo work as written in bash, zsh, and PowerShell:

   ```bash
   uv run scripts/fetch_data.py
   ```

5. Create the shared train/val/test split (`data/processed/split.csv`). The printed fingerprint should match your teammates':

   ```bash
   uv run scripts/make_split.py
   ```

6. Run scripts within the environment using `uv run`, from the repo root:

   ```bash
   uv run python -m models.<model>.train
   ```

## Predict on new images (final model)

One command: finds each deer with MegaDetector (weights download on first use, ~280 MB), crops it, and classifies age + antler status. First download the trained weights (45 MB, [release v1.0](https://github.com/kishanKOTA/ML-Marathon-2026/releases/tag/v1.0)) into place:

```bash
curl -L --create-dirs -o logs/runs/dual_resnet18/res_320_best.pt https://github.com/kishanKOTA/ML-Marathon-2026/releases/download/v1.0/res_320_best.pt
```

(SHA-256 `696fbf6f7993f1072ab81a35ed9c465351903d7baef6005b94e197a765188cca`; on Windows PowerShell use `curl.exe`.) Then:

```bash
uv run python -m models.dual_resnet18.inference --config res_320.toml --images path/to/images --out predictions.csv --submission submission.csv
```

When the images come with a box CSV (like the competition's `Snapshot_WI-Oh_Deer_test-v1u.csv`), pass it with `--boxes` to use those boxes and months instead of running MegaDetector (~10x faster, same predictions). This is how our competition submission was made:

```bash
uv run python -m models.dual_resnet18.inference --config res_320.toml --images data/submission_eval/Deer --boxes data/submission_eval/Snapshot_WI-Oh_Deer_test-v1u.csv --submission submission.csv
```

`submission.csv` is the Kaggle format, one row per image: `filename`, `antler_status` (ANTLERED/ANTLERLESS), `age_status` (ADULT/YOUNG), and the extra prediction `day_night` (night = grayscale infrared image). Score it against a ground-truth CSV with the official metric: `uv run python -m metrics.competition solution.csv submission.csv`.

`predictions.csv` is the detailed output, with one row per detected deer: `label` (adult_antlered / adult_antlerless / young_antlerless / adult_undetermined), `age_pred` (0 adult, 1 young), `antler_pred` (0 antlerless, 1 antlered), probabilities, and the MegaDetector box. For one answer per image, keep rows with `detection_rank == 0`. Images with no detected animal are classified on the full frame (`no_detection = True`). Details: `models/dual_resnet18/README.md`.

## Adding dependencies

To add a new dependency (shared config, needs a teammate's review):

```bash
uv add <package-name>
```

## AI use disclaimer

Claude Code was used to plan and generate repo scaffolding, data-download/preprocessing scripts, inference/evaluation plumbing, and documentation under human direction and review. Model architectures are written by team members without AI generation; after the late-November waiver, some training loops were generated by Claude Code and reviewed (each model's README says who wrote which file).
