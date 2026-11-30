"""Compare dual_resnet18 runs: one summary table, plus a paired bootstrap of each run's F1 difference vs the first.

Input:  run names (config file stems) whose train -> inference -> evaluate outputs exist in logs/runs/dual_resnet18/:
            <name>_log.csv, <name>_<split>_predictions.csv, <name>_<split>_eval.txt,
            <name>_<split>_predictions_eval_heads.csv, <name>_<split>_predictions_eval_by_day_night.csv
        and the shared split CSV (labels).
Output: printed tables (used for models/dual_resnet18/EXPERIMENTS.md).

Paired bootstrap (Efron & Tibshirani 1993, ch. 16): resample the split's images with replacement, recompute
F1(run) - F1(baseline) on the SAME resampled images, repeat, and keep the middle 95%. If that interval contains 0,
the difference can't be told apart from which images happened to land in the split. It does not capture
training randomness (seeds); compare against a seed rerun for that.

Usage (from the repo root):
    uv run python -m scripts.compare_dual_runs default seed_2 no_month equalize gray_0.6 wd_0.05 lr_backbone_3e-4
    uv run python -m scripts.compare_dual_runs default wd_0.05 --split test
"""

import argparse  # CLI flags
import re  # parse the ECE line from evaluate.py's text output
from pathlib import Path  # paths

import numpy as np  # bootstrap resampling
import pandas as pd  # tables

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "logs/runs/dual_resnet18"
SPLIT_CSV = ROOT / "data/processed/split_tagged.csv"
HEADS = {'age': 'young', 'antler': 'antlered'}


def binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1 of class 1, 0.0 when there are no true or predicted positives (same as sklearn's zero_division=0).

    Args:
        y_true: 0/1 labels.
        y_pred: 0/1 predictions.

    Returns:
        2TP / (2TP + FP + FN).
    """
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    denom = 2 * tp + int(np.sum((y_true == 0) & (y_pred == 1))) + int(np.sum((y_true == 1) & (y_pred == 0)))
    return 2 * tp / denom if denom else 0.0


def load_head_preds(name: str, split: str) -> pd.DataFrame:
    """Join one run's predictions to the ground-truth labels.

    Args:
        name: Run name (config file stem).
        split: 'val' or 'test'.

    Returns:
        One row per image: filename, age_true, antler_true, age_pred, antler_pred (all 0/1 ints).
    """
    pred = pd.read_csv(RUNS / f"{name}_{split}_predictions.csv")
    labels = pd.read_csv(SPLIT_CSV)
    labels = labels[labels['split'] == split]
    labels = labels.assign(
        age_true=(labels['age_status'] == 'YOUNG').astype(int),
        antler_true=(labels['antler_status'] == 'ANTLERED').astype(int),
    )[['filename', 'age_true', 'antler_true']]
    out = labels.merge(pred[['filename', 'age_pred', 'antler_pred']], on='filename', how='inner')
    for head, positive in HEADS.items():
        col = out[f'{head}_pred']
        out[f'{head}_pred'] = (col.str.lower() == positive).astype(int) if col.dtype == object else col.astype(int)
    return out


def paired_bootstrap_ci(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval of F1(b) - F1(a), resampling images with replacement and scoring both on the same sample.

    Args:
        y_true: 0/1 labels, one per image.
        pred_a: Baseline 0/1 predictions for the same images.
        pred_b: Other run's 0/1 predictions for the same images.
        n_boot: Number of resamples.
        seed: RNG seed, so the interval is reproducible.

    Returns:
        (2.5th percentile, 97.5th percentile) of the F1 difference.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        i = rng.integers(low=0, high=n, size=n)
        diffs[k] = binary_f1(y_true=y_true[i], y_pred=pred_b[i]) - binary_f1(y_true=y_true[i], y_pred=pred_a[i])
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def summarize_run(name: str, split: str) -> dict:
    """Headline numbers for one run from its evaluation outputs and training log.

    Args:
        name: Run name (config file stem).
        split: 'val' or 'test'.

    Returns:
        Per-head F1/accuracy (after the constraint), night/day age F1, ECE, epochs, and training minutes.

    Raises:
        ValueError: If the evaluate.py text output has no ECE line.
    """
    heads = pd.read_csv(RUNS / f"{name}_{split}_predictions_eval_heads.csv")
    h = heads[heads['variant'] == 'constrained'].iloc[0]
    dn = pd.read_csv(RUNS / f"{name}_{split}_predictions_eval_by_day_night.csv").set_index('day_night')
    ece = re.search(r"ECE: age ([\d.]+), antler ([\d.]+)", (RUNS / f"{name}_{split}_eval.txt").read_text())
    if ece is None:
        raise ValueError(f"no ECE line in {name}_{split}_eval.txt")
    log = pd.read_csv(RUNS / f"{name}_log.csv")
    return {
        'run': name,
        'age_f1': h['age_f1'],
        'antler_f1': h['antler_f1'],
        'mean_f1': (h['age_f1'] + h['antler_f1']) / 2,
        'age_acc': h['age_acc'],
        'antler_acc': h['antler_acc'],
        'age_f1_night': dn.loc['night', 'age_f1'],
        'age_f1_day': dn.loc['day', 'age_f1'],
        'antler_acc_night': dn.loc['night', 'antler_acc'],
        'ece_age': float(ece.group(1)),
        'ece_antler': float(ece.group(2)),
        'best_epoch': int(log.loc[log['val_mean_macro_f1'].idxmax(), 'epoch']),
        'epochs_run': len(log),
        'min_val_loss': log['val_loss'].min(),
        'train_min': log['epoch_seconds'].sum() / 60,
    }


def main() -> None:
    """Print the summary table and the bootstrap intervals vs the first run."""
    parser = argparse.ArgumentParser(description='Compare dual_resnet18 runs.')
    parser.add_argument('names', nargs='+', help="Run names; the first is the baseline")
    parser.add_argument('--split', default='val', choices=['val', 'test'])
    args = parser.parse_args()

    summary = pd.DataFrame([summarize_run(name=n, split=args.split) for n in args.names])
    print(summary.round(3).to_string(index=False))

    base = load_head_preds(name=args.names[0], split=args.split)
    rows = []
    for name in args.names[1:]:
        m = base.merge(load_head_preds(name=name, split=args.split), on='filename', suffixes=('_a', '_b'))
        row = {'run': name}
        for head in HEADS:
            lo, hi = paired_bootstrap_ci(
                y_true=m[f'{head}_true_a'].to_numpy(),
                pred_a=m[f'{head}_pred_a'].to_numpy(),
                pred_b=m[f'{head}_pred_b'].to_numpy(),
            )
            row[f'{head}_f1_diff_95CI'] = f"[{lo:+.3f}, {hi:+.3f}]"
        rows.append(row)
    print(f"\nPaired bootstrap 95% CI of F1 difference vs {args.names[0]} ({args.split}):")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
