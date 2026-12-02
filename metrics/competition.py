"""Official Kaggle metric for Snapshot WI - Oh Deer (from the competition's Evaluation page).

Input:  solution and submission DataFrames with filename, age_status (ADULT/YOUNG), antler_status
        (ANTLERED/ANTLERLESS); one row per image
Output: macro F1 over the three valid combined classes

age_status and antler_status are joined into one label per image (e.g. ADULT_ANTLERED), and F1 is averaged
over ADULT_ANTLERED, ADULT_ANTLERLESS, YOUNG_ANTLERLESS only. YOUNG_ANTLERED never occurs in the ground
truth, so predicting it is always an error (a false negative for the true class) and never earns credit.
Rows are matched by an inner merge on filename: images missing from the submission are silently dropped,
and duplicate filenames duplicate rows, so a submission must have exactly one row per image.

Usage (from the repo root):
    uv run python -m metrics.competition solution.csv submission.csv
"""

import argparse  # CLI
from pathlib import Path  # CSV paths

import pandas as pd  # tables
from sklearn.metrics import f1_score  # macro F1

VALID_CLASSES = ['ADULT_ANTLERED', 'ADULT_ANTLERLESS', 'YOUNG_ANTLERLESS']


def combined_label(age: pd.Series, antler: pd.Series) -> pd.Series:
    """Join age and antler status into the competition's combined label, e.g. 'ADULT_ANTLERED'.

    Args:
        age: ADULT/YOUNG strings (any case, surrounding spaces ignored).
        antler: ANTLERED/ANTLERLESS strings (any case, surrounding spaces ignored).

    Returns:
        Uppercase combined labels.
    """
    return age.astype(str).str.strip().str.upper() + '_' + antler.astype(str).str.strip().str.upper()


def compute_competition_f1(solution: pd.DataFrame, submission: pd.DataFrame) -> float:
    """Official competition score: macro F1 over the three valid combined classes.

    Args:
        solution: Ground truth with filename, age_status, antler_status.
        submission: Predictions with the same columns (extra columns are ignored).

    Returns:
        Macro F1 in [0, 1].
    """
    df = solution.merge(submission, on='filename', suffixes=('_true', '_pred'))
    y_true = combined_label(age=df['age_status_true'], antler=df['antler_status_true'])
    y_pred = combined_label(age=df['age_status_pred'], antler=df['antler_status_pred'])
    return float(f1_score(y_true, y_pred, labels=VALID_CLASSES, average='macro', zero_division=0))


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('solution', type=Path, help="CSV with filename, age_status, antler_status")
    parser.add_argument('submission', type=Path, help="CSV with filename, age_status, antler_status")
    args = parser.parse_args()
    solution, submission = pd.read_csv(args.solution), pd.read_csv(args.submission)
    print(f"Competition macro F1: {compute_competition_f1(solution=solution, submission=submission):.4f}")


if __name__ == '__main__':
    main()
