"""Tests for metrics/competition.py against hand-computed values.

Run: uv run pytest tests/test_competition_metric.py
"""

import pandas as pd  # toy solution/submission tables
import pytest  # approx

from metrics.competition import compute_competition_f1  # under test

TRUTH = [
    ('a.jpg', 'ADULT', 'ANTLERED'),
    ('b.jpg', 'ADULT', 'ANTLERED'),
    ('c.jpg', 'ADULT', 'ANTLERLESS'),
    ('d.jpg', 'ADULT', 'ANTLERLESS'),
    ('e.jpg', 'YOUNG', 'ANTLERLESS'),
    ('f.jpg', 'YOUNG', 'ANTLERLESS'),
]


def frame(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Build a filename / age_status / antler_status table."""
    return pd.DataFrame(rows, columns=['filename', 'age_status', 'antler_status'])


def test_perfect_submission_scores_one() -> None:
    """Predicting the truth gives 1.0."""
    assert compute_competition_f1(solution=frame(rows=TRUTH), submission=frame(rows=TRUTH)) == pytest.approx(1.0)


def test_hand_computed_macro_f1_with_impossible_class() -> None:
    """b predicted ADULT_ANTLERLESS, f predicted YOUNG_ANTLERED (impossible, never credited).

    ADULT_ANTLERED: TP 1, FN 1 -> F1 2/3. ADULT_ANTLERLESS: TP 2, FP 1 -> F1 0.8.
    YOUNG_ANTLERLESS: TP 1, FN 1 -> F1 2/3. Macro over the three valid classes = (2/3 + 0.8 + 2/3) / 3.
    Strings are lowercased/padded to check normalization; the extra column must be ignored.
    """
    pred = frame(
        rows=[
            ('a.jpg', 'adult', 'antlered'),
            ('b.jpg', ' ADULT', 'ANTLERLESS '),
            ('c.jpg', 'ADULT', 'ANTLERLESS'),
            ('d.jpg', 'ADULT', 'ANTLERLESS'),
            ('e.jpg', 'YOUNG', 'ANTLERLESS'),
            ('f.jpg', 'YOUNG', 'ANTLERED'),
        ]
    ).assign(day_night='day')
    expected = (2 / 3 + 0.8 + 2 / 3) / 3
    assert compute_competition_f1(solution=frame(rows=TRUTH), submission=pred) == pytest.approx(expected)
