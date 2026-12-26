"""Lesson 2: predict which of Harbour View Hotel's bookings will be cancelled, and measure the model honestly.

Run it with `python main.py`. Every booking is invented (see course_support/bookings.py).
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from course_support.bookings import Bookings, make_bookings, split

# The probability of cancelling at or above which the model says "cancelled". 0.5 is the usual starting point: say
# "cancelled" when it is more likely than not.
THRESHOLD = 0.5

# A lower threshold that this hotel tries, because missing a cancellation costs it more than a wrong warning: an
# empty room earns nothing, while a reminder email to a guest who was coming anyway costs almost nothing. It is a
# choice, and the right value depends on those costs.
LOWER_THRESHOLD = 0.3


def train_model(train: Bookings):
    """Train a model that gives each booking a probability of being cancelled."""
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(train.features(), train.cancelled)
    return model


def decisions_at(probabilities: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """Return 1 ("cancelled") where the probability is at least `threshold`, otherwise 0, as an array of ints."""
    return (np.asarray(probabilities) >= threshold).astype(int)


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Count the four outcomes of a yes/no prediction, where 1 means "cancelled".

    Return {"tp": ..., "fp": ..., "fn": ..., "tn": ...}: true positives (said 1, was 1), false positives (said 1,
    was 0), false negatives (said 0, was 1) and true negatives (said 0, was 0).
    Raise `ValueError("y_true and y_pred differ in length")` when the arrays differ in length.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred differ in length")
    return {
        "tp": int(np.sum((y_pred == 1) & (y_true == 1))),
        "fp": int(np.sum((y_pred == 1) & (y_true == 0))),
        "fn": int(np.sum((y_pred == 0) & (y_true == 1))),
        "tn": int(np.sum((y_pred == 0) & (y_true == 0))),
    }


def accuracy(counts: dict[str, int]) -> float:
    """Return the share of all predictions that were right: (tp + tn) / everything."""
    return (counts["tp"] + counts["tn"]) / sum(counts.values())


def precision(counts: dict[str, int]) -> float:
    """Return the share of "cancelled" predictions that were right: tp / (tp + fp), or 0.0 when there are none."""
    said_yes = counts["tp"] + counts["fp"]
    return counts["tp"] / said_yes if said_yes else 0.0


def recall(counts: dict[str, int]) -> float:
    """Return the share of real cancellations that were found: tp / (tp + fn), or 0.0 when there are none."""
    were_yes = counts["tp"] + counts["fn"]
    return counts["tp"] / were_yes if were_yes else 0.0


def f1(counts: dict[str, int]) -> float:
    """Return the F1 score, which balances precision and recall: 2pr / (p + r), or 0.0 when both are 0."""
    p, r = precision(counts), recall(counts)
    return 2 * p * r / (p + r) if p + r else 0.0


def describe(name: str, counts: dict[str, int]) -> str:
    """One line with the four measures, for printing."""
    return (
        f"{name}: accuracy {accuracy(counts):.1%}, precision {precision(counts):.1%},"
        f" recall {recall(counts):.1%}, F1 {f1(counts):.2f}  {counts}"
    )


def main() -> None:
    train, test = split(make_bookings())
    model = train_model(train)
    probabilities = model.predict_proba(test.features())[:, 1]  # column 1 is the probability of label 1
    print(f"Cancelled in the test set: {test.cancelled.mean():.1%} of {len(test)} bookings")
    print(describe("Always 'not cancelled'", confusion_counts(test.cancelled, np.zeros(len(test), dtype=int))))
    for threshold in (THRESHOLD, LOWER_THRESHOLD):
        counts = confusion_counts(test.cancelled, decisions_at(probabilities, threshold))
        print(describe(f"Model at threshold {threshold}", counts))


if __name__ == "__main__":
    main()
