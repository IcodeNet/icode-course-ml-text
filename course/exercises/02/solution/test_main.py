"""Tests for lesson 2. They use small hand-made arrays and the invented bookings only."""

import numpy as np
import pytest
from sklearn import metrics

from course_support.bookings import make_bookings, split
from main import (
    LOWER_THRESHOLD,
    THRESHOLD,
    accuracy,
    confusion_counts,
    decisions_at,
    f1,
    precision,
    recall,
    train_model,
)

Y_TRUE = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
Y_PRED = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0])


def test_decisions_follow_the_threshold():
    probabilities = np.array([0.1, 0.3, 0.5, 0.9])
    assert decisions_at(probabilities).tolist() == [0, 0, 1, 1]
    assert decisions_at(probabilities, 0.3).tolist() == [0, 1, 1, 1]


def test_confusion_counts():
    assert confusion_counts(Y_TRUE, Y_PRED) == {"tp": 2, "fp": 1, "fn": 1, "tn": 6}


def test_confusion_counts_rejects_different_lengths():
    with pytest.raises(ValueError, match="differ in length"):
        confusion_counts(np.array([1, 0]), np.array([1]))


def test_the_four_measures_by_hand():
    counts = confusion_counts(Y_TRUE, Y_PRED)
    assert accuracy(counts) == pytest.approx(0.8)
    assert precision(counts) == pytest.approx(2 / 3)
    assert recall(counts) == pytest.approx(2 / 3)
    assert f1(counts) == pytest.approx(2 / 3)


def test_the_measures_match_scikit_learn():
    rng = np.random.default_rng(5)
    y_true, y_pred = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    counts = confusion_counts(y_true, y_pred)
    assert accuracy(counts) == pytest.approx(metrics.accuracy_score(y_true, y_pred))
    assert precision(counts) == pytest.approx(metrics.precision_score(y_true, y_pred))
    assert recall(counts) == pytest.approx(metrics.recall_score(y_true, y_pred))
    assert f1(counts) == pytest.approx(metrics.f1_score(y_true, y_pred))


def test_never_saying_yes_scores_zero_precision_and_recall():
    counts = confusion_counts(Y_TRUE, np.zeros(len(Y_TRUE), dtype=int))
    assert accuracy(counts) == pytest.approx(0.7)
    assert precision(counts) == 0.0
    assert recall(counts) == 0.0
    assert f1(counts) == 0.0


def test_a_lower_threshold_finds_more_cancellations():
    train, test = split(make_bookings())
    probabilities = train_model(train).predict_proba(test.features())[:, 1]
    usual = confusion_counts(test.cancelled, decisions_at(probabilities, THRESHOLD))
    lower = confusion_counts(test.cancelled, decisions_at(probabilities, LOWER_THRESHOLD))
    assert recall(lower) > recall(usual)
    assert precision(lower) < precision(usual)
