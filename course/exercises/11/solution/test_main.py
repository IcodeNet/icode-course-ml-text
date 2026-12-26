"""Tests for lesson 1. They use small hand-made arrays and the invented bookings only."""

import numpy as np
import pytest
from sklearn import metrics

from course_support.bookings import EXTRA_GUEST, FEATURES, ROOM_EXTRA, make_bookings, split
from main import baseline_predictions, mean_absolute_error, price_effects, r_squared, train_model


def test_the_baseline_repeats_the_training_average():
    assert baseline_predictions(np.array([100.0, 120.0, 140.0]), 2).tolist() == [120.0, 120.0]


def test_mean_absolute_error_ignores_the_sign():
    assert mean_absolute_error(np.array([100.0, 200.0]), np.array([110.0, 190.0])) == 10.0


def test_mean_absolute_error_matches_scikit_learn():
    rng = np.random.default_rng(1)
    y_true, y_pred = rng.normal(100, 20, 50), rng.normal(100, 20, 50)
    assert mean_absolute_error(y_true, y_pred) == pytest.approx(metrics.mean_absolute_error(y_true, y_pred))


def test_mean_absolute_error_rejects_bad_input():
    with pytest.raises(ValueError, match="differ in length"):
        mean_absolute_error(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="No values to compare"):
        mean_absolute_error(np.array([]), np.array([]))


def test_perfect_predictions_score_one_and_the_average_scores_zero():
    y_true = np.array([90.0, 120.0, 150.0])
    assert r_squared(y_true, y_true) == 1.0
    assert r_squared(y_true, np.full(3, 120.0)) == 0.0


def test_r_squared_matches_scikit_learn():
    rng = np.random.default_rng(2)
    y_true = rng.normal(100, 20, 50)
    y_pred = y_true + rng.normal(0, 5, 50)
    assert r_squared(y_true, y_pred) == pytest.approx(metrics.r2_score(y_true, y_pred))


def test_r_squared_needs_spread():
    with pytest.raises(ValueError, match="All true values are the same"):
        r_squared(np.array([5.0, 5.0]), np.array([4.0, 6.0]))


def test_the_model_beats_the_baseline_on_unseen_bookings():
    train, test = split(make_bookings())
    model = train_model(train)
    model_error = mean_absolute_error(test.price_per_night, model.predict(test.features()))
    baseline_error = mean_absolute_error(test.price_per_night, baseline_predictions(train.price_per_night, len(test)))
    assert model_error < baseline_error / 2
    assert r_squared(test.price_per_night, model.predict(test.features())) > 0.9


def test_price_effects_name_every_feature_and_recover_the_price_list():
    train, _ = split(make_bookings())
    effects = price_effects(train_model(train))
    assert list(effects) == list(FEATURES)
    assert all(round(value, 2) == value for value in effects.values())
    # The invented price list adds these amounts; the model should learn them back to within a few pounds.
    assert effects["room_suite"] == pytest.approx(ROOM_EXTRA["suite"], abs=5)
    assert effects["guests"] == pytest.approx(EXTRA_GUEST, abs=2)
