"""Tests for lesson 3. They use small hand-made arrays and the invented bookings only."""

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from course_support.bookings import make_bookings
from main import (
    K,
    cluster_features,
    cluster_sizes,
    fit_clusters,
    profiles,
    silhouette_by_k,
    standardise,
)

# Two clear groups of three rows each: short trips booked late, and long trips booked early.
TWO_GROUPS = np.array([[2.0, 1.0], [3.0, 1.0], [4.0, 2.0], [100.0, 7.0], [110.0, 6.0], [120.0, 7.0]])


def test_standardise_gives_average_zero_and_spread_one():
    scaled = standardise(TWO_GROUPS)
    assert scaled.mean(axis=0) == pytest.approx([0.0, 0.0])
    assert scaled.std(axis=0) == pytest.approx([1.0, 1.0])


def test_a_constant_column_becomes_zeros():
    scaled = standardise(np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]]))
    assert scaled[:, 1].tolist() == [0.0, 0.0, 0.0]


def test_fit_clusters_finds_two_clear_groups():
    labels = fit_clusters(standardise(TWO_GROUPS), 2)
    assert len(set(labels[:3])) == 1 and len(set(labels[3:])) == 1
    assert labels[0] != labels[3]


def test_fit_clusters_gives_the_same_groups_every_run():
    X = standardise(cluster_features(make_bookings(300)))
    assert np.array_equal(fit_clusters(X), fit_clusters(X))


def test_cluster_sizes():
    assert cluster_sizes(np.array([1, 0, 1, 2, 1])) == {0: 1, 1: 3, 2: 1}


def test_profiles_are_averages_in_the_original_units():
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert profiles(TWO_GROUPS, labels, ("days", "nights")) == {
        0: {"days": 3.0, "nights": 1.3},
        1: {"days": 110.0, "nights": 6.7},
    }


def test_silhouette_prefers_the_real_number_of_clear_groups():
    scores = silhouette_by_k(standardise(TWO_GROUPS), (2, 3))
    assert list(scores) == [2, 3]
    assert scores[2] > scores[3]
    assert all(round(value, 3) == value for value in scores.values())


def test_scaled_clusters_find_the_hidden_kinds_of_guest():
    bookings = make_bookings()
    labels = fit_clusters(standardise(cluster_features(bookings)), K)
    assert len(cluster_sizes(labels)) == K
    # Agreement of 1 means the same groups as the hidden kinds of guest, and 0 means no better than chance.
    assert adjusted_rand_score(bookings.segment, labels) > 0.9


def test_unscaled_clusters_miss_them():
    bookings = make_bookings()
    labels = fit_clusters(cluster_features(bookings), K)
    # Without scaling, days ahead (spread of about 55) drowns out guests (spread of about 1), and agreement falls.
    assert adjusted_rand_score(bookings.segment, labels) < 0.5
