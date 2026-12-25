"""Tests for the invented hotel bookings dataset that the classic machine learning lessons share."""

import numpy as np

from course_support.bookings import FEATURES, ROOM_TYPES, SEASONS, SEGMENTS, make_bookings, split


def test_the_same_seed_gives_the_same_rows():
    first, second = make_bookings(300, seed=3), make_bookings(300, seed=3)
    assert np.array_equal(first.features(), second.features())
    assert np.array_equal(first.price_per_night, second.price_per_night)
    assert np.array_equal(first.cancelled, second.cancelled)
    assert np.array_equal(first.segment, second.segment)


def test_a_different_seed_gives_different_rows():
    assert not np.array_equal(make_bookings(300, seed=3).price_per_night, make_bookings(300, seed=4).price_per_night)


def test_shapes_and_values():
    bookings = make_bookings(500)
    assert len(bookings) == 500
    assert bookings.features().shape == (500, len(FEATURES))
    assert set(np.unique(bookings.room_type)) <= set(ROOM_TYPES)
    assert set(np.unique(bookings.season)) <= set(SEASONS)
    assert set(np.unique(bookings.segment)) == set(SEGMENTS)
    assert set(np.unique(bookings.cancelled)) <= {0, 1}
    assert bookings.lead_time_days.min() >= 0
    assert bookings.nights.min() >= 1
    assert 1 <= bookings.guests.min() and bookings.guests.max() <= 4
    assert bookings.price_per_night.min() > 0


def test_one_hot_columns_match_the_words():
    bookings = make_bookings(200)
    X = bookings.features()
    assert np.array_equal(X[:, FEATURES.index("room_suite")] == 1, bookings.room_type == "suite")
    assert np.array_equal(X[:, FEATURES.index("season_high")] == 1, bookings.season == "high")


def test_about_one_booking_in_five_is_cancelled():
    assert 0.15 < make_bookings().cancelled.mean() < 0.3


def test_the_hidden_kinds_of_guest_differ():
    bookings = make_bookings()
    lead = {name: bookings.lead_time_days[bookings.segment == name].mean() for name in SEGMENTS}
    assert lead["business"] < lead["short break"] < lead["family"]


def test_split_keeps_every_row_once():
    bookings = make_bookings(100)
    train, test = split(bookings, test_share=0.3)
    assert (len(train), len(test)) == (70, 30)
    together = np.concatenate([train.price_per_night, test.price_per_night])
    assert sorted(together) == sorted(bookings.price_per_night)
