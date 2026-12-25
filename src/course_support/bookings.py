"""An invented hotel bookings dataset for the classic machine learning lessons.

Every value is made up by a random-number generator with a fixed seed, so the same call always returns the same
rows. No row describes a real hotel, guest or booking.

The story behind the numbers: an invented hotel, called Harbour View Hotel in this course, keeps one row for every
booking. Its guests come in three kinds, which the hotel never writes down:

- ``business``: one guest, booked a few days ahead, staying one or two nights;
- ``short break``: two guests, booked a few weeks ahead, staying two or three nights;
- ``family``: three or four guests, booked months ahead, staying a week, often in summer.

The dataset keeps that hidden kind in ``segment`` so that lesson 3 can check whether clustering finds it. No model is
ever trained on it.
"""

from dataclasses import dataclass

import numpy as np

ROOM_TYPES = ("standard", "deluxe", "suite")
SEASONS = ("low", "shoulder", "high")
SEGMENTS = ("business", "short break", "family")

# The columns that `Bookings.features()` returns, in order. Room type and season are words, and a model needs
# numbers, so each becomes one-hot columns: `room_deluxe` is 1 for a deluxe room and 0 otherwise. A standard room in
# the low season has 0 in all four of those columns; it is the starting point that the others are compared with.
FEATURES = (
    "lead_time_days",
    "nights",
    "guests",
    "room_deluxe",
    "room_suite",
    "season_shoulder",
    "season_high",
)

# How the three kinds of guest are mixed: the share of bookings of each kind, in the order of SEGMENTS.
SEGMENT_SHARES = (0.40, 0.35, 0.25)

# The price list behind `price_per_night`, in pounds. A standard room in the low season with one guest starts at
# BASE_PRICE; each of the other facts adds or takes away a fixed amount. Lesson 1's model tries to learn these
# amounts back from the data, so they are written down here to compare with.
BASE_PRICE = 80.0
ROOM_EXTRA = {"standard": 0.0, "deluxe": 45.0, "suite": 140.0}
SEASON_EXTRA = {"low": 0.0, "shoulder": 20.0, "high": 55.0}
EXTRA_GUEST = 12.0  # for each guest after the first
EARLY_DISCOUNT_PER_DAY = 0.10  # booking 100 days ahead takes £10 off a night
PRICE_NOISE = 10.0  # the spread, in pounds, of everything the price list does not explain


@dataclass(frozen=True)
class Bookings:
    """Invented hotel bookings: one row per booking. Every array has one value per booking."""

    lead_time_days: np.ndarray  # days between making the booking and arriving
    nights: np.ndarray  # nights booked
    guests: np.ndarray  # people staying in the room
    room_type: np.ndarray  # "standard", "deluxe" or "suite"
    season: np.ndarray  # "low", "shoulder" or "high"
    price_per_night: np.ndarray  # pounds paid for one night
    cancelled: np.ndarray  # 1 when the guest cancelled before arriving, otherwise 0
    segment: np.ndarray  # the hidden kind of guest, for checking only: "business", "short break" or "family"

    def __len__(self) -> int:
        return len(self.nights)

    def rows(self, index: np.ndarray) -> "Bookings":
        """The bookings at `index` (an array of row numbers or a true/false mask), as a new Bookings."""
        return Bookings(
            self.lead_time_days[index],
            self.nights[index],
            self.guests[index],
            self.room_type[index],
            self.season[index],
            self.price_per_night[index],
            self.cancelled[index],
            self.segment[index],
        )

    def features(self) -> np.ndarray:
        """The facts that a model may use, as numbers: one row per booking and one column per name in FEATURES."""
        return np.column_stack(
            [
                self.lead_time_days,
                self.nights,
                self.guests,
                self.room_type == "deluxe",
                self.room_type == "suite",
                self.season == "shoulder",
                self.season == "high",
            ]
        ).astype(float)


def make_bookings(n: int = 2000, seed: int = 7) -> Bookings:
    """Return `n` invented bookings. The same `n` and `seed` always give the same rows."""
    rng = np.random.default_rng(seed)
    kind = rng.choice(len(SEGMENTS), size=n, p=SEGMENT_SHARES)
    business, short_break, family = (kind == i for i in range(len(SEGMENTS)))

    # Days booked ahead: a gamma distribution gives positive, skewed values (most near the average, a few far above).
    # The averages are about 6, 30 and 120 days for the three kinds of guest.
    mean_lead = np.select([business, short_break], [6.0, 30.0], 120.0)
    lead_time_days = np.round(rng.gamma(shape=4.0, scale=mean_lead / 4.0)).astype(int)

    nights = np.select(
        [business, short_break],
        [rng.integers(1, 3, size=n), rng.integers(2, 4, size=n)],
        rng.integers(5, 9, size=n),
    )
    guests = np.select([business, short_break], [1, 2], rng.integers(3, 5, size=n))

    # Families take bigger rooms and come in summer; the others spread over the year.
    room_index = np.where(
        family,
        rng.choice(len(ROOM_TYPES), size=n, p=(0.2, 0.5, 0.3)),
        rng.choice(len(ROOM_TYPES), size=n, p=(0.7, 0.25, 0.05)),
    )
    season_index = np.where(
        family,
        rng.choice(len(SEASONS), size=n, p=(0.1, 0.3, 0.6)),
        rng.choice(len(SEASONS), size=n, p=(0.35, 0.35, 0.3)),
    )
    room_type = np.array(ROOM_TYPES)[room_index]
    season = np.array(SEASONS)[season_index]

    price = (
        BASE_PRICE
        + np.vectorize(ROOM_EXTRA.get)(room_type)
        + np.vectorize(SEASON_EXTRA.get)(season)
        + EXTRA_GUEST * (guests - 1)
        - EARLY_DISCOUNT_PER_DAY * lead_time_days
        + rng.normal(0.0, PRICE_NOISE, size=n)
    )
    price_per_night = np.round(price, 2)

    # Cancelling: bookings made far ahead are cancelled more often (plans change), and high-season bookings a little
    # more. The numbers set the log-odds, the scale that logistic regression uses; about one booking in four cancels.
    log_odds = -2.0 + 0.012 * lead_time_days + 0.5 * (season == "high") - 0.4 * business
    cancelled = (rng.random(n) < 1.0 / (1.0 + np.exp(-log_odds))).astype(int)

    return Bookings(
        lead_time_days=lead_time_days,
        nights=nights,
        guests=guests,
        room_type=room_type,
        season=season,
        price_per_night=price_per_night,
        cancelled=cancelled,
        segment=np.array(SEGMENTS)[kind],
    )


def split(bookings: Bookings, test_share: float = 0.3, seed: int = 7) -> tuple[Bookings, Bookings]:
    """Split into a training part and a test part. `test_share` is the share of rows kept back for testing."""
    order = np.random.default_rng(seed).permutation(len(bookings))
    cut = int(len(bookings) * (1 - test_share))
    return bookings.rows(order[:cut]), bookings.rows(order[cut:])
