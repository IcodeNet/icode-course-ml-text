"""Lesson 3: find groups of similar guests in Harbour View Hotel's bookings, with no labels at all.

Run it with `python main.py`. Every booking is invented (see course_support/bookings.py).
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from course_support.bookings import Bookings, make_bookings

# The facts that describe a trip: how far ahead it was booked, how long it is, and how many people come. Price is left
# out on purpose, because it depends on the room and the season that the guest picked, not only on the kind of trip.
CLUSTER_FEATURES = ("lead_time_days", "nights", "guests")

# The number of groups this lesson asks for. It is a choice: the hotel wants groups it can write an offer for, and
# this lesson compares the choice with what the silhouette score suggests.
K = 3

# The values of k that `silhouette_by_k` compares, from 2 (the fewest groups that can be compared) to 6.
KS = (2, 3, 4, 5, 6)

# k-means starts from random centres. A fixed seed makes every run give the same groups, and N_INIT runs it from
# 10 different starts and keeps the best, so one unlucky start does not decide the result.
SEED = 7
N_INIT = 10


def cluster_features(bookings: Bookings) -> np.ndarray:
    """The facts in CLUSTER_FEATURES, one row per booking, as floats."""
    return np.column_stack([getattr(bookings, name) for name in CLUSTER_FEATURES]).astype(float)


def standardise(X: np.ndarray) -> np.ndarray:
    """Return X with every column rescaled to an average of 0 and a standard deviation of 1.

    A column whose values are all the same has nothing to rescale, and becomes all zeros.
    """
    X = np.asarray(X, dtype=float)
    spread = X.std(axis=0)
    safe = np.where(spread == 0, 1.0, spread)
    return (X - X.mean(axis=0)) / safe


def fit_clusters(X: np.ndarray, k: int = K) -> np.ndarray:
    """Return a group number from 0 to k - 1 for every row of X, using k-means with SEED and N_INIT."""
    return KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit_predict(X)


def cluster_sizes(labels: np.ndarray) -> dict[int, int]:
    """Return {group number: how many rows are in it}, sorted by group number."""
    numbers, counts = np.unique(labels, return_counts=True)
    return {int(n): int(c) for n, c in zip(numbers, counts, strict=True)}


def profiles(X: np.ndarray, labels: np.ndarray, names: tuple[str, ...] = CLUSTER_FEATURES) -> dict:
    """Return each group's average of each feature, rounded to 1 decimal place: {group: {name: average}}.

    Use the original, unscaled values in X, so that the averages are in days, nights and guests.
    """
    return {
        int(group): {name: round(float(X[labels == group, i].mean()), 1) for i, name in enumerate(names)}
        for group in np.unique(labels)
    }


def silhouette_by_k(X: np.ndarray, ks: tuple[int, ...] = KS) -> dict[int, float]:
    """Return {k: silhouette score of k-means with k groups}, each rounded to 3 decimal places."""
    return {k: round(float(silhouette_score(X, fit_clusters(X, k))), 3) for k in ks}


def main() -> None:
    bookings = make_bookings()
    raw = cluster_features(bookings)
    scaled = standardise(raw)

    for title, X in (("Without scaling", raw), ("With scaling", scaled)):
        labels = fit_clusters(X)
        agreement = adjusted_rand_score(bookings.segment, labels)
        print(f"{title}: sizes {cluster_sizes(labels)}, agreement with the hidden kinds of guest {agreement:.2f}")

    labels = fit_clusters(scaled)
    for group, averages in profiles(raw, labels).items():
        print(f"  group {group}: {averages}")
    print(f"Silhouette score by k: {silhouette_by_k(scaled)}")


if __name__ == "__main__":
    main()
