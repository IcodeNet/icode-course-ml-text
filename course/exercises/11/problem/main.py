"""Lesson 1: predict the price per night of Harbour View Hotel's bookings with a regression model.

Run it with `python main.py`. Every booking is invented (see course_support/bookings.py).
"""

import numpy as np
from sklearn.linear_model import LinearRegression

from course_support.bookings import FEATURES, Bookings, make_bookings, split


def train_model(train: Bookings) -> LinearRegression:
    """Train a linear regression that predicts the price per night from the booking's features."""
    model = LinearRegression()
    model.fit(train.features(), train.price_per_night)
    return model


def baseline_predictions(y_train: np.ndarray, n: int) -> np.ndarray:
    """Return `n` predictions that all equal the average of `y_train`: the guess you can make with no model at all."""
    raise NotImplementedError("Not implemented: baseline_predictions")


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return the average size of the errors, ignoring their sign, in the units of `y_true`.

    Raise `ValueError("y_true and y_pred differ in length")` when the arrays differ in length, and
    `ValueError("No values to compare")` when they are empty.
    """
    raise NotImplementedError("Not implemented: mean_absolute_error")


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return R squared: 1 minus (the squared errors of the predictions / the squared errors of the average).

    Raise `ValueError("All true values are the same")` when `y_true` has no spread, because then the average makes
    no errors and the ratio is undefined.
    """
    raise NotImplementedError("Not implemented: r_squared")


def price_effects(model: LinearRegression, names: tuple[str, ...] = FEATURES) -> dict[str, float]:
    """Return what one more unit of each feature adds to the predicted price, in pounds, rounded to 2 decimal places.

    The keys are `names`, in their order; the values are the model's coefficients (`model.coef_`).
    """
    raise NotImplementedError("Not implemented: price_effects")


def main() -> None:
    train, test = split(make_bookings())
    model = train_model(train)
    predicted = model.predict(test.features())
    baseline = baseline_predictions(train.price_per_night, len(test))
    baseline_error = mean_absolute_error(test.price_per_night, baseline)
    print(f"Average error of the baseline (always £{baseline[0]:.2f}): £{baseline_error:.2f}")
    print(f"Average error of the model: £{mean_absolute_error(test.price_per_night, predicted):.2f}")
    print(f"R squared of the model: {r_squared(test.price_per_night, predicted):.3f}")
    print(f"Starting price (intercept): £{model.intercept_:.2f}")
    for name, pounds in price_effects(model).items():
        print(f"  one more {name}: {pounds:+.2f} pounds")


if __name__ == "__main__":
    main()
