# Regression: predict a booking's price

## Concept

Harbour View Hotel sets its prices from a price list that nobody has written down in one place: room type, season, how many guests, and a small discount for booking early. The revenue manager wants to know what a new booking will pay per night, and which facts move the price most. That is a question whose answer is a number, so it is a **regression** task.

This lesson trains the simplest regression model, a straight-line one, and asks the question that matters more than the model: is it better than a guess? Every model in this course is measured against a **baseline**, the answer you could give with no model at all. A model that cannot beat the baseline is not worth running.

## Theory

**The data.** `course_support/bookings.py` makes 2,000 invented bookings with a fixed seed, so everyone gets the same rows. Each booking has five facts: `lead_time_days` (how many days ahead it was made), `nights`, `guests`, `room_type` ("standard", "deluxe" or "suite") and `season` ("low", "shoulder" or "high"). It also has the answer this lesson predicts, `price_per_night` in pounds. `split` keeps 600 bookings (30%) back as the test set and trains on the other 1,400.

**Words become numbers.** A model works on numbers, and "deluxe" is a word. `Bookings.features()` turns each word column into **one-hot** columns: `room_deluxe` is 1 for a deluxe room and 0 otherwise, and `room_suite` is 1 for a suite. A standard room has 0 in both, so it is the starting point that the others are compared with. Season works the same way. That gives seven numeric features, listed in `FEATURES`. The planned lesson on feature preparation covers it in depth.

**Linear regression.** A [linear regression](https://scikit-learn.org/stable/modules/linear_model.html#ordinary-least-squares) predicts the price as a starting amount plus a fixed amount for each unit of each feature:

```text
price = intercept + weight_1 × lead_time_days + weight_2 × nights + … + weight_7 × season_high
```

The starting amount is the **intercept**, and the amounts are the **coefficients** (or weights). Training chooses them to make the squared errors on the training set as small as possible, which is why it is also called **least squares**. In scikit-learn, `LinearRegression().fit(X, y)` trains it, `model.predict(X)` gives predictions, `model.coef_` holds the coefficients in the order of the columns and `model.intercept_` holds the intercept. Because the model is a sum, each coefficient has a plain meaning: "one more unit of this feature adds this many pounds, with the others unchanged".

**The baseline.** With no model, the best single guess for every booking is the average price of the training bookings. `baseline_predictions` makes that guess for every test booking.

**Mean absolute error (MAE).** The average size of the errors, ignoring whether a prediction was too high or too low:

```text
MAE = average of |true price − predicted price|
```

It is in the units of the answer, pounds here, so "the model is off by £8 a night on average" is something a revenue manager can judge. See scikit-learn's [mean absolute error](https://scikit-learn.org/stable/modules/model_evaluation.html#mean-absolute-error).

**R squared (R²).** How much of the spread in prices the model explains, compared with the baseline:

```text
R² = 1 − (sum of squared errors of the model) / (sum of squared errors of always guessing the average)
```

1 means perfect predictions, 0 means no better than guessing the average, and a negative value means worse than the average. It has no units, so it is useful for comparing models and less useful for explaining one. See scikit-learn's [R² score](https://scikit-learn.org/stable/modules/model_evaluation.html#r2-score). It is undefined when every true value is the same, because then the average makes no errors at all.

**Reading the coefficients.** The invented price list is written in `course_support/bookings.py`: a suite adds £140, each guest after the first adds £12, the high season adds £55, and each day booked ahead takes 10 pence off. A good model learns amounts close to these from the bookings alone, and you can check that it does. With real data there is no list to check against, so the coefficients are a clue, not proof: two features that move together share their effect between them in ways that are hard to read.

## Check questions

```question
id: baseline-first
prompt: A new model predicts prices with a mean absolute error of £40. Why do you also need the baseline's error?
options:
  - You do not; £40 is small
  - Because £40 means nothing until you know what a guess with no model scores; if the average price also scores £40, the model adds nothing
  - Because the baseline is always better
answer: Because £40 means nothing until you know what a guess with no model scores; if the average price also scores £40, the model adds nothing
explanation: >-
  Here the baseline is off by about £42 and the model by about £8, so the model clearly earns its place. A model
  that only matches the baseline is costing effort for nothing.
```

```question
id: mae-by-hand
prompt: Three bookings paid £100, £150 and £200 a night. A model predicted £110, £140 and £230. What is its mean absolute error?
options:
  - "£16.67: (10 + 10 + 30) / 3"
  - "£0: the errors cancel out"
  - "£50: the largest error"
answer: "£16.67: (10 + 10 + 30) / 3"
explanation: >-
  The errors are +10, −10 and +30. Ignoring the sign gives 10, 10 and 30, and their average is 50 / 3, about
  £16.67. Without the absolute value, the +10 and −10 would cancel and hide two real mistakes.
```

```question
id: r2-zero
prompt: A model has an R² of 0 on the test set. What does that tell you?
options:
  - It predicts every price exactly
  - It is no better than always guessing the average price
  - It is wrong on every booking
answer: It is no better than always guessing the average price
explanation: >-
  R² compares the model's squared errors with those of the average. Equal errors give 1 − 1 = 0. A perfect model
  scores 1, and a model worse than the average scores below 0.
```

```question
id: read-a-coefficient
prompt: In your own words, what does a coefficient of +12 for `guests` mean in this model?
answer: With every other feature unchanged, each extra guest adds about £12 to the predicted price per night.
explanation: >-
  A linear model is a sum, so each coefficient is the change in the prediction for one more unit of its feature. It
  matches the £12 per extra guest in the invented price list, which shows that the model learnt the rule from the
  bookings.
```

## Hands-on

`main.py` trains the model for you in `train_model`. Write four functions, and read `test_main.py` first, because the tests are the specification:

- `baseline_predictions(y_train, n)`: `n` copies of the average of `y_train`. `np.full(n, value)` makes an array of `n` copies of `value`.
- `mean_absolute_error(y_true, y_pred)`: the average of the absolute errors (`np.abs` and `np.mean`), with a `ValueError` for arrays of different lengths or no values.
- `r_squared(y_true, y_pred)`: the formula above, with a `ValueError` when `y_true` has no spread.
- `price_effects(model, names)`: a dictionary from each feature name to its coefficient, rounded to 2 decimal places.

The tests compare your two measures with scikit-learn's own, so you know that yours are right. Press **Run tests**, and use **Compare** when you are stuck.

**Then run it.** In a second terminal, from the `course` folder:

```sh
source .venv/bin/activate
cd .workshop/tracks/python/playgrounds/11
python main.py
```

The baseline guesses about £145 for every booking and is off by about £42 on average. The model is off by about £8, and its R² is about 0.97. The suite adds about £138, a guest about £12 and the high season about £56: close to the invented price list. The intercept is about £68, not the list's £80, because it is the price for zero guests, and the first guest's £12 is part of it. **Experiment:** in `train_model`, fit on `train.rows(np.arange(10))`, only the first 10 bookings (`numpy` is already imported as `np`). The error rises to about £30, and the suite's coefficient falls to 0, because none of those 10 bookings is a suite. A model can only learn from the examples it sees.

## Recap and next

You trained a regression model, measured it against a no-model baseline with MAE and R², and read its coefficients as pounds per unit. **Next:** step 1.2 predicts a label, cancelled or not, and shows why accuracy alone can make a useless model look good.
