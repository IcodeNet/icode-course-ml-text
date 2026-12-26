# Classification and its metrics

## Concept

About one booking in five at Harbour View Hotel is cancelled before the guest arrives, and an empty room earns nothing. If the hotel knew which bookings were likely to cancel, it could send those guests a reminder, or take a careful extra booking for the night. The answer to "will this booking be cancelled?" is one of two labels, so this is a **classification** task.

Measuring a classifier is where most mistakes happen. A model that never predicts a single cancellation is right about 80% of the time here, because 80% of bookings are not cancelled, and it is completely useless. This lesson writes the measures that see through that, and shows that the model's answer depends on a choice that you make: the threshold.

## Theory

**The data and the label.** The bookings are lesson 1's: 1,400 to train on and 600 to test. The label is `cancelled`: 1 for a cancelled booking and 0 for one that went ahead. In the test set, 117 of the 600 bookings (19.5%) are cancelled. A label that is much rarer than the other is called **imbalanced**, and it is the usual case: fraud, faults and cancellations are all rarer than their opposites.

**The model gives a probability.** [Logistic regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression) works like lesson 1's linear model, a weighted sum of the features, and then squeezes the sum into a number between 0 and 1: the **probability** that the booking is cancelled. `train_model` puts a `StandardScaler` in front, which rescales every feature to the same range so that days ahead (up to hundreds) do not drown out the one-hot columns (0 or 1). `model.predict_proba(X)` returns two columns, the probabilities of label 0 and of label 1, and `[:, 1]` takes the second.

**The threshold turns a probability into a decision.** The hotel needs a yes or no, so it picks a **threshold**: say "cancelled" when the probability is at least the threshold. `THRESHOLD = 0.5` means "more likely than not". It is a choice, and this lesson tries a second one, `LOWER_THRESHOLD = 0.3`, because missing a cancellation (an empty room) costs the hotel more than a wrong warning (a reminder email to a guest who was coming anyway).

**The confusion matrix.** Every yes/no prediction lands in one of four boxes:

| | Really cancelled (1) | Really went ahead (0) |
|---|---|---|
| **Predicted cancelled (1)** | true positive (tp) | false positive (fp): a false alarm |
| **Predicted went ahead (0)** | false negative (fn): a miss | true negative (tn) |

"Positive" means the label the model is looking for, here a cancellation; it says nothing about good or bad news. The four counts together are the **confusion matrix**. See scikit-learn's [confusion matrix](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix).

**Four measures from the four counts.**

| Measure | Formula | The question it answers |
|---|---|---|
| Accuracy | (tp + tn) / all | How often is the model right? |
| Precision | tp / (tp + fp) | When it says "cancelled", how often is it right? |
| Recall | tp / (tp + fn) | Of the real cancellations, how many does it find? |
| F1 | 2 × precision × recall / (precision + recall) | One number that is high only when both are high |

When a model never says "cancelled", tp + fp is 0 and precision would divide by zero; this lesson returns 0.0 then, as scikit-learn does with `zero_division=0`. See scikit-learn's [accuracy](https://scikit-learn.org/stable/modules/model_evaluation.html#accuracy-score) and [precision, recall and F-measures](https://scikit-learn.org/stable/modules/model_evaluation.html#precision-recall-f-measure-metrics).

**Why accuracy misleads.** The baseline for this task is "always say not cancelled". It is right 80.5% of the time on the test set and finds no cancellation at all: precision 0, recall 0. The model at 0.5 is right 81.8% of the time, barely more, and yet it finds 22 real cancellations. Accuracy hides the difference, and precision and recall show it. On an imbalanced label, always report precision and recall beside accuracy.

**The trade-off.** Lowering the threshold makes the model say "cancelled" more often. It finds more real cancellations (recall goes up), and more of its warnings are false alarms (precision goes down). No threshold is right in general: the right one depends on what a miss and a false alarm cost, which is a business decision, not a statistical one.

## Check questions

```question
id: accuracy-trap
prompt: Two in every hundred card payments are fraud. A model says "not fraud" for every payment. What is its accuracy, and is it useful?
options:
  - "98%, and it is useful because 98% is high"
  - "98%, and it is useless because it finds no fraud: its recall is 0"
  - "2%, because it misses every fraud"
answer: "98%, and it is useless because it finds no fraud: its recall is 0"
explanation: >-
  On an imbalanced label, saying the common answer every time scores high accuracy. Recall shows the truth: of the
  frauds, it found none. That is why this lesson's baseline is "always not cancelled".
```

```question
id: precision-by-hand
prompt: A model warns about 40 bookings. 30 of them are really cancelled, and it misses 20 other cancellations. What are its precision and recall?
options:
  - "Precision 0.75 (30 of 40 warnings), recall 0.6 (30 of 50 cancellations)"
  - "Precision 0.6, recall 0.75"
  - "Precision 30, recall 20"
answer: "Precision 0.75 (30 of 40 warnings), recall 0.6 (30 of 50 cancellations)"
explanation: >-
  tp = 30, fp = 10 and fn = 20. Precision is 30 / (30 + 10) = 0.75: how many warnings were right. Recall is
  30 / (30 + 20) = 0.6: how many of the 50 real cancellations it found.
```

```question
id: lower-threshold
prompt: The hotel lowers the threshold from 0.5 to 0.3. What happens?
options:
  - Recall rises and precision falls, because the model says "cancelled" more often
  - Both rise, because the model is better
  - Nothing changes, because the model is the same
answer: Recall rises and precision falls, because the model says "cancelled" more often
explanation: >-
  The model and its probabilities do not change; only the decision does. More bookings cross the lower line, so
  more real cancellations are caught and more false alarms are raised. Here recall goes from about 19% to 39% and
  precision from about 61% to 52%.
```

```question
id: choose-threshold
prompt: In your own words, who should choose the threshold, and from what?
answer: The people who own the decision, from the cost of a miss and the cost of a false alarm. A data scientist shows how precision and recall change with the threshold; the business decides which mistakes it can afford.
explanation: >-
  For the hotel, a missed cancellation is an empty room and a false alarm is a reminder email, so a lower threshold
  makes sense. For a fraud team that blocks cards, a false alarm stops a real customer paying, so the balance is
  different. Write the choice down as a named constant, as this lesson does.
```

## Hands-on

`main.py` trains the model for you. Write six small functions, and read `test_main.py` first, because the tests are the specification:

- `decisions_at(probabilities, threshold)`: 1 where the probability is at least the threshold, otherwise 0. `(array >= value).astype(int)` turns true/false into 1/0.
- `confusion_counts(y_true, y_pred)`: the four counts as `{"tp": ..., "fp": ..., "fn": ..., "tn": ...}`. `(y_pred == 1) & (y_true == 1)` is true where both hold, and `np.sum` counts the trues.
- `accuracy`, `precision`, `recall` and `f1`: the formulas above, each taking the counts. Precision, recall and F1 return 0.0 instead of dividing by zero.

The tests compare your measures with scikit-learn's own. Press **Run tests**, and use **Compare** when you are stuck.

**Then run it.** In a second terminal, from the `course` folder:

```sh
source .venv/bin/activate
cd .workshop/tracks/python/playgrounds/02
python main.py
```

"Always not cancelled" scores 80.5% accuracy with 0 recall. At 0.5, the model scores 81.8% accuracy, 61.1% precision and 18.8% recall: it finds 22 of the 117 cancellations. At 0.3, it finds 46 (recall 39.3%), with precision 51.7% and F1 rising from 0.29 to 0.45. **Experiment:** set `LOWER_THRESHOLD = 0.1` and run it again. Recall jumps to about 95%, and accuracy falls to about 26%, because the model now warns about almost every booking. A threshold that finds everything is as useless as one that finds nothing.

## Recap and next

You trained a classifier, counted its four outcomes, and measured it with accuracy, precision, recall and F1 against a baseline that accuracy alone would have praised. You saw that the threshold is a business choice. **Next:** lesson 3 has no labels at all: it finds groups of similar guests with clustering.
