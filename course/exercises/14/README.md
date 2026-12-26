# Recap: what we learned

Module 1 started from questions about an invented hotel and answered three of them from one table of bookings: what a booking will pay, whether it will be cancelled, and what kinds of guest there are. One idea sits under all three lessons. A model is worth only what it scores on data it has not seen, compared with what you could do without it, and the choices around it (the threshold, the scaling, the number of groups) are decisions that a person makes and writes down.

## What each step solved

| Lesson | The problem | What you built | What changes in production |
|---|---|---|---|
| Start here | Not every question is for the same kind of model | A check of which task answers each question | Start every project by writing down what the answer looks like |
| 1. Regression | "What will this booking pay?" has no rule written down | A linear model, measured with MAE and R² against the average | Retrain as prices change, and watch the error on new bookings each month |
| 2. Classification | Accuracy praised a model that finds nothing | A cancellation model, a confusion matrix, precision, recall, F1 and a threshold | Set the threshold from the real cost of a miss and of a false alarm, and review it |
| 3. Clustering | Nobody had labelled the kinds of guest | Scaled k-means, profiles and a silhouette comparison | Re-run as guests change, and keep the names that people gave the groups under review |

## Check questions

```question
id: always-a-baseline
prompt: A team reports that its new model is 92% accurate. What do you ask first?
options:
  - Which library it used
  - What a simple baseline scores on the same held-back data, and what precision and recall are
  - How long it took to train
answer: What a simple baseline scores on the same held-back data, and what precision and recall are
explanation: >-
  In lesson 2, "always not cancelled" was 80.5% accurate and useless. A score means something only beside a
  baseline, and on an imbalanced label only beside precision and recall.
```

```question
id: which-lesson
prompt: The hotel wants to know how many nights a new booking will stay. Which lesson's method fits, and how would you measure it?
options:
  - Regression, measured with mean absolute error against the average number of nights
  - Clustering, measured with the silhouette score
  - Classification, measured with recall
answer: Regression, measured with mean absolute error against the average number of nights
explanation: >-
  The answer is a number, so it is regression, and MAE says how many nights it is off by on average. The average
  number of nights in the training set is the baseline to beat.
```

```question
id: decisions-in-code
prompt: In your own words, which choices in Module 1 were made by people rather than learnt by a model, and why are they named constants in the code?
answer: The decision threshold, the number of groups k, which features to cluster on, the test share and the seed. They change the result, so they are named and commented in one place where a reviewer can find, question and change them.
explanation: >-
  A model learns coefficients and centres from data. Everything around it is a decision, and a bare number inside
  a function hides it. Lesson 4 adds more such choices, in how features are prepared.
```

## Further reading

- [The scikit-learn user guide](https://scikit-learn.org/stable/user_guide.html): the official guide to every model and measure in this module, with examples.
- [Model evaluation in scikit-learn](https://scikit-learn.org/stable/modules/model_evaluation.html): the full list of measures for regression and classification, and when each fits.
- [Clustering in scikit-learn](https://scikit-learn.org/stable/modules/clustering.html): k-means and the other clustering methods, with a comparison of what each is good at.
- [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html): scaling, leakage and other mistakes, which lesson 4 takes on.
