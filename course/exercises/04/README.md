# Recap: what we learned

Module 0 started from questions that Harbour View Hotel wants answered and sorted them by the shape of their answer: a number, one of a few labels, or groups that nobody has named yet. That shape decides the kind of task, and the kind of task decides the model and how it is measured.

There is no hands-on in this step. `notes.md` is yours to fill in.

## What each step solved

| Step | The problem | What you built | What changes in production |
|---|---|---|---|
| 0.1 Start here | Not every question is for the same kind of model | A check of which task answers each question | Start every project by writing down what the answer looks like, and keep a test set back from the first day |

## Check questions

```question
id: shape-of-the-answer
prompt: How many guests will stay next weekend? What kind of task is this?
options:
  - Regression, because the answer is a number
  - Classification, because the answer is one of a few labels
  - Clustering, because there are no labels
answer: Regression, because the answer is a number
explanation: >-
  The answer is a count on a scale, so predicting it is regression. Step 0.1 sorts each question by the shape of
  its answer before any model is chosen.
```

```question
id: no-labels
prompt: Nobody has written down what kind of guest each booking is. Which kind of learning can still find groups?
options:
  - Supervised learning
  - Unsupervised learning, such as clustering
  - Neither
answer: Unsupervised learning, such as clustering
explanation: >-
  Clustering needs no labels: it looks for examples that are alike. A person still names and judges the groups it
  finds, as step 1.3 shows.
```

```question
id: test-set-first
prompt: In your own words, why does the course keep a test set back before training any model?
answer: A model is used on bookings it has never seen, so it must be measured on bookings it did not learn from. A score on the training data rewards learning the examples by heart.
explanation: >-
  Keeping rows back from the start means every score in the course is an honest one, measured as the model will be
  used.
```

## Further reading

- [The scikit-learn user guide](https://scikit-learn.org/stable/user_guide.html): the official guide to every model and measure in this course, with examples.
- [Choosing the right estimator](https://scikit-learn.org/stable/machine_learning_map.html): scikit-learn's map from the kind of answer to the kind of model.

**Next:** step 1.1 answers the first question, the price per night, with a regression model.
