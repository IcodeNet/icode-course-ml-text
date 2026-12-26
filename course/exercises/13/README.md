# Clustering guests into groups

## Concept

Harbour View Hotel's marketing team wants to send different offers to different kinds of guest. Nobody has ever written down what kind of guest each booking is, so there is no label to learn from, and steps 1.1 and 1.2 cannot help. **Clustering** looks for groups of bookings that are alike, with no answers given. It is **unsupervised** learning.

The model can find groups, and only a person can say what they mean. This lesson finds the groups, describes each one in plain numbers so that the team can name it, and shows the two decisions that change the answer most: how the features are scaled, and how many groups to ask for.

## Theory

**The features.** Three facts describe a trip: `lead_time_days` (how far ahead it was booked), `nights` and `guests`. They are in `CLUSTER_FEATURES`. Price is left out on purpose, because it depends on the room and the season the guest picked, and the team wants groups by kind of trip.

**k-means.** [k-means](https://scikit-learn.org/stable/modules/clustering.html#k-means) is the most common clustering method. You choose **k**, the number of groups. It places k centre points, gives every booking to its nearest centre, moves each centre to the average of its bookings, and repeats until nothing changes. The result is a group number, 0 to k − 1, for every booking. The numbers are only names: group 2 is not "more" than group 0, and a different seed can number the same groups differently. In scikit-learn, `KMeans(n_clusters=k, n_init=10, random_state=7).fit_predict(X)` does all of it. `random_state` fixes the random starting centres, so every run gives the same groups, and `n_init=10` runs it from 10 starts and keeps the best.

**Scaling comes first.** k-means measures "nearest" as a straight-line distance, which adds up the differences in every feature. Days ahead range from 0 to hundreds (a standard deviation of about 55), and guests from 1 to 4 (a standard deviation of about 1). Without scaling, a difference of 3 days counts as much as the difference between 1 guest and 4, so the groups split on days ahead alone. **Standardising** fixes it: subtract each column's average and divide by its **standard deviation** (the typical distance from the average), so every column has an average of 0 and a spread of 1, and each feature has an equal say. A column with no spread at all has nothing to rescale and becomes all zeros. scikit-learn's [StandardScaler](https://scikit-learn.org/stable/modules/preprocessing.html#standardization-or-mean-removal-and-variance-scaling) does the same; you write it yourself here.

**Profiles turn groups into words.** A group number means nothing to the marketing team. A **profile**, each group's average of each feature in the original units, does: "booked 6 days ahead, 1.5 nights, 1 guest" reads as a business traveller. The profile uses the unscaled values, because "0.3 standard deviations" means nothing to anyone either.

**How many groups? The silhouette score.** For each booking, the [silhouette coefficient](https://scikit-learn.org/stable/modules/clustering.html#silhouette-coefficient) compares a, its average distance to the other bookings in its own group, with b, its average distance to the bookings in the nearest other group: (b − a) / the larger of a and b. It is near 1 when the booking sits well inside its group, near 0 on a border, and below 0 when it is probably in the wrong group. `silhouette_score` averages it over every booking. A higher average means tighter, better-separated groups. It is a guide, not an answer: it cannot know what the groups are for.

**Checking against hidden kinds.** Real data has no answers to check against. The invented bookings keep a hidden `segment` (business, short break or family) for this lesson only, and `main.py` compares the groups with it using the [adjusted Rand index](https://scikit-learn.org/stable/modules/clustering.html#rand-index), a score of how often two bookings that share a hidden kind also share a group. 1 means the same grouping and 0 means no better than chance. The model never sees `segment`.

## Check questions

```question
id: why-scale
prompt: Before scaling, k-means splits the bookings almost only by days ahead. Why?
options:
  - Days ahead is the most important fact about a guest
  - Days ahead has a much larger spread than nights or guests, so it dominates the distance
  - k-means always uses the first column
answer: Days ahead has a much larger spread than nights or guests, so it dominates the distance
explanation: >-
  Distance adds up raw differences. A typical difference of tens of days swamps a difference of one or two guests.
  Standardising gives every feature the same spread, and agreement with the hidden kinds rises from about 0.32 to
  0.99.
```

```question
id: group-numbers
prompt: k-means labels a group "2". What does the number tell you?
options:
  - It is the second most important group
  - Nothing on its own; it is a name, and its profile says what the group is
  - It holds the guests who booked two nights
answer: Nothing on its own; it is a name, and its profile says what the group is
explanation: >-
  Group numbers are arbitrary labels. Only the profile, the averages in real units, tells you that group 2 books
  6 days ahead for 1.5 nights with 1 guest, which a person can name "business travellers".
```

```question
id: silhouette-choice
prompt: The silhouette score is highest for 2 groups, and the hotel uses 3. Is that a mistake?
options:
  - Yes, the highest silhouette score is always the right k
  - No, the score is a guide; 2 groups merge business travellers with short breaks, which need different offers
  - Yes, k must always be an even number
answer: No, the score is a guide; 2 groups merge business travellers with short breaks, which need different offers
explanation: >-
  The families are far from everyone else, so splitting them off alone gives the tidiest two groups. But the team
  wants groups it can act on, and the 3-group profiles each describe a different offer. Choose k for the use,
  check it with the score, and write the choice down.
```

```question
id: name-the-groups
prompt: In your own words, what is the last step after clustering, and who does it?
answer: A person reads each group's profile, gives it a name that the business understands, and checks that the groups are useful for the decision they are for. The model only says which bookings are alike.
explanation: >-
  Clustering has no labels, so nothing tells it what a group means or whether it matters. The profiles make the
  groups readable, and the people who will use them decide whether they are the right groups.
```

## Hands-on

`main.py` gives you `cluster_features`, which picks the three columns. Write five functions, and read `test_main.py` first, because the tests are the specification:

- `standardise(X)`: subtract each column's average (`X.mean(axis=0)`) and divide by its standard deviation (`X.std(axis=0)`). Where the standard deviation is 0, divide by 1 instead, so that the column becomes zeros.
- `fit_clusters(X, k)`: k-means with `SEED` and `N_INIT`, returning one group number per row.
- `cluster_sizes(labels)`: how many rows are in each group. `np.unique(labels, return_counts=True)` returns the groups and their counts.
- `profiles(X, labels, names)`: each group's average of each feature, rounded to 1 decimal place. `X[labels == group, i]` picks column `i` of one group's rows.
- `silhouette_by_k(X, ks)`: the silhouette score of `fit_clusters(X, k)` for each k, rounded to 3 decimal places, using `silhouette_score` from `sklearn.metrics`.

Press **Run tests**, and use **Compare** when you are stuck. The tests take a few seconds, because k-means runs several times.

**Then run it.** In a second terminal, from the `course` folder:

```sh
source .venv/bin/activate
cd .workshop/tracks/python/playgrounds/13
python main.py
```

Without scaling, one group holds 1,518 of the 2,000 bookings and agreement with the hidden kinds is 0.32. With scaling, the groups hold 687, 503 and 810 bookings, and agreement is 0.99. The profiles read as three kinds of trip: about 6 days ahead, 1.5 nights and 1 guest (business travellers); 30 days ahead, 2.5 nights and 2 guests (short breaks); and about 120 days ahead, 6.5 nights and 3.5 guests (families). The silhouette score is 0.714 for 2 groups and 0.645 for 3. **Experiment:** in `main`, call `fit_clusters(scaled, 2)` and `fit_clusters(scaled, 4)` for the profiles. With 2, business travellers and short breaks merge into one group of 1,491 bookings. With 4, the families split by days ahead into about 87 and 191 days, which may or may not be worth a separate offer. That is the team's call.

## Recap and next

You found groups with no labels, saw that scaling decides what "alike" means, turned groups into readable profiles, and compared a chosen k with the silhouette score. **Next:** the recap goes back over Module 1, and the planned lesson on feature preparation shows how preparing features carelessly can make a test lie.
