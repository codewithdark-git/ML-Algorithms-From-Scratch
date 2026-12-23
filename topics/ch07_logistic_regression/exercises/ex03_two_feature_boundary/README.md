# Exercise 7.3: Two-Feature Decision Boundary

**Chapter:** 7 - Logistic Regression
**Difficulty:** Medium
**Path:** `topics/ch07_logistic_regression/exercises/ex03_two_feature_boundary`

---

## Task Description

Pick any two features from the heart disease dataset and train a logistic regression model
on only those two. Plot the data points and the decision boundary. Compute the test accuracy
and explain why it is lower than the full-feature model's.

The solution uses maximum heart rate (`thalach`) and ST depression (`oldpeak`), two
measured features that need no category codes.

**Data:** `load_heart_disease()` reads `data/raw/heart.csv` and returns labels with
1 = disease. The file stores them the other way round; Chapter 7, "Check What the Labels
Mean", shows how you can tell. The split is the chapter's (20% test, `random_state=42`,
stratified, made with scikit-learn), so results can be compared with the book. The file
has 1,025 rows but only 302 different ones, and 196 of the 205 test rows also occur in the
training set. Read the scores as a comparison between models, not as the accuracy on new
patients.

---

## Learning Objectives

- Solve `b + w1 z1 + w2 z2 = 0` for the boundary and draw it in the original units.
- Shade the predicted probability over a grid.
- Explain what a model loses when it does not see most of the features.

---

## Starter Guide

`starter.py` provides `load_heart_split` and the column numbers. You write:

1. `fit_scaled`: scaler and model, both fitted on the training rows.
2. `boundary_line`: standardize the first feature, solve for the second, convert back.
3. `plot_boundary`: heatmap, line and points, saved to
   `figures/generated/two_feature_decision_boundary.png`.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 7 --exercise 3 --variant starter
python scripts/run_exercise.py --chapter 7 --exercise 3 --variant solution
python -m pytest topics/ch07_logistic_regression/exercises/ex03_two_feature_boundary/test_ch07_ex03_two_feature_boundary.py -v
```

---

## Acceptance Criteria

The tests check that:

- points on the line get probability 0.5 and the line is straight;
- the side of the line agrees with `predict` for every test patient;
- a higher maximum heart rate lowers the predicted risk;
- a boundary that is vertical raises a clear error;
- the two-feature accuracy is near 0.737 and the 13-feature accuracy near 0.824;
- the figure file is written.

The solution prints a test accuracy of 0.7366 with two features and 0.8244 with all 13, and
a training loss of 0.5322 against 0.3506.

---

## Common Pitfalls

- Drawing the standardized line on a plot with raw units.
- Standardizing the grid with its own mean instead of the training scaler.
- Picking two category codes, such as `cp` and `ca`. All points then sit on a few grid
  positions and the plot shows little.

---

## Further Exploration

- Try all 78 pairs of features and rank them by training accuracy. Why should you not
  pick the winner by its test accuracy?
- Add `thalach * oldpeak` as a third feature. What happens to the shape of the boundary?
