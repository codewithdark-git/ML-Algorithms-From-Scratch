# Exercise 8.3: 2D Visualization

**Chapter:** 8 - Naive Bayes
**Difficulty:** Medium
**Path:** `topics/ch08_naive_bayes/exercises/ex03_2d_visualization`

---

## Task Description

Pick two features from the heart disease dataset (keep the line that recodes `target`) and
train a Naive Bayes model on those two alone. Plot the data points, the decision boundary,
and the class probability as a heatmap with contour lines. Then fit logistic regression on
the same two features and compare the shapes of the two boundaries.

The solution uses maximum heart rate (`thalach`) and ST depression (`oldpeak`).
`load_heart_disease()` already contains the recoding line.

**Data:** `load_heart_disease()` reads `data/raw/heart.csv` and returns labels with
1 = disease. The file stores them the other way round; Chapter 7, "Check What the Labels
Mean", shows how you can tell. The split is the chapter's (20% test, `random_state=42`,
stratified, made with scikit-learn), so results can be compared with the book. The file
has 1,025 rows but only 302 different ones, and 196 of the 205 test rows also occur in the
training set. Read the scores as a comparison between models, not as the accuracy on new
patients.

---

## Learning Objectives

- Draw a probability heatmap with contour lines and a boundary.
- Show that the log-odds of Gaussian Naive Bayes are quadratic in the features.
- Say when its boundary is straight: when both classes have the same variances.

---

## Starter Guide

`starter.py` provides the two-feature split and fits Naive Bayes. You write:

1. `quadratic_coefficients`: the `x_i^2` terms of the log-odds.
2. `plot_models`: one panel per model, saved to
   `figures/generated/naive_bayes_2d_boundary.png`.
3. The logistic regression fit on the same features, standardized first.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 8 --exercise 3 --variant starter
python scripts/run_exercise.py --chapter 8 --exercise 3 --variant solution
python -m pytest topics/ch08_naive_bayes/exercises/ex03_2d_visualization/test_ch08_ex03_2d_visualization.py -v
```

---

## Acceptance Criteria

The tests check that:

- the quadratic coefficients match second differences of the model's own log-odds;
- the log-odds of logistic regression are linear;
- equal variances make the quadratic coefficients vanish;
- patients with disease have a lower mean heart rate and more ST depression;
- the accuracies are near 0.717 and 0.737, and the figure is written.

The solution prints a test accuracy of 0.7171 for Naive Bayes and 0.7366 for logistic
regression. The standard deviation of `oldpeak` is 0.80 without disease and 1.29 with it,
which bends the Naive Bayes boundary; logistic regression draws a straight line.

---

## Common Pitfalls

- Plotting hard predictions instead of probabilities. The heatmap then has two colors.
- Fitting logistic regression by gradient descent on the raw features. It converges very
  slowly (Exercise 7.2).
- Forgetting that `oldpeak` is far from Gaussian: about a third of the patients have
  exactly 0. The model fits a bell curve anyway.

---

## Further Exploration

- Force both classes to share the average variance and draw the boundary again.
- Use `age` and `chol`, the chapter's pair for logistic regression in Chapter 7.
