# Exercise 8.2: Manual Prediction

**Chapter:** 8 - Naive Bayes
**Difficulty:** Easy
**Path:** `topics/ch08_naive_bayes/exercises/ex02_manual_prediction`

---

## Task Description

Compute the prior probabilities for the heart disease training set by hand and check that they
match `model_heart.priors`. Then pick one test example and compute the log-posterior for
each class with the formulas from this chapter. Check that the class with the larger value
is the one `model_heart.predict()` returns.

In the maintained `GaussianNB` the priors are called `class_prior_`, the means `theta_` and
the variances `var_`.

**Data:** `load_heart_disease()` reads `data/raw/heart.csv` and returns labels with
1 = disease. The file stores them the other way round; Chapter 7, "Check What the Labels
Mean", shows how you can tell. The split is the chapter's (20% test, `random_state=42`,
stratified, made with scikit-learn), so results can be compared with the book. The file
has 1,025 rows but only 302 different ones, and 196 of the 205 test rows also occur in the
training set. Read the scores as a comparison between models, not as the accuracy on new
patients.

---

## Learning Objectives

- Compute priors, means and variances without NumPy's shortcuts.
- Add up a log-posterior feature by feature.
- Turn two log-posteriors into a probability.

---

## Starter Guide

`starter.py` provides `load_heart_split` and the fitted model's answers. You write:

1. `manual_priors`: the share of each class.
2. `log_gaussian`: the logarithm of the normal density.
3. `manual_log_posteriors`: log prior plus 13 log densities, for each class.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 8 --exercise 2 --variant starter
python scripts/run_exercise.py --chapter 8 --exercise 2 --variant solution
python -m pytest topics/ch08_naive_bayes/exercises/ex02_manual_prediction/test_ch08_ex02_manual_prediction.py -v
```

---

## Acceptance Criteria

The tests check that:

- the priors are exactly 421/820 and 399/820 and equal the model's;
- `log_gaussian` is right at the mean and one standard deviation away;
- a one-feature example worked by hand gives equal scores to both classes;
- for the first eight test patients the larger score names the predicted class and the
  probability matches `predict_proba`;
- a training set with a single class gets prior 1.

For test patient 0 the solution prints log-posteriors of -26.5924 (no disease) and -29.9124
(disease), so P(disease) = 0.0349 and the prediction is class 0. This patient does have the
disease: the hand calculation confirms the formulas, not the diagnosis.

---

## Common Pitfalls

- Dividing by `n - 1` in the variance. The chapter and the model divide by `n`.
- Multiplying the 13 densities instead of adding their logarithms.
- Reading the log-posterior as a probability. The term `-log P(x)` is missing, which is the
  same for both classes.

---

## Further Exploration

- List the 13 terms for this patient. Which feature pushes hardest toward "no disease"?
- Repeat the calculation with equal priors of 0.5. Does the prediction change?
