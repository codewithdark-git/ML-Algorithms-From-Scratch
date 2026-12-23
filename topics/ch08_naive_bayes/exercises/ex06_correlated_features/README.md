# Exercise 8.6: Correlated Features

**Chapter:** 8 - Naive Bayes
**Difficulty:** Hard
**Path:** `topics/ch08_naive_bayes/exercises/ex06_correlated_features`

---

## Task Description

Generate a synthetic dataset with two strongly correlated features, `x2 = 2 x1 + noise`.
Train Naive Bayes and logistic regression on it, and compare their test accuracies and
decision boundaries. Naive Bayes ignores the correlation. Does that cost it visible accuracy
here? Does the answer change as you add more noise?

---

## Learning Objectives

- Build data for which the best possible accuracy is known (0.8413).
- Separate a wrong decision from an overconfident probability with the log loss.
- Average over training sets before comparing two close accuracies.

---

## Starter Guide

`starter.py` lists the noise levels. You write:

1. `make_correlated_data`: `x1` around -1 or +1 by class, `x2 = 2 x1 + noise`.
2. `evaluate`: accuracy and mean log loss.
3. The sweep over noise levels, and both boundaries in
   `figures/generated/naive_bayes_correlated_features.png`.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 8 --exercise 6 --variant starter
python scripts/run_exercise.py --chapter 8 --exercise 6 --variant solution
python -m pytest topics/ch08_naive_bayes/exercises/ex06_correlated_features/test_ch08_ex06_correlated_features.py -v
```

---

## Acceptance Criteria

The tests check that:

- the data follows the recipe;
- with zero noise, Naive Bayes doubles its log-odds and keeps every prediction;
- logistic regression reaches the best possible accuracy within 0.01 at every noise level;
- the accuracy cost of Naive Bayes is below 0.005 at noise 0.1, between 0.005 and 0.03 at
  noise 2, and smaller again at noise 10;
- the gap between its log loss and that of logistic regression shrinks as the noise grows.

The solution averages five training sets of 500 points and tests on 50,000:

| noise | Naive Bayes accuracy | logistic accuracy | Naive Bayes log loss | logistic log loss |
|---|---|---|---|---|
| 0.1 | 0.8387 | 0.8382 | 0.4376 | 0.3588 |
| 1 | 0.8337 | 0.8376 | 0.4367 | 0.3599 |
| 3 | 0.8265 | 0.8376 | 0.4069 | 0.3600 |
| 10 | 0.8355 | 0.8376 | 0.3660 | 0.3600 |

So the correlation costs almost no accuracy: 1.1 points at worst, at medium noise. It does
cost trust in the probabilities.

---

## Common Pitfalls

- Comparing on one test set of 100 points. The differences here are far smaller than its
  sampling error.
- Expecting the damage to be largest at the strongest correlation. An exact copy keeps the
  winner.
- Judging the models by accuracy only.

---

## Further Exploration

- Add ten noisy copies of `x1` instead of one. How do accuracy and log loss change?
- Drop `x2` and compare Naive Bayes with logistic regression again.
