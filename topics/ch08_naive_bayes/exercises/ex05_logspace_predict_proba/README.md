# Exercise 8.5: Log-Space predict_proba

**Chapter:** 8 - Naive Bayes
**Difficulty:** Hard
**Path:** `topics/ch08_naive_bayes/exercises/ex05_logspace_predict_proba`

---

## Task Description

Rewrite `predict_proba()` so it works in log space from start to finish and avoids underflow.
Hint: compute the log unnormalized posteriors, subtract the log of their sum (the
log-sum-exp trick), and exponentiate. Check that your output matches the current version up
to numerical precision. Then generate a dataset with 50 features whose standard deviations
are near 1, and run both versions on it. Multiply every feature by 10^6, fit again and compare
once more. Which version now returns `nan`, and why does the unit of a feature matter for the
product of densities?

The maintained `GaussianNB` already works in log space. `ProductGaussianNB` in this folder
is the chapter's version, which multiplies the densities.

---

## Learning Objectives

- Implement log-sum-exp and explain why it is safe.
- Find out what makes a product of densities leave the floating-point range.
- Test two versions against each other where both work.

---

## Starter Guide

`starter.py` provides `ProductGaussianNB` and `make_data(n_features, scale)`. You write:

1. `log_sum_exp`: subtract the row maximum, exponentiate, add it back.
2. `GaussianNBLogSpace.predict_proba`: log prior plus log densities, normalized.

Then look for a `scale` at which the product fails with 50 features.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 8 --exercise 5 --variant starter
python scripts/run_exercise.py --chapter 8 --exercise 5 --variant solution
python -m pytest topics/ch08_naive_bayes/exercises/ex05_logspace_predict_proba/test_ch08_ex05_logspace_predict_proba.py -v
```

---

## Acceptance Criteria

The tests check that:

- `log_sum_exp` matches SciPy for scores of -1000 and 900;
- both versions agree within 1e-12 with 1, 5 and 50 features at scale 1;
- with 50 features at scale 1e6 or 1e-7 the product gives NaN in all 200 rows, and the
  log-space probabilities equal those at scale 1;
- the log-space version matches scikit-learn with 500 features;
- a point far from both classes still gets probabilities that sum to 1.

The solution prints:

| features | feature scale | NaN rows, product | NaN rows, log space |
|---|---|---|---|
| 5 | 1 | 0 of 200 | 0 |
| 50 | 1 | 0 of 200 | 0 |
| 50 | 1,000,000 | 200 of 200 | 0 |
| 50 | 0.0000001 | 200 of 200 | 0 |
| 500 | 1 | 2 of 200 | 0 |

So 50 features alone do not break the product. The number of features and their units decide
together.

---

## Common Pitfalls

- Taking the logarithm of the finished product. It is already 0 at that point.
- Forgetting `keepdims=True`, which subtracts the wrong values.
- Clipping the product to a tiny positive number. The NaN disappears, but the probabilities
  are wrong.

---

## Further Exploration

- For scale 1, find the number of features at which half of the rows fail.
- Return log probabilities and show that they stay useful where `predict_proba` rounds to
  0 and 1.
