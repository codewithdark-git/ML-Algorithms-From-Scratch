# Exercise 7.7: Multi-Class Extension

**Chapter:** 7 - Logistic Regression
**Difficulty:** Hard
**Path:** `topics/ch07_logistic_regression/exercises/ex07_multinomial_extension`

---

## Task Description

Extend your class to K >= 3 classes in one of two ways. In **one-vs-rest**, train K binary
models, model `k` separating class `k` from all the others, and predict the class whose
model gives the highest probability. In **softmax regression**, give each class its own
score `z_k` and turn the scores into probabilities with `p_k = exp(z_k) / sum_j exp(z_j)`,
then minimize the cross-entropy. Test your version on a synthetic three-class dataset with a
fixed seed and compare its accuracy with scikit-learn's.

The solution implements both ways.

---

## Learning Objectives

- Compute softmax without overflow.
- Derive and use the gradient `X^T (P - Y) / m` with one-hot labels.
- Know a case where one-vs-rest and softmax behave differently.

---

## Starter Guide

`starter.py` provides `make_three_classes` and scikit-learn's accuracy as a reference. You
write either class, or both:

1. `softmax`, then `MultinomialLogisticRegression.fit` and `predict`.
2. `OvRLogisticRegression`, from K binary `LogisticRegression` models.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 7 --exercise 7 --variant starter
python scripts/run_exercise.py --chapter 7 --exercise 7 --variant solution
python -m pytest topics/ch07_logistic_regression/exercises/ex07_multinomial_extension/test_ch07_ex07_multinomial_extension.py -v
```

---

## Acceptance Criteria

The tests check that:

- softmax is right on a hand-worked row and with scores of 10,000;
- the softmax probabilities match scikit-learn's within 0.005;
- the cost starts at log 3 and never rises;
- with two classes, softmax gives the same probabilities as the binary model;
- the class labels can be strings;
- on three equal clouds the accuracy is within 0.03 of the best possible classifier;
- accuracy and recall match scikit-learn within 0.03 in both settings below.

The solution prints the same values for ours and for scikit-learn:

| data | model | accuracy | recall of class 1 |
|---|---|---|---|
| centers in a triangle | softmax | 0.8500 | 0.8333 |
| centers in a triangle | one-vs-rest | 0.8500 | 0.8167 |
| centers in a row, small middle class | softmax | 0.8881 | 0.5000 |
| centers in a row, small middle class | one-vs-rest | 0.8714 | 0.1583 |

It also writes `figures/generated/multiclass_logistic_regression.png`.

---

## Common Pitfalls

- Calling `np.exp` on large scores before subtracting the row maximum.
- Expecting the one-vs-rest probabilities of a row to sum to 1.
- Comparing with scikit-learn's default model, which has an L2 penalty. Use `C=1e10`.
- Looking at accuracy only. In the row, one-vs-rest loses little accuracy but most of the
  middle class.

---

## Further Exploration

- Add an L2 penalty to the softmax model and compare it with scikit-learn's default.
- Run both models on Iris and compare them with Naive Bayes (Exercise 8.4).
