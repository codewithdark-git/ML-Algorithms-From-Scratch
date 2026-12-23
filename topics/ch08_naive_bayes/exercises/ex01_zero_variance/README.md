# Exercise 8.1: Zero Variance

**Chapter:** 8 - Naive Bayes
**Difficulty:** Easy
**Path:** `topics/ch08_naive_bayes/exercises/ex01_zero_variance`

---

## Task Description

Remove the `+ 1e-9` epsilon from the variance computation in `fit()`. Generate a dataset
where one class has zero variance for a feature, so every example in that class has the same
value. Run the model. NumPy prints a `RuntimeWarning` about division by zero and keeps
going. Look at what `predict()` and `predict_proba()` return. Which class does the model now
predict for every point, and what fills the probabilities? Then put the epsilon back and
check both outputs again.

The maintained `GaussianNB` has a parameter for this: `var_smoothing=0` removes the epsilon.
Its epsilon is `var_smoothing` times the largest feature variance, as in scikit-learn, while
the chapter's class adds a fixed 1e-9.

---

## Learning Objectives

- See how NaN moves through a computation without stopping it.
- Explain why `np.argmax` turns NaN into a confident, wrong prediction.
- Explain what a small addition to the variances repairs.

---

## Starter Guide

`starter.py` shows the default model on four numbers. You write:

1. `make_zero_variance_data`: two classes, with feature 0 constant in one of them.
2. `fit_and_predict`: predictions, probabilities and accuracy for a given `var_smoothing`.

Then make the other class constant and see whether the prediction follows it.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 8 --exercise 1 --variant starter
python scripts/run_exercise.py --chapter 8 --exercise 1 --variant solution
python -m pytest topics/ch08_naive_bayes/exercises/ex01_zero_variance/test_ch08_ex01_zero_variance.py -v
```

---

## Acceptance Criteria

The tests check, with the constant feature in class 0 and then in class 1, that:

- without the epsilon, every prediction is the constant class, every probability is NaN,
  accuracy is 0.5, and NumPy warns about a division by zero;
- with `var_smoothing=1e-9` there is no warning, the probabilities are finite and sum to 1,
  and accuracy is above 0.95;
- on data without a constant feature the epsilon changes no probability by more than 1e-6.

The solution prints an accuracy of 0.50 without the epsilon and 1.00 with it, in both cases.

---

## Common Pitfalls

- Expecting an exception. NumPy only warns, and the program goes on.
- Concluding that class 0 always wins. `np.argmax` returns the first NaN, which sits in the
  column of the constant class.
- Silencing all warnings in a notebook, which hides the only sign of the problem.

---

## Further Exploration

- Make the feature constant in both classes. Which class is predicted, and why?
- Increase `var_smoothing` to 0.1 and 10. What happens to the probabilities?
