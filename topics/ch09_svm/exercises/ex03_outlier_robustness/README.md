# Exercise 3: Outlier Robustness

**Chapter:** 9 - Support Vector Machines  
**Difficulty:** Medium  
**Path:** `topics/ch09_svm/exercises/ex03_outlier_robustness`

---

## Task Description

From the book: generate a well-separated binary dataset. Add 5% random outliers:
points from one class placed at random in the other class's region. Train an SVM with
`C` in {0.1, 1, 100} and plot the decision boundaries. Which `C` is most robust to the
outliers?

The solution uses two Gaussian clusters, moves 10 of 200 points from class 0 into the
region of class 1, and fits an RBF SVM with `gamma = 0.5`. It scores every model on
1,000 clean points and averages over 5 datasets.

---

## Learning Objectives

- Build outliers in a controlled, seeded way and keep a mask of them.
- Measure robustness on clean data instead of on the contaminated training set.
- Explain the effect of `C` through the price of a margin violation.

---

## Starter Guide

`make_clusters()` is provided. The TODOs are:

1. `add_outliers(X, y, fraction, seed)` - moved points plus their mask.
2. `outlier_experiment(seed, C_values, gamma)` - fit per `C`, clean accuracy, outliers fitted.
3. `plot_boundaries(results)` - one panel per `C` with the outliers marked.

### Run Commands

```bash
# Run starter
python scripts/run_exercise.py --chapter 9 --exercise 3 --variant starter

# Run solution
python scripts/run_exercise.py --chapter 9 --exercise 3 --variant solution

# Run tests
python -m pytest topics/ch09_svm/exercises/ex03_outlier_robustness/test_ch09_ex03_outlier_robustness.py -v
```

---

## Acceptance Criteria

- Exactly 5% of all points move, all of them from class 0, and no other row changes.
- `C = 0.1` and `C = 1` score above 0.98 on clean data; `C = 100` is lower by more than 0.005 (the solution prints 0.994, 0.993 and 0.972).
- `C = 0.1` fits none of the outliers; `C = 100` fits more than `C = 1`.
- `fraction=0` leaves the data unchanged.
- The figure `figures/generated/outlier_robustness.png` is written.

---

## Common Pitfalls

- Ranking the models by training accuracy, which rewards the model that chases outliers.
- Adding the outliers to the test set as well.
- Reading a difference of 0.001 between `C = 0.1` and `C = 1` as a winner.

---

## Further Exploration

- Repeat with a linear kernel. Why does `C` matter much less?
- Raise the outlier share to 20%. When does `C = 1` start to fail?
