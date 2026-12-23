# Exercise 16.5: Property-Based Test

**Chapter:** 16 - Production Software
**Difficulty:** Hard
**Path:** `topics/ch16_production_software/exercises/ex05_property_based_test`

---

## Task Description

Write a property-based test for the K-Means implementation from Chapter 11. Multiply every
feature by 10 and check that the cluster assignments do not change. They should not, because
the rescaling multiplies every Euclidean distance by the same factor, so the nearest centroid
stays the nearest. Use the same `random_state` for both runs. Then try a factor of 1e-6 and
explain why the assignments change. (Hint: compare the movement of the centroids with the
fixed threshold `tol`.)

The data are random: every seed gives another size, dimension, number of clusters and overlap.

---

## Learning Objectives

- Test a rule that must hold for any input, without knowing the right answer.
- Search many random inputs for one that breaks the rule.
- Trace a broken property to an absolute tolerance in the stopping rule.

---

## Starter Guide

The random data are provided. You write:

1. `labels_survive_scaling`: fit K-Means on `X` and on `factor * X`, compare the labels.
2. `find_counterexample`: try many seeds, return the first one that breaks the rule.
3. In `main`: for the dataset that breaks at 1e-6, compare the iterations and the first
   movement of the centroids with `tol`.

### Run Commands

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 16 --exercise 5 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 16 --exercise 5 --variant solution

# Run the tests (add -m "not slow" for the quick ones only)
python -m pytest topics/ch16_production_software/exercises/ex05_property_based_test/test_ch16_ex05_property_based_test.py -v
```

---

## Acceptance Criteria

The tests check that:

- for factors 0.1, 0.5, 2, 10 and 100 no random dataset changes its labels;
- a factor of 1e-6 breaks the rule, and multiplying `tol` by the same factor repairs it;
- at 1e-6 K-Means stops after one iteration, because the first movement is below `tol`;
- a clustering that depends on the units is caught.

---

## Common Pitfalls

- Testing one dataset. Well-separated clusters can survive even the factor 1e-6.
- Using different seeds for the two runs: the labels then differ by the start and not by the scale.
- Scaling only one feature. That changes the distances, so the labels may change.

---

## Further Exploration

- Test another property: add the same vector to every point.
- scikit-learn multiplies `tol` by the mean variance of the features. Does it pass at 1e-6?
