# Exercise 7.6: Nonlinear Decision Boundary

**Chapter:** 7 - Logistic Regression
**Difficulty:** Hard
**Path:** `topics/ch07_logistic_regression/exercises/ex06_nonlinear_boundary`

---

## Task Description

Generate a synthetic dataset whose classes are not linearly separable, such as two concentric
circles with one class inside and the other outside. Train logistic regression on the raw
features and confirm that it cannot reach good accuracy. Then add the polynomial features
`x1^2`, `x2^2` and `x1 x2`, and show that logistic regression can now separate the classes.
Plot the decision boundary for both cases.

---

## Learning Objectives

- Generate ring-shaped data from a seeded random generator.
- Show that a model that is linear in its inputs can draw a curved boundary.
- Read the circle from the learned weights.

---

## Starter Guide

`starter.py` provides `fit_and_score`. You write:

1. `make_circles`: radius 0.5 for class 1, radius 1 for class 0, with noise.
2. `add_quadratic_features`: by hand, or with `PolynomialFeatures`.
3. The two-panel plot in `figures/generated/nonlinear_decision_boundary.png`.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 7 --exercise 6 --variant starter
python scripts/run_exercise.py --chapter 7 --exercise 6 --variant solution
python -m pytest topics/ch07_logistic_regression/exercises/ex06_nonlinear_boundary/test_ch07_ex06_nonlinear_boundary.py -v
```

---

## Acceptance Criteria

The tests check that:

- the two rings have the right radii, equal sizes, and repeat with the same seed;
- for three seeds, accuracy on fresh data is below 0.7 with the raw features and above 0.95
  with the quadratic ones;
- the learned boundary crosses eight rays from the center at a radius of 0.75 +/- 0.08,
  midway between the rings;
- rings without noise are separated perfectly;
- the figure file is written.

The solution prints a test accuracy of 0.5083 on the raw features and 1.0000 with the
quadratic features. Both square terms get a weight of about -20.

---

## Common Pitfalls

- Expecting more iterations to help the raw model. No straight line separates the rings.
- Adding the squares to the training data only, not to the test data and the plot grid.
- Leaving out the original features when the rings are not centered at the origin.

---

## Further Exploration

- Move the rings away from the origin. Which weights change?
- Replace the squares by the single feature `x1^2 + x2^2`. Is that enough?
