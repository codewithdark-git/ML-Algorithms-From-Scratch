# Exercise 2: Responsibility Vector

**Chapter:** 12 - Gaussian Mixture Models  
**Difficulty:** Easy  
**Path:** `topics/ch12_gaussian_mixture/exercises/ex02_responsibility_vector`

---

## Task Description

Pick a point in the overlap region of the synthetic data and print its full
responsibility vector across all components. Check that the entries sum to 1. Then
compare it with what K-Means would assign: a hard 0 or 1 for each cluster.

---

## Learning Objectives

- Compute a responsibility from a weight and a density.
- Read a soft assignment next to a hard one.
- Match the components of two models that number their clusters differently.

---

## Starter Guide

`make_overlap_data` returns the chapter's 450 points, and both models are fitted for
you. The TODOs are `gaussian_density`, `responsibilities_by_hand`, `hard_vector`, and
the choice of a point in the overlap.

`starter.py` runs as it is: it prints what it has loaded and names the first
unfinished TODO.

---

## Acceptance Criteria

The tests check that:

- The density matches SciPy (relative tolerance 1e-12).
- Halfway between two equal components the responsibilities equal the weights.
- A single component gets responsibility 1.
- Your vector matches `predict_proba` (tolerance 1e-10) and sums to 1.
- 31 points have a largest responsibility below 0.75, as in the chapter.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 12 --exercise 2 --variant starter
python scripts/run_exercise.py --chapter 12 --exercise 2 --variant solution
python -m pytest topics/ch12_gaussian_mixture/exercises/ex02_responsibility_vector/test_ch12_ex02_responsibility_vector.py -v
```

---

## What the Solution Finds

The most ambiguous point is number 429 at (0.596, 1.878), between the clusters at
(0, 0) and (0, 4). Its responsibilities are 0.489, 0.014 and 0.497. K-Means assigns
it to the first cluster with a hard 1, although the mixture slightly prefers the
third.

---

## Common Pitfalls

- Leaving out the weights. They matter most where the densities are close.
- Comparing entry k of both vectors without matching the clusters first.
- Using plain densities far from the data, where every one underflows to 0.

---

## Further Exploration

- Evaluate the point (100, 100) by hand and with `predict_proba`. Explain the
  difference with the log-sum-exp trick.
- Plot the largest responsibility over a grid.

---

## Reference

Chapter 12 of the book.
