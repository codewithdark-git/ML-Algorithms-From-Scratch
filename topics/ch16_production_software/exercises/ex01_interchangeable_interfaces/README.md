# Exercise 16.1: Interchangeable Interfaces

**Chapter:** 16 - Production Software
**Difficulty:** Easy
**Path:** `topics/ch16_production_software/exercises/ex01_interchangeable_interfaces`

---

## Task Description

Pick a from-scratch model you built in this book, such as the Decision Tree from Chapter 10.
Write a thin wrapper class that gives your implementation and scikit-learn's equivalent the
same `fit`/`predict`/`score` interface. A single configuration parameter should switch between
the two.

The data are the 302 different patients in `data/raw/heart.csv` (the file has 1,025 rows,
but most are repeats), with 1 = disease. Chapter 7 explains the label coding.

---

## Learning Objectives

- Hide a choice of implementation behind one interface.
- Write code that uses a model without knowing which library made it.
- Make a score mean the same thing for both backends.

---

## Starter Guide

The data and the demonstration are provided. In `SwitchableTree` you write:

1. `__init__`: reject an unknown backend, then create the chosen tree with the same settings.
2. `fit`, `predict` and `score`: pass the calls on. Compute the accuracy yourself in `score`.

### Run Commands

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 16 --exercise 1 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 16 --exercise 1 --variant solution

# Run the tests (add -m "not slow" for the quick ones only)
python -m pytest topics/ch16_production_software/exercises/ex01_interchangeable_interfaces/test_ch16_ex01_interchangeable_interfaces.py -v
```

---

## Acceptance Criteria

The tests check that:

- `backend` decides whether the package's tree or scikit-learn's does the work;
- the wrapper gives exactly the predictions of the model inside it;
- the two backends agree on at least 90% of the test patients;
- labels given as a column of shape `(n, 1)` are scored correctly;
- an unknown backend raises `ValueError`.

---

## Common Pitfalls

- Putting `if backend == ...` in every method. Decide once, in `__init__`.
- Giving the two trees different settings and then comparing them.
- Expecting identical trees. When two splits are equally good, each library breaks the tie in its own way.

---

## Further Exploration

- Add a third backend, for example a model that always predicts the most common class.
- Read the settings from a YAML file, as Exercise 16.4 does.
