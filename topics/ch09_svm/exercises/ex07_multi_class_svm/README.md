# Exercise 7: Multi-class SVM (repository extra)

**Chapter:** 9 - Support Vector Machines  
**Difficulty:** Hard  
**Path:** `topics/ch09_svm/exercises/ex07_multi_class_svm`

---

## Task Description

This exercise is not in the chapter; it exists only in the repository. An SVM separates
two classes. Build a multi-class classifier from binary SVMs in two ways and compare
them on Iris:

- **One-vs-rest:** one model per class against all others; the largest decision score wins.
- **One-vs-one:** one model per pair of classes; the majority vote wins.

---

## Learning Objectives

- Reduce a multi-class problem to binary problems in two ways.
- Handle ties and regions that no binary model claims.
- Compare the number of models and their training sizes.

---

## Starter Guide

`load_iris_split()` and the class outlines are provided. The TODOs are:

1. `OvRSVM.fit` and `OvRSVM.predict`.
2. `OvOSVM.fit` and `OvOSVM.predict`, including a rule for ties.

### Run Commands

```bash
# Run starter
python scripts/run_exercise.py --chapter 9 --exercise 7 --variant starter

# Run solution
python scripts/run_exercise.py --chapter 9 --exercise 7 --variant solution

# Run tests
python -m pytest topics/ch09_svm/exercises/ex07_multi_class_svm/test_ch09_ex07_multi_class_svm.py -v
```

---

## Acceptance Criteria

- Both strategies reach at least 0.9 test accuracy on Iris (the solution prints 0.911 and 0.933, one flower apart).
- One-vs-one agrees with scikit-learn's `SVC` on at least 95% of the test flowers.
- Four classes give 4 one-vs-rest and 6 one-vs-one models, and string labels work.
- With two classes, one-vs-one gives the same predictions as a single `KernelSVM`.
- The figure `figures/generated/multiclass_svm_comparison.png` is written.

---

## Common Pitfalls

- Taking the first one-vs-rest model that answers "yes" instead of the largest score.
- Training a one-vs-one model on all rows instead of the rows of its two classes.
- Letting `argmax` settle tied votes: it always favors the lowest class index.

---

## Further Exploration

- Compare both strategies on `load_digits`, where one-vs-one needs 45 models.
- Tune `C` and `gamma` per strategy with cross-validation.
