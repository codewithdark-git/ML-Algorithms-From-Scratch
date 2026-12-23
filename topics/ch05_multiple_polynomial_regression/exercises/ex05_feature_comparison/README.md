# Exercise 5: Feature Comparison on Heart Data

**Chapter:** 5 - Multiple and Polynomial Regression  
**Difficulty:** Medium  
**Path:** `topics/ch05_multiple_polynomial_regression/exercises/ex05_feature_comparison`

## Task Description

On the heart disease dataset, compare three models: age only, age and `trestbps`, and all three
features (age, `trestbps`, `thalach`). Report R^2 for each. Does adding features always improve
performance? Explain why or why not.

As in the chapter, the target is the cholesterol level (`chol`). The disease label is not used.

## Learning Objectives

- Compare nested regression models on real data
- Explain why training R^2 cannot fall when a feature is added
- Measure whether a feature helps on patients the model has not seen

## Starter Guide

`starter.py` runs from the start. It prints what it has and stops at the first unfinished step.
Provided: loading `data/raw/heart.csv`, removing repeated patients, and selecting columns. You write:

1. `training_fit`: training R^2 and standardized coefficients
2. `cross_validated_r2`: R^2 of held-out predictions

Reuse the classes in `ml_from_scratch` that the starter imports.

### Run Commands

Run these from the repository root.

```bash
python scripts/run_exercise.py --chapter 5 --exercise 5 --variant starter
python scripts/run_exercise.py --chapter 5 --exercise 5 --variant solution
python -m pytest topics/ch05_multiple_polynomial_regression/exercises/ex05_feature_comparison/test_ch05_ex05_feature_comparison.py -v
```

The tests check `solution.py` and that the unfinished starter runs.

## Acceptance Criteria

- [ ] Training R^2 is 0.0483, 0.0534 and 0.0575
- [ ] The full model has standardized coefficients of about 11.8, 3.5 and 3.6, as in the chapter
- [ ] Cross-validated R^2 on the 302 unique patients is about 0.028, 0.024 and 0.024: the extra features do not help

## Common Pitfalls

- Answering from training R^2 alone
- Cross-validating on all 1,025 rows. They repeat 302 patients, so copies of held-out patients would be in the training folds
- Reading "R^2 went up" as "the model is good": all three explain about 6% of the variation or less

## Further Exploration

Optional:

- Add `sex` or `oldpeak`. Does held-out R^2 rise?
- Cross-validate on the repeated rows and see how the score is inflated
