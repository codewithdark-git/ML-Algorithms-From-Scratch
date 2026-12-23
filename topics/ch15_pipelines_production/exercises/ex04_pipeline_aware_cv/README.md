# Exercise 15.4: Pipeline-Aware Cross-Validation

**Chapter:** 15 - Pipelines and Production
**Difficulty:** Medium
**Path:** `topics/ch15_pipelines_production/exercises/ex04_pipeline_aware_cv`

---

## Task Description

The end-to-end example passes a function that builds a new pipeline. Change
`k_fold_cross_validation` so it accepts a `Pipeline` object you have already built, and make a
fresh copy of it for each fold (for example with `copy.deepcopy`). Explain why reusing the
same fitted object across folds could carry information from earlier folds into later ones.

The first part runs on the chapter's 242 training patients (unique rows of
`data/raw/heart.csv`, 1 = disease). The second part uses synthetic data and a scaler that keeps
a running total, which makes the danger visible.

---

## Learning Objectives

- Copy an object so that fitting the copy leaves the original untouched.
- Name the kind of step for which reusing the object leaks: one whose `fit` does not start over.
- Show a leak directly, by looking at what a step has learned.

---

## Starter Guide

Fold indices, both datasets, the pipelines and `IncrementalScaler` are provided. You write:

1. `k_fold_cross_validation`: one `copy.deepcopy(pipeline)` per fold, fit, score.
2. `fold_scaler_means`: record what the scaler has seen in each fold, with and without copies.

### Run Commands

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 15 --exercise 4 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 15 --exercise 4 --variant solution

# Run the tests (add -m "not slow" for the quick ones only)
python -m pytest topics/ch15_pipelines_production/exercises/ex04_pipeline_aware_cv/test_ch15_ex04_pipeline_aware_cv.py -v
```

---

## Acceptance Criteria

The tests check that:

- on the heart data the five scores are the chapter's: 0.857, 0.816, 0.771, 0.833, 0.708;
- the scores equal those of newly built pipelines;
- the pipeline you passed in is still unfitted afterwards;
- with copies the scaler sees 80 rows per fold, without them 80, 160, 240, 320, 400;
- more folds than rows raises `ValueError`.

---

## Common Pitfalls

- `copy.copy` instead of `copy.deepcopy`: the steps inside would still be shared.
- Copying a pipeline that is already fitted. A deep copy keeps what it has learned.
- Concluding that reuse is always safe because `StandardScaler` starts over on every `fit`.

---

## Further Exploration

- Use `ml_from_scratch.clone` instead of `deepcopy`. What is different for a fitted pipeline?
- Find a scikit-learn estimator with a `warm_start` option and repeat the experiment.
