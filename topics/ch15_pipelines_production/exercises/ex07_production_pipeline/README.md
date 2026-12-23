# Exercise 15.7: Production Pipeline

**Chapter:** 15 - Pipelines and Production
**Difficulty:** Hard (repository extra)
**Path:** `topics/ch15_pipelines_production/exercises/ex07_production_pipeline`

---

## Task Description

This exercise is not in the book. Join the pieces of the chapter in one `ProductionPipeline`
class: imputer, scaler, model, cross-validation and test metrics. It should also

- store a few facts about the training run (date, settings, rows, features, score), so you can
  tell later how the model was made;
- refuse input with the wrong columns, with a clear error;
- save itself to a file and load again.

The data are the 302 different patients in `data/raw/heart.csv` (the file has 1,025 rows,
but most are repeats), with 1 = disease. Chapter 7 explains the label coding. The split
is the chapter's.

---

## Learning Objectives

- Put a workflow behind a small interface: `fit`, `evaluate`, `predict`, `save`, `load`.
- Decide which facts about a model must travel with it.
- Check input at the border, before it reaches the model.

---

## Starter Guide

The data and the inner pipeline (`_build`) are provided. You write `fit`, `predict`,
`evaluate`, `save` and `load`, in that order. `ModelSerializer` from the package does the file
handling.

### Run Commands

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 15 --exercise 7 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 15 --exercise 7 --variant solution

# Run the tests (add -m "not slow" for the quick ones only)
python -m pytest topics/ch15_pipelines_production/exercises/ex07_production_pipeline/test_ch15_ex07_production_pipeline.py -v
```

The solution writes `build/ch15_ex07/heart_pipeline.pkl`; `build/` is ignored by git.

---

## Acceptance Criteria

The tests check that:

- the test metrics are the chapter's: 52 of 60 correct, confusion matrix `[[23, 0], [8, 29]]`;
- the metadata hold the number of rows, class counts, feature names and cross-validation score;
- a saved and loaded pipeline gives identical probabilities;
- a missing value gives the same result as the training mean in its place;
- a missing column, an infinite value or an unfitted pipeline raises a clear error;
- the model object you pass in stays unfitted.

---

## Common Pitfalls

- Saving the model without the imputer and scaler. New rows would then reach it unscaled.
- Loading a pickle file from a source you do not trust: loading can run code.
- Fitting the object the caller passed in instead of a copy.

---

## Further Exploration

- Store the range of each feature in the training rows and warn when a new patient is outside it.
- Store the package version and refuse to load a file from another version.
