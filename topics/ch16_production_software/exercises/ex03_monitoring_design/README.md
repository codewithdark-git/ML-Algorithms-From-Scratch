# Exercise 16.3: Monitoring Design

**Chapter:** 16 - Production Software
**Difficulty:** Medium
**Path:** `topics/ch16_production_software/exercises/ex03_monitoring_design`

---

## Task Description

Design a monitoring system for the heart disease pipeline from Chapter 15. Work on paper; you do
not need to implement it. Which metrics would you track in production? What signal would tell
you the model needs retraining?

The solution gives a design as a table, and also writes it as a small class that it tries on
four simulated situations.

The data are the 302 different patients in `data/raw/heart.csv` (the file has 1,025 rows,
but most are repeats), with 1 = disease. Chapter 7 explains the label coding. The
simulated traffic draws from patients the model has not seen; the response times are invented.

---

## Learning Objectives

- List what can go wrong after release, and the earliest signal for each problem.
- Tell signals you know at once from signals that need the true diagnosis.
- Separate "investigate" from "retrain".

---

## Starter Guide

Fill in two things in `starter.py`:

1. `DESIGN`: at least one signal each for the inputs, the outputs, the accuracy and the
   response time, with a limit and an action.
2. `RETRAINING_RULE`: what tells you to retrain, and what does not.

`review` lists what is still missing. It checks the form and not the quality of your ideas.

### Run Commands

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 16 --exercise 3 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 16 --exercise 3 --variant solution

# Run the tests (add -m "not slow" for the quick ones only)
python -m pytest topics/ch16_production_software/exercises/ex03_monitoring_design/test_ch16_ex03_monitoring_design.py -v
```

---

## Acceptance Criteria

The tests check that:

- the design covers inputs, missing values, outputs, accuracy and response time, each with a limit and an action;
- ten windows of normal traffic raise no alarm;
- a cholesterol test that reads 80 mg/dL too high is reported as a shift of `chol`;
- a changed disease pattern shows only in the accuracy, and two bad windows in a row ask for retraining;
- a slow server never asks for retraining;
- windows without diagnoses, or with an empty column, are handled.

---

## Common Pitfalls

- Using the training accuracy as the reference. It is too high, so you would see a "drop" on the first day.
- Relying on accuracy alone. The true diagnosis can arrive weeks later.
- Retraining after every input alarm. A wrong unit has to be fixed at its source.

---

## Further Exploration

- Track recall as well as accuracy. How many sick patients does a window need for a stable value?
- A change of spread leaves the mean alone, so this design misses it. Add a signal for it.
