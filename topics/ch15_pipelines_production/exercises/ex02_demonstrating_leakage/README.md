# Exercise 15.2: Demonstrating Leakage

**Chapter:** 15 - Pipelines and Production
**Difficulty:** Easy
**Path:** `topics/ch15_pipelines_production/exercises/ex02_demonstrating_leakage`

---

## Task Description

Introduce a leakage bug on purpose: fit the scaler on the full dataset before you split it into
train and test. In the chapter this changed nothing for logistic regression. Repeat the
experiment over 20 splits with `KernelSVM` (`kernel='rbf'`, `C=1.0`, `gamma=0.1`,
`random_state=42`). Before you run it, write down how large a difference you expect. Does the
average accuracy move? Is the leaked version always the higher one? Explain what you find.

The data are the 302 different patients in `data/raw/heart.csv` (the file has 1,025 rows,
but most are repeats), with 1 = disease. Chapter 7 explains the label coding.

---

## Learning Objectives

- Measure a leak over many splits, because one split cannot answer the question.
- Keep the splits identical, so only the rows the scaler sees differ.
- Tell leaks that never look at the labels from leaks that do.

---

## Starter Guide

The data and the model are provided. You write:

1. `EXPECTED_DIFFERENCE`: your guess, before you run anything.
2. `correct_accuracy`: split, then fit a scaler and SVM pipeline on the training rows.
3. `leaky_accuracy`: the bug. Fit the scaler on all rows, then split.
4. `compare_over_splits`: both versions for seeds 0 to 19.

### Run Commands

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 15 --exercise 2 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 15 --exercise 2 --variant solution

# Run the tests (add -m "not slow" for the quick ones only)
python -m pytest topics/ch15_pipelines_production/exercises/ex02_demonstrating_leakage/test_ch15_ex02_demonstrating_leakage.py -v
```

The 40 SVM fits take about half a minute. In our run the averages were 0.8267 (correct) and
0.8292 (leaky): the leaked version was higher on 3 splits, lower on 1 and equal on 16.

---

## Acceptance Criteria

The tests check that:

- the correct scaler holds the training means and the leaky one the means of all rows;
- the average accuracy moves by less than one test patient;
- over 20 splits the leaked version is higher on some and lower on others (slow test);
- the two versions agree when both scalers learn the same numbers.

---

## Common Pitfalls

- Using different seeds for the two versions. You would then measure the split and not the leak.
- Forgetting to drop the repeated rows. That is a much larger leak, and it hides this one.
- Concluding from a small difference that the order does not matter.

---

## Further Exploration

- Repeat with `gamma=1.0` or with 30 training patients. When does the leak become visible?
- Leak a feature selection step instead, as the chapter does, with the SVM.
