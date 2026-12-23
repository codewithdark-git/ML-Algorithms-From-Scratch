# Exercise 4.6: Scaling Crossover

**Chapter:** 4 - Linear Regression
**Difficulty:** Hard
**Path:** `topics/ch04_linear_regression/exercises/ex06_scaling_crossover`

---

## Task Description

Generate data sets of 100, 1,000, 10,000 and 100,000 examples with 10 features each. For each
size, time how long the Normal Equation and gradient descent each take to reach an R^2 of 0.90.
Plot time against data set size on a log-log plot. Does a crossover appear, where gradient
descent becomes faster? Use the chapter's tip box "Normal Equation vs Gradient Descent"
to explain why or why not.

---

## Learning Objectives

- Time an iterative method fairly: count the iterations first, then time exactly that many.
- Compare measured times with operation counts.
- Explain which quantity, rows or features, decides between the two methods.

---

## Starter Guide

`starter.py` provides `make_data` (standardized train and test sets whose best R^2 is about 0.96)
and `print_table`. You write:

1. `normal_equation` and `gradient_descent`: the two solvers.
2. `iterations_needed`: the first iteration with a test R^2 of at least 0.90.
3. `median_seconds` and `measure`: the timing.
4. `first_crossover`: the size from which gradient descent stays faster.
5. `plot_results`: the log-log plot, saved to `figures/generated/scaling_crossover.png`.

### Run Commands

Run these from the repository root.

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 4 --exercise 6 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 4 --exercise 6 --variant solution

# Run the tests (they check solution.py)
python -m pytest topics/ch04_linear_regression/exercises/ex06_scaling_crossover/test_ch04_ex06_scaling_crossover.py -v
```

---

## Acceptance Criteria

The tests check that:

- both solvers match `ml_from_scratch.LinearRegression`;
- `iterations_needed` returns the first iteration that reaches the target, and `None` when the
  target is out of reach;
- the iteration count is nearly the same for 1,000 and 20,000 examples;
- `measure` reports R^2 of at least 0.90 for both methods;
- `first_crossover` ignores an early win that does not last.

No test asserts where the crossover is, because that depends on the machine.

In our run there was no crossover with 10 features: the Normal Equation was 8 to 25 times
faster at every size, because both methods cost time proportional to the number of rows. With
5,000 examples and a growing number of features, gradient descent became faster between 400 and
1,000 features. Your times will differ.

---

## Common Pitfalls

- Writing `O(n^3)` without saying what `n` is. In the chapter `n` is the number of features;
  the number of rows `m` enters only linearly.
- Giving gradient descent a fixed 1,000 iterations. It needs about 20 here.
- Including the search for the iteration count in the measured time.
- Trusting one timing on a busy machine. Use the median, and look at the shape of the curves.

---

## Further Exploration

- Raise the target R^2 to 0.95. How many more iterations does gradient descent need?
- Make two features nearly equal. What happens to the iteration count?
- Time mini-batch gradient descent on 100,000 examples as a third method.
