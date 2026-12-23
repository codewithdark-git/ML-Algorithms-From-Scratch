# Exercise 3.4: Scaling Experiment

**Chapter:** 3 - Gradient Descent
**Difficulty:** Medium
**Path:** `topics/ch03_gradient_descent/exercises/ex04_scaling_experiment`

---

## Task Description

Time all three variants on data sets of 100, 1,000, 10,000 and 100,000 examples. For each
method, plot the time it takes to reach a fixed cost threshold against data set size on a
log-log scale. Which variant scales best? Does the answer change with the threshold?

---

## Learning Objectives

- Time an algorithm up to a target instead of for a fixed number of iterations.
- Separate the number of updates needed from the cost of one update.
- Read a scaling exponent from the slope of a log-log plot.
- Explain why a tight threshold changes the ranking.

---

## Starter Guide

`starter.py` provides `make_data`, `cost`, `optimal_cost` and the settings: thresholds of
`J* + 0.1` (loose) and `J* + 0.0005` (tight), where `J*` is the lowest possible cost of the
data set. You write:

1. `time_to_cost`: run gradient descent with a given batch size and return the seconds and
   the updates until the full-data cost is at most the target. Check the cost during the
   epoch and stop the clock while you check.
2. `run_experiment`: the median time for every size, threshold and method.
3. `scaling_exponent`: the slope of log(time) against log(size).
4. `plot_results`: one log-log panel per threshold, saved to
   `figures/generated/scaling_experiment.png`.

### Run Commands

Run these from the repository root.

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 3 --exercise 4 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 3 --exercise 4 --variant solution

# Run the tests (they check solution.py)
python -m pytest topics/ch03_gradient_descent/exercises/ex04_scaling_experiment/test_ch03_ex04_scaling_experiment.py -v
```

---

## Acceptance Criteria

The tests check that:

- the update count for batch descent agrees with the cost history of
  `ml_from_scratch.batch_gradient_descent`, within the 5% spacing of the checks;
- the update count changes by less than 40% between 1,000 and 20,000 examples for every
  method, so SGD needs only a fraction of an epoch;
- at the tight threshold, batch and mini-batch descent arrive and SGD at rate 0.01 does
  not;
- a target already met needs 0 updates, and an unreachable one gives `nan`;
- `scaling_exponent` recovers a known power law and skips `nan`.

No test compares wall times, because they depend on the machine.

In our run the loose threshold took batch descent 3 ms on 100 examples and 877 ms on
100,000. SGD took 5 ms and 15 ms, and mini-batch descent 8 ms and 15 ms. At the tight
threshold SGD never arrived for 1,000 examples or more. Your times will differ; the update
counts will not. The solution takes about half a minute.

---

## Common Pitfalls

- Timing whole epochs. One epoch over 100,000 examples is far more work than SGD needs to
  pass a loose threshold.
- Leaving the cost checks inside the measured time. Each one reads the whole data set, which
  hides the advantage of SGD.
- Using the running cost of an epoch as the threshold. It mixes old and new weights.
- Expecting a slope of exactly 1 for batch descent. On small data sets the fixed cost of a
  NumPy call dominates.

---

## Further Exploration

- Add the decay of Exercise 3.3 to SGD. Does it reach the tight threshold?
- Sweep the batch size from 1 to 4,096 on 100,000 examples and find the fastest.
- Give each method its own best learning rate. Does the ranking change?
