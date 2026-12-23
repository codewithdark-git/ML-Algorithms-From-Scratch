# Exercise 5: Regression Output

**Chapter:** 13 - Neural Networks
**Difficulty:** Hard
**Path:** `topics/ch13_neural_networks/exercises/ex05_regression_output`

---

## Task Description

Modify the network to solve a regression problem instead of a classification problem. Make the
output layer linear (the identity activation) instead of sigmoid. Replace binary
cross-entropy with mean squared error as the loss. Test the result on a simple regression
dataset.

The dataset is `y = 3 sin(2x) + 0.5x + noise` with 400 points on [-3, 3] and noise of standard
deviation 0.3. The network is `[1, 32, 32, 1]`.

---

## Learning Objectives

- Derive the output error for a new loss and output activation.
- See that the rest of backpropagation does not change.
- Standardize a target and map the predictions back.

---

## Starter Guide

`../ch13_network.py` provides the chapter's `NeuralNetwork` and its gradient check
`largest_error`. The TODOs:

1. `output_activation`: the identity.
2. `loss`: the mean squared error.
3. `output_error`: the derivative of one row's squared error.
4. `run_experiment`: train, map the predictions back, compute R^2 and MSE, and compare with a straight line.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 13 --exercise 5 --variant starter
python scripts/run_exercise.py --chapter 13 --exercise 5 --variant solution
python -m pytest topics/ch13_neural_networks/exercises/ex05_regression_output/test_ch13_ex05_regression_output.py -v
```

---

## Acceptance Criteria

The tests check that:

- the gradient check stays below 1e-7;
- a network without hidden layers finds the least-squares coefficients within 1e-6;
- the test R^2 is above 0.93 and the straight line stays below 0.2;
- the predictions leave [0, 1], the range of a sigmoid.

What the solution prints (learning rate 0.05, 5000 epochs, 100 test points):

| model | test R^2 | test MSE |
|---|---|---|
| our network | 0.9630 | 0.1354 |
| the maintained `MLPRegressor` | 0.9358 | 0.2345 |
| straight line | -0.0021 | 3.6630 |

The noise has variance 0.09, so an MSE near that value is as good as it gets. The solution
also writes `figures/generated/ch13_ex05_regression_fit.png`.

---

## Common Pitfalls

- Dropping the factor 2. The loss and its gradient then disagree, and the gradient check reports it.
- Dividing by the number of rows in `output_error`; `backward` already does that.
- Comparing errors on the standardized scale with errors on the original scale.

---

## Further Exploration

- Use the diabetes data from scikit-learn. Does the network beat linear regression there?
- Replace the squared error with the absolute error.
