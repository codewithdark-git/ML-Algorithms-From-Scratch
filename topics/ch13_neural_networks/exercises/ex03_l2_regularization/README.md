# Exercise 3: L2 Regularization

**Chapter:** 13 - Neural Networks
**Difficulty:** Medium
**Path:** `topics/ch13_neural_networks/exercises/ex03_l2_regularization`

---

## Task Description

Add the L2 penalty `(lam / 2) * sum(w^2)` to the loss, where the sum runs over all the
weights but not the biases. The gradient of the penalty with respect to a weight `w` is
`lam * w`, so `lam * self.weights[i]` is added to `dW[i]` before the update. Train on the
unique rows, try several values of `lam` between 0.001 and 1, and watch how each one changes
the gap between training and test accuracy.

The data is the "unique rows" split of the chapter: the 302 different patients in
`data/raw/heart.csv`, 241 for training and 61 for testing, with 1 = disease (see Chapter 7
for the label coding).

---

## Learning Objectives

- Add a penalty to a loss and its gradient to the backward pass, consistently.
- Recognize overfitting, a good penalty and underfitting in one sweep.
- Explain why biases are left out of the penalty.

---

## Starter Guide

`../ch13_network.py` provides the chapter's `NeuralNetwork`, its gradient check
`largest_error` and the data split `load_heart_split`. The TODOs:

1. `weight_sum_of_squares`.
2. `loss`: the cross-entropy plus the penalty.
3. `backward`: the gradients plus `lam * w`.
4. `train_with_lambda`: train and score one network.
5. `sweep`: one network per `lam`.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 13 --exercise 3 --variant starter
python scripts/run_exercise.py --chapter 13 --exercise 3 --variant solution
python -m pytest topics/ch13_neural_networks/exercises/ex03_l2_regularization/test_ch13_ex03_l2_regularization.py -v
```

---

## Acceptance Criteria

The tests check that:

- the gradient check of the penalized network stays below 1e-7;
- the penalty changes the weight gradients by exactly `lam * w` and the bias gradients not at all;
- `lam = 0` gives the chapter's network;
- `lam = 0.03` cuts the gap by more than 0.08 and raises the test accuracy;
- `lam = 1` drives all weights to 0, and a negative `lam` raises `ValueError`.

What the solution prints for `[13, 16, 8, 1]`, learning rate 0.1, 2000 epochs:

| lambda | train | test | gap | sum of w^2 | test, mean of 3 splits |
|---|---|---|---|---|---|
| 0 | 1.0000 | 0.7869 | 0.2131 | 109.660 | 0.7978 |
| 0.001 | 1.0000 | 0.7869 | 0.2131 | 90.598 | 0.8033 |
| 0.003 | 1.0000 | 0.7705 | 0.2295 | 65.272 | 0.7978 |
| 0.01 | 0.9959 | 0.8033 | 0.1926 | 29.556 | 0.8033 |
| 0.03 | 0.9004 | 0.8361 | 0.0643 | 8.948 | 0.8634 |
| 0.1 | 0.8548 | 0.8033 | 0.0515 | 3.199 | 0.8306 |
| 0.3 and 1 | 0.5436 | 0.5410 | 0.0026 | 0.000 | 0.5410 |

From `lam = 0.3` on, the penalty wins completely: every weight goes to 0 and the network
predicts the majority class for everyone. A small gap alone is not a good sign. The solution
also writes `figures/generated/ch13_ex03_l2_sweep.png`.

---

## Common Pitfalls

- Dividing the penalty by the number of rows but not its gradient, or the other way round. The gradient check finds it.
- Penalizing the biases.
- Choosing `lam` by the test accuracy. This exercise only looks at the effect; to choose a value, use a validation set as in Exercise 4.

---

## Further Exploration

- Choose `lam` with cross-validation on the training rows, then report the test accuracy once.
- Compare the weights of the first layer for `lam = 0` and `lam = 0.03`.
