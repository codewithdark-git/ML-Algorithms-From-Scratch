# Exercise 1: Architecture Sweep

**Chapter:** 13 - Neural Networks
**Difficulty:** Easy
**Path:** `topics/ch13_neural_networks/exercises/ex01_architecture_sweep`

---

## Task Description

Train the network on the unique rows with `layer_sizes` set to `[13, 4, 1]`, a tiny
network, and then to `[13, 64, 32, 16, 1]`, a much larger one. Compare the training loss
curves, training accuracy and test accuracy. As the network grows, what happens to the gap
between training and test accuracy?

The data is the "unique rows" split of the chapter: the 302 different patients in
`data/raw/heart.csv`, 241 for training and 61 for testing, with 1 = disease (see Chapter 7
for the label coding). The chapter's own `[13, 16, 8, 1]` is trained as well, for reference.

---

## Learning Objectives

- Count the parameters of a network from its layer sizes.
- Compare architectures fairly: same split, same learning rate, same number of epochs.
- Read overfitting from the gap between training and test accuracy.

---

## Starter Guide

`../ch13_network.py` provides the chapter's `NeuralNetwork`, its gradient check
`largest_error` and the data split `load_heart_split`. The TODOs:

1. `count_parameters`: weights plus biases.
2. `train_architecture`: train one network and return its accuracies, their gap and the loss curve.
3. `sweep`: run every architecture on one split.
4. Plot the loss curves and repeat the sweep on other splits.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 13 --exercise 1 --variant starter
python scripts/run_exercise.py --chapter 13 --exercise 1 --variant solution
python -m pytest topics/ch13_neural_networks/exercises/ex01_architecture_sweep/test_ch13_ex01_architecture_sweep.py -v
```

---

## Acceptance Criteria

The tests check that:

- the split has 241 + 61 patients and none of them is in both parts;
- `[13, 16, 8, 1]` reproduces the chapter's 1.000 training and 0.787 test accuracy;
- both larger networks reach a training accuracy of 1.000 and have a clearly larger gap;
- `count_parameters` matches the network.

What the solution prints (learning rate 0.1, 2000 epochs):

| network | parameters | final loss | train | test | gap | gap, mean of 5 splits |
|---|---|---|---|---|---|---|
| `[13, 4, 1]` | 61 | 0.2404 | 0.9129 | 0.8033 | 0.1096 | 0.1014 |
| `[13, 16, 8, 1]` | 369 | 0.0096 | 1.0000 | 0.7869 | 0.2131 | 0.2295 |
| `[13, 64, 32, 16, 1]` | 3521 | 0.0007 | 1.0000 | 0.7869 | 0.2131 | 0.2426 |

The gap doubles as soon as the network can memorize the training patients, and then grows
little. The solution also writes `figures/generated/ch13_ex01_loss_curves.png`.

---

## Common Pitfalls

- Using all 1,025 rows: copies of the test patients are then in the training set and the gap almost disappears.
- Ranking networks by one split: a single test patient is worth 0.016 of accuracy.
- Scaling with the mean and standard deviation of all rows instead of the training rows.

---

## Further Exploration

- Train `[13, 1]`, which is logistic regression. Is any hidden layer worth it on this data?
- Keep the parameter count near 370 and vary the depth.
