# Exercise 4: Overfitting Point

**Chapter:** 13 - Neural Networks
**Difficulty:** Medium
**Path:** `topics/ch13_neural_networks/exercises/ex04_overfitting_point`

---

## Task Description

Start from the unique rows. Hold out 20% of the training rows as a validation set. Plot the
training accuracy and the validation accuracy over epochs, along with the loss. Find the
epoch where validation accuracy peaks while training accuracy keeps rising. Past that epoch
the network overfits. Then report the test accuracy once, for that epoch. Chapter 15 explains
why the test set must not choose the epoch.

The 302 different patients in `data/raw/heart.csv` give 192 training, 49 validation and 61 test
rows, with 1 = disease (see Chapter 7 for the label coding).

---

## Learning Objectives

- Split data into three parts and give each part one job.
- Record learning curves on training and validation rows.
- Stop training at the right epoch and keep that network.

---

## Starter Guide

`../ch13_network.py` provides the chapter's `NeuralNetwork` (one `step` is one update) and
`load_unique_rows`. The TODOs:

1. `load_three_way_split`: two stratified splits, scaled with the training rows.
2. `train_with_history`: record loss and accuracy after every epoch and keep a copy of the best weights.
3. `find_peak_epoch`.
4. Plot the four curves.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 13 --exercise 4 --variant starter
python scripts/run_exercise.py --chapter 13 --exercise 4 --variant solution
python -m pytest topics/ch13_neural_networks/exercises/ex04_overfitting_point/test_ch13_ex04_overfitting_point.py -v
```

---

## Acceptance Criteria

The tests check that:

- the three parts have 192, 49 and 61 rows and share no patient;
- after the peak the training accuracy still rises to 1.000 while the validation accuracy falls;
- the network that is scored on the test rows has the weights of the peak epoch;
- in a tie the first epoch wins.

What the solution prints for `[13, 16, 8, 1]`, learning rate 0.1:

| epoch | training loss | validation loss | training accuracy | validation accuracy |
|---|---|---|---|---|
| 183 | 0.2612 | 0.5677 | 0.8906 | 0.6939 |
| 276 | 0.2066 | 0.5958 | 0.9427 | 0.7755 |
| 1000 | 0.0229 | 1.5262 | 1.0000 | 0.6735 |
| 2000 | 0.0048 | 2.2569 | 1.0000 | 0.6735 |

Validation accuracy peaks at epoch 276, with a test accuracy of 0.7869. The validation loss
is lowest earlier, at epoch 183. With 49 validation rows one patient is worth 0.02, so the
accuracy curve is a staircase and its peak is less certain than the lowest loss. The solution
also writes `figures/generated/ch13_ex04_overfitting_point.png`.

---

## Common Pitfalls

- Looking at the test accuracy of several epochs and reporting the best one.
- Storing `net.weights` without copying the arrays. The updates change them in place.
- Scaling before splitting, which lets validation and test rows into the mean.

---

## Further Exploration

- Choose the epoch by the lowest validation loss instead and compare the test accuracy.
- Repeat with other seeds. How much does the peak epoch move?
