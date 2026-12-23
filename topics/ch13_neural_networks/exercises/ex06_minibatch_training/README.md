# Exercise 6: Mini-Batch Training

**Chapter:** 13 - Neural Networks
**Difficulty:** Hard
**Path:** `topics/ch13_neural_networks/exercises/ex06_minibatch_training`

---

## Task Description

Implement mini-batch gradient descent for this network. Each iteration should train on a
random subset of the data instead of the full training set. Compare training speed and final
performance with full-batch training.

The data is the "unique rows" split of the chapter: the 302 different patients in
`data/raw/heart.csv`, 241 for training and 61 for testing, with 1 = disease (see Chapter 7
for the label coding).

---

## Learning Objectives

- Draw mini-batches so that every row is used once per epoch.
- Tell epochs, updates and seconds apart when comparing training speed.
- See how the batch size changes the loss, the time and the test accuracy.

---

## Starter Guide

`../ch13_network.py` provides the chapter's `NeuralNetwork` and the data split `load_heart_split`. The TODOs:

1. `minibatches`: one shuffle per epoch, cut into slices.
2. `MiniBatchNetwork.fit`: one `step` per batch.
3. Report updates, seconds and the first epoch with a loss below 0.1 for each batch size.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 13 --exercise 6 --variant starter
python scripts/run_exercise.py --chapter 13 --exercise 6 --variant solution
python -m pytest topics/ch13_neural_networks/exercises/ex06_minibatch_training/test_ch13_ex06_minibatch_training.py -v
```

---

## Acceptance Criteria

The tests check that:

- the batches of one epoch contain every row exactly once and the last batch may be smaller;
- every epoch gets a new order, and a batch size below 1 raises `ValueError`;
- a batch as large as the data gives the chapter's full-batch losses;
- after the same number of epochs, batches of 32 have less than half the full-batch loss.

What the solution prints for `[13, 16, 8, 1]`, learning rate 0.1:

| batch | epochs | updates | final loss | train | test | loss < 0.1 at epoch |
|---|---|---|---|---|---|---|
| full | 300 | 300 | 0.2512 | 0.9046 | 0.7869 | not reached |
| 64 | 300 | 1200 | 0.0445 | 0.9959 | 0.8033 | 219 |
| 32 | 300 | 2400 | 0.0058 | 1.0000 | 0.7869 | 112 |
| 8 | 300 | 9300 | 0.0005 | 1.0000 | 0.7213 | 37 |
| full | 2000 | 2000 | 0.0096 | 1.0000 | 0.7869 | 860 |

Smaller batches need fewer epochs, but each epoch takes longer because it makes more updates.
The solution prints the seconds as well; they depend on the machine. The lower training loss
does not buy test accuracy: on 241 patients it mostly means more overfitting. The solution
also writes `figures/generated/ch13_ex06_minibatch.png`.

---

## Common Pitfalls

- Shuffling `X` and `y` separately, which pairs patients with the wrong labels. Shuffle indices.
- Comparing epochs only: an epoch with batches of 8 makes 31 updates, a full-batch epoch makes one.
- Forgetting the last, smaller batch, or averaging its gradient over the full batch size.

---

## Further Exploration

- Lower the learning rate as the batch gets smaller. Does batch 8 still overfit as fast?
- Repeat on all 1,025 rows, where a full batch costs more.
