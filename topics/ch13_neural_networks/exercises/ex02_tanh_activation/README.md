# Exercise 2: Tanh Activation

**Chapter:** 13 - Neural Networks
**Difficulty:** Easy
**Path:** `topics/ch13_neural_networks/exercises/ex02_tanh_activation`

---

## Task Description

Replace ReLU with tanh in the hidden layers. The function is
`tanh(z) = (e^z - e^-z) / (e^z + e^-z)` and its derivative is `1 - tanh(z)^2`. Retrain the
network and compare its convergence speed and final accuracy with the ReLU version.

The data is the "unique rows" split of the chapter: the 302 different patients in
`data/raw/heart.csv`, 241 for training and 61 for testing, with 1 = disease (see Chapter 7
for the label coding).

---

## Learning Objectives

- Implement an activation function and its derivative without overflow.
- Know which two places of the code depend on the hidden activation.
- Measure convergence speed as the first epoch below a fixed loss.

---

## Starter Guide

`../ch13_network.py` provides the chapter's `NeuralNetwork`, its gradient check
`largest_error` and the data split `load_heart_split`. The TODOs:

1. `tanh`, in a form that does not overflow.
2. `tanh_derivative`. `TanhNetwork` already uses both functions.
3. `epochs_to_threshold`.
4. `compare_activations`: train both networks from the same start.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 13 --exercise 2 --variant starter
python scripts/run_exercise.py --chapter 13 --exercise 2 --variant solution
python -m pytest topics/ch13_neural_networks/exercises/ex02_tanh_activation/test_ch13_ex02_tanh_activation.py -v
```

---

## Acceptance Criteria

The tests check that:

- `tanh` agrees with `np.tanh` within 1e-12, also at z = 800 and z = -800;
- the gradient check of `TanhNetwork` stays below 1e-7;
- both networks start from the same weights and both reach a similar accuracy;
- ReLU passes each loss threshold first, but not by more than 50%.

What the solution prints for `[13, 16, 8, 1]`, learning rate 0.1, 2000 epochs:

| hidden | final loss | train | test | loss < 0.3 at epoch | loss < 0.1 at epoch | test, mean of 5 splits |
|---|---|---|---|---|---|---|
| ReLU | 0.0096 | 1.0000 | 0.7869 | 183 | 861 | 0.7705 |
| tanh | 0.0349 | 0.9917 | 0.7869 | 214 | 1001 | 0.7967 |

ReLU converges about 15% faster here. The test accuracies do not separate the two. The
solution also writes `figures/generated/ch13_ex02_relu_vs_tanh.png`.

---

## Common Pitfalls

- Changing the forward pass but leaving ReLU's derivative in the backward pass. Training still runs, only badly; the gradient check finds it.
- Replacing the output sigmoid too. The output has to stay a probability.
- Passing `tanh(z)` instead of `z` to a function that computes `1 - tanh(z)^2`.

---

## Further Exploration

- He initialization is made for ReLU. Try `sqrt(1 / n_in)` with tanh.
- Train a network with five hidden layers with each activation and compare the size of the first layer's gradient.
