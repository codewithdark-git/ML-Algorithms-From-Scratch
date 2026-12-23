# Exercise 4: Depth and Width Sweep

**Chapter:** 14 - Physics-Informed Neural Networks
**Difficulty:** Medium
**Path:** `topics/ch14_pinn/exercises/ex04_depth_width_sweep`

---

## Task Description

Try different network depths and widths for the chapter's Poisson PINN, such as
[1, 5, 1], [1, 20, 20, 20, 1] and others. How do the final physics residual and the
match to the exact solution change? With slow numerical-gradient training, is there a
point where more layers stop helping, or even hurt?

The solution trains six architectures with the same seed, data, learning rate (0.005)
and budget (1500 epochs), and times one call of the chapter's `numerical_gradient`
per network to show what numerical-gradient training would cost.

---

## Learning Objectives

- Count the parameters of a fully connected network from its layer sizes.
- Compare architectures fairly (same data, seed and training budget).
- Relate numerical-gradient cost to parameter count (two loss evaluations per
  parameter per epoch).
- Spot diminishing returns: deeper or wider is not automatically better.

---

## Starter Guide

`starter.py` provides the chapter's PINN code and the list of architectures. The TODOs:

1. `count_parameters(layer_sizes)`.
2. `train_architecture`: time one `numerical_gradient` call, then train with the fast
   backprop loop and record MSE, physics loss and timings.
3. `sweep`: run every architecture.

---

## Acceptance Criteria

The tests check that:

- `count_parameters` matches the number of entries in `SimpleNN`'s weights and biases;
- the chapter's [1, 8, 1] network, with its 25 parameters, reproduces the MSE of 7.1e-5;
- four hidden layers of 10 units do more than 10x worse under the same budget;
- one numerical-gradient epoch gets more expensive as the parameter count grows.

What the solution prints with seed 42, 1500 epochs and lr 0.005 (seconds depend on the
machine):

| network | parameters | MSE | physics loss | one numerical-gradient epoch |
|---|---|---|---|---|
| [1, 5, 1] | 16 | 1.3e-4 | 0.016 | 0.02 s |
| [1, 8, 1] | 25 | 7.1e-5 | 0.024 | 0.02 s |
| [1, 20, 1] | 61 | 1.7e-4 | 0.050 | 0.05 s |
| [1, 10, 10, 1] | 141 | 3.1e-4 | 0.014 | 0.15 s |
| [1, 20, 20, 20, 1] | 901 | 1.3e-3 | 0.022 | 1.4 s |
| [1, 10, 10, 10, 10, 1] | 361 | 1.2e-2 | 0.121 | 0.9 s |

More layers do not help here, and 1500 numerical-gradient epochs of the 901-parameter
network would take over half an hour. The order of the small networks changes with the seed.
Over the seeds 42, 0, 1 and 2, the MSE of [1, 8, 1] stays between 6e-5 and 1.2e-4, while
[1, 10, 10, 10, 10, 1] ranges from 5e-7 to 1.2e-2.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 14 --exercise 4 --variant starter
python scripts/run_exercise.py --chapter 14 --exercise 4 --variant solution
python -m pytest topics/ch14_pinn/exercises/ex04_depth_width_sweep/test_ch14_ex04_depth_width_sweep.py -v
```

---

## Common Pitfalls

- Using different seeds or collocation points per architecture, which mixes up
  architecture effects with data effects.
- Reading timing numbers from a busy machine as exact; compare ratios, not seconds.
- Assuming a deeper network needs the same learning rate: deep narrow tanh networks
  train more slowly with plain gradient descent.

---

## Further Exploration

- Give each network the same wall-clock budget instead of the same number of epochs.
- Repeat the sweep over several seeds and plot MSE against parameter count.
