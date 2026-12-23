# Exercise 6: Automatic Differentiation

**Chapter:** 14 - Physics-Informed Neural Networks
**Difficulty:** Hard
**Path:** `topics/ch14_pinn/exercises/ex06_autodiff`

---

## Task Description

Automatic differentiation computes exact derivatives by applying the chain rule
through a computational graph instead of approximating them numerically. With
PyTorch (or JAX), reimplement the chapter's Poisson PINN using autodiff for both the
physics derivative u'' and the weight gradients, then compare its training speed
with the finite-difference NumPy version.

The solution times three methods on the chapter's [1, 8, 1] network and on a larger
[1, 20, 20, 20, 1], with the same data and initial weights: the chapter's `numerical_gradient` training (a few epochs, then
extrapolated), NumPy with backpropagated weight gradients, and PyTorch autograd.

---

## Learning Objectives

- Compute u'' of a network exactly with two calls of `torch.autograd.grad`
  (`create_graph=True`) and check it against the finite-difference estimate.
- Build a training loop where the loss contains derivatives of the network output.
- Measure and explain why numerical weight gradients scale with the parameter count
  while reverse-mode autodiff costs a small multiple of one forward pass.
- Keep heavy optional dependencies optional (guarded import, clear error message).

---

## Starter Guide

`starter.py` provides the chapter's NumPy network, losses, `numerical_gradient` and
`train_pinn`, plus a guarded `import torch`. The TODOs:

1. `train_numpy_numerical` and `train_numpy_backprop`: time both NumPy methods.
2. `torch_model_from_numpy`: copy the NumPy weights into a float64 torch model.
3. `torch_second_derivative`: u'' by autograd.
4. `train_torch_autodiff`: SGD on data + physics loss.
5. `compare_training_speed`: collect the timings, skipping torch if it is missing.

Requires the optional dependency for the torch part: `pip install -e '.[pinn]'`.

---

## Acceptance Criteria

- Backpropagated NumPy gradients match `numerical_gradient` within 1%.
- One numerical-gradient epoch of a [1, 10, 10, 1] network is more than 10x slower than a
  backprop epoch.
- With `torch` unavailable, `torch_available()` is False, `train_torch_autodiff`
  raises `ImportError` and the comparison contains only the two NumPy methods.
- (torch) The torch model reproduces the NumPy output within 1e-12, and the autograd
  u'' agrees with the finite-difference u'' within 1e-3.
- (torch) After 300 epochs from the same start, torch and NumPy physics losses agree
  within 1%, and the torch physics loss has dropped more than 10x.
- `main()`: on [1, 8, 1] both backprop versions reach the chapter's MSE of 7.1e-5.

Timings of one run (they depend on the machine; compare them only with each other):

| method | [1, 8, 1], 25 parameters | [1, 20, 20, 20, 1], 901 parameters |
|---|---|---|
| NumPy, numerical gradient | 11 ms/epoch | 1043 ms/epoch |
| NumPy, backpropagation | 0.28 ms/epoch | 0.78 ms/epoch |
| PyTorch, autodiff | 4.8 ms/epoch | 8.0 ms/epoch |

On the chapter's tiny network autodiff is only about twice as fast as the numerical gradient,
because PyTorch spends its time on the overhead of each operation. With 901 parameters it is
about 130 times faster. Hand-written backpropagation is faster still, but it has to be derived
again for every new equation.

Torch tests are skipped automatically (`pytest.importorskip`) when torch is missing.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 14 --exercise 6 --variant starter
python scripts/run_exercise.py --chapter 14 --exercise 6 --variant solution
python -m pytest topics/ch14_pinn/exercises/ex06_autodiff/test_ch14_ex06_autodiff.py -v
```

---

## Common Pitfalls

- Forgetting `create_graph=True` on the first `autograd.grad` call: u'' then has no
  graph and the physics loss cannot be backpropagated to the weights.
- Mixing float32 (torch default) and float64 (NumPy): results and timings stop being
  comparable. The solution builds the torch model in float64.
- Timing the full 1500-epoch numerical-gradient run: it takes minutes. Time a few
  epochs and extrapolate.
- Comparing speeds with torch using many threads on a tiny network; the solution
  pins one thread.

---

## Further Exploration

- Repeat the timing for [1, 50, 50, 1] or a batch of 1000 collocation points, where
  autodiff overhead is amortised.
- Rewrite the torch version in JAX with `jax.grad` and `jax.jit`.
