# Exercise 6: Correlated Features and Elastic Net

**Chapter:** 6 - Regularized Regression  
**Difficulty:** Hard  
**Path:** `topics/ch06_regularized_regression/exercises/ex06_correlated_features_elastic_net`

## Task Description

Generate data where features come in correlated pairs: x2 is close to x1, x4 is close to x3, and so on
(duplicate each feature and add small noise). Fit Lasso and observe that it tends to pick one
feature from each pair arbitrarily. Then fit Elastic Net with `l1_ratio=0.5` and observe that it
tends to keep or drop each pair together. Plot the coefficients from both models and explain the
difference.

The solution also fits Ridge and two more values of `l1_ratio` for comparison.

### Notation

`ElasticNetRegression` minimizes
`||Xw - y||^2 / (2m) + alpha * l1_ratio * ||w||_1 + 0.5 * alpha * (1 - l1_ratio) * ||w||^2`.

## Learning Objectives

- See why Lasso is unstable when features are nearly equal
- Explain how the L2 part makes correlated features share weight
- Compare penalties at equal L1 strength

## Starter Guide

`starter.py` runs from the start. It prints what it has and stops at the first unfinished step.
Provided: the data, the repeated experiment on fresh datasets and the plot. You write:

1. `fit_models`: Ridge, Lasso and one Elastic Net per `l1_ratio`
2. `pair_balance`: how evenly each pair shares its weight
3. An explanation of why the L2 part prefers an even split

Reuse the classes in `ml_from_scratch` that the starter imports.

### Run Commands

Run these from the repository root.

```bash
python scripts/run_exercise.py --chapter 6 --exercise 6 --variant starter
python scripts/run_exercise.py --chapter 6 --exercise 6 --variant solution
python -m pytest topics/ch06_regularized_regression/exercises/ex06_correlated_features_elastic_net/test_ch06_ex06_correlated_features_elastic_net.py -v
```

The tests check `solution.py` and that the unfinished starter runs.

## Acceptance Criteria

- [ ] Elastic Net with `l1_ratio=0.5` gives the two members of each useful pair weights within 10% of each other and drops both useless pairs
- [ ] Lasso drops one member of at least one useful pair, and which one it prefers changes with the data
- [ ] Ridge keeps all 10 features
- [ ] `figures/generated/correlated_features_elastic_net.png` is written

## Common Pitfalls

- Giving Lasso and Elastic Net the same `alpha`: Elastic Net then has half the L1 strength. Keep `alpha * l1_ratio` equal
- Expecting Lasso to drop a member of every pair; it sometimes splits the weight unevenly
- Trusting the feature Lasso keeps: only the first member of a pair enters y, yet Lasso often keeps the second

## Further Exploration

Optional:

- Weaken the correlation by raising `copy_noise` to 0.5. When does Lasso start to pick the right member?
- Compare with `sklearn.linear_model.ElasticNet`, which uses the same objective
