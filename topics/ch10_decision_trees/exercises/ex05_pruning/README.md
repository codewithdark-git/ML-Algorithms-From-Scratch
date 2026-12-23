# Exercise 5: Pruning

**Chapter:** 10 - Decision Trees  
**Difficulty:** Hard  
**Path:** `topics/ch10_decision_trees/exercises/ex05_pruning`

---

## Task Description

From the book: add a public method `prune(self, X_val, y_val)` that calls
`self._prune(self.root, X_val, y_val)` and returns `self`. Split off 25% of the training
rows as a validation set, grow a full tree on the rest, and prune it. Compare the test
accuracy and the number of leaves before and after pruning. Repeat the experiment after
dropping duplicate rows. Does pruning help on one version of the data and hurt on the
other? Why?

The solution adds `prune` to `ReducedErrorPrunedTree`, a subclass of
`DecisionTreeClassifier`. The package calls the root `tree_` instead of `root`, and its
nodes do not store a majority class, so `_prune` also receives the training rows. Data:
`data/raw/heart.csv` through `load_heart_disease()`, 10 splits (seeds 42-51).

---

## Learning Objectives

- Implement bottom-up reduced error pruning on the package's `Node` tree.
- Route both training and validation rows through the tree to evaluate each subtree.
- Compare the effect of pruning with and without repeated rows, over several splits.

---

## Starter Guide

`load_heart_data()`, `count_leaves()` and `ReducedErrorPrunedTree.fit()` are provided.
The TODOs are:

1. `ReducedErrorPrunedTree.prune(X_val, y_val)` - recursive bottom-up pruning; a node
   becomes a leaf (majority training class) when that leaf makes no more validation
   errors than the subtree.
2. `prune_experiment(X, y, seed)` - split, fit, prune a deep copy, report leaves and accuracies.

### Run Commands

```bash
# Run starter
python scripts/run_exercise.py --chapter 10 --exercise 5 --variant starter

# Run solution
python scripts/run_exercise.py --chapter 10 --exercise 5 --variant solution

# Run tests
python -m pytest topics/ch10_decision_trees/exercises/ex05_pruning/test_ch10_ex05_pruning.py -v
```

---

## Acceptance Criteria

- On a 2-feature linear problem with 15% label noise, pruning never lowers validation
  accuracy and removes more than half the leaves.
- Pruning twice with the same validation set gives the same tree.
- Pruning a perfectly fitted tree against its own training set removes nothing.
- `prune` returns the tree itself; an empty validation set prunes it down to one leaf.
- On the unique heart rows the pruned tree has no more leaves and no lower validation
  accuracy than the full tree, and test accuracy within [0.55, 1.0].
- Over 10 splits, pruning lowers the mean test accuracy on all rows and raises it on
  unique rows. The solution prints -0.035 (49.7 to 40.4 leaves) and +0.030 (31.4 to 7.3
  leaves). Repeated rows reward memorizing single patients; unique rows do not.

---

## Common Pitfalls

- Pruning top down: a parent must be judged after its children are pruned.
- Using the validation majority class for the new leaf; the leaf's class must come
  from the training rows, otherwise the validation set is fitted directly.
- Forgetting nodes that no validation row reaches; with `<=` they are pruned.
- Mutating the full tree when you still want to compare against it (use `copy.deepcopy`).

---

## Further Exploration

- Implement cost-complexity pruning (`R(T) + alpha * |leaves|`) and compare.
- Compare reduced error pruning with simply choosing `max_depth` on the validation set.
