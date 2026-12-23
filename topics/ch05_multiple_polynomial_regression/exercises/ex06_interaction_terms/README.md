# Exercise 6: Interaction Terms

**Chapter:** 5 - Multiple and Polynomial Regression  
**Difficulty:** Hard  
**Path:** `topics/ch05_multiple_polynomial_regression/exercises/ex06_interaction_terms`

## Task Description

Generate data with an interaction effect: `y = 5 x1 + 3 x2 + 2 x1 x2 + noise`. First fit a model on
x1 and x2 alone, with no interaction term. Then fit a second model that also includes x1 x2 as a
feature. Compare the R^2 values and the residual plots. Why does the second model do better? What
happens to the coefficients of x1 and x2 when you add the interaction term?

## Learning Objectives

- Add an interaction as an ordinary feature column
- See a missing interaction in the residuals
- Interpret main effects in a model with an interaction

## Starter Guide

`starter.py` runs from the start. It prints what it has and stops at the first unfinished step.
Provided: the data generator, the residual plot and the report. You write:

1. `add_interaction`: append the column x1 * x2
2. `compare_models`: fit both models and collect coefficients, R^2 and residuals
3. An explanation of the main effects when the features average 2 instead of 0

Reuse the classes in `ml_from_scratch` that the starter imports.

### Run Commands

Run these from the repository root.

```bash
python scripts/run_exercise.py --chapter 5 --exercise 6 --variant starter
python scripts/run_exercise.py --chapter 5 --exercise 6 --variant solution
python -m pytest topics/ch05_multiple_polynomial_regression/exercises/ex06_interaction_terms/test_ch05_ex06_interaction_terms.py -v
```

The tests check `solution.py` and that the unfinished starter runs.

## Acceptance Criteria

- [ ] For features centered on 0, R^2 rises from about 0.876 to 0.972 and the three coefficients are close to 5, 3 and 2
- [ ] For features centered on 2, the model without the term reports about 8.6 and 7.4; adding the term brings them back near 5 and 3
- [ ] `figures/generated/interaction_terms_residuals.png` is written

## Common Pitfalls

- Expecting the main effects to change a lot in every dataset: with centered features they hardly do
- Reading 5 as "the effect of x1". With an interaction it is the effect of x1 where x2 = 0
- Using a learning rate that suits features centered on 0 for features centered on 2, where gradient descent needs smaller steps

## Further Exploration

Optional:

- Center the features before multiplying them. Which coefficients change?
- Use `PolynomialFeatures(degree=2, interaction_only=True)` to build the same column
