# Learning paths

These are the three paths of Chapter 2 of the book. To find yours, rate yourself
on 24 skills with

```bash
python scripts/self_assess.py
```

| Total | Path | Reading order |
|---|---|---|
| 24-71 | Beginner | Chapters 1 to 16 in order |
| 72-95 | Intermediate | Skim 2 to 6; read 7; read 8, 9 and 10 in any order; then 11, 12, 13, 15 and 16. Add 14 after 13 if you want physics-informed networks |
| 96-120 | Expert | Skim 2, 3, 4, 7 and 13; read 14, 15 and 16 |

Below 36 points, read Chapter 2 slowly with Appendix A open. If you cannot yet
write Python functions, loops and lists, do an introductory Python tutorial first.

Skimming means reading the chapter opening, the code and the Key Takeaways, so
that you know the notation and the classes that later chapters reuse.

## What each chapter needs

An arrow means that the second chapter builds on the first. Every chapter after
Part I also assumes Chapters 2 and 3.

```text
1 -> 2 -> 3 -> 4 -> 5 -> 6
               4 -> 7 -> 8, 9, 10
                    7 -> 13 -> 14
          3 -> 11 -> 12
4 to 14 (the ones whose models you use) -> 15 -> 16
```

`python scripts/self_assess.py --before 13` lists everything Chapter 13 needs.

| Part | Chapter | Topic | Needs | Exercises |
|---|---|---|---|---|
| I | 1 | Introduction | - | - |
| I | 2 | Prerequisites | 1 | - |
| I | 3 | Gradient descent | 2 | 5 |
| II | 4 | Linear regression | 3 | 6 |
| II | 5 | Multiple and polynomial regression | 4 | 6 |
| II | 6 | Regularized regression | 5 | 6 |
| II | 7 | Logistic regression | 4 | 7 |
| II | 8 | Naive Bayes | 7 | 7 |
| II | 9 | Support vector machines | 7 | 7 |
| II | 10 | Decision trees | 7 | 6 |
| III | 11 | K-means clustering | 3 | 6 |
| III | 12 | Gaussian mixture models | 11 | 6 |
| IV | 13 | Neural networks | 7 | 6 |
| IV | 14 | Physics-informed neural networks | 13 | 7 |
| V | 15 | Building complete pipelines | models from Parts II to IV | 7 |
| V | 16 | From scratch to production | 15 | 7 |

The exercise counts add up to 89: 84 exercises from the book and five
repository extras (Exercise 7 of Chapters 8, 9, 14, 15 and 16).

## How to use an exercise

1. Read the exercise's `README.md`.
2. Fill in the TODOs in `starter.py` and run it with `scripts/run_exercise.py`.
3. When it works, or when you are stuck, compare it with `solution.py`.
4. Read the test next to it to see which properties a correct answer must have.

Everything runs on a CPU. Only the automatic-differentiation part of Chapter 14
needs PyTorch.
