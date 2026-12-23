# Exercise 16.6: What Mattered Most

**Chapter:** 16 - Production Software
**Difficulty:** Reflection
**Path:** `topics/ch16_production_software/exercises/ex06_reflection`

---

## Task Description

Write a one-page note on the two or three algorithms from this book that you found most
valuable to implement yourself. For each one, say what you learned from writing it that you
would not have learned by calling the library function.

There is no correct answer. The solution is a sample note on gradient descent,
backpropagation, EM and data leakage. Each entry comes with a small experiment that shows its
claim.

---

## Learning Objectives

- Name what the code taught you that the formula did not.
- Support a claim with an experiment of a few lines.
- Keep to one page.

---

## Starter Guide

Fill in the two entries of `NOTES` in `starter.py`; a third one is welcome. The comments suggest
questions. `review` checks only that the note has two or three complete entries and fits on a
page.

### Run Commands

```bash
# Run your attempt
python scripts/run_exercise.py --chapter 16 --exercise 6 --variant starter

# Run the reference solution
python scripts/run_exercise.py --chapter 16 --exercise 6 --variant solution

# Run the tests (add -m "not slow" for the quick ones only)
python -m pytest topics/ch16_production_software/exercises/ex06_reflection/test_ch16_ex06_reflection.py -v
```

---

## Acceptance Criteria

The tests check that:

- the sample note fits on a page and every entry has an experiment;
- just below the learning-rate limit the cost falls, and just above it the cost grows;
- a network with a wrong gradient still lowers its loss, and the gradient check finds the bug;
- the direct E-step formula returns nan with 1000 features, and logarithms repair it;
- selecting columns before the split gives a high score on random labels;
- the starter's `review` accepts a complete note and rejects empty or very long ones.

---

## Common Pitfalls

- Writing what the algorithm does. The question is what writing it taught you.
- Staying general. "I understand it better now" says nothing; name the bug or the surprise.
- Copying the sample. Your own note is more useful to you.

---

## Further Exploration

- Back one of your own entries with a short experiment, as the solution does.
- Reimplement that algorithm from memory in a month and compare.
