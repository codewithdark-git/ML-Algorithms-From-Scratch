# Exercise 8.7: Multinomial NB Text

**Chapter:** 8 - Naive Bayes
**Difficulty:** Hard
**Path:** `topics/ch08_naive_bayes/exercises/ex07_multinomial_nb_text`

---

## Task Description

This exercise is an extra of the repository; it is not in the chapter's exercise list. Train
Multinomial and Bernoulli Naive Bayes on word counts. Compute the smoothed word
probabilities of the multinomial model by hand, find the most telling words of each topic,
and compare the two models for several values of the smoothing constant `alpha`.

The documents are synthetic: about 25 words each, drawn from a word distribution per topic
(sports, politics, technology) over a vocabulary of 25 words.

---

## Learning Objectives

- Compute `log[(count + alpha) / (total + alpha * vocabulary)]` by hand.
- Tell a count model from a presence model.
- Explain when smoothing matters.

---

## Starter Guide

`starter.py` provides four tiny documents and the package's answer for them. You write:

1. `multinomial_log_prob`: smoothed log probabilities, one row per class.
2. `make_documents`: random word counts per topic.
3. The comparison of `MultinomialNB` and `BernoulliNB`.

### Run Commands

```bash
python scripts/run_exercise.py --chapter 8 --exercise 7 --variant starter
python scripts/run_exercise.py --chapter 8 --exercise 7 --variant solution
python -m pytest topics/ch08_naive_bayes/exercises/ex07_multinomial_nb_text/test_ch08_ex07_multinomial_nb_text.py -v
```

---

## Acceptance Criteria

The tests check that:

- no document is empty and the word shares match the distribution they were drawn from;
- the log probabilities are right on a hand-worked example and equal those of
  `MultinomialNB`;
- both package models match scikit-learn's probabilities;
- without smoothing, a word that a class never used has log probability minus infinity;
- the five most telling words of each topic are its topic words;
- over five data sets, counts beat presence by more than one point on average.

With `alpha = 1` the solution prints a test accuracy of 0.8827 for `MultinomialNB` and
0.8212 for `BernoulliNB` on 179 documents. Other values of `alpha` between 0.01 and 100
change these by about one point at most.

---

## Common Pitfalls

- Dividing by the number of documents instead of the number of words in the class.
- Forgetting `alpha * vocabulary` in the denominator. The probabilities then do not sum to 1.
- Using `alpha = 0`. One unseen word then rules a class out, whatever else the document says.

---

## Further Exploration

- Shorten the documents to 5 words. Does the gap between the two models shrink?
- Train on only 10 documents per topic. Does `alpha` matter now?
