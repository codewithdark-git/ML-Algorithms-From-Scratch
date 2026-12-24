# Data

`raw/heart.csv` is the heart disease dataset used throughout the book
(Chapters 3, 5, 7–13 and 15). It is the widely shared Kaggle copy of the
UCI Cleveland heart disease data: 1,025 rows and 14 columns, of which only
302 rows are unique. The book points out where these repeated rows inflate
test scores.

## The labels are reversed in the file

In this copy, `target = 1` means **no** disease and `target = 0` means disease.
We keep the raw file as it is and recode right after loading, so that 1 means
disease everywhere in the book and the code:

```python
data = pd.read_csv('data/raw/heart.csv')
data['target'] = 1 - data['target']   # this copy stores 1 = healthy; make 1 = disease
```

`ml_from_scratch.load_heart_disease()` already does this: its `y` is 1 for
disease. Do not recode its output again.

| | Rows | Unique rows |
|---|---|---|
| Disease (1 after recoding) | 499 | 138 |
| No disease (0 after recoding) | 526 | 164 |

The evidence: 164 unique rows have `target = 1`, which matches the 164 healthy
patients in the original UCI data. Those rows also have less exercise angina,
fewer blocked vessels, lower `oldpeak` and a higher maximum heart rate than the
others. Chapter 7 gives the full explanation.

## Source

Janosi, A., Steinbrunn, W., Pfisterer, M. and Detrano, R. (1988).
*Heart Disease* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C52P4X (CC BY 4.0).

Run the book's listings from the repository root so that the path
`data/raw/heart.csv` resolves.
