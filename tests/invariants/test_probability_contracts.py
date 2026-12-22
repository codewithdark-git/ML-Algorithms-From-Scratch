"""Probabilities are valid, and predict agrees with predict_proba, for every classifier."""

import numpy as np
import pytest

from ml_from_scratch import (
    BernoulliNB,
    DecisionTreeClassifier,
    GaussianMixture,
    GaussianNB,
    LogisticRegression,
    MLPClassifier,
    MultinomialNB,
)

pytestmark = pytest.mark.invariant

MODELS = [
    LogisticRegression(learning_rate=0.1, n_iters=200),
    GaussianNB(),
    MultinomialNB(),
    BernoulliNB(binarize=2.0),
    DecisionTreeClassifier(max_depth=2),
    MLPClassifier((4,), max_iter=20, random_state=0),
    GaussianMixture(2, random_state=0),
]


@pytest.mark.parametrize("model", MODELS, ids=lambda m: type(m).__name__)
def test_rows_sum_to_one_and_predict_takes_the_largest(model, binary_data) -> None:
    X, y = binary_data
    X = X - X.min()  # MultinomialNB needs non-negative values
    if isinstance(model, GaussianMixture):
        labels = np.arange(2)
        proba = model.fit(X).predict_proba(X)
    else:
        labels = np.array(["no", "yes"])
        proba = model.fit(X, labels[y]).predict_proba(X)
    assert proba.shape == (len(y), 2)
    assert np.all((proba >= 0) & (proba <= 1))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    untied = np.abs(proba[:, 0] - proba[:, 1]) > 1e-12
    np.testing.assert_array_equal(model.predict(X)[untied], labels[proba.argmax(axis=1)][untied])
