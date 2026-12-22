"""Compare the from-scratch estimators and metrics with scikit-learn."""

import numpy as np
import pytest
from sklearn import (
    cluster,
    linear_model,
    metrics,
    mixture,
    naive_bayes,
    preprocessing,
    svm,
    tree,
)

import ml_from_scratch as mfs

pytestmark = pytest.mark.parity


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (mfs.LinearRegression(), linear_model.LinearRegression()),
        (mfs.RidgeRegression(alpha=5.0), linear_model.Ridge(alpha=5.0)),
    ],
    ids=["linear", "ridge"],
)
def test_closed_form_regression(ours, theirs, linear_data) -> None:
    X, y = linear_data
    X = X * [1.0, 5.0, 0.3] + 2.0  # not standardized on purpose
    ours.fit_normal_equation(X, y)
    theirs.fit(X, y)
    np.testing.assert_allclose(ours.coef_, theirs.coef_, rtol=1e-8)
    assert ours.intercept_ == pytest.approx(theirs.intercept_)


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (mfs.LassoRegression(alpha=0.3, tol=1e-10), linear_model.Lasso(alpha=0.3, tol=1e-10)),
        (
            mfs.ElasticNetRegression(alpha=0.3, l1_ratio=0.4, tol=1e-10),
            linear_model.ElasticNet(alpha=0.3, l1_ratio=0.4, tol=1e-10),
        ),
    ],
    ids=["lasso", "elastic-net"],
)
def test_coordinate_descent_on_unscaled_features(ours, theirs, linear_data) -> None:
    X, y = linear_data
    X = X * [1.0, 5.0, 0.3] + 2.0
    ours.fit(X, y)
    theirs.fit(X, y)
    np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=1e-6)
    assert ours.intercept_ == pytest.approx(theirs.intercept_, abs=1e-5)


def test_logistic_regression_with_the_same_c(binary_data) -> None:
    X, y = binary_data
    ours = mfs.LogisticRegression(C=0.5, learning_rate=0.5, n_iters=5000).fit(X, y)
    theirs = linear_model.LogisticRegression(C=0.5, tol=1e-10).fit(X, y)
    np.testing.assert_allclose(ours.coef_, theirs.coef_[0], atol=1e-4)
    np.testing.assert_allclose(ours.predict_proba(X), theirs.predict_proba(X), atol=1e-4)


def test_naive_bayes_probabilities(binary_data) -> None:
    X, y = binary_data
    X = X * [1.0, 100.0]  # var_smoothing is relative to the largest variance
    counts = np.random.default_rng(0).poisson(1 + 3 * np.column_stack((y, 1 - y)))
    pairs = [
        (mfs.GaussianNB(var_smoothing=1e-3), naive_bayes.GaussianNB(var_smoothing=1e-3), X),
        (mfs.BernoulliNB(), naive_bayes.BernoulliNB(), X),
        (mfs.MultinomialNB(alpha=0.5), naive_bayes.MultinomialNB(alpha=0.5), counts),
    ]
    for ours, theirs, data in pairs:
        np.testing.assert_allclose(
            ours.fit(data, y).predict_proba(data), theirs.fit(data, y).predict_proba(data)
        )


def test_kernel_svm_decision_function(binary_data) -> None:
    X, y = binary_data
    ours = mfs.KernelSVM(kernel="rbf", C=1.0, gamma=0.5, random_state=0).fit(X, y)
    theirs = svm.SVC(kernel="rbf", C=1.0, gamma=0.5).fit(X, y)
    np.testing.assert_allclose(ours.decision_function(X), theirs.decision_function(X), atol=0.05)


def test_linear_svm_accuracy(binary_data) -> None:
    X, y = binary_data
    ours = mfs.LinearSVM(C=1.0, random_state=0).fit(X, y)
    theirs = svm.SVC(kernel="linear", C=1.0).fit(X, y)
    assert ours.score(X, y) == pytest.approx(theirs.score(X, y), abs=0.03)


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_decision_tree(criterion, binary_data) -> None:
    X, y = binary_data
    stump = mfs.DecisionTreeClassifier(criterion, max_depth=1).fit(X, y)
    reference = tree.DecisionTreeClassifier(criterion=criterion, max_depth=1).fit(X, y)
    assert stump.tree_.threshold == pytest.approx(reference.tree_.threshold[0], abs=1e-6)
    np.testing.assert_allclose(stump.feature_importances_, reference.feature_importances_)
    np.testing.assert_allclose(stump.predict_proba(X), reference.predict_proba(X))

    # Deeper trees may break ties between equal splits differently, so compare accuracy.
    ours = mfs.DecisionTreeClassifier(criterion, max_depth=3).fit(X, y)
    theirs = tree.DecisionTreeClassifier(criterion=criterion, max_depth=3, random_state=0)
    assert ours.score(X, y) == pytest.approx(theirs.fit(X, y).score(X, y), abs=0.03)


def test_kmeans_inertia(three_blobs) -> None:
    X, _ = three_blobs
    ours = mfs.KMeans(3, random_state=0).fit(X)
    theirs = cluster.KMeans(3, n_init=10, random_state=0).fit(X)
    assert ours.inertia_ == pytest.approx(theirs.inertia_, rel=1e-6)


@pytest.mark.parametrize("covariance_type", ["full", "tied", "diag", "spherical"])
def test_gaussian_mixture_likelihood(covariance_type, three_blobs) -> None:
    X, _ = three_blobs
    ours = mfs.GaussianMixture(3, covariance_type, random_state=0).fit(X)
    theirs = mixture.GaussianMixture(3, covariance_type=covariance_type, random_state=0).fit(X)
    assert ours.bic(X) == pytest.approx(theirs.bic(X), rel=1e-3)
    assert ours.aic(X) == pytest.approx(theirs.aic(X), rel=1e-3)


def test_scaler(linear_data) -> None:
    X = linear_data[0] * 7 + 2
    np.testing.assert_allclose(
        mfs.StandardScaler().fit_transform(X), preprocessing.StandardScaler().fit_transform(X)
    )


@pytest.mark.parametrize("average", ["macro", "micro", "weighted"])
def test_multiclass_metrics(average) -> None:
    rng = np.random.default_rng(0)
    y_true, y_pred = rng.integers(0, 3, 60), rng.integers(0, 3, 60)
    for name in ("precision_score", "recall_score", "f1_score"):
        ours = getattr(mfs, name)(y_true, y_pred, average=average)
        assert ours == pytest.approx(getattr(metrics, name)(y_true, y_pred, average=average)), name


def test_clustering_and_ranking_metrics(three_blobs) -> None:
    X, y = three_blobs
    noisy = np.where(np.arange(len(y)) % 7 == 0, (y + 1) % 3, y)
    assert mfs.silhouette_score(X, noisy) == pytest.approx(metrics.silhouette_score(X, noisy))
    assert mfs.adjusted_rand_score(y, noisy) == pytest.approx(metrics.adjusted_rand_score(y, noisy))
    np.testing.assert_array_equal(mfs.confusion_matrix(y, noisy), metrics.confusion_matrix(y, noisy))


def test_roc_auc_with_tied_scores(three_blobs) -> None:
    X, y = three_blobs
    scores, target = np.round(X[:, 1] / 4), (y == 2).astype(int)
    target[::9] = 1 - target[::9]
    assert mfs.roc_auc_score(target, scores) == pytest.approx(metrics.roc_auc_score(target, scores))
