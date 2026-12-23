"""Every public name imports, and every estimator follows the shared interface."""

import subprocess
import sys

import numpy as np
import pytest

import ml_from_scratch as mfs

pytestmark = pytest.mark.smoke

REGRESSORS = [
    mfs.LinearRegression(),
    mfs.RidgeRegression(),
    mfs.LassoRegression(alpha=0.01),
    mfs.ElasticNetRegression(alpha=0.01),
    mfs.DecisionTreeRegressor(max_depth=3),
    mfs.MLPRegressor((8,), max_iter=5, random_state=0),
]
CLASSIFIERS = [
    mfs.LogisticRegression(),
    mfs.GaussianNB(),
    mfs.BernoulliNB(binarize=0.5),
    mfs.LinearSVM(max_iter=50, random_state=0),
    mfs.KernelSVM(random_state=0),
    mfs.DecisionTreeClassifier(max_depth=3),
    mfs.MLPClassifier((8,), max_iter=5, random_state=0),
]
CLUSTERERS = [mfs.KMeans(3, random_state=0), mfs.GaussianMixture(3, random_state=0)]


def class_name(model: object) -> str:
    return type(model).__name__


def test_every_public_name_can_be_imported() -> None:
    for name in mfs.__all__:
        assert getattr(mfs, name) is not None, name


def test_package_import_is_lazy() -> None:
    code = (
        "import sys, ml_from_scratch; "
        "print([m for m in ('sklearn', 'scipy', 'pandas', 'matplotlib') if m in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize("model", REGRESSORS, ids=class_name)
def test_regressor_interface(model, linear_data) -> None:
    X, y = linear_data
    assert model.fit(X, y) is model
    assert model.predict(X[:5]).shape == (5,)
    assert np.isscalar(model.score(X, y))


@pytest.mark.parametrize("model", CLASSIFIERS, ids=class_name)
def test_classifier_interface(model, binary_data) -> None:
    X, y = binary_data
    assert model.fit(X, y) is model
    assert model.predict(X[:5]).shape == (5,)
    assert set(np.unique(model.predict(X))) <= {0, 1}
    assert 0.0 <= model.score(X, y) <= 1.0


@pytest.mark.parametrize("model", CLUSTERERS, ids=class_name)
def test_clusterer_interface(model, three_blobs) -> None:
    X, _ = three_blobs
    labels = model.fit_predict(X)
    assert labels.shape == (len(X),)
    np.testing.assert_array_equal(labels, model.predict(X))
    assert np.isscalar(model.score(X))


@pytest.mark.parametrize("model", REGRESSORS + CLASSIFIERS + CLUSTERERS, ids=class_name)
def test_clone_keeps_the_parameters(model) -> None:
    assert mfs.clone(model).get_params() == model.get_params()
