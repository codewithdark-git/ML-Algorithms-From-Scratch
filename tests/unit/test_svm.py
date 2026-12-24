import warnings

import numpy as np
import pytest

from ml_from_scratch import KernelSVM, LinearSVM
from ml_from_scratch.ch09_svm.svm import linear_kernel, polynomial_kernel, rbf_kernel


def test_kernels_on_known_points() -> None:
    a, b = np.array([[1.0, 2.0]]), np.array([[3.0, 1.0]])
    assert linear_kernel(a, b)[0, 0] == pytest.approx(5.0)
    assert rbf_kernel(a, b, gamma=0.1)[0, 0] == pytest.approx(np.exp(-0.5))
    assert polynomial_kernel(a, b, degree=2, gamma=1.0, coef0=1.0)[0, 0] == pytest.approx(36.0)


def test_linear_svm_separates_named_classes() -> None:
    X = np.array([[-2.0, -1.0], [-1.0, -1.0], [1.0, 1.0], [2.0, 1.0]])
    y = np.array(["left", "left", "right", "right"])
    model = LinearSVM(C=2.0, random_state=0).fit(X, y)
    assert model.predict(X).tolist() == y.tolist()
    by_hand = X @ np.ravel(model.coef_) + model.intercept_
    np.testing.assert_allclose(model.decision_function(X), by_hand)


def test_linear_svm_is_seeded(binary_data) -> None:
    X, y = binary_data
    first, second = (LinearSVM(max_iter=50, random_state=4).fit(X, y) for _ in range(2))
    np.testing.assert_array_equal(first.decision_function(X), second.decision_function(X))


def test_rbf_kernel_solves_xor_but_linear_kernel_cannot() -> None:
    corners = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    y = np.array([0, 0, 1, 1])
    rbf = KernelSVM(kernel="rbf", gamma=2.0, C=100.0, random_state=0).fit(corners, y)
    linear = KernelSVM(kernel="linear", C=100.0, max_iter=200, random_state=0).fit(corners, y)
    assert rbf.score(corners, y) == 1.0
    assert linear.score(corners, y) <= 0.75


def test_two_point_problem_has_the_known_maximum_margin() -> None:
    # Points at 0 and 2: the boundary is x = 1 and the decision function is x - 1.
    X = np.array([[0.0], [2.0]])
    model = KernelSVM(kernel="linear", C=10.0, random_state=0).fit(X, np.array([0, 1]))
    np.testing.assert_allclose(
        model.decision_function(np.array([[0.0], [1.0], [2.0]])), [-1.0, 0.0, 1.0], atol=1e-2
    )


@pytest.mark.parametrize("selection", ["random", "max_violation"])
def test_warns_only_when_it_stops_at_max_iter(selection) -> None:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 2))
    y = (X[:, 0] + rng.standard_normal(60) > 0).astype(int)
    with pytest.warns(RuntimeWarning, match="without converging"):
        KernelSVM(selection=selection, max_iter=3, random_state=0).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        KernelSVM(selection=selection, random_state=0).fit(X, y)


def test_reproduces_the_chapter_9_moons_run() -> None:
    # Chapter 9 prints accuracy 0.980 with 29 support vectors for its SVM class.
    datasets = pytest.importorskip("sklearn.datasets")
    X, y = datasets.make_moons(n_samples=100, noise=0.1, random_state=42)
    model = KernelSVM(gamma=1.0, max_passes=5, max_iter=200, random_state=0).fit(X, y)
    assert model.score(X, y) == pytest.approx(0.98)
    assert len(model.support_) == 29


@pytest.mark.parametrize("C", [1e-3, 1e-2])
def test_small_c_uses_the_middle_intercept_and_does_not_warn(C) -> None:
    # Unequal classes and a tiny C push every multiplier of the smaller class to C, so no
    # support vector fixes the intercept. LIBSVM then takes the middle of the allowed range.
    svm = pytest.importorskip("sklearn.svm")
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], [70, 40])
    X = rng.standard_normal((110, 2)) + y[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = KernelSVM(C=C, gamma=0.5, selection="max_violation").fit(X, y)
    reference = svm.SVC(C=C, gamma=0.5).fit(X, y)
    np.testing.assert_allclose(
        model.decision_function(X), reference.decision_function(X), atol=5e-3
    )
