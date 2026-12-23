"""Support Vector Machines (Chapter 9).

* :class:`KernelSVM` solves the soft-margin dual problem with a simplified
  Sequential Minimal Optimization (SMO): it visits every multiplier that
  violates the KKT conditions and pairs it with a second multiplier chosen
  **at random** (seeded by ``random_state``). Platt's full SMO uses smarter
  heuristics for the second choice.
* :class:`LinearSVM` solves the primal problem with the Pegasos stochastic
  sub-gradient method (Shalev-Shwartz et al., 2007), which suits linear
  kernels and large datasets.

Both minimize the same objective as ``sklearn.svm.SVC``:
``0.5 * ||w||^2 + C * sum_i max(0, 1 - y_i (w . x_i + b))``.
"""

from __future__ import annotations

import warnings
from typing import Callable, Optional, Union

import numpy as np

from .._estimator import BaseEstimator
from ..ch03_gradient_descent.validation import check_features, check_is_fitted
from ..metrics import accuracy_score


def linear_kernel(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Linear kernel: K(x, y) = x . y."""
    return X @ Y.T


def rbf_kernel(X: np.ndarray, Y: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """RBF (Gaussian) kernel: K(x, y) = exp(-gamma * ||x - y||^2)."""
    X_norm = np.sum(X**2, axis=1)[:, None]
    Y_norm = np.sum(Y**2, axis=1)[None, :]
    sq_dists = np.maximum(X_norm + Y_norm - 2.0 * (X @ Y.T), 0.0)
    return np.exp(-gamma * sq_dists)


def polynomial_kernel(
    X: np.ndarray, Y: np.ndarray, degree: int = 3, coef0: float = 1.0, gamma: float = 1.0
) -> np.ndarray:
    """Polynomial kernel: K(x, y) = (gamma * x . y + coef0)^degree (sklearn convention)."""
    return (gamma * (X @ Y.T) + coef0) ** degree


KERNELS: dict[str, Callable[..., np.ndarray]] = {
    "linear": linear_kernel,
    "rbf": rbf_kernel,
    "poly": polynomial_kernel,
}


def _binary_labels(y: np.ndarray, n_samples: int, name: str) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y).ravel()
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError(f"{name} supports binary classification only; got {len(classes)} classes")
    if len(y) != n_samples:
        raise ValueError(f"X and y must have the same number of samples: {n_samples} vs {len(y)}")
    return classes, np.where(y == classes[1], 1.0, -1.0)


class BaseSVM(BaseEstimator):
    """Shared hyperparameters and prediction code for the SVM classifiers."""

    def __init__(
        self,
        C: float = 1.0,
        kernel: Union[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = "rbf",
        degree: int = 3,
        gamma: Union[str, float] = "scale",
        coef0: float = 0.0,
        tol: float = 1e-3,
        max_iter: int = -1,
        verbose: bool = False,
        random_state: Optional[int] = None,
    ):
        self.C = C
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        self.tol = tol
        self.max_iter = max_iter
        self.verbose = verbose
        self.random_state = random_state

        self.support_vectors_: Optional[np.ndarray] = None
        self.support_: Optional[np.ndarray] = None
        self.dual_coef_: Optional[np.ndarray] = None
        self.intercept_: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None
        self.n_support_: Optional[np.ndarray] = None
        self._gamma_value: float = 1.0

    # Kept for backwards compatibility: older code used this attribute name.
    @property
    def support_vector_indices_(self) -> Optional[np.ndarray]:
        return self.support_

    def _compute_gamma(self, X: np.ndarray) -> float:
        """``'scale'`` = 1 / (n_features * X.var()), ``'auto'`` = 1 / n_features (as sklearn)."""
        if self.gamma == "scale":
            var = X.var()
            return 1.0 / (X.shape[1] * var) if var > 0 else 1.0
        if self.gamma == "auto":
            return 1.0 / X.shape[1]
        return float(self.gamma)

    def _compute_kernel_matrix(self, X: np.ndarray, Y: Optional[np.ndarray] = None) -> np.ndarray:
        if Y is None:
            Y = X
        if callable(self.kernel):
            return np.asarray(self.kernel(X, Y), dtype=float)
        if self.kernel == "linear":
            return linear_kernel(X, Y)
        if self.kernel == "rbf":
            return rbf_kernel(X, Y, self._gamma_value)
        if self.kernel == "poly":
            return polynomial_kernel(X, Y, self.degree, self.coef0, self._gamma_value)
        raise ValueError(f"Unknown kernel: {self.kernel!r}")

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Signed distance-like score; positive means ``classes_[1]``."""
        check_is_fitted(self, ["support_vectors_", "dual_coef_", "intercept_"])
        assert self.support_vectors_ is not None and self.dual_coef_ is not None
        assert self.intercept_ is not None
        X = check_features(X, self.support_vectors_.shape[1])
        if self.support_vectors_.shape[0] == 0:
            return np.full(X.shape[0], float(self.intercept_[0]))
        K = self._compute_kernel_matrix(X, self.support_vectors_)
        return K @ self.dual_coef_.ravel() + self.intercept_[0]

    # Backwards-compatible private name.
    def _decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.decision_function(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict ``classes_[1]`` where the decision function is > 0, else ``classes_[0]``."""
        check_is_fitted(self, ["classes_"])
        scores = self.decision_function(X)
        assert self.classes_ is not None
        return np.where(scores > 0, self.classes_[1], self.classes_[0])

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean accuracy on (X, y)."""
        return float(accuracy_score(np.asarray(y).ravel(), self.predict(X)))


class LinearSVM(BaseSVM):
    """
    Linear soft-margin SVM trained with mini-batch Pegasos.

    Pegasos minimizes ``(lam / 2) ||w||^2 + mean_i hinge_i`` with
    ``lam = 1 / (C * n_samples)``, which has the same minimizer as the SVC
    objective ``0.5 ||w||^2 + C * sum_i hinge_i``. At step ``t`` it uses the
    step size ``1 / (lam * t)`` on a random mini-batch, then projects ``w``
    onto the ball of radius ``1 / sqrt(lam)``. The intercept is learned as an
    extra weight on a constant feature (so it is lightly regularized, as in
    liblinear). The returned weights are the average of the iterates from the
    second half of training, which removes most of the stochastic noise.

    Parameters
    ----------
    C : float, default=1.0
        Inverse regularization strength (sklearn meaning). Must be > 0.
    max_iter : int, default=1000
        Number of passes (epochs) over the training data.
    batch_size : int, default=32
        Mini-batch size.
    tol : float, default=1e-3
        Margin tolerance used to report support vectors (points with
        ``y * f(x) <= 1 + tol``).
    verbose : bool, default=False
        Print the objective every 100 epochs.
    random_state : int, optional
        Seed for the mini-batch sampling.

    Attributes
    ----------
    coef_ : ndarray, shape (1, n_features)
        Learned weight vector.
    intercept_ : ndarray, shape (1,)
        Learned intercept.
    classes_ : ndarray, shape (2,)
        Class labels; ``classes_[1]`` is the positive class.
    support_ : ndarray
        Indices of training points on or inside the margin.
    support_vectors_ : ndarray
        Those training points.
    objective_history_ : list of float
        SVC objective after every epoch.
    """

    def __init__(
        self,
        C: float = 1.0,
        tol: float = 1e-3,
        max_iter: int = 1000,
        batch_size: int = 32,
        verbose: bool = False,
        random_state: Optional[int] = None,
    ):
        super().__init__(
            C=C, kernel="linear", tol=tol, max_iter=max_iter, verbose=verbose,
            random_state=random_state,
        )
        self.batch_size = batch_size
        self.coef_: Optional[np.ndarray] = None
        self.objective_history_: list[float] = []

    def _objective(self, X: np.ndarray, y_bin: np.ndarray, w: np.ndarray, b: float) -> float:
        hinge = np.maximum(0.0, 1.0 - y_bin * (X @ w + b))
        return float(0.5 * w @ w + self.C * hinge.sum())

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> "LinearSVM":
        """Fit with mini-batch Pegasos. ``sample_weight`` is not supported."""
        if sample_weight is not None:
            raise NotImplementedError("LinearSVM does not support sample_weight")
        if self.C <= 0:
            raise ValueError(f"C must be > 0, got {self.C}")
        X = check_features(X)
        self.classes_, y_bin = _binary_labels(y, X.shape[0], "LinearSVM")
        n_samples, n_features = X.shape
        rng = np.random.default_rng(self.random_state)

        Xa = np.column_stack((X, np.ones(n_samples)))  # constant feature carries the bias
        lam = 1.0 / (self.C * n_samples)
        radius = 1.0 / np.sqrt(lam)
        batch = max(1, min(self.batch_size, n_samples))
        steps_per_epoch = int(np.ceil(n_samples / batch))
        n_epochs = max(1, self.max_iter)
        total_steps = n_epochs * steps_per_epoch
        avg_start = total_steps // 2

        w = np.zeros(n_features + 1)
        w_avg = np.zeros(n_features + 1)
        n_avg = 0
        self.objective_history_ = []
        t = 0
        for epoch in range(n_epochs):
            order = rng.permutation(n_samples)
            for start in range(0, n_samples, batch):
                t += 1
                idx = order[start : start + batch]
                eta = 1.0 / (lam * t)
                margins = y_bin[idx] * (Xa[idx] @ w)
                viol = margins < 1.0
                w *= 1.0 - eta * lam
                if np.any(viol):
                    w += (eta / len(idx)) * (y_bin[idx][viol] @ Xa[idx][viol])
                norm = np.linalg.norm(w)
                if norm > radius:
                    w *= radius / norm
                if t > avg_start:
                    n_avg += 1
                    w_avg += (w - w_avg) / n_avg
            current = w_avg if n_avg else w
            obj = self._objective(X, y_bin, current[:-1], current[-1])
            self.objective_history_.append(obj)
            if self.verbose and epoch % 100 == 0:
                print(f"Epoch {epoch}: objective = {obj:.6f}")

        w_final = w_avg if n_avg else w
        self.coef_ = w_final[:-1].reshape(1, -1)
        self.intercept_ = np.array([w_final[-1]])

        margins = y_bin * (X @ w_final[:-1] + w_final[-1])
        self.support_ = np.where(margins <= 1.0 + self.tol)[0]
        self.support_vectors_ = X[self.support_]
        self.n_support_ = np.array(
            [np.sum(y_bin[self.support_] < 0), np.sum(y_bin[self.support_] > 0)]
        )
        self.dual_coef_ = None  # the primal solver has no dual coefficients
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """``X @ coef_ + intercept_`` (uses the learned primal weights)."""
        check_is_fitted(self, ["coef_", "intercept_"])
        assert self.coef_ is not None and self.intercept_ is not None
        X = check_features(X, self.coef_.shape[1])
        return X @ self.coef_.ravel() + self.intercept_[0]


class KernelSVM(BaseSVM):
    """
    Kernel soft-margin SVM trained with simplified SMO.

    Solves the dual problem ``max sum(alpha) - 0.5 sum_ij alpha_i alpha_j y_i
    y_j K(x_i, x_j)`` subject to ``0 <= alpha_i <= C`` and
    ``sum_i alpha_i y_i = 0``. Any two class labels are mapped to -1/+1
    (``classes_[1]`` is +1).

    Each sweep visits every training point; when point ``i`` violates the KKT
    conditions by more than ``tol`` it is optimized jointly with a randomly
    chosen ``j != i``. Training stops after ``max_passes`` consecutive sweeps
    without any update, or after ``max_iter`` sweeps in total (see
    ``selection`` for a faster deterministic alternative). The prediction
    errors ``f(x_k) - y_k`` are kept in a cache and updated after each pair
    step, so a sweep costs O(n * updates) rather than O(n^2).

    This is the algorithm of the ``SVM`` class printed in Chapter 9, and with the
    same settings and seed it makes the same updates. The book's names map to
    ``max_quiet_passes`` -> ``max_passes``, ``max_passes`` -> ``max_iter`` and
    ``passes`` -> ``n_iter_``; its defaults are ``gamma=0.1``, ``coef0=1.0``,
    ``max_quiet_passes=5``, ``max_passes=200`` and ``random_state=0``::

        KernelSVM(kernel="rbf", C=1.0, gamma=0.1, max_passes=5, max_iter=200, random_state=0)

    On overlapping data a few multipliers can keep changing by small amounts,
    so the quiet sweeps may never come; set ``max_iter`` to bound the run time.

    Parameters
    ----------
    C : float, default=1.0
        Penalty for margin violations.
    kernel : {'linear', 'rbf', 'poly'} or callable, default='rbf'
        Kernel function; a callable receives (X, Y) and returns the Gram matrix.
    degree : int, default=3
        Degree of the polynomial kernel.
    gamma : {'scale', 'auto'} or float, default='scale'
        Kernel coefficient for 'rbf' and 'poly' (sklearn conventions).
    coef0 : float, default=0.0
        Independent term of the polynomial kernel.
    tol : float, default=1e-3
        KKT violation tolerance.
    max_iter : int, default=-1
        Maximum number of sweeps (``selection='random'``) or pair updates
        (``selection='max_violation'``). -1 means 10,000 sweeps, or
        ``100 * n_samples + 10_000`` pair updates. A ``RuntimeWarning`` is
        issued whenever training stops at this limit.
    max_passes : int, default=10
        ``selection='random'`` only: stop after this many consecutive sweeps
        without an update.
    selection : {'random', 'max_violation'}, default='random'
        How the second multiplier is chosen. ``'random'`` is the simplified
        SMO described in the book. ``'max_violation'`` always optimizes the
        maximal violating pair (Keerthi et al., 2001), is deterministic and is
        usually much faster on more than a few hundred samples.
    verbose : bool, default=False
        Print progress.
    random_state : int, optional
        Seed for the random choice of the second multiplier.

    Attributes
    ----------
    support_vectors_ : ndarray, shape (n_SV, n_features)
    support_ : ndarray, shape (n_SV,)
        Indices of the support vectors in the training data.
    dual_coef_ : ndarray, shape (1, n_SV)
        ``alpha_i * y_i`` for the support vectors.
    intercept_ : ndarray, shape (1,)
    n_support_ : ndarray, shape (2,)
        Number of support vectors per class (ordered as ``classes_``).
    classes_ : ndarray, shape (2,)
    n_iter_ : int
        Number of sweeps (random) or pair updates (max_violation) run.
    alpha_ : ndarray, shape (n_samples,)
        All Lagrange multipliers. Points with a multiplier above ``1e-5``
        (or ``1e-3 * C`` if that is smaller) are the support vectors.
    """

    def __init__(
        self,
        C: float = 1.0,
        kernel: Union[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = "rbf",
        degree: int = 3,
        gamma: Union[str, float] = "scale",
        coef0: float = 0.0,
        tol: float = 1e-3,
        max_iter: int = -1,
        max_passes: int = 10,
        selection: str = "random",
        verbose: bool = False,
        random_state: Optional[int] = None,
    ):
        super().__init__(
            C=C, kernel=kernel, degree=degree, gamma=gamma, coef0=coef0, tol=tol,
            max_iter=max_iter, verbose=verbose, random_state=random_state,
        )
        self.max_passes = max_passes
        self.selection = selection
        self.n_iter_ = 0

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None
    ) -> "KernelSVM":
        """Fit with simplified SMO. ``sample_weight`` is not supported."""
        if sample_weight is not None:
            raise NotImplementedError("KernelSVM does not support sample_weight")
        if self.C <= 0:
            raise ValueError(f"C must be > 0, got {self.C}")
        X = check_features(X)
        self.classes_, y_bin = _binary_labels(y, X.shape[0], "KernelSVM")
        n_samples = X.shape[0]
        rng = np.random.default_rng(self.random_state)

        self._gamma_value = self._compute_gamma(X)
        K = self._compute_kernel_matrix(X)
        C, tol = float(self.C), float(self.tol)

        alpha = np.zeros(n_samples)
        # Multipliers and steps below this size count as zero (1e-5 in the book).
        small = min(1e-5, 1e-3 * C)
        # 'max_violation' accepts much smaller steps, down to the round-off of values near C.
        tiny = max(1e-10 * min(1.0, C), 4 * np.finfo(float).eps * C)
        min_step = small if self.selection == "random" else tiny
        errors = -y_bin.copy()  # f(x_k) - y_k with alpha = 0 and b = 0
        state = {"b": 0.0}

        def take_step(i: int, j: int) -> bool:
            """Jointly optimize alpha_i and alpha_j analytically; True if they moved."""
            b = state["b"]
            a_i_old, a_j_old = alpha[i], alpha[j]
            if y_bin[i] != y_bin[j]:
                L, H = max(0.0, a_j_old - a_i_old), min(C, C + a_j_old - a_i_old)
            else:
                L, H = max(0.0, a_i_old + a_j_old - C), min(C, a_i_old + a_j_old)
            if L >= H:
                return False
            eta = 2.0 * K[i, j] - K[i, i] - K[j, j]  # minus a squared distance
            if eta >= 0:
                if self.selection == "random":
                    return False  # try another partner later
                # Two copies of one point with different labels: the objective is linear
                # along this pair, so a tiny curvature sends the step to the box edge (LIBSVM).
                eta = -1e-12
            a_j = float(np.clip(a_j_old - y_bin[j] * (errors[i] - errors[j]) / eta, L, H))
            if abs(a_j - a_j_old) < min_step:
                return False
            a_i = a_i_old + y_bin[i] * y_bin[j] * (a_j_old - a_j)
            d_i, d_j = a_i - a_i_old, a_j - a_j_old

            b1 = b - errors[i] - y_bin[i] * d_i * K[i, i] - y_bin[j] * d_j * K[i, j]
            b2 = b - errors[j] - y_bin[i] * d_i * K[i, j] - y_bin[j] * d_j * K[j, j]
            if 0 < a_i < C:
                b_new = b1
            elif 0 < a_j < C:
                b_new = b2
            else:
                b_new = 0.5 * (b1 + b2)

            errors[:] += y_bin[i] * d_i * K[:, i] + y_bin[j] * d_j * K[:, j] + b_new - b
            alpha[i], alpha[j] = a_i, a_j
            state["b"] = b_new
            return True

        if self.selection == "random":
            max_sweeps = self.max_iter if self.max_iter > 0 else 10_000
            passes = 0
            sweeps = 0
            while passes < self.max_passes and sweeps < max_sweeps:
                sweeps += 1
                n_changed = 0
                i = -1
                while True:
                    # Next KKT violator after i, judged with the current errors.
                    r = y_bin[i + 1 :] * errors[i + 1 :]
                    a = alpha[i + 1 :]
                    violators = np.flatnonzero(((r < -tol) & (a < C)) | ((r > tol) & (a > 0)))
                    if len(violators) == 0:
                        break
                    moved = False
                    for i in (i + 1 + violators).tolist():
                        j = int(rng.integers(n_samples - 1))
                        j = j if j < i else j + 1  # uniform over all indices except i
                        if take_step(i, j):
                            n_changed += 1
                            moved = True
                            break  # the errors changed, so look for violators again
                    if not moved:
                        break
                passes = passes + 1 if n_changed == 0 else 0
                if self.verbose and sweeps % 10 == 0:
                    print(f"Sweep {sweeps}: {n_changed} pairs updated")
            hit_limit = passes < self.max_passes
        elif self.selection == "max_violation":
            # Keerthi et al. (2001): take the maximal violating pair,
            # i = argmin E over I_up and j = argmax E over I_low; stop when the
            # duality-gap proxy max(E_low) - min(E_up) falls below 2 * tol.
            max_steps = self.max_iter if self.max_iter > 0 else 100 * n_samples + 10_000
            pos = y_bin > 0
            # A multiplier this close to 0 or C has no room for a step of min_step.
            edge = 2 * min_step
            sweeps = 0
            hit_limit = True
            while sweeps < max_steps:
                in_up = (pos & (alpha < C - edge)) | (~pos & (alpha > edge))
                in_low = (pos & (alpha > edge)) | (~pos & (alpha < C - edge))
                if not in_up.any() or not in_low.any():
                    hit_limit = False
                    break
                e_up = np.where(in_up, errors, np.inf)
                e_low = np.where(in_low, errors, -np.inf)
                i, j = int(np.argmin(e_up)), int(np.argmax(e_low))
                if e_low[j] - e_up[i] < 2 * tol:
                    hit_limit = False
                    break
                sweeps += 1
                if not take_step(i, j):
                    break
        else:
            raise ValueError(
                f"selection must be 'random' or 'max_violation', got {self.selection!r}"
            )
        if hit_limit:
            unit = "sweeps" if self.selection == "random" else "pair updates"
            warnings.warn(
                f"KernelSVM stopped after {sweeps} {unit} without converging to tol={tol:g}; "
                "increase max_iter, lower C or scale the features",
                RuntimeWarning,
                stacklevel=2,
            )
        b = state["b"]
        if self.selection == "max_violation":
            # The last pair update need not leave the best b. A free support vector lies on the
            # margin, so its error should be 0. Without any, every b between two limits is
            # optimal, and the middle is used, as in LIBSVM.
            free = (alpha > small) & (alpha < C - small)
            if free.any():
                b -= float(np.mean(errors[free]))
            elif np.isfinite(e_up[i]) and np.isfinite(e_low[j]):
                b -= float(e_up[i] + e_low[j]) / 2

        self.n_iter_ = sweeps
        sv = alpha > small
        self.support_ = np.where(sv)[0]
        self.support_vectors_ = X[sv]
        self.dual_coef_ = (alpha[sv] * y_bin[sv]).reshape(1, -1)
        self.intercept_ = np.array([b])
        self.n_support_ = np.array([np.sum(sv & (y_bin < 0)), np.sum(sv & (y_bin > 0))])
        self.alpha_ = alpha
        return self
