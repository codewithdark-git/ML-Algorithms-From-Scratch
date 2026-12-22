"""ML From Scratch - Building Machine Learning Algorithms from First Principles.

Every public name is importable from the package root, for example
``from ml_from_scratch import LinearRegression``. The names are loaded lazily
(PEP 562): ``import ml_from_scratch`` only imports NumPy, and a submodule such
as the matplotlib-based plotting helpers is imported the first time one of its
names is used. This keeps ``import ml_from_scratch`` fast.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.2.0"

# public name -> module that defines it
_LAZY_IMPORTS: dict[str, str] = {}


def _register(module: str, *names: str) -> None:
    for name in names:
        _LAZY_IMPORTS[name] = module


# Core optimization (Chapter 3)
_register(
    "ml_from_scratch.ch03_gradient_descent.optimization",
    "batch_gradient_descent",
    "stochastic_gradient_descent",
    "minibatch_gradient_descent",
    "gradient_descent",
    "learning_rate_schedule",
    "MomentumOptimizer",
)
# Linear models (Chapters 4, 5, 6)
_register("ml_from_scratch.ch04_linear_regression.linear_regression", "LinearRegression")
_register(
    "ml_from_scratch.ch06_regularized_regression.regularized_regression",
    "RidgeRegression",
    "LassoRegression",
    "ElasticNetRegression",
)
# Classification (Chapters 7-10)
_register("ml_from_scratch.ch07_logistic_regression.logistic_regression", "LogisticRegression")
_register(
    "ml_from_scratch.ch08_naive_bayes.naive_bayes", "GaussianNB", "MultinomialNB", "BernoulliNB"
)
_register("ml_from_scratch.ch09_svm.svm", "LinearSVM", "KernelSVM")
_register(
    "ml_from_scratch.ch10_decision_trees.trees", "DecisionTreeClassifier", "DecisionTreeRegressor"
)
# Clustering (Chapters 11, 12)
_register("ml_from_scratch.ch11_kmeans_clustering.clustering", "KMeans")
_register("ml_from_scratch.ch12_gaussian_mixture.clustering", "GaussianMixture")
# Neural networks (Chapter 13)
_register("ml_from_scratch.ch13_neural_networks.neural_networks", "MLPClassifier", "MLPRegressor")
# PINN (Chapter 14)
_register(
    "ml_from_scratch.ch14_pinn.pinn",
    "PINNBase",
    "PoissonEquation1D",
    "HeatEquation1D",
    "WaveEquation1D",
    "BurgersEquation1D",
    "create_pinn_data",
)
# Pipelines and production (Chapters 15, 16)
_register(
    "ml_from_scratch.ch15_pipelines_production.pipeline",
    "Pipeline",
    "FeatureUnion",
    "cross_val_score",
    "KFold",
    "StratifiedKFold",
)
_register(
    "ml_from_scratch.ch16_production_software.production",
    "ModelMonitor",
    "ModelSerializer",
    "ModelServer",
    "ExperimentTracker",
)
# Utilities
_register("ml_from_scratch.ch03_gradient_descent.validation", "validate_data", "check_array")
_register("ml_from_scratch.ch03_gradient_descent.randomness", "set_seed", "get_rng")
_register("ml_from_scratch._estimator", "clone")
_register(
    "ml_from_scratch.metrics.metrics",
    "mean_squared_error",
    "root_mean_squared_error",
    "mean_absolute_error",
    "r2_score",
    "accuracy_score",
    "precision_score",
    "recall_score",
    "f1_score",
    "roc_auc_score",
    "confusion_matrix",
    "silhouette_score",
    "silhouette_samples",
    "adjusted_rand_score",
)
_register(
    "ml_from_scratch.ch05_multiple_polynomial_regression.preprocessing",
    "StandardScaler",
    "SimpleImputer",
    "PolynomialFeatures",
    "train_test_split",
)
_register(
    "ml_from_scratch.datasets",
    "load_heart_disease",
    "make_regression",
    "make_classification",
    "make_blobs",
)
_register(
    "ml_from_scratch.utils.plotting",
    "plot_learning_curve",
    "plot_decision_boundary",
    "plot_regression_line",
    "plot_cost_comparison",
    "plot_feature_importance",
    "plot_confusion_matrix",
    "plot_silhouette_analysis",
    "plot_elbow_curve",
)

__all__ = sorted(_LAZY_IMPORTS)


def __getattr__(name: str) -> Any:
    module_name = _LAZY_IMPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value  # cache: later lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


if TYPE_CHECKING:  # pragma: no cover - static type checkers see eager imports
    from ml_from_scratch._estimator import clone
    from ml_from_scratch.ch03_gradient_descent.optimization import (
        MomentumOptimizer,
        batch_gradient_descent,
        gradient_descent,
        learning_rate_schedule,
        minibatch_gradient_descent,
        stochastic_gradient_descent,
    )
    from ml_from_scratch.ch03_gradient_descent.randomness import get_rng, set_seed
    from ml_from_scratch.ch03_gradient_descent.validation import check_array, validate_data
    from ml_from_scratch.ch04_linear_regression.linear_regression import LinearRegression
    from ml_from_scratch.ch05_multiple_polynomial_regression.preprocessing import (
        PolynomialFeatures,
        SimpleImputer,
        StandardScaler,
        train_test_split,
    )
    from ml_from_scratch.ch06_regularized_regression.regularized_regression import (
        ElasticNetRegression,
        LassoRegression,
        RidgeRegression,
    )
    from ml_from_scratch.ch07_logistic_regression.logistic_regression import LogisticRegression
    from ml_from_scratch.ch08_naive_bayes.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
    from ml_from_scratch.ch09_svm.svm import KernelSVM, LinearSVM
    from ml_from_scratch.ch10_decision_trees.trees import (
        DecisionTreeClassifier,
        DecisionTreeRegressor,
    )
    from ml_from_scratch.ch11_kmeans_clustering.clustering import KMeans
    from ml_from_scratch.ch12_gaussian_mixture.clustering import GaussianMixture
    from ml_from_scratch.ch13_neural_networks.neural_networks import MLPClassifier, MLPRegressor
    from ml_from_scratch.ch14_pinn.pinn import (
        BurgersEquation1D,
        HeatEquation1D,
        PINNBase,
        PoissonEquation1D,
        WaveEquation1D,
        create_pinn_data,
    )
    from ml_from_scratch.ch15_pipelines_production.pipeline import (
        FeatureUnion,
        KFold,
        Pipeline,
        StratifiedKFold,
        cross_val_score,
    )
    from ml_from_scratch.ch16_production_software.production import (
        ExperimentTracker,
        ModelMonitor,
        ModelSerializer,
        ModelServer,
    )
    from ml_from_scratch.datasets import (
        load_heart_disease,
        make_blobs,
        make_classification,
        make_regression,
    )
    from ml_from_scratch.metrics.metrics import (
        accuracy_score,
        adjusted_rand_score,
        confusion_matrix,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
        precision_score,
        r2_score,
        recall_score,
        roc_auc_score,
        root_mean_squared_error,
        silhouette_samples,
        silhouette_score,
    )
    from ml_from_scratch.utils.plotting import (
        plot_confusion_matrix,
        plot_cost_comparison,
        plot_decision_boundary,
        plot_elbow_curve,
        plot_feature_importance,
        plot_learning_curve,
        plot_regression_line,
        plot_silhouette_analysis,
    )
