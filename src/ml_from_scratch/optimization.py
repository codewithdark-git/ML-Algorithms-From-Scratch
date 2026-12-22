"""Gradient-descent optimizers (Chapter 3).

This module is the short import path ``ml_from_scratch.optimization``. The
implementation lives in :mod:`ml_from_scratch.ch03_gradient_descent.optimization`;
both paths give the same objects.
"""

from ml_from_scratch.ch03_gradient_descent.optimization import (
    MomentumOptimizer,
    batch_gradient_descent,
    gradient_descent,
    learning_rate_schedule,
    minibatch_gradient_descent,
    stochastic_gradient_descent,
)

__all__ = [
    "MomentumOptimizer",
    "batch_gradient_descent",
    "gradient_descent",
    "learning_rate_schedule",
    "minibatch_gradient_descent",
    "stochastic_gradient_descent",
]
