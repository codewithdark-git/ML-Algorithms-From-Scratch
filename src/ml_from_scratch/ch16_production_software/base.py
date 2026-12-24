"""Re-export of :class:`BaseLinearModel` so each chapter folder reads on its own.

The single maintained implementation is
:mod:`ml_from_scratch.ch04_linear_regression.base`.
"""

from ml_from_scratch.ch04_linear_regression.base import BaseLinearModel

__all__ = ["BaseLinearModel"]
