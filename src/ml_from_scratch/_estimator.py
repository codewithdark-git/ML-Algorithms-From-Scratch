"""Small estimator base class shared by every model in the package.

It gives each estimator scikit-learn style ``get_params`` / ``set_params``
(read from the ``__init__`` signature), a readable ``repr`` and a ``clone``
helper, so that pipelines and cross-validation can copy unfitted models.
"""

from __future__ import annotations

import copy
import inspect
from typing import Any


class BaseEstimator:
    """Mixin with ``get_params``, ``set_params`` and ``__repr__``.

    Hyperparameters are the named arguments of ``__init__``; each one must be
    stored on the instance under the same name (or exposed as a property).
    """

    @classmethod
    def _init_parameters(cls) -> dict[str, inspect.Parameter]:
        """Named arguments of ``__init__``; ``**kwargs`` adds those of the parent class."""
        found: dict[str, inspect.Parameter] = {}
        for klass in cls.__mro__:
            init = klass.__dict__.get("__init__")
            if init is None or klass is object:
                continue
            params = list(inspect.signature(init).parameters.values())[1:]  # skip self
            for p in params:
                if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                    found.setdefault(p.name, p)
            if not any(p.kind is p.VAR_KEYWORD for p in params):
                break
        return found

    @classmethod
    def _param_names(cls) -> list[str]:
        return list(cls._init_parameters())

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the estimator's hyperparameters as a dict."""
        out: dict[str, Any] = {}
        for name in self._param_names():
            value = getattr(self, name, None)
            out[name] = value
            if deep and hasattr(value, "get_params") and not isinstance(value, type):
                assert value is not None
                for key, sub in value.get_params(deep=True).items():
                    out[f"{name}__{key}"] = sub
        return out

    def set_params(self, **params: Any) -> "BaseEstimator":
        """Set hyperparameters; ``step__param`` sets a nested estimator's parameter."""
        valid = set(self._param_names())
        for key, value in params.items():
            name, _, sub_key = key.partition("__")
            if name not in valid:
                raise ValueError(
                    f"Invalid parameter {name!r} for {type(self).__name__}. "
                    f"Valid parameters: {sorted(valid)}"
                )
            if sub_key:
                getattr(self, name).set_params(**{sub_key: value})
            else:
                setattr(self, name, value)
        return self

    def __repr__(self) -> str:
        defaults = {name: p.default for name, p in self._init_parameters().items()}
        parts = []
        for name, value in self.get_params(deep=False).items():
            default = defaults.get(name, inspect.Parameter.empty)
            try:
                same = bool(value == default)
            except Exception:
                same = False
            if not same:
                parts.append(f"{name}={value!r}")
        return f"{type(self).__name__}({', '.join(parts)})"


def clone(estimator: Any) -> Any:
    """Return an unfitted copy of ``estimator`` with the same hyperparameters.

    Estimators that expose ``get_params`` are rebuilt from their (shallow)
    parameters, with nested estimators cloned recursively. Anything else is
    deep-copied.
    """
    if hasattr(estimator, "get_params") and not isinstance(estimator, type):
        params = estimator.get_params(deep=False)
        new_params = {}
        for key, value in params.items():
            if hasattr(value, "get_params") and not isinstance(value, type):
                new_params[key] = clone(value)
            elif isinstance(value, list) and all(
                isinstance(v, tuple) and len(v) == 2 for v in value
            ):
                # Pipeline / FeatureUnion style list of (name, estimator) pairs.
                new_params[key] = [(n, clone(v)) for n, v in value]
            else:
                new_params[key] = copy.deepcopy(value)
        return type(estimator)(**new_params)
    return copy.deepcopy(estimator)
