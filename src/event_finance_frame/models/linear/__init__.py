from sklearn.linear_model import (
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    QuantileRegressor,
    Ridge,
)

from .huber_quantile import HuberQuantileRegressor
from .torch_linear import torch_linear

__all__ = [
    "ElasticNet",
    "HuberQuantileRegressor",
    "HuberRegressor",
    "Lasso",
    "LinearRegression",
    "QuantileRegressor",
    "Ridge",
    "torch_linear",
]
