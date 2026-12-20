"""Huber 化检查损失与 L2 正则的线性分位数回归 (IRLS 求解)"""

from __future__ import annotations

import numpy as np

__all__ = ["HuberQuantileRegressor"]


class HuberQuantileRegressor:
    """基于迭代重加权最小二乘的 Huber 化线性分位数回归器"""

    def __init__(
        self,
        alpha: float = 0.5,
        *,
        delta: float = 0.005,
        l2: float = 1e-3,
        max_iter: int = 20,
    ) -> None:
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.l2 = float(l2)
        self.max_iter = int(max_iter)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> HuberQuantileRegressor:
        """标准化特征并用 IRLS 拟合 Huber 化 L2 线性分位数回归

        Args:
            X: 二维特征矩阵, 形状为 (样本数, 特征数)
            y: 一维目标数组, 形状为 (样本数,)

        Returns:
            HuberQuantileRegressor: 拟合完成后的回归器自身

        Raises:
            np.linalg.LinAlgError: 正规方程奇异无法求解

        Example:
            >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
            >>> y = np.array([0.0, 1.0, 2.0, 3.0])
            >>> float(HuberQuantileRegressor(0.5).fit(X, y).predict([[2.0]])[0].round(2))
            2.0
        """
        x_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        mu = x_arr.mean(axis=0)
        sd = x_arr.std(axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)

        x_aug = np.column_stack([np.ones(len(x_arr)), (x_arr - mu) / sd])
        reg = np.eye(x_aug.shape[1], dtype=np.float64) * (len(x_arr) * self.l2)
        reg[0, 0] = 0.0

        beta = np.zeros(x_aug.shape[1], dtype=np.float64)
        beta[0] = float(np.quantile(y_arr, self.alpha))
        for _ in range(self.max_iter):
            resid = y_arr - x_aug @ beta
            w = np.where(resid >= 0.0, self.alpha, 1.0 - self.alpha) / np.maximum(
                np.abs(resid), self.delta
            )
            xw = x_aug * w[:, None]
            beta = np.linalg.solve(xw.T @ x_aug + reg, xw.T @ y_arr)

        self.mean_ = mu
        self.scale_ = sd
        self.coef_ = beta
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """输出样本的指定分位数预测值

        Args:
            X: 二维特征矩阵, 形状为 (样本数, 特征数)

        Returns:
            np.ndarray: 一维分位数预测数组

        Raises:
            TypeError: 尚未调用 fit 即执行预测

        Example:
            >>> X = np.array([[0.0], [1.0], [2.0]])
            >>> HuberQuantileRegressor(0.5).fit(X, X[:, 0]).predict(X).shape
            (3,)
        """
        x_arr = np.asarray(X, dtype=np.float64)
        x_aug = np.column_stack(
            [np.ones(len(x_arr)), (x_arr - self.mean_) / self.scale_]
        )
        return x_aug @ self.coef_
