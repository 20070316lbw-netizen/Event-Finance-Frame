"""分位数预测损失指标"""

from __future__ import annotations

import numpy as np
import pandas as pd


def pinball_loss(
    y: np.ndarray | pd.Series,
    q: np.ndarray | pd.Series,
    tau: float,
) -> np.ndarray:
    """计算指定分位点 tau 的 Pinball Loss (弹球损失)

    Args:
        y: 真实观测值序列
        q: 模型预测的 tau 分位数序列
        tau: 分位数水平, 需在 (0, 1) 内

    Returns:
        np.ndarray: 逐样本非负损失数组, 单位与 y 一致

    Raises:
        ValueError: tau 不在 (0, 1) 内

    Example:
        >>> pinball_loss(np.array([0.1, -0.1]), np.array([0.0, 0.0]), 0.5).tolist()
        [0.05, 0.05]
    """
    if not (0.0 < tau < 1.0):
        raise ValueError("tau 必须在 (0, 1) 内")
    diff = np.asarray(y, dtype=np.float64) - np.asarray(q, dtype=np.float64)
    return np.maximum(tau * diff, (tau - 1.0) * diff)
