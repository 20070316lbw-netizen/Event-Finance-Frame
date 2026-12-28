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


def pre_sort_crossing_rate(
    df: pd.DataFrame,
    lo_col: str = "raw_lower",
    med_col: str = "raw_median",
    hi_col: str = "raw_upper",
) -> float:
    """计算重排前的原始分位数预测交叉比例

    Args:
        df: 任意索引, 包含下列三列的 DataFrame, NaN 比较为 False
        lo_col: 下分位列名, 默认 "raw_lower"
        med_col: 中位数列名, 默认 "raw_median"
        hi_col: 上分位列名, 默认 "raw_upper"

    Returns:
        float: 发生下界>中位, 中位>上界或下界>上界的样本比例, 空表返回 NaN

    Raises:
        KeyError: 缺少分位数预测列

    Example:
        >>> d = pd.DataFrame({"raw_lower": [0.1, -0.1], "raw_median": [0.0, 0.0], "raw_upper": [0.2, 0.2]})
        >>> pre_sort_crossing_rate(d)
        0.5
    """
    lo = df[lo_col].to_numpy(dtype=np.float64)
    med = df[med_col].to_numpy(dtype=np.float64)
    hi = df[hi_col].to_numpy(dtype=np.float64)
    return float(np.mean((lo > med) | (med > hi) | (lo > hi)))
