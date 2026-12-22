"""预测区间几何特征"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["interval_features"]


def interval_features(
    lower: pd.Series,
    upper: pd.Series,
    median: pd.Series,
    vol_w: pd.Series,
    *,
    horizon: int = 5,
) -> pd.DataFrame:
    """计算预测区间的宽度, 左右不对称性及标准化下界距离

    Args:
        lower: 预测区间下界序列 (累计对数超额收益小数)
        upper: 预测区间上界序列 (累计对数超额收益小数)
        median: 预测中位数序列 (累计对数超额收益小数)
        vol_w: 日尺度周度波动率序列 (如 har_tot_w)
        horizon: 持有期交易日数, 默认 5

    Returns:
        pd.DataFrame: 沿用 lower 索引的宽表, 列为 interval_width, interval_skew_asym, dist_lower_norm

    Raises:
        ValueError: horizon 非正

    Example:
        >>> s = lambda v: pd.Series([v])
        >>> interval_features(s(-0.02), s(0.04), s(0.01), s(0.01)).round(3).values.tolist()
        [[0.06, 0.0, 0.894]]
    """
    if horizon < 1:
        raise ValueError("horizon 必须为正整数")
    width = upper - lower
    skew = ((upper - median) - (median - lower)) / width.clip(lower=1e-4)
    dist_lower = -lower / (vol_w * np.sqrt(horizon)).clip(lower=1e-4)
    return pd.DataFrame(
        {
            "interval_width": width,
            "interval_skew_asym": skew,
            "dist_lower_norm": dist_lower,
        },
        index=lower.index,
    )
