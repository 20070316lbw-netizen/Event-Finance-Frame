"""点预测误差与截面 Rank IC 评价指标"""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


def evaluate_point(dates, actual, pred):
    """汇总点预测误差及逐日截面 Spearman 相关系数的等权均值

    Args:
        dates: 逐行交易日
        actual: 一维实际值, 与日期等长
        pred: 按行对应的一维预测, 与实际值同单位

    Returns:
        dict, n 为完整行数, mae 同目标单位, r2 至少需要两行,
        rank_ic 忽略常数截面, ic_days 为有效天数, 无法计算时返回 NaN

    Raises:
        ValueError: 数组长度不一致

    Example:
        >>> evaluate_point([1, 1], [1, 2], [1, 2])["rank_ic"].round(3)
        np.float64(1.0)
    """
    rows = pd.DataFrame(
        {
            "date": np.asarray(dates),
            "actual": np.asarray(actual),
            "pred": np.asarray(pred),
        }
    ).dropna()
    y, p = rows.actual, rows.pred
    ic = daily_rank_ic(rows.date, y, p)
    return {
        "n": len(y),
        "mae": (y - p).abs().mean(),
        "r2": r2_score(y, p) if len(y) > 1 else float("nan"),
        "rank_ic": ic.mean(),
        "ic_days": ic.count(),
    }


def daily_rank_ic(dates, actual, pred) -> pd.Series:
    """计算每日横截面 Spearman 相关系数

    Args:
        dates, actual, pred: 按位置对应的等长一维日期, 真实值和预测值

    Returns:
        日期升序的 rank_ic 序列, 忽略缺失行, 常数截面或不足两行返回 NaN

    Raises:
        ValueError: 输入长度不一致

    Example:
        >>> daily_rank_ic([1, 1], [1, 2], [2, 1]).tolist()
        [-1.0]
    """
    rows = pd.DataFrame(
        {
            "date": np.asarray(dates),
            "actual": np.asarray(actual),
            "pred": np.asarray(pred),
        }
    ).dropna()
    ranks = rows.groupby("date")[["actual", "pred"]].rank()
    centered = ranks - ranks.groupby(rows.date).transform("mean")
    den = centered.pow(2).groupby(rows.date).sum().prod(axis=1).pow(0.5)
    ic = (centered.actual * centered.pred).groupby(rows.date).sum() / den.where(den > 0)
    return ic.rename("rank_ic")
