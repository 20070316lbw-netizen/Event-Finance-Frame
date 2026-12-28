import numpy as np
import pandas as pd


def quarter_windows(
    dates: pd.Series,
    min_start: str,
) -> list[tuple[pd.Timestamp, np.ndarray]]:
    """按自然季度生成样本外预测窗口起始日及布尔掩码

    Args:
        dates: 样本交易日序列, 任意索引, 忽略缺失日期
        min_start: 首次拟合截止日, 可以位于季中

    Returns:
        list[tuple[pd.Timestamp, np.ndarray]]: 各季度的 (首次指定日期或后续季初日期, 测试集布尔掩码) 列表

    Raises:
        ValueError: 不存在不早于 min_start 的有效样本

    Example:
        >>> s = pd.Series(pd.to_datetime(["2023-03-31", "2023-04-03", "2023-07-03"]))
        >>> len(quarter_windows(s, "2023-04-01"))
        2
    """
    dt = pd.to_datetime(dates)
    sub = dt[dt >= pd.Timestamp(min_start)]
    if sub.empty:
        raise ValueError(f"没有不早于 {min_start} 的预测样本")
    periods = sub.dt.to_period("Q").sort_values().unique()
    windows = []
    full_p = dt.dt.to_period("Q")
    for p in periods:
        q_start = p.start_time.normalize()
        mask = (full_p == p) & (dt >= pd.Timestamp(min_start))
        windows.append(
            (max(q_start, pd.Timestamp(min_start)), mask.to_numpy(dtype=bool))
        )
    return windows
