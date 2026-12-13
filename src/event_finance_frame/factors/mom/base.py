"""通用动量因子算子: 基于价格面板按股票分组错位求收益率"""

from __future__ import annotations

import pandas as pd

__all__ = ["base_momfactor"]


def base_momfactor(
    df: pd.DataFrame | pd.Series,
    window: int,
    *,
    skip: int = 0,
    col: str = "adj_close",
) -> pd.Series:
    """按 mom[t] = price[t - skip] / price[t - skip - window] - 1 计算动量因子

    Args:
        df: 按 ["date", "ticker"] 升序的 MultiIndex DataFrame 或 Series
        window: 回溯交易日数, 必须为正整数
        skip: 跳过最近交易日数, 默认 0
        col: 输入为 DataFrame 时提取的价格列名, 默认 "adj_close"

    Returns:
        pd.Series: 同索引动量序列, name 为 f"mom_{window}_{skip}", 样本不足时为 NaN

    Raises:
        KeyError: DataFrame 缺少指定 col 列或索引不含 ticker 层级

    Example:
        >>> idx = pd.MultiIndex.from_tuples(
        ...     [
        ...         (pd.Timestamp("2024-01-02"), "A"),
        ...         (pd.Timestamp("2024-01-03"), "A"),
        ...         (pd.Timestamp("2024-01-04"), "A"),
        ...     ],
        ...     names=["date", "ticker"],
        ... )
        >>> s = pd.Series([100.0, 110.0, 121.0], index=idx)
        >>> base_momfactor(s, window=1, skip=1).round(6).tolist()
        [nan, nan, 0.1]
    """
    series = df[col] if isinstance(df, pd.DataFrame) else df
    grouped = series.groupby(level="ticker", sort=False)
    out = grouped.shift(skip) / grouped.shift(skip + window) - 1
    out.name = f"mom_{window}_{skip}"
    return out
