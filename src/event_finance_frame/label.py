"""对数据库内数据生成标签"""

from __future__ import annotations

import pandas as pd

__all__ = ["label_future_return"]


def _end_date(df: pd.DataFrame, calendar: pd.DataFrame, horizon: int) -> pd.Series:
    """根据交易日历, 批量计算 df 中每个日期往后数第 horizon 个交易日的日期

    供 market_calendar 表使用
    """

    days = pd.to_datetime(calendar.loc[calendar["is_open"], "date"]).sort_values()

    mapping = pd.Series(days.array, index=days).shift(
        -horizon
    )  # 将值整体向上移动 horizon 位, 索引不变

    return pd.to_datetime(df["date"]).map(
        mapping
    )  # 每个索引日期对应的就是它后面第 horizon 个交易日


def label_future_return(
    df: pd.DataFrame,
    calendar: pd.DataFrame,
    horizon: int = 1,
    *,
    col: str = "adj_close",
) -> pd.Series:
    """计算未来 N 个交易日的简单收益率

    Args:
        df: 普通索引 DataFrame, 必需列为 date, ticker 和 col 指定的价格列
        calendar: 交易日历 DataFrame, 必需列为 date 和布尔列 is_open
        horizon: 向前跨度的开盘交易日数, 默认 1
        col: 用于计算收益率的价格列名, 默认 "adj_close"

    Returns:
        pd.Series: 沿用 df 索引的未来简单收益率序列, name 为 "future_return"
        目标交易日超出日历末尾, 当前日期不在开盘日中或目标日缺行情时返回 NaN

    Raises:
        KeyError: df 或 calendar 缺少必需列
        ValueError: 日期列无法解析或 (ticker, date) 存在重复行

    Example:
        >>> cal = pd.DataFrame({
        ...     "date": ["2024-01-02", "2024-01-03"],
        ...     "is_open": [True, True],
        ... })
        >>> px = pd.DataFrame({
        ...     "date": ["2024-01-02", "2024-01-03"],
        ...     "ticker": ["A", "A"],
        ...     "adj_close": [100.0, 110.0],
        ... })
        >>> label_future_return(px, cal, horizon=1).round(6).tolist()
        [0.1, nan]
    """

    end = _end_date(df, calendar, horizon)

    prices = df.assign(date=pd.to_datetime(df["date"])).set_index(["ticker", "date"])[
        col
    ]  # assign() 只返回新列, 不做修改

    future = prices.reindex(
        pd.MultiIndex.from_arrays([df["ticker"], end])
    )  # reindex 按照新索引去查表, 找到对应就取出来, 没找到就返回 NAN, 索引变成 ticker, end
    future.index = df.index  # 把索引再改回来

    return (future / df[col] - 1).rename("future_return")
