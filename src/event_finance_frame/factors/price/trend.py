"""价格趋势结构与动量路径平滑度因子"""

from __future__ import annotations

import pandas as pd

from event_finance_frame.error import EventFinanceError, FactorErrorCode
from event_finance_frame.factors import factor

__all__ = [
    "high_52w",
    "mom_smooth_12_1",
    "mom_smooth_base",
]


@factor(
    "high_52w",
    source="prices",
    lookback=lambda window=252, **_: window,
    description="52 周新高距离因子 (adj_close / 过去 window 交易日最高 adj_close, George-Hwang 锚定效应)",
)
def high_52w(
    prices: pd.DataFrame | pd.Series,
    *,
    window: int = 252,
    price_col: str = "adj_close",
) -> pd.Series:
    """计算收盘价与过去 window 日最高价之比, 落在 (0, 1], 越接近 1 趋势越强"""
    cap = "high_52w"
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"window 必须是 >= 1 的整数, 实际为 {window!r}",
            capability=cap,
        )
    if isinstance(prices, pd.DataFrame):
        if price_col not in prices.columns:
            raise EventFinanceError(
                FactorErrorCode.MISSING_COLUMN,
                f"输入 DataFrame 缺少价格列 {price_col!r}",
                capability=cap,
            )
        series = prices[price_col]
    else:
        series = prices

    if series.empty:
        return pd.Series(dtype="float64", index=series.index, name="high_52w")

    px = series.astype("float64").where(lambda s: s > 0)
    roll_max = (
        px.groupby(level="ticker", sort=False)
        .rolling(window=window, min_periods=window)
        .max()
        .droplevel(0)
        .reindex(series.index)
    )
    result = (px / roll_max.where(roll_max > 0)).reindex(series.index)
    result.name = "high_52w"
    return result


@factor(
    "mom_smooth_base",
    source="log_returns",
    lookback=lambda window, skip=0, **_: window + skip,
    description="动量路径平滑度因子 (sum(lr) / sum(|lr|), 区分稳步上涨与剧烈震荡)",
)
def mom_smooth_base(
    log_returns: pd.DataFrame | pd.Series,
    window: int,
    *,
    skip: int = 0,
    col: str = "log_return",
) -> pd.Series:
    """计算带符号路径平滑度: sum(lr) / sum(|lr|), 落在 [-1, 1]"""
    cap = "mom_smooth_base"
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"window 必须是 >= 1 的整数, 实际为 {window!r}",
            capability=cap,
        )
    if isinstance(skip, bool) or not isinstance(skip, int) or skip < 0:
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"skip 必须是非负整数, 实际为 {skip!r}",
            capability=cap,
        )

    if isinstance(log_returns, pd.DataFrame):
        if col not in log_returns.columns:
            raise EventFinanceError(
                FactorErrorCode.MISSING_COLUMN,
                f"输入 DataFrame 缺少对数收益率列 {col!r}",
                capability=cap,
            )
        series = log_returns[col]
    else:
        series = log_returns

    out_name = f"mom_smooth_{window}_{skip}"
    if series.empty:
        return pd.Series(dtype="float64", index=series.index, name=out_name)

    values = series.astype("float64")
    num = (
        values.groupby(level="ticker", sort=False)
        .rolling(window=window, min_periods=window)
        .sum()
        .droplevel(0)
    )
    den = (
        values.abs()
        .groupby(level="ticker", sort=False)
        .rolling(window=window, min_periods=window)
        .sum()
        .droplevel(0)
    )
    ratio = num / den.where(den > 1e-12)
    if skip > 0:
        ratio = ratio.groupby(level="ticker", sort=False).shift(skip)
    result = ratio.reindex(series.index)
    result.name = out_name
    return result


@factor(
    "mom_smooth_12_1",
    source="log_returns",
    lookback=252,
    description="12-1 月动量路径平滑度因子 (window=231, skip=21)",
)
def mom_smooth_12_1(
    log_returns: pd.DataFrame | pd.Series, *, col: str = "log_return"
) -> pd.Series:
    out = mom_smooth_base(log_returns, window=231, skip=21, col=col)
    out.name = "mom_smooth_12_1"
    return out
