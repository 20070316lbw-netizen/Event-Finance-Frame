"""流动性与量价结构因子 (使用拆股不变的成交额 close * volume 与复权收益)"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from event_finance_frame.error import EventFinanceError, FactorErrorCode
from event_finance_frame.factors import factor

__all__ = [
    "amihud_21",
    "amihud_60",
    "amihud_base",
    "dollar_vol_ratio_5_60",
    "dollar_vol_ratio_base",
    "pv_corr_20",
    "pv_corr_base",
]


def _require_columns(prices: pd.DataFrame, required: tuple[str, ...], capability: str) -> None:
    if not isinstance(prices, pd.DataFrame):
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"输入必须是 DataFrame, 实际为 {type(prices).__name__}",
            capability=capability,
        )
    missing = [c for c in required if c not in prices.columns]
    if missing:
        raise EventFinanceError(
            FactorErrorCode.MISSING_COLUMN,
            f"输入行情 DataFrame 缺少必需列: {missing}",
            capability=capability,
        )


def _dollar_volume(prices: pd.DataFrame) -> pd.Series:
    close = prices["close"].astype("float64").where(lambda s: s > 0)
    vol = prices["volume"].astype("float64").where(lambda s: s > 0)
    return close * vol


def _daily_log_return(prices: pd.DataFrame, price_col: str) -> pd.Series:
    px = prices[price_col].astype("float64").where(lambda s: s > 0)
    prev = px.groupby(level="ticker", sort=False).shift(1)
    return np.log(px) - np.log(prev)


@factor(
    "amihud_base",
    source="prices",
    lookback=lambda window=21, **_: window + 1,
    description="Amihud 非流动性因子 (滚动均值 |log_return| / (close * volume) * scale)",
)
def amihud_base(
    prices: pd.DataFrame,
    window: int = 21,
    *,
    scale: float = 1e9,
    price_col: str = "adj_close",
) -> pd.Series:
    """计算 Amihud 非流动性因子 (拆股不变成交额; 值越大代表流动性越差)"""
    cap = "amihud_base"
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"window 必须是 >= 1 的整数, 实际为 {window!r}",
            capability=cap,
        )
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or scale <= 0
    ):
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"scale 必须是正有限实数, 实际为 {scale!r}",
            capability=cap,
        )
    _require_columns(prices, (price_col, "close", "volume"), cap)

    out_name = f"amihud_{window}"
    if prices.empty:
        return pd.Series(dtype="float64", index=prices.index, name=out_name)

    lr = _daily_log_return(prices, price_col)
    dv = _dollar_volume(prices)
    daily = (lr.abs() / dv) * float(scale)
    rolled = (
        daily.groupby(level="ticker", sort=False)
        .rolling(window=window, min_periods=window)
        .mean()
        .droplevel(0)
        .reindex(prices.index)
    )
    rolled.name = out_name
    return rolled


@factor(
    "amihud_21",
    source="prices",
    lookback=22,
    description="21 交易日 Amihud 非流动性因子",
)
def amihud_21(prices: pd.DataFrame, *, price_col: str = "adj_close") -> pd.Series:
    out = amihud_base(prices, window=21, price_col=price_col)
    out.name = "amihud_21"
    return out


@factor(
    "amihud_60",
    source="prices",
    lookback=61,
    description="60 交易日 Amihud 非流动性因子",
)
def amihud_60(prices: pd.DataFrame, *, price_col: str = "adj_close") -> pd.Series:
    out = amihud_base(prices, window=60, price_col=price_col)
    out.name = "amihud_60"
    return out


@factor(
    "dollar_vol_ratio_base",
    source="prices",
    lookback=lambda short_window=5, long_window=60, **_: max(short_window, long_window),
    description="成交额短期/长期均值比 (MA_short(close*vol) / MA_long(close*vol))",
)
def dollar_vol_ratio_base(
    prices: pd.DataFrame,
    short_window: int = 5,
    long_window: int = 60,
) -> pd.Series:
    """计算短期成交额均线与长期成交额均线之比 (衡量放量/缩量异动)"""
    cap = "dollar_vol_ratio_base"
    if isinstance(short_window, bool) or not isinstance(short_window, int) or short_window < 1:
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"short_window 必须是 >= 1 的整数, 实际为 {short_window!r}",
            capability=cap,
        )
    if isinstance(long_window, bool) or not isinstance(long_window, int) or long_window < 1:
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"long_window 必须是 >= 1 的整数, 实际为 {long_window!r}",
            capability=cap,
        )
    _require_columns(prices, ("close", "volume"), cap)

    out_name = f"dollar_vol_ratio_{short_window}_{long_window}"
    if prices.empty:
        return pd.Series(dtype="float64", index=prices.index, name=out_name)

    dv = _dollar_volume(prices)
    ma_short = (
        dv.groupby(level="ticker", sort=False)
        .rolling(window=short_window, min_periods=short_window)
        .mean()
        .droplevel(0)
        .reindex(prices.index)
    )
    ma_long = (
        dv.groupby(level="ticker", sort=False)
        .rolling(window=long_window, min_periods=long_window)
        .mean()
        .droplevel(0)
        .reindex(prices.index)
    )
    result = (ma_short / ma_long.where(ma_long > 0)).reindex(prices.index)
    result.name = out_name
    return result


@factor(
    "dollar_vol_ratio_5_60",
    source="prices",
    lookback=60,
    description="5 日 / 60 日成交额均线比",
)
def dollar_vol_ratio_5_60(prices: pd.DataFrame) -> pd.Series:
    out = dollar_vol_ratio_base(prices, short_window=5, long_window=60)
    out.name = "dollar_vol_ratio_5_60"
    return out


@factor(
    "pv_corr_base",
    source="prices",
    lookback=lambda window=20, **_: window + 1,
    description="量价相关性因子 (滚动窗口 log_return 与 ln(close * volume) 的 Pearson 相关系数)",
)
def pv_corr_base(
    prices: pd.DataFrame,
    window: int = 20,
    *,
    price_col: str = "adj_close",
) -> pd.Series:
    """计算滚动窗口内对数收益率与对数成交额的 Pearson 相关系数"""
    cap = "pv_corr_base"
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"window 必须是 >= 2 的整数, 实际为 {window!r}",
            capability=cap,
        )
    _require_columns(prices, (price_col, "close", "volume"), cap)

    out_name = f"pv_corr_{window}"
    if prices.empty:
        return pd.Series(dtype="float64", index=prices.index, name=out_name)

    lr = _daily_log_return(prices, price_col)
    log_dv = np.log(_dollar_volume(prices))
    valid = lr.notna() & log_dv.notna()
    x = lr.where(valid)
    y = log_dv.where(valid)

    w = float(window)
    sx = x.groupby(level="ticker", sort=False).rolling(window, min_periods=window).sum().droplevel(0)
    sy = y.groupby(level="ticker", sort=False).rolling(window, min_periods=window).sum().droplevel(0)
    sxx = (
        (x * x)
        .groupby(level="ticker", sort=False)
        .rolling(window, min_periods=window)
        .sum()
        .droplevel(0)
    )
    syy = (
        (y * y)
        .groupby(level="ticker", sort=False)
        .rolling(window, min_periods=window)
        .sum()
        .droplevel(0)
    )
    sxy = (
        (x * y)
        .groupby(level="ticker", sort=False)
        .rolling(window, min_periods=window)
        .sum()
        .droplevel(0)
    )

    cov = sxy - (sx * sy) / w
    vx = sxx - (sx * sx) / w
    vy = syy - (sy * sy) / w
    denom = np.sqrt(vx.where(vx > 1e-18) * vy.where(vy > 1e-18))
    corr = (cov / denom).clip(lower=-1.0, upper=1.0).reindex(prices.index)
    corr.name = out_name
    return corr


@factor(
    "pv_corr_20",
    source="prices",
    lookback=21,
    description="20 交易日量价相关性因子",
)
def pv_corr_20(prices: pd.DataFrame, *, price_col: str = "adj_close") -> pd.Series:
    out = pv_corr_base(prices, window=20, price_col=price_col)
    out.name = "pv_corr_20"
    return out
