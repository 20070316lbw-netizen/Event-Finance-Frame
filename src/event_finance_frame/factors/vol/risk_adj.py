"""风险调整动量与尾部/彩票效应因子 (基于对数收益率面板)"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from event_finance_frame.error import EventFinanceError, FactorErrorCode
from event_finance_frame.factors import factor
from event_finance_frame.factors.mom.base import base_momfactor

__all__ = [
    "max_ret_21",
    "max_ret_base",
    "sharpe_mom_6_1",
    "sharpe_mom_12_1",
    "sharpe_mom_base",
]


def _extract_lr(log_returns: pd.DataFrame | pd.Series, col: str, capability: str) -> pd.Series:
    if isinstance(log_returns, pd.DataFrame):
        if col not in log_returns.columns:
            raise EventFinanceError(
                FactorErrorCode.MISSING_COLUMN,
                f"输入 DataFrame 缺少对数收益率列 {col!r}",
                capability=capability,
            )
        return log_returns[col]
    return log_returns


@factor(
    "sharpe_mom_base",
    source="log_returns",
    lookback=lambda window, skip=0, vol_window=None, **_: (
        max(window, window if vol_window is None else vol_window) + skip
    ),
    description="风险调整动量因子 (滚动对数动量 / 年化对数收益标准差)",
)
def sharpe_mom_base(
    log_returns: pd.DataFrame | pd.Series,
    window: int,
    *,
    skip: int = 0,
    vol_window: int | None = None,
    col: str = "log_return",
) -> pd.Series:
    """计算风险调整动量: mom(window, skip) / (std(vol_window, ddof=1).shift(skip) * sqrt(252))"""
    cap = "sharpe_mom_base"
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
    vw = window if vol_window is None else vol_window
    if isinstance(vw, bool) or not isinstance(vw, int) or vw < 2:
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"vol_window 必须是 >= 2 的整数, 实际为 {vw!r}",
            capability=cap,
        )

    series = _extract_lr(log_returns, col, cap)
    out_name = f"sharpe_mom_{window}_{skip}"
    if series.empty:
        return pd.Series(dtype="float64", index=series.index, name=out_name)

    mom = base_momfactor(series, window=window, skip=skip)
    values = series.astype("float64")
    vol = (
        values.groupby(level="ticker", sort=False)
        .rolling(window=vw, min_periods=vw)
        .std(ddof=1)
        .droplevel(0)
        * math.sqrt(252.0)
    )
    if skip > 0:
        vol = vol.groupby(level="ticker", sort=False).shift(skip)
    vol = vol.reindex(series.index)

    valid_vol = vol.where(vol > 1e-12)
    result = (mom / valid_vol).reindex(series.index)
    result.name = out_name
    return result


@factor(
    "sharpe_mom_12_1",
    source="log_returns",
    lookback=252,
    description="12-1 月风险调整动量 (window=231, skip=21)",
)
def sharpe_mom_12_1(
    log_returns: pd.DataFrame | pd.Series, *, col: str = "log_return"
) -> pd.Series:
    out = sharpe_mom_base(log_returns, window=231, skip=21, col=col)
    out.name = "sharpe_mom_12_1"
    return out


@factor(
    "sharpe_mom_6_1",
    source="log_returns",
    lookback=126,
    description="6-1 月风险调整动量 (window=105, skip=21)",
)
def sharpe_mom_6_1(
    log_returns: pd.DataFrame | pd.Series, *, col: str = "log_return"
) -> pd.Series:
    out = sharpe_mom_base(log_returns, window=105, skip=21, col=col)
    out.name = "sharpe_mom_6_1"
    return out


@factor(
    "max_ret_base",
    source="log_returns",
    lookback=lambda window=21, **_: window,
    description="滚动窗口最大单日收益 (前 top_n 日均值, 彩票效应因子)",
)
def max_ret_base(
    log_returns: pd.DataFrame | pd.Series,
    window: int = 21,
    *,
    top_n: int = 1,
    col: str = "log_return",
) -> pd.Series:
    """计算滚动窗口内最大的 top_n 个日对数收益均值 (自然值; 去彩票效应可在 YAML 配负权重)"""
    cap = "max_ret_base"
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"window 必须是 >= 1 的整数, 实际为 {window!r}",
            capability=cap,
        )
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1 or top_n > window:
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"top_n 必须在 [1, window] 之间, 实际为 {top_n!r} (window={window})",
            capability=cap,
        )

    series = _extract_lr(log_returns, col, cap)
    out_name = f"max_ret_{window}" if top_n == 1 else f"max_ret_{window}_top{top_n}"
    if series.empty:
        return pd.Series(dtype="float64", index=series.index, name=out_name)

    values = series.astype("float64")
    if top_n == 1:
        rolled = (
            values.groupby(level="ticker", sort=False)
            .rolling(window=window, min_periods=window)
            .max()
            .droplevel(0)
        )
        result = rolled.reindex(series.index)
        result.name = out_name
        return result

    parts: list[pd.Series] = []
    for _, grp in values.groupby(level="ticker", sort=False):
        arr = grp.to_numpy(dtype=np.float64, copy=False)
        out_arr = np.full(len(arr), np.nan, dtype=np.float64)
        if len(arr) >= window:
            win = np.lib.stride_tricks.sliding_window_view(arr, window)
            valid = ~np.isnan(win).any(axis=1)
            if np.any(valid):
                part = np.partition(win[valid], window - top_n, axis=1)[:, -top_n:]
                out_arr[window - 1 :][valid] = part.mean(axis=1)
        parts.append(pd.Series(out_arr, index=grp.index, dtype="float64"))

    result = pd.concat(parts).reindex(series.index)
    result.name = out_name
    return result


@factor(
    "max_ret_21",
    source="log_returns",
    lookback=21,
    description="21 交易日最大单日对数收益 (Bali-Cakici-Whitelaw 彩票效应)",
)
def max_ret_21(log_returns: pd.DataFrame | pd.Series, *, col: str = "log_return") -> pd.Series:
    out = max_ret_base(log_returns, window=21, top_n=1, col=col)
    out.name = "max_ret_21"
    return out
