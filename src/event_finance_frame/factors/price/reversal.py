"""短期反转因子 (基于对数收益率面板)"""

from __future__ import annotations

import pandas as pd

from event_finance_frame.factors import factor
from event_finance_frame.factors.mom.base import base_momfactor

__all__ = [
    "rev_1m",
    "rev_5d",
    "rev_base",
]


@factor(
    "rev_base",
    source="log_returns",
    lookback=lambda window, skip=0, **_: window + skip,
    description="短期反转因子 (过去 window 期对数收益取负, 支持 skip 后移)",
)
def rev_base(
    log_returns: pd.DataFrame | pd.Series,
    window: int,
    *,
    skip: int = 0,
    col: str = "log_return",
) -> pd.Series:
    """计算短期反转因子 (-mom), 数值越高表示前期跌幅越大、预期反弹越强"""
    out = -base_momfactor(log_returns, window=window, skip=skip, col=col)
    out.name = f"rev_{window}_{skip}"
    return out


@factor(
    "rev_5d",
    source="log_returns",
    lookback=5,
    description="5 交易日(周度)短期反转因子",
)
def rev_5d(log_returns: pd.DataFrame | pd.Series, *, col: str = "log_return") -> pd.Series:
    out = rev_base(log_returns, window=5, skip=0, col=col)
    out.name = "rev_5d"
    return out


@factor(
    "rev_1m",
    source="log_returns",
    lookback=21,
    description="21 交易日(月度)短期反转因子",
)
def rev_1m(log_returns: pd.DataFrame | pd.Series, *, col: str = "log_return") -> pd.Series:
    out = rev_base(log_returns, window=21, skip=0, col=col)
    out.name = "rev_1m"
    return out
