"""预设经典波动率因子 (基于 SQL PIT 波动率表宏)"""

from __future__ import annotations

import pandas as pd

from event_finance_frame.factors import factor
from event_finance_frame.factors.vol.base import (
    downside_vol_base,
    parkinson_vol_base,
    vol_base,
)

__all__ = [
    "downside_vol_60",
    "parkinson_vol_20",
    "vol_20",
    "vol_60",
    "vol_126",
]


@factor(
    "vol_20",
    source="realized_volatility",
    lookback=1,
    source_params={"n_periods": 20, "annualize": True},
    description="20 交易日年化已实现波动率",
)
def vol_20(vol_panel: pd.DataFrame | pd.Series, *, col: str = "realized_vol") -> pd.Series:
    out = vol_base(vol_panel, window=20, skip=0, annualize=True, col=col)
    out.name = "vol_20"
    return out


@factor(
    "vol_60",
    source="realized_volatility",
    lookback=1,
    source_params={"n_periods": 60, "annualize": True},
    description="60 交易日年化已实现波动率",
)
def vol_60(vol_panel: pd.DataFrame | pd.Series, *, col: str = "realized_vol") -> pd.Series:
    out = vol_base(vol_panel, window=60, skip=0, annualize=True, col=col)
    out.name = "vol_60"
    return out


@factor(
    "vol_126",
    source="realized_volatility",
    lookback=1,
    source_params={"n_periods": 126, "annualize": True},
    description="126 交易日(半年)年化已实现波动率",
)
def vol_126(vol_panel: pd.DataFrame | pd.Series, *, col: str = "realized_vol") -> pd.Series:
    out = vol_base(vol_panel, window=126, skip=0, annualize=True, col=col)
    out.name = "vol_126"
    return out


@factor(
    "downside_vol_60",
    source="downside_volatility",
    lookback=1,
    source_params={"n_periods": 60, "annualize": True},
    description="60 交易日年化下行半波波动率",
)
def downside_vol_60(
    vol_panel: pd.DataFrame | pd.Series, *, col: str = "downside_vol"
) -> pd.Series:
    out = downside_vol_base(vol_panel, window=60, skip=0, annualize=True, col=col)
    out.name = "downside_vol_60"
    return out


@factor(
    "parkinson_vol_20",
    source="parkinson_volatility",
    lookback=1,
    source_params={"n_periods": 20, "annualize": True},
    description="20 交易日年化 Parkinson 日内极差波动率",
)
def parkinson_vol_20(
    vol_panel: pd.DataFrame | pd.Series, *, col: str = "parkinson_vol"
) -> pd.Series:
    out = parkinson_vol_base(vol_panel, window=20, skip=0, annualize=True, col=col)
    out.name = "parkinson_vol_20"
    return out
