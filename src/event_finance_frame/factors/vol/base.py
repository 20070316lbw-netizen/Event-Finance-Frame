"""通用波动率因子算子: 基于 SQL PIT 波动率表宏面板的跳期后移提取"""

from __future__ import annotations

import pandas as pd

from event_finance_frame.error import EventFinanceError, FactorErrorCode
from event_finance_frame.factors import factor

__all__ = [
    "downside_vol_base",
    "parkinson_vol_base",
    "vol_base",
]


def _extract_vol_series(
    vol_panel: pd.DataFrame | pd.Series,
    *,
    window: int,
    min_window: int,
    skip: int,
    annualize: bool,
    col: str,
    prefix: str,
    capability: str,
) -> pd.Series:
    if isinstance(window, bool) or not isinstance(window, int) or window < min_window:
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"window 必须是 >= {min_window} 的整数, 实际为 {window!r}",
            capability=capability,
        )
    if isinstance(skip, bool) or not isinstance(skip, int) or skip < 0:
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"skip 必须是非负整数, 实际为 {skip!r}",
            capability=capability,
        )
    if not isinstance(annualize, bool):
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"annualize 必须是 bool, 实际为 {type(annualize).__name__}",
            capability=capability,
        )

    if isinstance(vol_panel, pd.DataFrame):
        if col not in vol_panel.columns:
            raise EventFinanceError(
                FactorErrorCode.MISSING_COLUMN,
                f"输入 DataFrame 缺少波动率列 {col!r}",
                capability=capability,
            )
        series = vol_panel[col]
    else:
        series = vol_panel

    out_name = f"{prefix}_{window}_{skip}"
    if series.empty:
        return pd.Series(dtype="float64", index=series.index, name=out_name)

    values = series.astype("float64")
    if skip > 0:
        values = values.groupby(level="ticker", sort=False).shift(skip)
    result = values.reindex(series.index)
    result.name = out_name
    return result


@factor(
    "vol_base",
    source="realized_volatility",
    lookback=lambda window=20, skip=0, **_: skip + 1,
    source_params=lambda window=20, annualize=True, **_: {
        "n_periods": window,
        "annualize": annualize,
    },
    description="基于 PIT SQL 已实现波动率面板的通用波动率因子 (支持 skip 后移)",
)
def vol_base(
    vol_panel: pd.DataFrame | pd.Series,
    window: int = 20,
    *,
    skip: int = 0,
    annualize: bool = True,
    col: str = "realized_vol",
) -> pd.Series:
    """提取 PIT 已实现波动率 (自然正值; 低波选股时可在组合 YAML 中配负权重)"""
    return _extract_vol_series(
        vol_panel,
        window=window,
        min_window=2,
        skip=skip,
        annualize=annualize,
        col=col,
        prefix="vol",
        capability="vol_base",
    )


@factor(
    "downside_vol_base",
    source="downside_volatility",
    lookback=lambda window=20, skip=0, **_: skip + 1,
    source_params=lambda window=20, annualize=True, **_: {
        "n_periods": window,
        "annualize": annualize,
    },
    description="基于 PIT SQL 下行波动率面板的通用下行半波因子 (支持 skip 后移)",
)
def downside_vol_base(
    vol_panel: pd.DataFrame | pd.Series,
    window: int = 20,
    *,
    skip: int = 0,
    annualize: bool = True,
    col: str = "downside_vol",
) -> pd.Series:
    """提取 PIT 下行波动率 (自然正值; 低波选股时可在组合 YAML 中配负权重)"""
    return _extract_vol_series(
        vol_panel,
        window=window,
        min_window=2,
        skip=skip,
        annualize=annualize,
        col=col,
        prefix="downside_vol",
        capability="downside_vol_base",
    )


@factor(
    "parkinson_vol_base",
    source="parkinson_volatility",
    lookback=lambda window=20, skip=0, **_: skip + 1,
    source_params=lambda window=20, annualize=True, **_: {
        "n_periods": window,
        "annualize": annualize,
    },
    description="基于 PIT SQL Parkinson 日内极差波动率面板的通用极差波动率因子",
)
def parkinson_vol_base(
    vol_panel: pd.DataFrame | pd.Series,
    window: int = 20,
    *,
    skip: int = 0,
    annualize: bool = True,
    col: str = "parkinson_vol",
) -> pd.Series:
    """提取 PIT Parkinson 日内极差波动率 (自然正值; 低波选股时可在组合 YAML 中配负权重)"""
    return _extract_vol_series(
        vol_panel,
        window=window,
        min_window=1,
        skip=skip,
        annualize=annualize,
        col=col,
        prefix="parkinson_vol",
        capability="parkinson_vol_base",
    )
