"""SEC PIT 基本面成长因子 (EPS YoY / 净利润 YoY)"""

from __future__ import annotations

import pandas as pd

from event_finance_frame.factors import (
    FundamentalInput,
    factor,
    validate_fundamental_input,
)
from event_finance_frame.factors.fundamental.ttm import (
    compute_ttm_period,
    to_factor_series,
)

__all__ = [
    "eps_yoy",
    "net_income_yoy",
]


@factor(
    "eps_yoy",
    source="fundamentals",
    lookback=1,
    source_params={"tags": ["EarningsPerShareDiluted"], "n_reports": 24},
    validator=validate_fundamental_input,
    description="PIT 稀释每股收益 TTM 同比增长率 ((EPS_TTM - EPS_TTM_1Y) / |EPS_TTM_1Y|)",
)
def eps_yoy(data: FundamentalInput) -> pd.Series:
    """计算 PIT 稀释 EPS TTM 同比增长率"""
    curr = compute_ttm_period(
        data.fundamentals,
        ("EarningsPerShareDiluted",),
        unit="USD/shares",
        as_of_date=data.as_of_date,
        offset_years=0,
    )
    prev = compute_ttm_period(
        data.fundamentals,
        ("EarningsPerShareDiluted",),
        unit="USD/shares",
        as_of_date=data.as_of_date,
        offset_years=1,
    )
    prev = prev.where(prev.abs() > 1e-6).dropna()
    common = curr.index.intersection(prev.index)
    vals = (curr.loc[common] - prev.loc[common]) / prev.loc[common].abs()
    return to_factor_series(vals, data.as_of_date, "eps_yoy")


@factor(
    "net_income_yoy",
    source="fundamentals",
    lookback=1,
    source_params={"tags": ["NetIncomeLoss"], "n_reports": 24},
    validator=validate_fundamental_input,
    description="PIT 净利润 TTM 同比增长率 ((NetIncome_TTM - NetIncome_TTM_1Y) / |NetIncome_TTM_1Y|)",
)
def net_income_yoy(data: FundamentalInput) -> pd.Series:
    """计算 PIT 净利润 TTM 同比增长率"""
    curr = compute_ttm_period(
        data.fundamentals,
        ("NetIncomeLoss",),
        unit="USD",
        as_of_date=data.as_of_date,
        offset_years=0,
    )
    prev = compute_ttm_period(
        data.fundamentals,
        ("NetIncomeLoss",),
        unit="USD",
        as_of_date=data.as_of_date,
        offset_years=1,
    )
    prev = prev.where(prev.abs() > 1e-6).dropna()
    common = curr.index.intersection(prev.index)
    vals = (curr.loc[common] - prev.loc[common]) / prev.loc[common].abs()
    return to_factor_series(vals, data.as_of_date, "net_income_yoy")
