"""SEC PIT 基本面质量因子 (ROE / ROA / CFO-to-Assets / Accruals)"""

from __future__ import annotations

import pandas as pd

from event_finance_frame.factors import (
    FundamentalInput,
    factor,
    validate_fundamental_input,
)
from event_finance_frame.factors.fundamental.ttm import (
    compute_ttm_period,
    extract_latest_instant,
    to_factor_series,
)

__all__ = [
    "accruals",
    "cfo_to_assets",
    "roa",
    "roe",
]

_NET_INCOME_TAGS = ("NetIncomeLoss",)
_CFO_TAGS = ("NetCashProvidedByUsedInOperatingActivities",)
_EQUITY_TAGS = ("StockholdersEquity",)
_ASSET_TAGS = ("Assets",)


@factor(
    "roe",
    source="fundamentals",
    lookback=1,
    source_params={"tags": ["NetIncomeLoss", "StockholdersEquity"], "n_reports": 16},
    validator=validate_fundamental_input,
    description="PIT 净资产收益率 (NetIncomeLoss TTM / StockholdersEquity)",
)
def roe(data: FundamentalInput) -> pd.Series:
    """计算 PIT ROE (分母净资产须严格为正)"""
    ni = compute_ttm_period(data.fundamentals, _NET_INCOME_TAGS, unit="USD", as_of_date=data.as_of_date)
    eq_df = extract_latest_instant(data.fundamentals, _EQUITY_TAGS, unit="USD", as_of_date=data.as_of_date)
    eq = eq_df["val"].where(eq_df["val"] > 0).dropna()
    common = ni.index.intersection(eq.index)
    vals = ni.loc[common] / eq.loc[common]
    return to_factor_series(vals, data.as_of_date, "roe")


@factor(
    "roa",
    source="fundamentals",
    lookback=1,
    source_params={"tags": ["NetIncomeLoss", "Assets"], "n_reports": 16},
    validator=validate_fundamental_input,
    description="PIT 总资产收益率 (NetIncomeLoss TTM / Assets)",
)
def roa(data: FundamentalInput) -> pd.Series:
    """计算 PIT ROA (分母总资产须严格为正)"""
    ni = compute_ttm_period(data.fundamentals, _NET_INCOME_TAGS, unit="USD", as_of_date=data.as_of_date)
    assets_df = extract_latest_instant(data.fundamentals, _ASSET_TAGS, unit="USD", as_of_date=data.as_of_date)
    assets = assets_df["val"].where(assets_df["val"] > 0).dropna()
    common = ni.index.intersection(assets.index)
    vals = ni.loc[common] / assets.loc[common]
    return to_factor_series(vals, data.as_of_date, "roa")


@factor(
    "cfo_to_assets",
    source="fundamentals",
    lookback=1,
    source_params={
        "tags": ["NetCashProvidedByUsedInOperatingActivities", "Assets"],
        "n_reports": 16,
    },
    validator=validate_fundamental_input,
    description="PIT 经营现金流资产比 (CFO TTM / Assets)",
)
def cfo_to_assets(data: FundamentalInput) -> pd.Series:
    """计算 PIT 经营活动现金流 / 总资产"""
    cfo = compute_ttm_period(data.fundamentals, _CFO_TAGS, unit="USD", as_of_date=data.as_of_date)
    assets_df = extract_latest_instant(data.fundamentals, _ASSET_TAGS, unit="USD", as_of_date=data.as_of_date)
    assets = assets_df["val"].where(assets_df["val"] > 0).dropna()
    common = cfo.index.intersection(assets.index)
    vals = cfo.loc[common] / assets.loc[common]
    return to_factor_series(vals, data.as_of_date, "cfo_to_assets")


@factor(
    "accruals",
    source="fundamentals",
    lookback=1,
    source_params={
        "tags": ["NetIncomeLoss", "NetCashProvidedByUsedInOperatingActivities", "Assets"],
        "n_reports": 16,
    },
    validator=validate_fundamental_input,
    description="PIT 应计项目比率 ((NetIncomeLoss TTM - CFO TTM) / Assets, 越低盈利质量越高)",
)
def accruals(data: FundamentalInput) -> pd.Series:
    """计算 PIT 应计异象因子 (自然值 = (净利润 - 经营现金流) / 总资产; 做多高质量可在 YAML 配负权重)"""
    ni = compute_ttm_period(data.fundamentals, _NET_INCOME_TAGS, unit="USD", as_of_date=data.as_of_date)
    cfo = compute_ttm_period(data.fundamentals, _CFO_TAGS, unit="USD", as_of_date=data.as_of_date)
    assets_df = extract_latest_instant(data.fundamentals, _ASSET_TAGS, unit="USD", as_of_date=data.as_of_date)
    assets = assets_df["val"].where(assets_df["val"] > 0).dropna()
    common = ni.index.intersection(cfo.index).intersection(assets.index)
    vals = (ni.loc[common] - cfo.loc[common]) / assets.loc[common]
    return to_factor_series(vals, data.as_of_date, "accruals")
