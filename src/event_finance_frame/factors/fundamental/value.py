"""SEC PIT 基本面估值与股东回报因子 (Book-to-Market / Earnings Yield / CFO Yield / Buyback Yield)"""

from __future__ import annotations

import pandas as pd

from event_finance_frame.factors import (
    FundamentalInput,
    factor,
    validate_fundamental_input,
)
from event_finance_frame.factors.fundamental.ttm import (
    compute_pit_market_cap,
    compute_ttm_period,
    extract_latest_instant,
    to_factor_series,
)

__all__ = [
    "book_to_market",
    "buyback_yield",
    "cfo_yield",
    "earnings_yield",
]

_SHARE_TAGS = [
    "EntityCommonStockSharesOutstanding",
    "CommonStockSharesOutstanding",
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "EntityPublicFloat",
]


@factor(
    "book_to_market",
    source="fundamentals_prices",
    lookback=400,
    source_params={"tags": ["StockholdersEquity", *_SHARE_TAGS], "n_reports": 16},
    validator=validate_fundamental_input,
    description="PIT 账面市值比 (StockholdersEquity / 拆股免疫 PIT 市值)",
)
def book_to_market(data: FundamentalInput) -> pd.Series:
    """计算 PIT B/P 估值因子"""
    eq_df = extract_latest_instant(
        data.fundamentals, ("StockholdersEquity",), unit="USD", as_of_date=data.as_of_date
    )
    eq = eq_df["val"].where(eq_df["val"] > 0).dropna()
    mcap = compute_pit_market_cap(data)
    common = eq.index.intersection(mcap.index)
    vals = eq.loc[common] / mcap.loc[common]
    return to_factor_series(vals, data.as_of_date, "book_to_market")


@factor(
    "earnings_yield",
    source="fundamentals_prices",
    lookback=400,
    source_params={"tags": ["NetIncomeLoss", *_SHARE_TAGS], "n_reports": 16},
    validator=validate_fundamental_input,
    description="PIT 盈利收益率 (NetIncomeLoss TTM / 拆股免疫 PIT 市值)",
)
def earnings_yield(data: FundamentalInput) -> pd.Series:
    """计算 PIT E/P 估值因子"""
    ni = compute_ttm_period(
        data.fundamentals, ("NetIncomeLoss",), unit="USD", as_of_date=data.as_of_date
    )
    mcap = compute_pit_market_cap(data)
    common = ni.index.intersection(mcap.index)
    vals = ni.loc[common] / mcap.loc[common]
    return to_factor_series(vals, data.as_of_date, "earnings_yield")


@factor(
    "cfo_yield",
    source="fundamentals_prices",
    lookback=400,
    source_params={
        "tags": ["NetCashProvidedByUsedInOperatingActivities", *_SHARE_TAGS],
        "n_reports": 16,
    },
    validator=validate_fundamental_input,
    description="PIT 经营现金流收益率 (CFO TTM / 拆股免疫 PIT 市值)",
)
def cfo_yield(data: FundamentalInput) -> pd.Series:
    """计算 PIT CFO/P 估值因子"""
    cfo = compute_ttm_period(
        data.fundamentals,
        ("NetCashProvidedByUsedInOperatingActivities",),
        unit="USD",
        as_of_date=data.as_of_date,
    )
    mcap = compute_pit_market_cap(data)
    common = cfo.index.intersection(mcap.index)
    vals = cfo.loc[common] / mcap.loc[common]
    return to_factor_series(vals, data.as_of_date, "cfo_yield")


@factor(
    "buyback_yield",
    source="fundamentals_prices",
    lookback=400,
    source_params={
        "tags": ["PaymentsForRepurchaseOfCommonStock", *_SHARE_TAGS],
        "n_reports": 16,
    },
    validator=validate_fundamental_input,
    description="PIT 股票回购收益率 (PaymentsForRepurchaseOfCommonStock TTM / 拆股免疫 PIT 市值)",
)
def buyback_yield(data: FundamentalInput) -> pd.Series:
    """计算 PIT 回购收益率 (负向异常值截断为 0)"""
    repurchase = compute_ttm_period(
        data.fundamentals,
        ("PaymentsForRepurchaseOfCommonStock",),
        unit="USD",
        as_of_date=data.as_of_date,
    ).clip(lower=0.0)
    mcap = compute_pit_market_cap(data)
    common = repurchase.index.intersection(mcap.index)
    vals = repurchase.loc[common] / mcap.loc[common]
    return to_factor_series(vals, data.as_of_date, "buyback_yield")
