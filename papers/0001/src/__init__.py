"""papers/0001 公共路径, 特征集合与实证常量定义"""

from __future__ import annotations

from pathlib import Path

from event_finance_frame.config import DUCKDB_PATH, ROOT
from event_finance_frame.factors.filing import FILING_FEATURES

PAPER_DIR = Path(__file__).resolve().parents[1]
PAPER_0001_DB = PAPER_DIR / "0001.duckdb"
LAB_DB = DUCKDB_PATH
MINUTE_DB = ROOT / "data" / "minute_bars.duckdb"
COMPANYFACTS_ZIP = ROOT / "data" / "companyfacts.zip"
RESULTS_DB = PAPER_DIR / "results.duckdb"
TABLES_DIR = PAPER_DIR / "tables"
FIGURES_DIR = PAPER_DIR / "figures"
PAPER_TEX_DIR = PAPER_DIR / "paper"

DAILY_FEATURES = [
    "mom_5d",
    "mom_21d",
    "mom_63d",
    "downside_vol_22d",
    "excess_vol_5d",
    "excess_vol_22d",
    "excess_vol_63d",
    "gk_vol_5d",
    "gk_vol_22d",
    "price_mom_20d",
    "excess_vol_ewma",
]

MARKET_FEATURES = [
    "market_vol_5d",
    "market_vol_22d",
    "market_mom_21d",
    "market_intraday_vol_1d",
    "market_intraday_vol_5d",
    "market_intraday_vol_22d",
    "cs_disp_5d",
]

INTRADAY_FEATURES = [
    "intraday_vol_1d",
    "intraday_vol_5d",
    "intraday_vol_22d",
    "total_vol_1d",
    "total_vol_5d",
    "total_vol_22d",
    "jump_vol_5d",
    "jump_vol_22d",
    "jump_ratio_5d",
    "jump_ratio_22d",
    "negative_vol_5d",
    "positive_vol_5d",
    "semivariance_asym_5d",
    "overnight_vol_5d",
    "overnight_share_5d",
    "overnight_share_22d",
    "rskew_5d",
    "total_vol_ratio_1d_22d",
    "intraday_range_5d",
    "vol_of_vol_22d",
    "total_vol_ewma",
]

HAR_CORE_FEATURES = [
    "intraday_vol_1d",
    "intraday_vol_5d",
    "intraday_vol_22d",
    "total_vol_1d",
    "total_vol_5d",
    "total_vol_22d",
    "jump_vol_5d",
    "jump_vol_22d",
    "negative_vol_5d",
    "positive_vol_5d",
    "overnight_vol_5d",
    "market_intraday_vol_1d",
    "market_intraday_vol_5d",
    "market_intraday_vol_22d",
]

F_DAILY = DAILY_FEATURES + MARKET_FEATURES
F_HF = INTRADAY_FEATURES + MARKET_FEATURES
F_BASE = DAILY_FEATURES + MARKET_FEATURES + INTRADAY_FEATURES
F_FULL = F_BASE + list(FILING_FEATURES)

ALPHA = 0.10
WINDOW_DAYS = 63
WARMUP_START = "2023-04-01"
EVAL_START = "2023-07-01"
FILING_CUTOFF = "2026-10-08"
SURVIVAL_SPLIT = "2025-04-08"

REGIME_NAMES = {
    0: "Post_Filing",
    1: "Quiet",
    2: "Event_Due",
}
REGIME_ORDER = ["Post_Filing", "Quiet", "Event_Due"]
