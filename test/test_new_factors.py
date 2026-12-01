"""测试 Batch 1 价量/波动率/流动性因子、Batch 2 SEC PIT 基本面因子、去极值/中性化与 YAML 回测"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from event_finance_frame import (
    Clock,
    EventFinanceError,
    FactorBundleConfig,
    FactorConfig,
    FactorErrorCode,
    FundamentalInput,
    PITDataView,
    ValidationErrorCode,
    combine_factor_scores,
    compute_factors_from_pit,
    discover_factors,
    get_factor,
    load_backtest_config,
    load_factor_bundle,
    run_backtest_from_config,
)
from event_finance_frame.calendar import load_calendar
from event_finance_frame.config import CONFIG, DB_STORAGE, DDL
from event_finance_frame.db.operation import read_sql
from event_finance_frame.factors.fundamental import (
    compute_pit_market_cap,
    compute_ttm_period,
    extract_latest_instant,
)
from event_finance_frame.factors.liq import (
    amihud_base,
    dollar_vol_ratio_base,
    pv_corr_base,
)
from event_finance_frame.factors.price import high_52w, mom_smooth_base, rev_base
from event_finance_frame.factors.vol import (
    max_ret_base,
    sharpe_mom_base,
    vol_base,
)


def _make_panel(rows: list[tuple[str, str, dict[str, float | None]]]) -> pd.DataFrame:
    flat = [{"date": d, "ticker": t, **vals} for d, t, vals in rows]
    df = pd.DataFrame(flat)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df.set_index(["date", "ticker"]).sort_index()


def test_new_factor_discovery_and_metadata_preservation():
    names = set(discover_factors())
    expected = {
        "mom_12_1",
        "mom_6_1",
        "mom_3_1",
        "mom_1m",
        "mom_base",
        "vol_base",
        "downside_vol_base",
        "parkinson_vol_base",
        "vol_20",
        "vol_60",
        "vol_126",
        "downside_vol_60",
        "parkinson_vol_20",
        "sharpe_mom_base",
        "sharpe_mom_12_1",
        "sharpe_mom_6_1",
        "max_ret_base",
        "max_ret_21",
        "rev_base",
        "rev_5d",
        "rev_1m",
        "high_52w",
        "mom_smooth_base",
        "mom_smooth_12_1",
        "amihud_base",
        "amihud_21",
        "amihud_60",
        "dollar_vol_ratio_base",
        "dollar_vol_ratio_5_60",
        "pv_corr_base",
        "pv_corr_20",
        "roe",
        "roa",
        "cfo_to_assets",
        "accruals",
        "book_to_market",
        "earnings_yield",
        "cfo_yield",
        "buyback_yield",
        "eps_yoy",
        "net_income_yoy",
    }
    assert expected <= names
    # 兼容既有断言: mom_12_1 元信息保持原样
    assert get_factor("mom_12_1").metadata == {"source": "log_returns", "lookback": 252}


def test_batch1_vol_price_and_liquidity_operators():
    dates = pd.bdate_range("2024-01-02", periods=6)
    lrs_aaa = [np.nan, 0.01, 0.02, -0.01, 0.03, 0.02]
    lr_panel = _make_panel(
        [(d.strftime("%Y-%m-%d"), "AAA", {"log_return": v}) for d, v in zip(dates, lrs_aaa, strict=True)]
    )

    # sharpe_mom_base (window=3, skip=1)
    sm = sharpe_mom_base(lr_panel, window=3, skip=1)
    win_lrs = [0.01, 0.02, -0.01]
    exp_sm = sum(win_lrs) / (float(np.std(win_lrs, ddof=1)) * math.sqrt(252.0))
    assert sm.loc[(dates[4], "AAA")] == pytest.approx(exp_sm)

    # zero-vol guard -> NaN
    flat_lr = _make_panel(
        [(d.strftime("%Y-%m-%d"), "ZZZ", {"log_return": 0.0}) for d in dates[:4]]
    )
    assert np.isnan(sharpe_mom_base(flat_lr, window=3).iloc[-1])

    # max_ret_base (top_n=2, window=4)
    mr = max_ret_base(lr_panel, window=4, top_n=2)
    assert mr.loc[(dates[4], "AAA")] == pytest.approx((0.02 + 0.03) / 2.0)

    # rev_base = -mom
    rv = rev_base(lr_panel, window=3, skip=0)
    assert rv.loc[(dates[5], "AAA")] == pytest.approx(-( -0.01 + 0.03 + 0.02))

    # mom_smooth_base: 单调上涨=1.0, 混合有正有负 < 1.0
    ms = mom_smooth_base(lr_panel, window=3, skip=0)
    assert ms.loc[(dates[3], "AAA")] == pytest.approx(
        (0.01 + 0.02 - 0.01) / (0.01 + 0.02 + 0.01)
    )
    assert ms.loc[(dates[4], "AAA")] < 1.0

    # high_52w / amihud / dollar_vol_ratio / pv_corr
    px_rows = [
        ("2024-01-02", "AAA", {"close": 100.0, "adj_close": 100.0, "volume": 1000.0}),
        ("2024-01-03", "AAA", {"close": 110.0, "adj_close": 110.0, "volume": 2000.0}),
        ("2024-01-04", "AAA", {"close": 121.0, "adj_close": 121.0, "volume": 4000.0}),
        ("2024-01-05", "AAA", {"close": 108.9, "adj_close": 108.9, "volume": 500.0}),
    ]
    px_panel = _make_panel(px_rows)
    h = high_52w(px_panel, window=3)
    assert h.loc[(pd.Timestamp("2024-01-04"), "AAA")] == pytest.approx(1.0)
    assert h.loc[(pd.Timestamp("2024-01-05"), "AAA")] == pytest.approx(108.9 / 121.0)

    am = amihud_base(px_panel, window=2, scale=1e6)
    r3 = abs(math.log(121.0 / 110.0)) / (121.0 * 4000.0) * 1e6
    r4 = abs(math.log(108.9 / 121.0)) / (108.9 * 500.0) * 1e6
    assert am.loc[(pd.Timestamp("2024-01-05"), "AAA")] == pytest.approx((r3 + r4) / 2.0)

    dvr = dollar_vol_ratio_base(px_panel, short_window=2, long_window=4)
    dvs = [100.0 * 1000.0, 110.0 * 2000.0, 121.0 * 4000.0, 108.9 * 500.0]
    assert dvr.loc[(pd.Timestamp("2024-01-05"), "AAA")] == pytest.approx(
        (sum(dvs[2:]) / 2.0) / (sum(dvs) / 4.0)
    )

    pvc = pv_corr_base(px_panel, window=3)
    xs = [math.log(110 / 100), math.log(121 / 110), math.log(108.9 / 121)]
    ys = [math.log(dvs[1]), math.log(dvs[2]), math.log(dvs[3])]
    assert pvc.loc[(pd.Timestamp("2024-01-05"), "AAA")] == pytest.approx(
        float(np.corrcoef(xs, ys)[0, 1])
    )

    # 参数校验
    with pytest.raises(EventFinanceError) as exc:
        vol_base(lr_panel, window=1)
    assert exc.value.code is FactorErrorCode.INVALID_ARGUMENT


def _create_full_synthetic_db() -> duckdb.DuckDBPyConnection:
    """构建包含价格、10:1 拆股、多行业成分和 SEC FY+YTD 财报的完整内存库"""
    con = duckdb.connect(":memory:")
    con.execute(read_sql(DDL / "prices.sql"))
    con.execute(read_sql(DDL / "universe.sql"))
    con.execute(read_sql(DDL / "fundamental_instant.sql"))
    con.execute(read_sql(DDL / "fundamental_period.sql"))

    # 30 个交易日横跨 2024-04 ~ 2024-07; NVDA_SIM 在 2024-06-10 发生 10:1 拆股
    # 设 2024-07-15 为当前截止日 T, 2024-04-19 流通股数=100(百万), close=800, 拆股后 2024-07-15 close=120
    # 正确 PIT 复权: adj_close(04-19) = 800 * 0.1 = 80, adj_close(07-15) = 120
    # MarketCap(07-15) = 100 * 800 * (120 / 80) = 120,000 (等价于拆股后股本 1000 * 120)
    dates = pd.bdate_range("2024-04-01", "2024-07-15")
    px_rows = []
    for idx, ts in enumerate(dates):
        d = ts.date()
        d_str = d.isoformat()
        # AAA: 稳健低波上涨 Tech
        p_a = 100.0 * (1.002 ** idx)
        px_rows.append((d_str, "AAA", p_a, p_a * 1.01, p_a * 0.99, p_a, p_a, 1_000_000))
        # BBB: 高波动震荡 Tech
        p_b = 50.0 * (1.03 if idx % 2 == 0 else 0.97)
        px_rows.append((d_str, "BBB", p_b, p_b * 1.04, p_b * 0.96, p_b, p_b, 500_000))
        # CCC: 10:1 拆股测试标的 (2024-06-10 拆股, 拆股前 close 800->880, 拆股后 close 100->120)
        if d < date(2024, 6, 10):
            close_c = 800.0 + (idx * 2.0)
            adj_c = close_c * 0.1
        else:
            close_c = 100.0 + (idx - 50) * 0.8
            if d == date(2024, 7, 15):
                close_c = 120.0
            adj_c = close_c
        px_rows.append((d_str, "CCC", close_c, close_c * 1.02, close_c * 0.98, close_c, adj_c, 2_000_000))
        # DDD: 单一独立行业 Energy (检验分组中性化退化逻辑)
        p_d = 40.0 * (1.001 ** idx)
        px_rows.append((d_str, "DDD", p_d, p_d * 1.01, p_d * 0.99, p_d, p_d, 800_000))

    con.executemany("INSERT INTO prices VALUES (?, ?, ?, ?, ?, ?, ?, ?)", px_rows)
    con.execute("""
        CREATE TABLE price_actions (date DATE, ticker VARCHAR, share_multiplier DOUBLE, cash_dividend DOUBLE);
        INSERT INTO price_actions VALUES ('2024-06-10', 'CCC', 10, 0), ('2024-06-20', 'CCC', 1, 4);
        UPDATE prices SET adj_close = adj_close * 0.96 WHERE ticker = 'CCC' AND date < '2024-06-20';
    """)
    load_calendar(con)

    con.executemany(
        "INSERT INTO universe VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("2024-04-01", "AAA", "0000000001", "Alpha", "NASDAQ", None, "Tech"),
            ("2024-04-01", "BBB", "0000000002", "Beta", "NASDAQ", None, "Tech"),
            ("2024-04-01", "CCC", "0000000003", "Gamma", "NYSE", None, "Tech"),
            ("2024-04-01", "DDD", "0000000004", "Delta", "NYSE", None, "Energy"),
        ],
    )

    inst_rows = [
        # AAA: 正常 USD 数据 + 一条 EUR 干扰单位
        ("0000000001", "us-gaap", "Assets", "USD", "2024-03-31", 1000.0, "a1", "2024-05-01", "10-Q", 2024, "Q1", None),
        ("0000000001", "us-gaap", "Assets", "EUR", "2024-06-30", 99999.0, "a-eur", "2024-07-05", "10-Q", 2024, "Q2", None),
        ("0000000001", "us-gaap", "StockholdersEquity", "USD", "2024-03-31", 500.0, "a1", "2024-05-01", "10-Q", 2024, "Q1", None),
        ("0000000001", "dei", "EntityCommonStockSharesOutstanding", "shares", "2024-04-19", 100.0, "a1", "2024-05-01", "10-Q", 2024, "Q1", None),
        # BBB
        ("0000000002", "us-gaap", "Assets", "USD", "2024-03-31", 2000.0, "b1", "2024-05-02", "10-Q", 2024, "Q1", None),
        ("0000000002", "us-gaap", "StockholdersEquity", "USD", "2024-03-31", 800.0, "b1", "2024-05-02", "10-Q", 2024, "Q1", None),
        ("0000000002", "dei", "EntityCommonStockSharesOutstanding", "shares", "2024-04-19", 200.0, "b1", "2024-05-02", "10-Q", 2024, "Q1", None),
        # CCC (拆股前 2024-04-19 股本 100.0)
        ("0000000003", "us-gaap", "Assets", "USD", "2024-03-31", 5000.0, "c1", "2024-05-03", "10-Q", 2024, "Q1", None),
        ("0000000003", "us-gaap", "StockholdersEquity", "USD", "2024-03-31", 3000.0, "c1", "2024-05-03", "10-Q", 2024, "Q1", None),
        ("0000000003", "dei", "EntityCommonStockSharesOutstanding", "shares", "2024-04-19", 100.0, "c1", "2024-05-03", "10-Q", 2024, "Q1", None),
        # DDD (仅有 EntityPublicFloat, 用于测试兜底)
        ("0000000004", "us-gaap", "Assets", "USD", "2024-03-31", 400.0, "d1", "2024-05-01", "10-Q", 2024, "Q1", None),
        ("0000000004", "us-gaap", "StockholdersEquity", "USD", "2024-03-31", 200.0, "d1", "2024-05-01", "10-Q", 2024, "Q1", None),
        ("0000000004", "dei", "EntityPublicFloat", "USD", "2024-04-19", 4000.0, "d1", "2024-05-01", "10-Q", 2024, "Q1", None),
    ]
    con.executemany("INSERT INTO fundamental_instant VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", inst_rows)

    # 期间表:
    # AAA: 完整 FY2023 (100) + Q1_2023 (20) + Q1_2024 (30) -> TTM = 100 + 30 - 20 = 110;
    #      再上一年的 FY2022 (80) -> 用于验证 net_income_yoy = (110 - 80) / 80 = 0.375
    #      现金流 CFO: FY2023=150, 6M_2023=60, 6M_2024=90 -> TTM=150+90-60=180
    #      回购: FY2023=50, Q1_2023=10, Q1_2024=20 -> TTM=60
    # BBB: 连续 4 个单季 (不给出 FY, 测 4Q 回退): Q2_23=10, Q3_23=15, Q4_23=20, Q1_24=25 -> TTM=70
    period_rows = [
        ("0000000001", "us-gaap", "NetIncomeLoss", "USD", "2022-01-01", "2022-03-31", 15.0, "a0q1", "2022-05-01", "10-Q", 2022, "Q1", None),
        ("0000000001", "us-gaap", "NetIncomeLoss", "USD", "2022-01-01", "2022-12-31", 80.0, "a0", "2023-02-20", "10-K", 2022, "FY", None),
        ("0000000001", "us-gaap", "NetIncomeLoss", "USD", "2023-01-01", "2023-12-31", 100.0, "a0b", "2024-02-20", "10-K", 2023, "FY", None),
        ("0000000001", "us-gaap", "NetIncomeLoss", "USD", "2023-01-01", "2023-03-31", 20.0, "a1", "2023-05-01", "10-Q", 2023, "Q1", None),
        ("0000000001", "us-gaap", "NetIncomeLoss", "USD", "2024-01-01", "2024-03-31", 30.0, "a1", "2024-05-01", "10-Q", 2024, "Q1", None),
        ("0000000001", "us-gaap", "NetCashProvidedByUsedInOperatingActivities", "USD", "2023-01-01", "2023-12-31", 150.0, "a0b", "2024-02-20", "10-K", 2023, "FY", None),
        ("0000000001", "us-gaap", "NetCashProvidedByUsedInOperatingActivities", "USD", "2023-01-01", "2023-06-30", 60.0, "a2p", "2023-08-01", "10-Q", 2023, "Q2", None),
        ("0000000001", "us-gaap", "NetCashProvidedByUsedInOperatingActivities", "USD", "2024-01-01", "2024-06-30", 90.0, "a2c", "2024-07-10", "10-Q", 2024, "Q2", None),
        ("0000000001", "us-gaap", "PaymentsForRepurchaseOfCommonStock", "USD", "2023-01-01", "2023-12-31", 50.0, "a0b", "2024-02-20", "10-K", 2023, "FY", None),
        ("0000000001", "us-gaap", "PaymentsForRepurchaseOfCommonStock", "USD", "2023-01-01", "2023-03-31", 10.0, "a1", "2023-05-01", "10-Q", 2023, "Q1", None),
        ("0000000001", "us-gaap", "PaymentsForRepurchaseOfCommonStock", "USD", "2024-01-01", "2024-03-31", 20.0, "a1", "2024-05-01", "10-Q", 2024, "Q1", None),
        ("0000000001", "us-gaap", "EarningsPerShareDiluted", "USD/shares", "2023-01-01", "2023-12-31", 2.0, "a0b", "2024-02-20", "10-K", 2023, "FY", None),
        ("0000000001", "us-gaap", "EarningsPerShareDiluted", "USD/shares", "2022-01-01", "2022-12-31", 1.0, "a0", "2023-02-20", "10-K", 2022, "FY", None),
        # BBB: 4 独立单季
        ("0000000002", "us-gaap", "NetIncomeLoss", "USD", "2023-04-01", "2023-06-30", 10.0, "b_q2", "2023-08-01", "10-Q", 2023, "Q2", None),
        ("0000000002", "us-gaap", "NetIncomeLoss", "USD", "2023-07-01", "2023-09-30", 15.0, "b_q3", "2023-11-01", "10-Q", 2023, "Q3", None),
        ("0000000002", "us-gaap", "NetIncomeLoss", "USD", "2023-10-01", "2023-12-31", 20.0, "b_q4", "2024-02-20", "10-K", 2023, "FY", None),
        ("0000000002", "us-gaap", "NetIncomeLoss", "USD", "2024-01-01", "2024-03-31", 25.0, "b_q1", "2024-05-02", "10-Q", 2024, "Q1", None),
        ("0000000002", "us-gaap", "NetCashProvidedByUsedInOperatingActivities", "USD", "2023-01-01", "2023-12-31", 90.0, "b0", "2024-02-20", "10-K", 2023, "FY", None),
        ("0000000002", "us-gaap", "PaymentsForRepurchaseOfCommonStock", "USD", "2023-01-01", "2023-12-31", 10.0, "b0", "2024-02-20", "10-K", 2023, "FY", None),
        # CCC / DDD 简化 FY 事实
        ("0000000003", "us-gaap", "NetIncomeLoss", "USD", "2023-01-01", "2023-12-31", 600.0, "c0", "2024-02-20", "10-K", 2023, "FY", None),
        ("0000000003", "us-gaap", "NetCashProvidedByUsedInOperatingActivities", "USD", "2023-01-01", "2023-12-31", 700.0, "c0", "2024-02-20", "10-K", 2023, "FY", None),
        ("0000000003", "us-gaap", "PaymentsForRepurchaseOfCommonStock", "USD", "2023-01-01", "2023-12-31", 100.0, "c0", "2024-02-20", "10-K", 2023, "FY", None),
        ("0000000004", "us-gaap", "NetIncomeLoss", "USD", "2023-01-01", "2023-12-31", 40.0, "d0", "2024-02-20", "10-K", 2023, "FY", None),
        ("0000000004", "us-gaap", "NetCashProvidedByUsedInOperatingActivities", "USD", "2023-01-01", "2023-12-31", 50.0, "d0", "2024-02-20", "10-K", 2023, "FY", None),
        ("0000000004", "us-gaap", "PaymentsForRepurchaseOfCommonStock", "USD", "2023-01-01", "2023-12-31", 0.0, "d0", "2024-02-20", "10-K", 2023, "FY", None),
    ]
    con.executemany(
        "INSERT INTO fundamental_period VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        period_rows,
    )
    return con


def test_fundamental_ttm_split_safe_mcap_and_pit_invariance():
    con = _create_full_synthetic_db()
    clk = Clock.from_duckdb(con)
    clk.seek("2024-07-15")
    pit = PITDataView(con, clk)

    fund_df = pit.fundamentals(n_reports=24)
    px_df = pit.prices(lookback=400, columns=["close", "adj_close", "share_multiplier"])

    # 单位过滤: AAA 的 Assets 必须取 USD=1000.0 而非 EUR=99999.0
    inst = extract_latest_instant(fund_df, ("Assets",), unit="USD", as_of_date=pit.now)
    assert inst.loc["AAA", "val"] == pytest.approx(1000.0)

    # TTM YTD 拆分 + 4Q 回退
    ni_ttm = compute_ttm_period(fund_df, ("NetIncomeLoss",), unit="USD", as_of_date=pit.now)
    assert ni_ttm["AAA"] == pytest.approx(110.0)  # FY(100) + Q1_24(30) - Q1_23(20)
    assert ni_ttm["BBB"] == pytest.approx(70.0)   # 10 + 15 + 20 + 25
    cfo_ttm = compute_ttm_period(
        fund_df, ("NetCashProvidedByUsedInOperatingActivities",), unit="USD", as_of_date=pit.now
    )
    assert cfo_ttm["AAA"] == pytest.approx(180.0)  # FY(150) + 6M_24(90) - 6M_23(60)

    # 拆股安全 PIT 市值: CCC 在 04-19 股本 100, 06-10 发生 10:1 拆股, 07-15 收盘价 120 -> 市值应为 100*10*120 = 120,000
    f_in = FundamentalInput(as_of_date=pit.now, fundamentals=fund_df, prices=px_df)
    mcap = compute_pit_market_cap(f_in)
    # 6 月分红影响复权价, 股本只随拆股变化
    assert mcap["CCC"] == pytest.approx(120_000.0)
    assert mcap["DDD"] > 0.0  # EntityPublicFloat 兜底生效

    # 批量从 PIT 计算质量/估值/成长/波动全套因子
    cfgs = [
        FactorConfig("roe"),
        FactorConfig("roa"),
        FactorConfig("cfo_to_assets"),
        FactorConfig("accruals"),
        FactorConfig("book_to_market"),
        FactorConfig("earnings_yield"),
        FactorConfig("cfo_yield"),
        FactorConfig("buyback_yield"),
        FactorConfig("eps_yoy"),
        FactorConfig("net_income_yoy"),
        FactorConfig("vol_20"),
        FactorConfig("downside_vol_60"),
        FactorConfig("parkinson_vol_20"),
    ]
    panel = compute_factors_from_pit(pit, cfgs)
    ts = pd.Timestamp("2024-07-15")
    today_row = panel.xs(ts, level="date")
    assert today_row.loc["AAA", "roe"] == pytest.approx(110.0 / 500.0)
    assert today_row.loc["AAA", "roa"] == pytest.approx(110.0 / 1000.0)
    assert today_row.loc["AAA", "cfo_to_assets"] == pytest.approx(180.0 / 1000.0)
    assert today_row.loc["AAA", "accruals"] == pytest.approx((110.0 - 180.0) / 1000.0)
    assert today_row.loc["AAA", "eps_yoy"] == pytest.approx((2.0 - 1.0) / 1.0)
    assert today_row.loc["AAA", "net_income_yoy"] == pytest.approx((110.0 - 85.0) / 85.0)
    assert today_row.loc["CCC", "book_to_market"] == pytest.approx(3000.0 / 120_000.0)
    assert today_row.loc["CCC", "earnings_yield"] == pytest.approx(600.0 / 120_000.0)

    # PIT 隔离测试: 注入 filed == T (2024-07-15) 的修订版及未来拆分, 结果必须纹丝不动
    con.execute(
        "INSERT INTO fundamental_instant VALUES ('0000000001', 'us-gaap', 'StockholdersEquity', 'USD', '2024-03-31', 999999.0, 'a1-rev', '2024-07-15', '10-Q/A', 2024, 'Q1', NULL)"
    )
    con.execute(
        "INSERT INTO prices VALUES ('2024-07-16', 'CCC', 60.0, 61.0, 59.0, 60.0, 60.0, 1000)"
    )
    panel_after = compute_factors_from_pit(pit, [FactorConfig("roe"), FactorConfig("book_to_market")])
    assert panel_after.xs(ts, level="date").loc["AAA", "roe"] == pytest.approx(
        today_row.loc["AAA", "roe"]
    )
    assert panel_after.xs(ts, level="date").loc["CCC", "book_to_market"] == pytest.approx(
        today_row.loc["CCC", "book_to_market"]
    )

    # 错误输入类型校验
    from event_finance_frame import run as reg_run

    with pytest.raises(EventFinanceError) as exc_bad_in:
        reg_run("roe", pd.DataFrame())
    assert exc_bad_in.value.code is ValidationErrorCode.INVALID_INPUT_TYPE
    con.close()


def test_winsorize_and_sub_industry_neutralization():
    cs = pd.DataFrame(
        {
            "f1": [10.0, 11.0, 12.0, 1000.0, 50.0],
        },
        index=pd.Index(["A", "B", "C", "D", "E"], name="ticker"),
    )

    # MAD 去极值把 1000.0 拉回到正常区间内
    bundle_w = FactorBundleConfig(
        name="win_test",
        combine="raw_weighted",
        winsorize=3.0,
        factors=(FactorConfig("roe", alias="f1", weight=1.0),),
    )
    res_w = combine_factor_scores(cs, bundle_w)
    assert res_w["D"] < 25.0

    # sub_industry 中性化: Tech 组内均值清零, Energy 单成员组退化为整体均值
    bundle_n = FactorBundleConfig(
        name="neu_test",
        combine="raw_weighted",
        neutralize="sub_industry",
        factors=(FactorConfig("roe", alias="f1", weight=1.0),),
    )
    cs_clean = pd.DataFrame({"f1": [10.0, 20.0, 30.0, 100.0]}, index=pd.Index(["A", "B", "C", "E"], name="ticker"))
    grp_clean = pd.Series(["Tech", "Tech", "Tech", "Energy"], index=cs_clean.index)
    res_n = combine_factor_scores(cs_clean, bundle_n, groups=grp_clean)
    assert res_n[["A", "B", "C"]].mean() == pytest.approx(0.0)
    assert res_n["E"] == pytest.approx(100.0 - cs_clean["f1"].mean())


def test_new_bundle_yamls_synthetic_backtest():
    con = _create_full_synthetic_db()
    base_cfg = load_backtest_config(CONFIG / "mom_equal_weight.yaml")

    for cfg_name in ("low_vol_60.yaml", "quality_value.yaml"):
        bundle = load_factor_bundle(cfg_name)
        assert bundle.factors
        test_cfg = replace(
            base_cfg,
            data=replace(base_cfg.data, start_date="2024-06-28", end_date="2024-07-15"),
            strategy=replace(
                base_cfg.strategy,
                factor_config=cfg_name,
                factor_bundle=bundle,
                top_k=2,
            ),
        )
        res, metrics = run_backtest_from_config(test_cfg, connection=con, write_log=False)
        assert metrics.n_days > 5
        assert len(res.events) >= 1
    con.close()


def test_real_lab_duckdb_new_bundles_smoke(tmp_path: Path):
    if not DB_STORAGE.exists():
        pytest.skip(f"{DB_STORAGE} 不存在, 跳过真实库多因子回测冒烟测试")

    base_cfg = load_backtest_config(CONFIG / "mom_equal_weight.yaml")
    smoke_cfg = replace(
        base_cfg,
        data=replace(base_cfg.data, start_date="2024-05-01", end_date="2024-06-28"),
    )

    for bundle_name in (
        "mom_low_vol.yaml",
        "price_vol_multi.yaml",
        "quality_value.yaml",
        "all_weather_multi.yaml",
    ):
        log_out = tmp_path / f"{bundle_name}.txt"
        res, metrics = run_backtest_from_config(
            smoke_cfg,
            factor_config_override=bundle_name,
            log_output_override=log_out,
        )
        assert metrics.n_days > 30
        assert metrics.n_trades >= 10
        assert len(res.events) >= 2
        assert metrics.final_equity > 0.0
        assert len(res.events[0].ticker_contexts) >= 30


def test_ttm_uses_four_quarters_when_only_standalone_q2_is_available():
    facts = pd.DataFrame(
        [
            ("2023-01-01", "2023-12-31", 100),
            ("2023-04-01", "2023-06-30", 20),
            ("2023-07-01", "2023-09-30", 30),
            ("2023-10-01", "2023-12-31", 40),
            ("2024-01-01", "2024-03-31", 15),
            ("2024-04-01", "2024-06-30", 30),
        ],
        columns=["start_date", "end_date", "val"],
    ).assign(
        ticker="AAA", fact_kind="period", tag="NetIncomeLoss",
        unit="USD", filed="2024-07-01", accn="a1",
    )
    ttm = compute_ttm_period(facts, ["NetIncomeLoss"], as_of_date=date(2024, 7, 15))
    assert ttm["AAA"] == 115


def test_price_factor_respects_selected_close_column():
    with _create_full_synthetic_db() as con:
        clock = Clock.from_duckdb(con)
        clock.seek("2024-06-10")
        pit = PITDataView(con, clock)
        config = [FactorConfig("high_52w", params={"window": 2})]
        raw = compute_factors_from_pit(pit, config, price_col="close", tickers="CCC")
        adjusted = compute_factors_from_pit(pit, config, price_col="adj_close", tickers="CCC")
    assert raw.iloc[-1]["high_52w"] < 0.2
    assert adjusted.iloc[-1]["high_52w"] == 1.0
