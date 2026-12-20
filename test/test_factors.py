from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from event_finance_frame.factors import filing, har, interval, intraday, price


def test_price_factor_multi_stock_and_trading_halt() -> None:
    cal = pd.DataFrame(
        {"date": pd.date_range("2024-01-02", periods=4), "is_open": True}
    )
    # 股票 A 跳过 2024-01-03 模拟停牌, 且行序故意按 date 交错验证原索引对齐
    df = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-04", "2024-01-05"],
            "ticker": ["A", "B", "B", "A", "B", "A"],
            "open": [100.0, 50.0, 55.0, 110.0, 60.5, 121.0],
            "high": [105.0, 52.0, 58.0, 115.0, 62.0, 125.0],
            "low": [95.0, 48.0, 52.0, 105.0, 58.0, 118.0],
            "close": [100.0, 50.0, 55.0, 110.0, 60.5, 121.0],
            "adj_close": [100.0, 50.0, 55.0, 110.0, 60.5, 121.0],
            "in_index": True,
        },
        index=[10, 20, 30, 40, 50, 60],
    )
    px = price.PriceFactor(df, calendar=cal)

    mom1 = px.momentum(1)
    assert mom1.index.equals(df.index)
    # A 在 2024-01-04 (index=40) 前一日停牌, 必须为 NaN
    assert np.isnan(mom1.loc[40])
    assert mom1.loc[60] == pytest.approx(0.1)
    assert mom1.loc[30] == pytest.approx(0.1)

    # 缓存验证: 多次访问 px.ret 返回同一对象
    assert px.ret is px.ret
    assert px.anomaly().sum() == 0
    assert px.volatility(2, use_excess=False).loc[50] >= 0
    assert px.downside_volatility(2, use_excess=False).loc[50] >= 0
    assert px.gk_volatility(2).loc[50] > 0
    assert px.ewma_volatility(use_excess=False).loc[50] > 0
    assert px.cum_return(2, use_excess=False).loc[50] == pytest.approx(np.log(60.5 / 50.0))

    df_cs = pd.DataFrame(
        {"date": ["2024-01-02", "2024-01-02"], "ticker": ["A", "B"], "rx_daily": [0.0, 0.02]}
    )
    assert price.PriceFactor(df_cs).cross_sectional_dispersion(1).round(6).tolist() == [
        0.014142,
        0.014142,
    ]


def test_price_factor_single_stock_simple_df() -> None:
    df = pd.DataFrame({"adj_close": [100.0, 110.0, 121.0, 108.9]})
    px = price.PriceFactor(df)
    assert px.momentum(1).iloc[1] == pytest.approx(0.1)
    assert px.volatility(2, use_excess=False).notna().tolist() == [False, False, True, True]
    assert px.downside_volatility(2, use_excess=False).iloc[-1] > 0


def test_har_factor_and_interval_features() -> None:
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=5),
            "ticker": "A",
            "rv_ex_5m": [0.0004] * 5,
            "jump_ex_5m": [0.0001] * 5,
            "rs_neg_ex": [0.0003] * 5,
            "rs_pos_ex": [0.0001] * 5,
            "ov_var_ex": [0.0001] * 5,
            "tot_var_ex": [0.0005] * 5,
        }
    )
    h = har.HarFactor(df)
    assert h.rv(5).iloc[-1] == pytest.approx(0.02)
    assert h.tot(1).iloc[-1] == pytest.approx(np.sqrt(0.0005))
    assert h.jump(2).iloc[-1] == pytest.approx(0.01)
    assert h.jump_ratio(2).iloc[-1] == pytest.approx(0.25)
    assert h.semivariance_asym(2).iloc[-1] == pytest.approx(0.5)
    assert h.overnight_share(2).iloc[-1] == pytest.approx(0.2)
    assert h.vol_of_vol(2, min_periods=2).iloc[-1] == pytest.approx(0.0)
    assert h.rv_ewma().iloc[-1] == pytest.approx(np.sqrt(0.0005))

    iv = interval.interval_features(
        pd.Series([-0.02]), pd.Series([0.04]), pd.Series([0.01]), pd.Series([0.01])
    )
    assert iv.round(3).values.tolist() == [[0.06, 0.0, 0.894]]


def test_filing_factor_and_intraday_daily_prices() -> None:
    with duckdb.connect() as con:
        con.execute(
            "CREATE TABLE universe AS SELECT DATE '2024-01-01' AS snapshot_date, 'A' AS ticker, '1' AS cik"
        )
        con.execute(
            "CREATE TABLE filing_calendar AS SELECT '1' AS cik, 'a1' AS accn, DATE '2024-02-01' AS filed, '10-Q' AS form, DATE '2023-12-31' AS report_date"
        )
        keys = pd.DataFrame({"date": ["2024-02-01", "2024-02-02"], "ticker": ["A", "A"]})
        f = filing.FilingFactor(con, strict=True)
        aligned = f.align(keys).df()
        assert pd.isna(aligned["days_since_filing"].iloc[0])
        assert aligned["days_since_filing"].iloc[1] == 1

        feats = f.cycle_features(
            aligned["days_since_filing"],
            aligned["est_days_to_anniv"],
            pd.Series([0.01, 0.01]),
        )
        assert feats["filing_regime"].tolist() == [1, 0]

        con.execute("CREATE TABLE market_calendar(date DATE, is_open BOOLEAN)")
        con.execute(
            "CREATE TABLE prices(date DATE, ticker VARCHAR, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, adj_close DOUBLE)"
        )
        con.execute("INSERT INTO market_calendar VALUES ('2024-01-02', TRUE)")
        con.execute(
            "INSERT INTO prices VALUES ('2024-01-02', 'A', 10, 11, 9, 10, 10)"
        )
        rel = intraday.IntradayFactor(con, "2024-01-01", "2024-01-31").daily_prices()
        assert rel.fetchall()[0][1:3] == (1, "A")


def test_anomaly_and_momentum_names() -> None:
    df = pd.DataFrame({
        "adj_close": [100., 101., 10.],
        "rx_daily": [0., 0.01, -2.],
        "is_corp_action_anomaly": [False, False, True],
        "tot_var_ex": [0.01, 0.02, 4.],
        "ov_var_ex": [0.001, 0.002, 3.],
    })
    p = price.PriceFactor(df)
    assert p.momentum(1).name == "price_mom_1d"
    assert p.cum_return(1).name == "mom_1d"
    h = har.HarFactor(df)
    assert np.isnan(h.tot(1).iloc[-1])
    assert np.isnan(h.overnight_share(2).iloc[-1])
    assert h.rv_ewma().iloc[-1] == h.rv_ewma().iloc[-2]
    assert df.tot_var_ex.iloc[-1] == 4.
