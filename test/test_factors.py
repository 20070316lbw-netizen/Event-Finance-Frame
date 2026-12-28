from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from event_finance_frame.factors import filing, har, interval, intraday, price


def test_price_factor_multi_stock_and_trading_halt() -> None:
    cal = pd.DataFrame(
        {"date": pd.date_range("2024-01-02", periods=4), "is_open": True}
    )
    # 股票 A 跳过 2024-01-03 模拟停牌, 且行序故意按 date 交错验证原索引对齐
    df = pd.DataFrame(
        {
            "date": [
                "2024-01-02",
                "2024-01-02",
                "2024-01-03",
                "2024-01-04",
                "2024-01-04",
                "2024-01-05",
            ],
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
    px = price.PriceFactor(df, calendar_df=cal)
    panel = px.init_panel()

    mom1 = px.price_momentum(1)
    assert mom1.index.equals(df.index)
    # A 在 2024-01-04 (index=40) 前一日停牌, 必须为 NaN
    assert np.isnan(mom1.loc[40])
    assert mom1.loc[60] == pytest.approx(0.1)
    assert mom1.loc[30] == pytest.approx(0.1)

    assert panel["is_corp_action_anomaly"].sum() == 0
    assert px.rolling_volatility(2, col="r_daily").loc[50] >= 0
    assert px.downside_volatility(2, col="r_daily").loc[50] >= 0
    assert px.gk_volatility(2).loc[50] > 0
    assert px.ewma_volatility(col="r_daily").loc[50] > 0
    assert px.rolling_return(2, col="r_daily").loc[50] == pytest.approx(
        np.log(60.5 / 50.0)
    )

    df_cs = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-02"],
            "ticker": ["A", "B"],
            "rx_daily": [0.0, 0.02],
        }
    )
    px_cs = price.PriceFactor(df_cs)
    px_cs.init_panel()
    assert px_cs.cross_sectional_dispersion(1).round(6).tolist() == [
        0.014142,
        0.014142,
    ]


def test_price_factor_single_stock_simple_df() -> None:
    df = pd.DataFrame({"adj_close": [100.0, 110.0, 121.0, 108.9]})
    px = price.PriceFactor(df)
    px.init_panel()
    assert px.price_momentum(1).iloc[1] == pytest.approx(0.1)
    assert px.rolling_volatility(2, col="r_daily").notna().tolist() == [
        False,
        False,
        True,
        True,
    ]
    assert px.downside_volatility(2, col="r_daily").iloc[-1] > 0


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
    assert h.realized_vol(5).iloc[-1] == pytest.approx(0.02)
    assert h.total_vol(1).iloc[-1] == pytest.approx(np.sqrt(0.0005))
    assert h.jump_vol(2).iloc[-1] == pytest.approx(0.01)
    assert h.jump_ratio(2).iloc[-1] == pytest.approx(0.25)
    assert h.semivariance_asym(2).iloc[-1] == pytest.approx(0.5)
    assert h.overnight_share(2).iloc[-1] == pytest.approx(0.2)
    assert h.vol_of_vol(2, min_periods=2).iloc[-1] == pytest.approx(0.0)
    assert h.ewma_total_vol().iloc[-1] == pytest.approx(np.sqrt(0.0005))

    iv = interval.interval_features(
        pd.Series([-0.02]), pd.Series([0.04]), pd.Series([0.01]), pd.Series([0.01])
    )
    assert list(iv.columns) == [
        "interval_width",
        "interval_skew_asym",
        "dist_lower_norm",
    ]
    assert iv.round(3).values.tolist() == [[0.06, 0.0, 0.894]]


def test_filing_factor_and_intraday_init() -> None:
    universe_df = pd.DataFrame(
        {
            "snapshot_date": ["2024-01-01"],
            "ticker": ["A"],
            "cik": ["1"],
        }
    )
    filing_calendar_df = pd.DataFrame(
        {
            "cik": ["1"],
            "accn": ["a1"],
            "filed": ["2024-02-01"],
            "form": ["10-Q"],
            "report_date": ["2023-12-31"],
        }
    )
    keys = pd.DataFrame(
        {"date": ["2024-02-01", "2024-02-02"], "ticker": ["A", "A"]}
    )
    f = filing.FilingFactor(keys, universe_df, filing_calendar_df, strict=True)
    aligned = f.init_filing()
    assert pd.isna(aligned["days_since_filing"].iloc[0])
    assert aligned["days_since_filing"].iloc[1] == 1

    feats = f.cycle_features(vol_w=pd.Series([0.01, 0.01]))
    assert feats["filing_regime"].tolist() == [1, 0]

    aligned["har_tot_w"] = 0.01
    feats_from_col = filing.FilingFactor(aligned).cycle_features(vol_col="har_tot_w")
    assert feats_from_col["filing_regime"].tolist() == [1, 0]

    cal = pd.DataFrame(
        {"date": pd.date_range("2024-01-02", periods=3), "is_open": True}
    )
    # 第 3 天模拟未复权异常 (20 -> 200, ln(10) > 1.2), 第 2 天正常
    daily = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04"] * 2,
            "ticker": ["A"] * 3 + ["B"] * 3,
            "open": [10.0, 10.0, 100.0, 20.0, 20.0, 20.0],
            "high": [10.5, 11.0, 105.0, 21.0, 21.0, 21.0],
            "low": [9.5, 9.5, 95.0, 19.0, 19.0, 19.0],
            "close": [10.0, 10.5, 100.0, 20.0, 20.0, 20.0],
            "adj_close": [10.0, 10.5, 100.0, 20.0, 20.0, 20.0],
        }
    )
    mins = pd.DataFrame(
        {
            "datetime": pd.to_datetime(
                [
                    "2024-01-02 09:30",
                    "2024-01-03 09:30",
                    "2024-01-03 10:00",
                    "2024-01-04 09:30",
                ]
                * 2
            ),
            "ticker": ["A"] * 4 + ["B"] * 4,
            "spell_id": ["s1"] * 8,
            "open": [10.0, 10.2, 10.3, 100.0, 20.0, 20.0, 20.0, 20.0],
            "high": [10.1, 10.4, 10.5, 101.0, 20.2, 20.2, 20.2, 20.2],
            "low": [9.9, 10.1, 10.2, 99.0, 19.8, 19.8, 19.8, 19.8],
            "close": [10.0, 10.3, 10.5, 100.0, 20.0, 20.0, 20.0, 20.0],
        }
    )
    intr_df = intraday.IntradayFactor(daily, mins, cal)
    panel_df, bars_df = intr_df.init_all()
    intr_arrow = intraday.IntradayFactor(daily, pa.Table.from_pandas(mins), cal)
    panel_arrow = intr_arrow.init_panel()
    bars_arrow = intr_arrow.init_path_bars()

    pd.testing.assert_frame_equal(panel_df, panel_arrow)
    pd.testing.assert_frame_equal(bars_df, bars_arrow)
    # 股票 A 第 3 天异常日自动屏蔽收益与含隔夜方差
    anom_row = panel_df.loc[panel_df["is_corp_action_anomaly"]].iloc[0]
    assert anom_row["ticker"] == "A"
    assert pd.isna(anom_row["r_daily"])
    assert pd.isna(anom_row["rx_daily"])
    assert pd.isna(anom_row["tot_var_ex"])
    # 有效股-日仅 3 个 (day_idx=2 的 A/B + day_idx=3 的 B), 每股每日 79 步
    assert len(bars_df) == 3 * 79


def test_anomaly_and_momentum_names() -> None:
    df = pd.DataFrame(
        {
            "adj_close": [100.0, 101.0, 10.0],
            "rx_daily": [0.0, 0.01, -2.0],
            "is_corp_action_anomaly": [False, False, True],
            "tot_var_ex": [0.01, 0.02, np.nan],
            "ov_var_ex": [0.001, 0.002, np.nan],
        }
    )
    p = price.PriceFactor(df)
    panel = p.init_panel()
    assert p.price_momentum(1).name == "price_mom_1d"
    assert p.rolling_return(1).name == "mom_1d"
    assert np.isnan(panel["rx_daily"].iloc[-1])
    assert df["rx_daily"].iloc[-1] == -2.0

    h = har.HarFactor(df)
    assert np.isnan(h.total_vol(1).iloc[-1])
    assert np.isnan(h.overnight_share(2).iloc[-1])
    assert h.ewma_total_vol().iloc[-1] == h.ewma_total_vol().iloc[-2]


@pytest.mark.parametrize("column", ["spell_id", "in_index"])
def test_intraday_arrow_membership(column: str) -> None:
    # Arrow.columns 返回数组，成员资格判断必须使用列名。
    mins = pa.table({column: [True, None]})
    assert intraday._has_col(mins, column)
    assert not intraday._has_col(mins, "absent")
