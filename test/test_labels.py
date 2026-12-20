from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from event_finance_frame.labels import coverage, horizon, path


def test_horizon_label_and_calendar_completeness() -> None:
    cal = pd.DataFrame(
        {"date": pd.date_range("2024-01-02", periods=4), "is_open": True}
    )
    px = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "ticker": "A",
            "adj_close": [100.0, 110.0, 121.0],
            "rx_daily": [0.0, 0.01, 0.02],
            "tot_var_ex": [0.0, 0.0002, 0.0002],
            "r_daily": [0.0, np.log(1.1), np.nan],
        },
        index=[5, 6, 7],
    )
    bench = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=3),
            "close": [200.0, 210.0, 220.5],
        }
    )
    hl = horizon.HorizonLabel(px, calendar=cal)

    assert hl.label_end(1).loc[5] == pd.Timestamp("2024-01-03")
    assert hl.future_return(1).loc[5] == pytest.approx(0.1)
    assert hl.future_excess_return(bench, 1).loc[5] == pytest.approx(0.05)

    y2 = hl.future_cum_return(horizon=2)
    assert y2.index.equals(px.index)
    assert y2.loc[5] == pytest.approx(0.03)
    assert np.isnan(y2.loc[6])
    assert hl.is_complete(2).tolist() == [True, True, False]

    assert hl.future_realized_vol(horizon=2).loc[5] == pytest.approx(0.02)

    settled = hl.settled_return(horizon=2)
    assert settled["settled_ret_2d"].loc[5] == pytest.approx(0.1)
    assert np.isnan(settled["ret_tot_2d"].loc[5])
    assert bool(settled["estimated_exit"].loc[5]) is True


def test_path_label_daily_intraday_and_coverage() -> None:
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=4),
            "ticker": "A",
            "rx_daily": [0.0, 0.02, -0.05, 0.01],
        }
    )
    pl = path.PathLabel(df)
    out = pl.daily_path(horizon=3, drop_threshold=-0.02)
    assert out["y_3d"].iloc[0] == pytest.approx(-0.02)
    assert out["path_min_rx"].iloc[0] == pytest.approx(-0.03)
    assert out["path_max_rx"].iloc[0] == pytest.approx(0.02)
    assert out["max_drawdown_3d"].iloc[0] == pytest.approx(-0.05)
    assert out["hit_drop_3d"].iloc[0] == pytest.approx(1.0)
    assert out["first_hit_day_3d"].iloc[0] == pytest.approx(2.0)

    with duckdb.connect() as con:
        bars = con.sql(
            "SELECT 'A' AS ticker, 2 AS day_idx, step, 0.001 AS rx FROM range(79) t(step)"
        )
        entries = pd.DataFrame({"ticker": ["A"], "day_idx": [1]})
        ipl = path.PathLabel(entries)
        assert ipl.intraday_path(con, bars, horizon=1).round(3).values.tolist() == [
            [0.079, 0.001, 0.079]
        ]
        fpt = ipl.first_passage(
            con,
            bars,
            lower=pd.Series([-0.02]),
            upper=pd.Series([0.001]),
            horizon=1,
        )
        assert fpt["first_breach_type"].tolist() == [2]
        assert bool(fpt["is_any_overnight"].iloc[0]) is True

    cov = coverage.CoverageLabel(
        lower=pd.Series([-0.02]),
        upper=pd.Series([0.02]),
    )
    assert cov.all(
        terminal=pd.Series([0.01]),
        path_min=pd.Series([-0.03]),
        path_max=pd.Series([0.02]),
    ).iloc[0].tolist() == [True, False, True]
