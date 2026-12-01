"""测试波动率表宏与 PITDataView 波动率方法一致性及 PIT 时点隔离"""

from __future__ import annotations

import math

import duckdb
import numpy as np
import pandas as pd
import pytest

from event_finance_frame import Clock, EventFinanceError, PITDataView, PITErrorCode
from event_finance_frame.calendar import load_calendar
from event_finance_frame.config import DDL, MACRO
from event_finance_frame.db.operation import read_sql


@pytest.fixture
def conn():
    c = duckdb.connect(":memory:")
    c.execute(read_sql(DDL / "prices.sql"))
    c.execute(read_sql(DDL / "universe.sql"))
    c.execute(read_sql(MACRO / "volatility.sql"))

    # AAA: 价格有涨有跌, 含正常高低开收
    # BBB: 01-03 含 Dolt 常见异常 (high < max(open, close), low > min(open, close)); 01-04 adj_close=0 脏数据
    rows = [
        ("2024-01-01", "AAA", 10.0, 11.0, 9.0, 10.0, 10.0, 100),
        ("2024-01-02", "AAA", 10.0, 12.0, 9.5, 11.0, 11.0, 100),
        ("2024-01-03", "AAA", 11.0, 13.0, 10.0, 12.0, 12.0, 100),
        ("2024-01-04", "AAA", 12.0, 12.5, 10.5, 11.5, 11.5, 100),
        ("2024-01-05", "AAA", 11.5, 13.5, 11.0, 12.5, 12.5, 100),
        ("2024-01-01", "BBB", 100.0, 100.0, 100.0, 100.0, 100.0, 100),
        ("2024-01-02", "BBB", 100.0, 104.0, 98.0, 102.0, 102.0, 100),
        ("2024-01-03", "BBB", 105.0, 103.0, 104.0, 101.0, 101.0, 100),
        ("2024-01-04", "BBB", 101.0, 102.0, 99.0, 101.0, 0.0, 100),
        ("2024-01-05", "BBB", 101.0, 103.0, 100.0, 102.0, 102.0, 100),
    ]
    c.executemany(
        "INSERT INTO prices (date, ticker, open, high, low, close, adj_close, volume) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    load_calendar(c)
    c.executemany(
        "INSERT INTO universe VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("2024-01-01", "AAA", "0000000001", "Alpha", "NASDAQ", None, "Tech"),
            ("2024-01-01", "BBB", "0000000002", "Beta", "NYSE", None, "Finance"),
        ],
    )
    yield c
    c.close()


def test_realized_and_downside_volatility_values(conn):
    prices_aaa = [10.0, 11.0, 12.0, 11.5, 12.5]
    lrs = [math.log(prices_aaa[i] / prices_aaa[i - 1]) for i in range(1, len(prices_aaa))]
    exp_rv_04 = float(np.std(lrs[:3], ddof=1)) * math.sqrt(252.0)
    exp_rv_05 = float(np.std(lrs[1:4], ddof=1)) * math.sqrt(252.0)
    exp_dv_04 = math.sqrt(sum(min(r, 0.0) ** 2 for r in lrs[:3]) / 3.0) * math.sqrt(252.0)
    exp_dv_05 = math.sqrt(sum(min(r, 0.0) ** 2 for r in lrs[1:4]) / 3.0) * math.sqrt(252.0)

    rv_rows = conn.execute(
        """
        SELECT date::VARCHAR, realized_vol
        FROM pit_realized_volatility(DATE '2024-01-05', n_periods := 3)
        WHERE ticker = 'AAA'
        """
    ).fetchall()
    assert [r[0] for r in rv_rows] == [
        "2024-01-01",
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
        "2024-01-05",
    ]
    assert rv_rows[0][1] is None and rv_rows[1][1] is None and rv_rows[2][1] is None
    assert rv_rows[3][1] == pytest.approx(exp_rv_04)
    assert rv_rows[4][1] == pytest.approx(exp_rv_05)

    # 非年化
    rv_raw = conn.execute(
        """
        SELECT realized_vol
        FROM pit_realized_volatility(DATE '2024-01-05', n_periods := 3, annualize := false)
        WHERE ticker = 'AAA' AND date = DATE '2024-01-05'
        """
    ).fetchone()[0]
    assert rv_raw == pytest.approx(exp_rv_05 / math.sqrt(252.0))

    # 下行波动率
    dv_rows = conn.execute(
        """
        SELECT date::VARCHAR, downside_vol
        FROM pit_downside_volatility(DATE '2024-01-05', n_periods := 3)
        WHERE ticker = 'AAA'
        """
    ).fetchall()
    assert dv_rows[2][1] is None
    assert dv_rows[3][1] == pytest.approx(exp_dv_04)
    assert dv_rows[4][1] == pytest.approx(exp_dv_05)

    # BBB 01-04 adj_close=0 脏数据导致 01-04/01-05 窗口均含 NULL 收益 -> NULL, close 列正常有值
    bbb_adj = conn.execute(
        """
        SELECT date::VARCHAR, realized_vol
        FROM pit_realized_volatility(DATE '2024-01-05', n_periods := 2)
        WHERE ticker = 'BBB'
        """
    ).fetchall()
    assert dict(bbb_adj)["2024-01-04"] is None
    assert dict(bbb_adj)["2024-01-05"] is None

    bbb_close = conn.execute(
        """
        SELECT realized_vol
        FROM pit_realized_volatility(DATE '2024-01-05', n_periods := 2, price_col := 'close')
        WHERE ticker = 'BBB' AND date = DATE '2024-01-05'
        """
    ).fetchone()[0]
    assert bbb_close is not None and math.isfinite(bbb_close)


def test_parkinson_volatility_and_ohlc_envelope(conn):
    # BBB 01-01: H=L=O=C=100 -> ln(1)=0
    # BBB 01-02: eff_H=104, eff_L=98
    # BBB 01-03: 原始 O=105, H=103, L=104, C=101 -> 防御包络清洗后 eff_H=105, eff_L=101
    hl_sq = [
        math.log(100.0 / 100.0) ** 2,
        math.log(104.0 / 98.0) ** 2,
        math.log(105.0 / 101.0) ** 2,
    ]
    exp_pv_03 = math.sqrt(sum(hl_sq) / 3.0 / (4.0 * math.log(2.0))) * math.sqrt(252.0)

    pv_rows = conn.execute(
        """
        SELECT date::VARCHAR, parkinson_vol
        FROM pit_parkinson_volatility(DATE '2024-01-05', n_periods := 3)
        WHERE ticker = 'BBB'
        """
    ).fetchall()
    assert pv_rows[0][1] is None and pv_rows[1][1] is None
    assert pv_rows[2][1] == pytest.approx(exp_pv_03)

    # n_periods = 1 且平盘日 -> 0.0
    pv_flat = conn.execute(
        """
        SELECT parkinson_vol
        FROM pit_parkinson_volatility(DATE '2024-01-01', n_periods := 1, annualize := false)
        WHERE ticker = 'BBB'
        """
    ).fetchone()[0]
    assert pv_flat == pytest.approx(0.0)


def test_volatility_macros_pit_and_pit_view_parity(conn):
    clk = Clock.from_duckdb(conn)
    clk.seek("2024-01-04")
    pit = PITDataView(conn, clk)

    rv_view = pit.realized_volatility(n_periods=2)
    dv_view = pit.downside_volatility(n_periods=2, annualize=False)
    pv_view = pit.parkinson_volatility(n_periods=2)

    rv_sql = conn.execute(
        "SELECT date, ticker, realized_vol FROM pit_realized_volatility(DATE '2024-01-04', n_periods := 2) ORDER BY date, ticker"
    ).df()
    rv_sql["date"] = pd.to_datetime(rv_sql["date"]).astype("datetime64[ns]")
    rv_sql = rv_sql.set_index(["date", "ticker"]).sort_index()
    pd.testing.assert_frame_equal(rv_view, rv_sql)

    dv_sql = conn.execute(
        "SELECT date, ticker, downside_vol FROM pit_downside_volatility(DATE '2024-01-04', n_periods := 2, annualize := false) ORDER BY date, ticker"
    ).df()
    dv_sql["date"] = pd.to_datetime(dv_sql["date"]).astype("datetime64[ns]")
    dv_sql = dv_sql.set_index(["date", "ticker"]).sort_index()
    pd.testing.assert_frame_equal(dv_view, dv_sql)

    pv_sql = conn.execute(
        "SELECT date, ticker, parkinson_vol FROM pit_parkinson_volatility(DATE '2024-01-04', n_periods := 2) ORDER BY date, ticker"
    ).df()
    pv_sql["date"] = pd.to_datetime(pv_sql["date"]).astype("datetime64[ns]")
    pv_sql = pv_sql.set_index(["date", "ticker"]).sort_index()
    pd.testing.assert_frame_equal(pv_view, pv_sql)

    # lookback 仅截取输出行数, 仍保留完整窗口历史计算
    rv_lb = pit.realized_volatility(n_periods=3, lookback=1)
    assert len(rv_lb) == 2
    assert rv_lb.loc[(pd.Timestamp("2024-01-04"), "AAA"), "realized_vol"] == pytest.approx(
        conn.execute(
            "SELECT realized_vol FROM pit_realized_volatility(DATE '2024-01-04', n_periods := 3) WHERE ticker='AAA' AND date=DATE '2024-01-04'"
        ).fetchone()[0]
    )

    # 注入未来价格不得改变 T=2024-01-04 视图结果
    conn.execute(
        "INSERT INTO prices VALUES ('2024-01-08', 'AAA', 50, 60, 40, 55, 55, 1000)"
    )
    pd.testing.assert_frame_equal(pit.realized_volatility(n_periods=2), rv_view)
    pd.testing.assert_frame_equal(pit.downside_volatility(n_periods=2, annualize=False), dv_view)
    pd.testing.assert_frame_equal(pit.parkinson_volatility(n_periods=2), pv_view)

    # PITDataView 参数校验
    with pytest.raises(EventFinanceError) as exc:
        pit.realized_volatility(n_periods=1)
    assert exc.value.code is PITErrorCode.INVALID_ARGUMENT

    with pytest.raises(EventFinanceError) as exc2:
        pit.parkinson_volatility(n_periods=0)
    assert exc2.value.code is PITErrorCode.INVALID_ARGUMENT


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM pit_realized_volatility(DATE '2024-01-05', n_periods := 1)",
        "SELECT * FROM pit_realized_volatility(DATE '2024-01-05', n_periods := 2.5)",
        "SELECT * FROM pit_realized_volatility(DATE '2024-01-05', price_col := 'open')",
        "SELECT * FROM pit_realized_volatility(DATE '2024-01-05', annualize := NULL)",
        "SELECT * FROM pit_downside_volatility(DATE '2024-01-05', n_periods := 1)",
        "SELECT * FROM pit_parkinson_volatility(DATE '2024-01-05', n_periods := 0)",
        "SELECT * FROM pit_parkinson_volatility(DATE '2024-01-05', annualize := NULL)",
    ],
)
def test_volatility_macro_invalid_arguments(conn, sql):
    with pytest.raises(duckdb.Error):
        conn.execute(sql).fetchall()
