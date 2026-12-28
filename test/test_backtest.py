import duckdb
import pandas as pd
import pytest

from event_finance_frame.backtest import Session
from event_finance_frame.config import CONFIG


def simulate(signals, **execution):
    prices = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=3),
            "ticker": "A",
            "open": [9, 11, 13],
            "close": [10, 12, 14],
        }
    )
    session = Session({"account": {"init_cash": 100}, "execution": execution}, prices)
    for ctx, targets in zip(session.market, signals, strict=True):
        session.execution(ctx)
        session.settlement(ctx)
        session.factor(ctx)
        ctx.signals = targets
        session.portfolio(ctx)
        session.recorder(ctx)
    return session.recorder


def test_roundtrip():
    r = simulate([{"A": 0.5}, {}, {"A": 1}], commission=0.01, slippage=0.1)
    assert r.orders.status.tolist() == ["filled", "filled", "pending"]
    assert r.fills.quantity.tolist() == [5, -5]
    assert r.fills.price.tolist() == pytest.approx([12.1, 11.7])
    assert r.equity.cash.tolist() == pytest.approx([100, 38.895, 96.81])
    assert r.equity.equity.tolist() == pytest.approx([100, 98.895, 96.81])
    assert r.positions.quantity.tolist() == [5]


def test_gap_and_export():
    r = simulate([{"A": 1}, None, None])
    assert r.orders.status.tolist() == ["partial"]
    assert r.positions.quantity.tolist() == [9, 9]
    assert r.equity.cash.tolist() == [100, 1, 1]
    with duckdb.connect() as con:
        r.to_duckdb(con)
        assert con.execute("select quantity from backtest.fills").fetchone() == (9,)
        with pytest.raises(duckdb.Error):
            r.to_duckdb(con)
        assert con.execute("select count(*) from backtest.equity").fetchone() == (3,)


def test_yaml_warmup_and_missing_open():
    prices = pd.DataFrame(
        {
            "date": pd.bdate_range(end="2024-01-03", periods=22),
            "ticker": "AAPL",
            "open": [10] * 21 + [float("nan")],
            "close": range(10, 32),
            "future_label": 1,
        }
    )
    session = Session.from_yaml(CONFIG / "backtest.yaml", prices)
    for ctx in session.market:
        session.execution(ctx)
        session.settlement(ctx)
        session.factor(ctx)
        assert "future_label" not in ctx.bars
        if ctx.date.day == 2:
            assert ctx.factors.mom_20d.item() == 2
            ctx.signals = {"AAPL": 0.5}
        session.portfolio(ctx)
        session.recorder(ctx)
    assert session.recorder.orders.status.tolist() == ["expired"]
    assert session.recorder.fills.empty
