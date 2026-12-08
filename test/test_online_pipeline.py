"""离线验证在线入口、复权衔接和 HF 文件版本增量"""

from datetime import date, datetime
from pathlib import Path

import duckdb
import pandas as pd
import yfinance as yf

from event_finance_frame import pipeline
from event_finance_frame.config import DDL


class MarketDate(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 4, 17, tzinfo=tz)


def snapshot(day: date) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "snapshot_date": day,
            "ticker": ["AAPL", "BRK-B", "MSFT"],
            "cik": ["0000320193", "0001067983", "0000789019"],
            "name": ["Apple", "Berkshire", "Microsoft"],
            "exchange": None,
            "sic": None,
            "sub_industry": None,
        }
    )


def yahoo_prices(symbols, *, actions, auto_adjust, end, **kwargs):
    assert actions is True and auto_adjust is False
    assert end == date(2026, 12, 4)
    prices = pd.DataFrame(
        {
            "Open": [51.0, 52.0, 54.0],
            "High": [52.0, 53.0, 55.0],
            "Low": [49.0, 51.0, 53.0],
            "Close": [51.0, 52.0, 55.0],
            "Adj Close": [50.0, 51.0, 55.0],
            "Volume": [100, 200, 300],
            "Dividends": [0.0, 0.25, 0.0],
            "Stock Splits": [0.0, 0.0, 2.0],
        },
        index=pd.DatetimeIndex(["2026-12-01", "2026-12-02", "2026-12-03"], name="Date"),
    )
    return pd.concat({symbol: prices for symbol in symbols}, axis=1)


def install_public_sources(monkeypatch, calls):
    monkeypatch.setattr(pipeline, "datetime", MarketDate)

    def fetch_universe(snapshot_date):
        calls.append("universe")
        return snapshot(snapshot_date)

    def fetch_catalog():
        calls.append("catalog")
        return {
            "AAPL": {"last_modified": "a1", "size_bytes": 10},
            "MSFT": {"last_modified": "m2", "size_bytes": 20},
        }

    def fetch_prices(symbols, **kwargs):
        calls.append("yahoo")
        return yahoo_prices(symbols, **kwargs)

    monkeypatch.setattr(pipeline, "fetch_sp500_universe", fetch_universe)
    monkeypatch.setattr(pipeline, "fetch_minute_symbols", fetch_catalog)
    monkeypatch.setattr(yf, "download", fetch_prices)
    monkeypatch.setattr(
        "event_finance_frame.sources.prices._pause", lambda seconds: None
    )


def test_main_updates_sources_in_order_and_reuses_checkpoints(
    tmp_path: Path, monkeypatch, capsys
):
    path = tmp_path / "lab.duckdb"
    calls = []
    install_public_sources(monkeypatch, calls)
    with duckdb.connect(str(path)) as db:
        db.execute((DDL / "universe.sql").read_text())
        db.execute("""
            INSERT INTO universe (snapshot_date, ticker, cik, name)
            VALUES ('2026-11-20', 'OLD', '0000000001', 'Old member');
        """)
        db.execute((DDL / "prices.sql").read_text())
        db.execute("""
            INSERT INTO prices (date, ticker, close, adj_close)
            VALUES ('2026-12-01', 'AAPL', 99, 100);
            CREATE TABLE price_actions (
                date DATE, ticker VARCHAR, share_multiplier DOUBLE, cash_dividend DOUBLE,
                PRIMARY KEY (date, ticker)
            );
        """)
        pipeline._setup_minute_storage(db)
        db.execute("""
            INSERT INTO hf_downloads VALUES
            ('AAPL', 'a1', 10, '2022-03-07', '2026-12-02', '2026-12-02', '2026-12-02'),
            ('MSFT', 'm1', 10, '2022-03-07', '2026-12-02', '2026-12-02', '2026-12-02');
            INSERT INTO bars_1m (datetime, ticker, hf_ticker, open, high, low, close, volume)
            VALUES ('2026-11-25 09:30', 'MSFT', 'MSFT', 9, 9, 9, 9, 100);
        """)

    def fetch_minute(tickers, start, through, *, api_key):
        calls.append("minute")
        assert tickers == ["MSFT"]
        assert start == date(2026, 11, 26)
        assert through == date(2026, 12, 4)
        assert api_key == "offline"
        frame = pd.DataFrame(
            {
                "open": [10.0],
                "high": [10.0],
                "low": [10.0],
                "close": [10.0],
                "volume": [50],
                "source": ["iex"],
            },
            index=pd.DatetimeIndex(["2026-12-03 09:30"], name="datetime"),
        )
        frame.attrs["available_last_date"] = date(2026, 12, 3)
        yield "MSFT", frame

    monkeypatch.setattr(pipeline, "iter_minute_bars", fetch_minute)
    first = pipeline.main(db_path=path, daily_start="2026-11-01", api_key="offline")
    second = pipeline.main(db_path=path, daily_start="2026-11-01", api_key="offline")

    assert calls == [
        "universe",
        "yahoo",
        "yahoo",
        "catalog",
        "minute",
        "universe",
        "yahoo",
        "catalog",
    ]
    assert first == {
        "snapshot_date": "2026-12-04",
        "universe": 3,
        "daily_rows": 8,
        "minute": {
            "tickers": 1,
            "changed_bars": 1,
            "unchanged": 1,
            "unavailable": 1,
            "pending": 0,
        },
    }
    assert second["daily_rows"] == 0
    assert second["minute"]["unchanged"] == 2
    assert second["minute"]["tickers"] == 0
    stderr = capsys.readouterr().err
    for label, done in [
        ("标普 500 成分", "2/2"),
        ("yfinance 日频", "4/4"),
        ("HF 分钟行情", "5/5"),
    ]:
        assert f"{label} [====================] {done}" in stderr

    with duckdb.connect(str(path), read_only=True) as db:
        assert db.execute("SELECT count(*) FROM universe").fetchone() == (4,)
        assert db.execute("""
            SELECT close, adj_close FROM prices WHERE ticker = 'AAPL' ORDER BY date
        """).fetchall() == [(99.0, 100.0), (104.0, 102.0), (55.0, 110.0)]
        assert db.execute("""
            SELECT share_multiplier, cash_dividend FROM price_actions
            WHERE ticker = 'AAPL' ORDER BY date
        """).fetchall() == [(1.0, 0.5), (2.0, 0.0)]
        assert db.execute("SELECT count(*) FROM calendar").fetchone() == (3,)
        assert db.execute(
            "SELECT remote_last_modified FROM hf_downloads WHERE hf_ticker = 'MSFT'"
        ).fetchone() == ("m2",)
        assert db.execute(
            "SELECT hf_ticker, close FROM bars_1m ORDER BY datetime"
        ).fetchall() == [
            ("MSFT", 9.0),
            ("MSFT", 10.0),
        ]


def test_main_reports_missing_hf_key_after_saving_daily_data(
    tmp_path: Path, monkeypatch
):
    path = tmp_path / "lab.duckdb"
    calls = []
    install_public_sources(monkeypatch, calls)
    monkeypatch.delenv("HF_API_KEY", raising=False)
    monkeypatch.delenv("HF_DATA_API_KEY", raising=False)

    result = pipeline.main(db_path=path, daily_start="2026-11-01", progress=False)

    assert calls == ["universe", "yahoo", "catalog"]
    assert result["daily_rows"] == 9
    assert result["minute"]["pending"] == 2
    with duckdb.connect(str(path), read_only=True) as db:
        assert db.execute("SELECT count(*) FROM universe").fetchone() == (3,)
        assert db.execute("SELECT count(*) FROM prices").fetchone() == (9,)
        assert db.execute("SELECT count(*) FROM hf_downloads").fetchone() == (0,)
        assert db.execute("""
            SELECT count(*) FROM duckdb_tables() WHERE table_name = 'price_actions'
        """).fetchone() == (0,)
