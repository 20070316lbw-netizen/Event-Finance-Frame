from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd
import pytest
import yfinance as yf

from event_finance_frame.config import DDL
from event_finance_frame.db.operation import read_sql
from event_finance_frame.sources import prices
from event_finance_frame.sources.prices import (
    get_prices,
    load_daily_prices,
    refresh_market_calendar,
    to_date_ticker_frame,
)


def test_to_date_ticker_frame_sorts_and_validates() -> None:
    raw = pd.DataFrame(
        {
            "date": ["2024-01-03", "2024-01-02", "2024-01-02"],
            "ticker": ["MSFT", "MSFT", "AAPL"],
            "close": [370.0, float("nan"), 185.0],
        }
    )

    panel = to_date_ticker_frame(df=raw)

    assert panel.index.names == ["date", "ticker"]
    assert panel.index.tolist() == [
        (pd.Timestamp("2024-01-02"), "AAPL"),
        (pd.Timestamp("2024-01-02"), "MSFT"),
        (pd.Timestamp("2024-01-03"), "MSFT"),
    ]
    assert pd.isna(panel.loc[(pd.Timestamp("2024-01-02"), "MSFT"), "close"])

    empty = pd.DataFrame(columns=["date", "ticker", "close"])
    empty_panel = to_date_ticker_frame(df=empty)
    assert empty_panel.empty
    assert empty_panel.index.names == ["date", "ticker"]
    assert empty_panel.columns.tolist() == ["close"]

    with pytest.raises(KeyError):
        to_date_ticker_frame(df=pd.DataFrame({"date": ["2024-01-02"], "close": [1.0]}))

    with pytest.raises(ValueError):
        to_date_ticker_frame(
            df=pd.DataFrame({"date": ["bad-date"], "ticker": ["AAPL"], "close": [1.0]})
        )


def test_get_prices_multi_ticker_cleans_and_drops_missing_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = pd.DataFrame(
        [
            [10.0, 9.5, 100.0, 20.0, 19.0, 200.5],
            [float("nan"), 9.0, 50.0, 21.0, 20.0, 300.0],
        ],
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="Date"),
        columns=pd.MultiIndex.from_tuples(
            [
                ("AAA", "Close"),
                ("AAA", "Adj Close"),
                ("AAA", "Volume"),
                ("BBB", "Close"),
                ("BBB", "Adj Close"),
                ("BBB", "Volume"),
            ]
        ),
    )
    calls: list[tuple[object, dict[str, object]]] = []

    def fake_download(tickers: object, **kwargs: object) -> pd.DataFrame:
        calls.append((tickers, kwargs))
        return raw.copy()

    monkeypatch.setattr(yf, "download", fake_download)

    result = get_prices(["AAA", "BBB"], "2024-01-01", "2024-01-05", progress=False)

    assert len(calls) == 1
    assert result.index.names == ["date", "ticker"]
    assert result.columns.tolist() == [
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
    ]
    assert result.index.tolist() == [
        (pd.Timestamp("2024-01-02"), "AAA"),
        (pd.Timestamp("2024-01-02"), "BBB"),
        (pd.Timestamp("2024-01-03"), "BBB"),
    ]
    assert str(result["volume"].dtype) == "Int64"
    assert result.loc[(pd.Timestamp("2024-01-02"), "AAA"), "volume"] == 100
    assert pd.isna(result.loc[(pd.Timestamp("2024-01-02"), "BBB"), "volume"])
    assert pd.isna(result.loc[(pd.Timestamp("2024-01-02"), "AAA"), "open"])


def test_get_prices_single_ticker_flat_columns_and_multi_flat_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flat_tz = pd.DataFrame(
        {
            "Open": [180.0],
            "High": [182.0],
            "Low": [179.0],
            "Close": [181.5],
            "Volume": [1234],
            "Dividends": [0.24],
            "Stock Splits": [0.0],
        },
        index=pd.DatetimeIndex(["2024-01-02 09:30:00-05:00"], name="Datetime"),
    )

    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: flat_tz.copy())

    res_adj = get_prices(
        "AAPL", "2024-01-01", auto_adjust=True, actions=True, progress=False
    )
    assert res_adj.index.tolist() == [(pd.Timestamp("2024-01-02 09:30:00"), "AAPL")]
    assert res_adj["adj_close"].tolist() == [181.5]
    assert res_adj["dividends"].tolist() == [0.24]
    assert res_adj["stock_splits"].tolist() == [0.0]

    res_unadj = get_prices(
        "AAPL", "2024-01-01", auto_adjust=False, actions=False, progress=False
    )
    assert pd.isna(res_unadj["adj_close"].iloc[0])
    assert "dividends" not in res_unadj.columns
    assert "stock_splits" not in res_unadj.columns

    with pytest.raises(ValueError, match="缺少 ticker 列层级"):
        get_prices(["AAPL", "MSFT"], "2024-01-01", progress=False)


def test_get_prices_retries_missing_tickers_and_handles_all_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pauses: list[float] = []
    monkeypatch.setattr(prices, "_pause", pauses.append)

    attempt_calls: list[tuple[list[str], object]] = []

    def fake_download(tickers: list[str], **kwargs: object) -> pd.DataFrame:
        attempt_calls.append((list(tickers), kwargs["threads"]))
        if len(attempt_calls) == 1:
            return pd.DataFrame(
                [[10.0, float("nan")]],
                index=pd.DatetimeIndex(["2024-01-02"], name="Date"),
                columns=pd.MultiIndex.from_tuples(
                    [("AAA", "Close"), ("BBB", "Close")]
                ),
            )
        if len(attempt_calls) == 2:
            return pd.DataFrame(
                [[20.0]],
                index=pd.DatetimeIndex(["2024-01-02"], name="Date"),
                columns=pd.MultiIndex.from_tuples([("BBB", "Close")]),
            )
        return pd.DataFrame()

    monkeypatch.setattr(yf, "download", fake_download)

    result = get_prices(["AAA", "BBB", "CCC"], "2024-01-01", progress=False)

    assert attempt_calls == [
        (["AAA", "BBB", "CCC"], prices._DOWNLOAD_THREADS),
        (["BBB", "CCC"], False),
        (["CCC"], False),
    ]
    assert pauses == [2.0, 5.0]
    assert result.index.tolist() == [
        (pd.Timestamp("2024-01-02"), "AAA"),
        (pd.Timestamp("2024-01-02"), "BBB"),
    ]

    # 全部失败时返回保留列与类型结构的空表
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: pd.DataFrame())
    empty = get_prices(["XXX"], "2024-01-01", actions=True, progress=False)
    assert empty.empty
    assert empty.index.names == ["date", "ticker"]
    assert empty.columns.tolist() == [
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
        "dividends",
        "stock_splits",
    ]
    assert str(empty["volume"].dtype) == "Int64"
    assert str(empty["dividends"].dtype) == "float64"


def test_get_prices_empty_tickers_and_chunking(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    pauses: list[float] = []
    monkeypatch.setattr(prices, "_pause", pauses.append)
    monkeypatch.setattr(prices, "_CHUNK_SIZE", 2)

    def fake_download(tickers: list[str], **kwargs: object) -> pd.DataFrame:
        calls.append(list(tickers))
        cols = pd.MultiIndex.from_tuples([(t, "Close") for t in tickers])
        return pd.DataFrame(
            [[10.0 + idx for idx in range(len(tickers))]],
            index=pd.DatetimeIndex(["2024-01-02"], name="Date"),
            columns=cols,
        )

    monkeypatch.setattr(yf, "download", fake_download)

    empty = get_prices([], "2024-01-01", progress=False)
    assert empty.empty
    assert calls == []

    chunked = get_prices(["A", "B", "C"], "2024-01-01", progress=False)
    assert calls == [["A", "B"], ["C"]]
    assert pauses == [prices._CHUNK_PAUSE_SECONDS]
    assert len(chunked) == 3


def test_refresh_market_calendar_empty_and_load_daily_prices_date_validation(
    duck_conn: duckdb.DuckDBPyConnection,
) -> None:
    duck_conn.execute(read_sql(DDL / "prices.sql"))
    duck_conn.execute(read_sql(DDL / "market_calendar.sql"))
    duck_conn.execute(
        "INSERT INTO market_calendar VALUES ('2024-01-02', 'Tue', TRUE)"
    )

    assert refresh_market_calendar(duck_conn) == 0
    assert duck_conn.execute("SELECT COUNT(*) FROM market_calendar").fetchone() == (0,)

    with pytest.raises(ValueError, match="start 必须早于 end"):
        load_daily_prices(
            duck_conn, ["AAPL"], start=date(2024, 1, 5), end=date(2024, 1, 5), progress=False
        )
    with pytest.raises(ValueError, match="start 必须早于 end"):
        load_daily_prices(
            duck_conn, ["AAPL"], start=date(2024, 1, 6), end=date(2024, 1, 5), progress=False
        )
