"""验证分钟行情只在 DuckDB 中更新, 并保留证券身份"""

from collections.abc import Iterator
from pathlib import Path
from urllib.error import URLError

import duckdb
import pandas as pd
import pytest

from event_finance_frame import pipeline


def bars(rows: list[tuple[str, float]]) -> pd.DataFrame:
    prices = [price for _, price in rows]
    return pd.DataFrame(
        {
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": pd.array([100] * len(rows), dtype="Int64"),
            "source": pd.array(["iex"] * len(rows), dtype="string"),
        },
        index=pd.DatetimeIndex([timestamp for timestamp, _ in rows], name="datetime"),
    )


def fake_download(
    monkeypatch: pytest.MonkeyPatch, data: dict[str, list[tuple[str, float]]]
) -> None:
    def download(tickers, start, through, *, api_key):
        if isinstance(tickers, str):
            tickers = [tickers]
        for ticker in tickers:
            if ticker in data:
                frame = bars(data[ticker])
                days = frame.index.normalize()
                selected = days >= pd.Timestamp(start)
                if through is not None:
                    selected &= days <= pd.Timestamp(through)
                yield ticker, frame.loc[selected]

    monkeypatch.setattr(pipeline, "iter_minute_bars", download)


def stored_rows(db_path: Path, day: str) -> list[tuple[str, float]]:
    with duckdb.connect(str(db_path), read_only=True) as conn:
        return conn.execute(
            """
            SELECT hf_ticker, close FROM bars_1m
            WHERE datetime::DATE = ? ORDER BY datetime, hf_ticker
        """,
            [day],
        ).fetchall()


def test_minute_pipeline_updates_only_requested_window_in_duckdb(tmp_path, monkeypatch):
    db_path = tmp_path / "lab.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE prices AS SELECT 42 AS close")

    data = {
        "AAPL": [
            ("2026-12-01 09:30", 10),
            ("2026-12-01 09:31", 11),
            ("2026-12-02 09:30", 12),
        ],
        "MSFT": [("2026-12-01 09:30", 20)],
    }
    fake_download(monkeypatch, data)
    options = {"db_path": db_path, "api_key": "offline"}

    initial = pipeline.update_minute_bars(["AAPL", "MSFT"], "2026-12-01", **options)
    assert initial == {"tickers": 2, "changed_bars": 4}
    assert stored_rows(db_path, "2026-12-01") == [
        ("AAPL", 10),
        ("MSFT", 20),
        ("AAPL", 11),
    ]
    rerun = pipeline.update_minute_bars(["AAPL", "MSFT"], "2026-12-01", **options)
    assert rerun == {"tickers": 2, "changed_bars": 0}

    data["AAPL"] = [("2026-12-01 09:30", 13), ("2026-12-01 09:32", 14)]
    del data["MSFT"]
    updated = pipeline.update_minute_bars(
        ["AAPL", "MSFT"], "2026-12-01", "2026-12-01", **options
    )
    assert updated == {"tickers": 1, "changed_bars": 3}
    assert stored_rows(db_path, "2026-12-01") == [
        ("AAPL", 13),
        ("MSFT", 20),
        ("AAPL", 14),
    ]
    assert stored_rows(db_path, "2026-12-02") == [("AAPL", 12)]

    deleted = pipeline.update_minute_bars("AAPL", "2026-12-02", "2026-12-02", **options)
    assert deleted == {"tickers": 1, "changed_bars": 1}
    assert stored_rows(db_path, "2026-12-02") == []
    assert sorted(path.name for path in tmp_path.iterdir()) == ["lab.duckdb"]
    with duckdb.connect(str(db_path), read_only=True) as conn:
        assert conn.execute("SELECT close FROM prices").fetchone() == (42,)
        assert conn.execute("SELECT count(*) FROM bars_1m").fetchone() == (3,)


def test_minute_pipeline_matches_identity_by_trading_day(tmp_path, monkeypatch):
    db_path = tmp_path / "lab.duckdb"
    data = {
        "AAPL": [("2026-12-01 09:30", 10), ("2026-12-02 09:30", 11)],
        "MSFT": [("2026-12-01 09:30", 20)],
    }
    fake_download(monkeypatch, data)
    pipeline.update_minute_bars([], db_path=db_path)
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("""
            INSERT INTO stored_bar_identity
            VALUES ('AAPL', DATE '2026-12-01', 'AAPL_OLD', 'AAPL-1', 320193)
        """)

    pipeline.update_minute_bars(["AAPL", "MSFT"], "2026-12-01", db_path=db_path)

    with duckdb.connect(str(db_path), read_only=True) as conn:
        assert conn.execute("""
            SELECT ticker, cik, spell_id FROM bars_1m ORDER BY datetime, hf_ticker
        """).fetchall() == [
            ("AAPL_OLD", 320193, "AAPL-1"),
            ("MSFT", None, None),
            ("AAPL", None, None),
        ]
        assert conn.execute("SELECT ticker FROM bars_1m_in_index").fetchall() == [
            ("AAPL_OLD",)
        ]


def test_minute_pipeline_preserves_rows_from_original_local_schema(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "lab.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        conn.execute("""
            CREATE TABLE bars_1m AS SELECT TIMESTAMP '2026-12-01 09:30:00' AS datetime,
                'AAPL' AS hf_ticker, 10.0::DOUBLE AS open, 10.0::DOUBLE AS high,
                10.0::DOUBLE AS low, 10.0::DOUBLE AS close, 100::BIGINT AS volume,
                'iex' AS source
        """)
    fake_download(monkeypatch, {"MSFT": [("2026-12-01 09:30", 20)]})

    pipeline.update_minute_bars("MSFT", "2026-12-01", db_path=db_path)

    with duckdb.connect(str(db_path), read_only=True) as conn:
        assert conn.execute("""
            SELECT ticker, hf_ticker, close FROM bars_1m ORDER BY hf_ticker
        """).fetchall() == [("AAPL", "AAPL", 10), ("MSFT", "MSFT", 20)]


def test_minute_pipeline_batch_failure_leaves_stored_bars_intact(tmp_path, monkeypatch):
    db_path = tmp_path / "lab.duckdb"
    day = "2026-12-01"
    fake_download(monkeypatch, {"AAPL": [(f"{day} 09:30", 10)]})
    pipeline.update_minute_bars("AAPL", day, db_path=db_path)

    def interrupted(*args, **kwargs) -> Iterator[tuple[str, pd.DataFrame]]:
        yield "AAPL", bars([(f"{day} 09:30", 13)])
        raise URLError("interrupted download")

    monkeypatch.setattr(pipeline, "iter_minute_bars", interrupted)
    with pytest.raises(URLError, match="interrupted download"):
        pipeline.update_minute_bars(["AAPL", "MSFT"], day, db_path=db_path)

    assert stored_rows(db_path, day) == [("AAPL", 10)]
