from __future__ import annotations

import json
from datetime import date, datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import duckdb
import pandas as pd
import pytest

from event_finance_frame import pipeline, sources
from event_finance_frame.config import DDL
from event_finance_frame.db.operation import read_sql
from event_finance_frame.sources import minute_bars, prices, universe


def test_sources_package_exports_expected_symbols() -> None:
    expected = {
        "CIK_PLACEHOLDER",
        "DEFAULT_MIN_FILED",
        "DEFAULT_MINUTE_START",
        "FILING_CALENDAR_COLUMNS",
        "HISTORY_FILE",
        "MissingMinuteApiKeyError",
        "SEC_FILE",
        "UNIVERSE_COLUMNS",
        "VALID_FORMS",
        "WIKI_FILE",
        "build_universe_frame",
        "download_sp500_sources",
        "fetch_minute_symbols",
        "fetch_sp500_universe",
        "get_prices",
        "iter_minute_bars",
        "load_daily_prices",
        "load_filing_calendar",
        "load_minute_bars",
        "load_sp500_index",
        "load_universe_snapshot",
        "normalize_minute_tickers",
        "read_filing_calendar",
        "read_sp500_membership",
        "refresh_market_calendar",
        "resolve_minute_api_key",
        "to_date_ticker_frame",
    }
    assert expected.issubset(set(sources.__all__))
    for name in expected:
        assert hasattr(sources, name)


def test_load_universe_snapshot_is_idempotent(
    duck_conn: duckdb.DuckDBPyConnection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html_v1 = b"""<table id="constituents">
      <tr><th>Symbol</th><th>Security</th><th>GICS Sub-Industry</th><th>CIK</th></tr>
      <tr><td>AAPL</td><td>Apple</td><td>Tech</td><td>320193</td></tr>
      <tr><td>BRK.B</td><td>Berkshire</td><td>Insurance</td><td>1067983</td></tr>
    </table>"""
    html_v2 = b"""<table id="constituents">
      <tr><th>Symbol</th><th>Security</th><th>GICS Sub-Industry</th><th>CIK</th></tr>
      <tr><td>AAPL</td><td>Apple Inc</td><td>Hardware</td><td>320193</td></tr>
    </table>"""

    monkeypatch.setattr(universe, "urlopen", lambda *args, **kwargs: BytesIO(html_v1))
    df1 = universe.load_universe_snapshot(duck_conn, snapshot_date=date(2026, 12, 1))
    assert len(df1) == 2

    monkeypatch.setattr(universe, "urlopen", lambda *args, **kwargs: BytesIO(html_v2))
    df2 = universe.load_universe_snapshot(duck_conn, snapshot_date=date(2026, 12, 1))
    assert len(df2) == 1

    rows = duck_conn.execute(
        "SELECT snapshot_date, ticker, cik, name, sub_industry FROM universe ORDER BY ticker"
    ).fetchall()
    assert rows == [(date(2026, 12, 1), "AAPL", "0000320193", "Apple Inc", "Hardware")]


def test_load_daily_prices_stitches_adj_close_and_refreshes_calendar(
    duck_conn: duckdb.DuckDBPyConnection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    duck_conn.execute(read_sql(DDL / "prices.sql"))
    duck_conn.execute(
        """
        INSERT INTO prices (date, ticker, open, high, low, close, adj_close, volume)
        VALUES ('2024-01-05', 'AAPL', 100.0, 102.0, 99.0, 100.0, 50.0, 1000)
        """
    )

    seen_calls: list[tuple[list[str], object, object]] = []

    def fake_get_prices(
        tickers: list[str],
        start: object,
        end: object,
        *,
        actions: bool = False,
        progress: bool = True,
    ) -> pd.DataFrame:
        seen_calls.append((list(tickers), start, end))
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-05", "2024-01-08"]),
                "ticker": ["AAPL", "AAPL"],
                "open": [200.0, 210.0],
                "high": [204.0, 214.0],
                "low": [198.0, 208.0],
                "close": [200.0, 210.0],
                "adj_close": [100.0, 105.0],
                "volume": pd.Series([1000, 1200], dtype="Int64"),
                "dividends": [0.0, 0.0],
                "stock_splits": [0.0, 2.0],
            }
        )
        return frame.set_index(["date", "ticker"]).sort_index()

    monkeypatch.setattr(prices, "get_prices", fake_get_prices)

    assert prices.load_daily_prices(duck_conn, [], progress=False) == 0

    inserted = prices.load_daily_prices(
        duck_conn,
        ["AAPL", "AAPL"],
        start=date(2024, 1, 1),
        end=date(2024, 1, 9),
        progress=False,
    )
    assert inserted == 1
    assert seen_calls == [(["AAPL"], date(2024, 1, 1), date(2024, 1, 9))]

    px_rows = duck_conn.execute(
        "SELECT date, close, adj_close, volume FROM prices ORDER BY date"
    ).fetchall()
    # 2024-01-05 保留库内原值; 2024-01-08 按重合日比例 50/100=0.5 衔接 adj_close -> 52.5
    assert px_rows == [
        (date(2024, 1, 5), 100.0, 50.0, 1000),
        (date(2024, 1, 8), 210.0, 52.5, 1200),
    ]

    cal_rows = duck_conn.execute(
        "SELECT date, weekday, is_open FROM market_calendar ORDER BY date"
    ).fetchall()
    assert cal_rows == [
        (date(2024, 1, 5), "Fri", True),
        (date(2024, 1, 6), "Sat", False),
        (date(2024, 1, 7), "Sun", False),
        (date(2024, 1, 8), "Mon", True),
    ]


def test_load_minute_bars_skips_unchanged_reports_pending_and_merges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "minute.duckdb"
    with duckdb.connect(db_path) as conn:
        conn.execute(read_sql(DDL / "duckdb_minute_bars.sql"))
        conn.execute(
            "INSERT INTO companies VALUES (320193, 'Apple Inc', 'AAPL', '2022-03-07', '2026-12-02', 'sec', 'high')"
        )
        conn.execute(
            "INSERT INTO stored_bar_identity VALUES ('AAPL', '2026-12-02', 'AAPL', 'AAPL#1', 320193)"
        )
        conn.execute(
            """
            INSERT INTO hf_downloads VALUES
            ('AAPL', 't1', 100, '2022-03-07', '2026-12-02', '2026-12-01', '2026-12-01'),
            ('MSFT', 'm1', 200, '2022-03-07', '2026-12-05', '2026-12-02', '2026-12-02')
            """
        )
        conn.execute(
            """
            INSERT INTO bars_1m VALUES
            ('2026-12-01 09:30:00', 'AAPL', 'AAPL', 320193, 'AAPL#1', 10.0, 11.0, 9.0, 10.5, 100, 'iex'),
            ('2026-12-01 09:31:00', 'AAPL', 'AAPL', 320193, 'AAPL#1', 11.0, 12.0, 10.0, 11.5, 150, 'iex')
            """
        )

        # 未变化且缺少密钥时, 仅检查元数据并返回 pending
        monkeypatch.delenv("HF_API_KEY", raising=False)
        monkeypatch.delenv("HF_DATA_API_KEY", raising=False)
        monkeypatch.setattr(
            minute_bars,
            "fetch_minute_symbols",
            lambda: {
                "AAPL": {"last_modified": "t2", "size_bytes": 120},
                "MSFT": {"last_modified": "m1", "size_bytes": 200},
            },
        )

        # AAPL 版本变更且无密钥 -> pending=1, MSFT 版本一致且已覆盖 -> unchanged=1
        pending_res = minute_bars.load_minute_bars(
            conn,
            through=date(2026, 12, 5),
            only_changed=True,
        )
        assert pending_res == {
            "tickers": 0,
            "changed_bars": 0,
            "unchanged": 1,
            "unavailable": 0,
            "pending": 1,
        }

        # 全部未变化 -> unchanged=2, pending=0
        monkeypatch.setattr(
            minute_bars,
            "fetch_minute_symbols",
            lambda: {
                "AAPL": {"last_modified": "t1", "size_bytes": 100},
                "MSFT": {"last_modified": "m1", "size_bytes": 200},
            },
        )
        unchanged_res = minute_bars.load_minute_bars(
            conn,
            through=date(2026, 12, 2),
            only_changed=True,
        )
        assert unchanged_res == {
            "tickers": 0,
            "changed_bars": 0,
            "unchanged": 2,
            "unavailable": 0,
            "pending": 0,
        }

        # 提供密钥且 AAPL 有更新: 09:30 价格更正, 09:31 删除, 12-02 09:30 新增
        monkeypatch.setattr(
            minute_bars,
            "fetch_minute_symbols",
            lambda: {
                "AAPL": {"last_modified": "t2", "size_bytes": 120},
                "MSFT": {"last_modified": "m1", "size_bytes": 200},
                "MISS": {"last_modified": "x1", "size_bytes": 10},
            },
        )

        def fake_iter_minute_bars(
            tickers: object,
            start: object,
            through: object,
            *,
            api_key: str | None = None,
        ) -> list[tuple[str, pd.DataFrame]]:
            assert list(tickers) == ["AAPL"]  # type: ignore[arg-type]
            assert api_key == "test-key"
            df = pd.DataFrame(
                {
                    "open": [10.0, 20.0],
                    "high": [11.0, 21.0],
                    "low": [9.0, 19.0],
                    "close": [10.8, 20.5],
                    "volume": [110, 300],
                    "source": ["iex", "iex"],
                },
                index=pd.DatetimeIndex(
                    [
                        pd.Timestamp("2026-12-01 09:30:00"),
                        pd.Timestamp("2026-12-02 09:30:00"),
                    ],
                    name="datetime",
                ),
            ).astype({"volume": "Int64", "source": "string"})
            df.attrs["available_last_date"] = date(2026, 12, 2)
            return [("AAPL", df)]

        monkeypatch.setattr(minute_bars, "iter_minute_bars", fake_iter_minute_bars)

        merged_res = minute_bars.load_minute_bars(
            conn,
            ["AAPL", "MSFT", "NOPE"],
            through=date(2026, 12, 5),
            api_key="test-key",
            only_changed=True,
        )
        assert merged_res == {
            "tickers": 1,
            "changed_bars": 3,
            "unchanged": 1,
            "unavailable": 1,
            "pending": 0,
        }

        bars = conn.execute(
            "SELECT datetime, ticker, cik, spell_id, close, volume FROM bars_1m ORDER BY datetime"
        ).fetchall()
        assert bars == [
            (datetime(2026, 12, 1, 9, 30), "AAPL", 320193, "AAPL#1", 10.8, 110),
            (datetime(2026, 12, 2, 9, 30), "AAPL", 320193, "AAPL#1", 20.5, 300),
        ]

        ckpt = conn.execute(
            "SELECT remote_last_modified, remote_size_bytes, through_date, last_bar_date, available_last_date FROM hf_downloads WHERE hf_ticker = 'AAPL'"
        ).fetchone()
        assert ckpt == ("t2", 120, date(2026, 12, 5), date(2026, 12, 2), date(2026, 12, 2))


def test_run_pipeline_end_to_end_and_selective_toggles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lab_db = tmp_path / "lab.duckdb"
    minute_db = tmp_path / "minute_bars.duckdb"
    facts_zip = tmp_path / "companyfacts.zip"
    sp500_csv = tmp_path / "SP500.csv"
    sp500_csv.write_text("observation_date,SP500\n2024-01-02,4742.83\n", encoding="utf-8")

    payload = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "form": "10-Q",
                                "accn": "0000320193-24-000001",
                                "filed": "2024-02-02",
                                "start": "2023-10-01",
                                "end": "2023-12-30",
                            }
                        ]
                    }
                }
            }
        }
    }
    with ZipFile(facts_zip, "w") as zf:
        zf.writestr("CIK0000320193.json", json.dumps(payload))

    html = b"""<table id="constituents">
      <tr><th>Symbol</th><th>Security</th><th>GICS Sub-Industry</th><th>CIK</th></tr>
      <tr><td>AAPL</td><td>Apple</td><td>Tech</td><td>320193</td></tr>
    </table>"""
    monkeypatch.setattr(universe, "urlopen", lambda *args, **kwargs: BytesIO(html))

    monkeypatch.setattr(
        prices,
        "get_prices",
        lambda tickers, start, end, actions=False, progress=True: pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-02"]),
                "ticker": ["AAPL"],
                "open": [185.0],
                "high": [186.0],
                "low": [184.0],
                "close": [185.5],
                "adj_close": [185.5],
                "volume": pd.Series([500], dtype="Int64"),
                "dividends": [0.0],
                "stock_splits": [0.0],
            }
        )
        .set_index(["date", "ticker"])
        .sort_index(),
    )
    monkeypatch.setattr(minute_bars, "fetch_minute_symbols", dict)

    full_res = pipeline.run_pipeline(
        db_path=lab_db,
        minute_db_path=minute_db,
        facts_zip=facts_zip,
        sp500_csv=sp500_csv,
        sp500_start="2024-01-01",
    )
    assert full_res["universe"] == 1
    assert full_res["daily_rows"] == 1
    assert full_res["sp500_index"] == 1
    assert full_res["filing_calendar"] == 1
    assert full_res["minute"] == {
        "tickers": 0,
        "changed_bars": 0,
        "unchanged": 0,
        "unavailable": 1,
        "pending": 0,
    }

    # 验证只启用指数与分钟检查时, 能够从已有 lab.duckdb 读取 universe tickers 并传入分钟更新
    seen_minute_tickers: list[object] = []

    def fake_load_minute_bars(
        conn: duckdb.DuckDBPyConnection,
        tickers: object = None,
        **kwargs: object,
    ) -> dict[str, int]:
        seen_minute_tickers.append(tickers)
        return {
            "tickers": 0,
            "changed_bars": 0,
            "unchanged": 1,
            "unavailable": 0,
            "pending": 0,
        }

    monkeypatch.setattr(pipeline, "load_minute_bars", fake_load_minute_bars)
    partial_res = pipeline.run_pipeline(
        db_path=lab_db,
        minute_db_path=minute_db,
        update_universe=False,
        update_prices=False,
        update_sp500_index=True,
        update_filing_calendar=False,
        update_minute_bars=True,
        sp500_csv=sp500_csv,
        sp500_start="2024-01-01",
    )
    assert set(partial_res) == {"sp500_index", "minute"}
    assert seen_minute_tickers == [["AAPL"]]


def test_load_minute_bars_handles_existing_tables_without_constraints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with duckdb.connect() as conn:
        conn.execute(
            """
            CREATE TABLE companies (cik BIGINT, legal_name VARCHAR);
            CREATE TABLE bars_1m (
                datetime TIMESTAMP, ticker VARCHAR, hf_ticker VARCHAR,
                cik BIGINT, spell_id VARCHAR,
                open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
                volume BIGINT, source VARCHAR
            );
            CREATE TABLE stored_bar_identity (
                hf_ticker VARCHAR, bar_date DATE, ticker VARCHAR, spell_id VARCHAR, cik BIGINT
            );
            CREATE TABLE hf_downloads (
                hf_ticker VARCHAR, remote_last_modified VARCHAR, remote_size_bytes BIGINT,
                first_date DATE, through_date DATE, last_bar_date DATE, available_last_date DATE
            );
            """
        )
        conn.execute(
            "INSERT INTO hf_downloads VALUES ('AAPL', 'v1', 10, '2022-03-07', '2026-12-01', '2026-12-01', '2026-12-01')"
        )
        df = pd.DataFrame(
            {
                "open": [10.0],
                "high": [11.0],
                "low": [9.0],
                "close": [10.5],
                "volume": [100],
                "source": ["iex"],
            },
            index=pd.DatetimeIndex([pd.Timestamp("2026-12-02 09:30:00")], name="datetime"),
        ).astype({"volume": "Int64", "source": "string"})
        df.attrs["available_last_date"] = date(2026, 12, 2)

        monkeypatch.setattr(
            minute_bars,
            "fetch_minute_symbols",
            lambda: {"AAPL": {"last_modified": "v2", "size_bytes": 20}},
        )
        monkeypatch.setattr(
            minute_bars,
            "iter_minute_bars",
            lambda *args, **kwargs: [("AAPL", df)],
        )

        res = minute_bars.load_minute_bars(
            conn,
            through=date(2026, 12, 5),
            api_key="test-key",
            only_changed=True,
        )
        assert res["tickers"] == 1
        assert res["changed_bars"] == 1
        assert conn.execute("SELECT COUNT(*) FROM hf_downloads").fetchone() == (1,)
        assert conn.execute("SELECT remote_last_modified FROM hf_downloads").fetchone() == ("v2",)


def test_run_pipeline_minute_only_facts_none_and_refresh_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lab_db = tmp_path / "lab.duckdb"
    minute_db = tmp_path / "minute_bars.duckdb"
    missing_lab = tmp_path / "missing.duckdb"

    with duckdb.connect(lab_db) as conn:
        conn.execute(read_sql(DDL / "universe.sql"))
        conn.executemany(
            "INSERT INTO universe VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (date(2024, 1, 1), "OLD", "0000000001", "Old", None, None, None),
                (date(2024, 2, 1), "MSFT", "0000789019", "Microsoft", None, None, None),
                (date(2024, 2, 1), "AAPL", "0000320193", "Apple", None, None, None),
            ],
        )

    seen_tickers: list[object] = []

    def fake_load_minute_bars(
        conn: duckdb.DuckDBPyConnection,
        tickers: object = None,
        **kwargs: object,
    ) -> dict[str, int]:
        seen_tickers.append(tickers)
        return {
            "tickers": 0,
            "changed_bars": 0,
            "unchanged": 0,
            "unavailable": 0,
            "pending": 0,
        }

    cache_calls = 0

    def fake_download_sp500_sources() -> None:
        nonlocal cache_calls
        cache_calls += 1

    monkeypatch.setattr(pipeline, "load_minute_bars", fake_load_minute_bars)
    monkeypatch.setattr(pipeline, "download_sp500_sources", fake_download_sp500_sources)

    # 仅启用 minute_bars 时通过只读路径读取已有 lab.duckdb 的最新成分股
    res_with_lab = pipeline.run_pipeline(
        db_path=lab_db,
        minute_db_path=minute_db,
        update_universe=False,
        update_prices=False,
        update_sp500_index=False,
        update_filing_calendar=False,
        update_minute_bars=True,
    )
    assert seen_tickers == [["AAPL", "MSFT"]]
    assert set(res_with_lab) == {"minute"}

    # lab.duckdb 不存在时传入 None
    pipeline.run_pipeline(
        db_path=missing_lab,
        minute_db_path=minute_db,
        update_universe=False,
        update_prices=False,
        update_sp500_index=False,
        update_filing_calendar=False,
        update_minute_bars=True,
    )
    assert seen_tickers == [["AAPL", "MSFT"], None]

    # facts_zip=None 时跳过财报日历且不报错, 同时验证 refresh_sp500_cache=True
    res_cache = pipeline.run_pipeline(
        db_path=lab_db,
        minute_db_path=minute_db,
        facts_zip=None,
        refresh_sp500_cache=True,
        update_universe=False,
        update_prices=False,
        update_sp500_index=False,
        update_filing_calendar=True,
        update_minute_bars=False,
    )
    assert cache_calls == 1
    assert res_cache == {"sp500_cache": True}
