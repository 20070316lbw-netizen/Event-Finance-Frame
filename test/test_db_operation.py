from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pytest

from event_finance_frame.config import DDL
from event_finance_frame.db import get_duckdb, read_sql, write_transaction
from event_finance_frame.db.tools import explain


def test_read_sql_preserves_content_and_missing_raises(tmp_path: Path) -> None:
    sql_file = tmp_path / "sample.sql"
    content = "-- 中文注释\nSELECT 1 AS a,\n       2 AS b;\n"
    sql_file.write_text(content, encoding="utf-8")

    assert read_sql(sql_file) == content

    with pytest.raises(FileNotFoundError):
        read_sql(tmp_path / "missing.sql")


def test_get_duckdb_read_only_missing_and_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "lab.duckdb"
    with pytest.raises(FileNotFoundError):
        get_duckdb(db_path, read_only=True)
    assert not db_path.parent.exists()

    with get_duckdb(db_path, read_only=False) as conn:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name VARCHAR)")
        conn.execute("INSERT INTO items (id, name) VALUES (1, 'ok')")

    with get_duckdb(db_path) as ro_conn:
        assert ro_conn.execute("SELECT id, name FROM items").fetchall() == [(1, "ok")]
        with pytest.raises(duckdb.Error):
            ro_conn.execute("INSERT INTO items (id, name) VALUES (2, 'blocked')")
        with pytest.raises(duckdb.Error):
            ro_conn.execute("CREATE TABLE forbidden (x INTEGER)")


def test_write_transaction_commits_and_rolls_back(
    duck_conn: duckdb.DuckDBPyConnection,
) -> None:
    duck_conn.execute("CREATE TABLE t (id INTEGER)")

    with write_transaction(duck_conn):
        duck_conn.execute("INSERT INTO t VALUES (1)")
    assert duck_conn.execute("SELECT id FROM t").fetchall() == [(1,)]

    with pytest.raises(RuntimeError, match="abort"), write_transaction(duck_conn):
        duck_conn.execute("INSERT INTO t VALUES (2)")
        raise RuntimeError("abort")
    assert duck_conn.execute("SELECT id FROM t").fetchall() == [(1,)]

    # manage_transaction=False 应复用外层事务而不嵌套 begin
    with (
        write_transaction(duck_conn),
        write_transaction(duck_conn, manage_transaction=False),
    ):
        duck_conn.execute("INSERT INTO t VALUES (3)")
    assert duck_conn.execute("SELECT id FROM t ORDER BY id").fetchall() == [(1,), (3,)]


def test_explain_returns_plan_lines(duck_conn: duckdb.DuckDBPyConnection) -> None:
    duck_conn.execute("CREATE TABLE probe (id INTEGER PRIMARY KEY, label VARCHAR)")
    duck_conn.execute("INSERT INTO probe VALUES (1, 'a'), (2, 'b')")

    plan_no_params = explain(duck_conn, "SELECT id FROM probe", label="NO_PARAMS")
    assert plan_no_params
    assert any("probe" in line for line in plan_no_params)

    plan_with_params = explain(
        duck_conn, "SELECT label FROM probe WHERE id = ?", params=[1], label="WITH_PARAM"
    )
    assert plan_with_params
    assert any("probe" in line for line in plan_with_params)


def test_all_ddl_scripts_are_idempotent_and_enforce_constraints(
    duck_conn: duckdb.DuckDBPyConnection,
) -> None:
    ddl_files = [
        "filing_calendar.sql",
        "market_calendar.sql",
        "prices.sql",
        "sp500_index.sql",
        "ticker_segment.sql",
        "universe.sql",
    ]
    for name in ddl_files:
        ddl_sql = read_sql(DDL / name)
        duck_conn.execute(ddl_sql)
        duck_conn.execute(ddl_sql)

    indexes = {
        row[0]
        for row in duck_conn.execute(
            "SELECT index_name FROM duckdb_indexes()"
        ).fetchall()
    }
    assert {
        "idx_filing_calendar_cik_filed",
        "idx_filing_calendar_filed",
        "idx_prices_date_ticker",
        "idx_ticker_segment_symbol_start",
        "idx_universe_ticker_snapshot",
    }.issubset(indexes)

    # prices: 主键与 volume >= 0 约束
    duck_conn.execute(
        "INSERT INTO prices (date, ticker, close, volume) VALUES (?, ?, ?, ?)",
        [date(2024, 1, 2), "AAPL", 185.0, 100],
    )
    with pytest.raises(duckdb.Error):
        duck_conn.execute(
            "INSERT INTO prices (date, ticker, close, volume) VALUES (?, ?, ?, ?)",
            [date(2024, 1, 2), "AAPL", 186.0, 100],
        )
    with pytest.raises(duckdb.Error):
        duck_conn.execute(
            "INSERT INTO prices (date, ticker, close, volume) VALUES (?, ?, ?, ?)",
            [date(2024, 1, 3), "AAPL", 186.0, -1],
        )

    # filing_calendar: 主键 (cik, accn) 重复插入应被拦截
    duck_conn.execute(
        """
        INSERT INTO filing_calendar (cik, accn, filed, form, report_date)
        VALUES (?, ?, ?, ?, ?)
        """,
        ["0000320193", "0000320193-24-000001", date(2024, 2, 2), "10-Q", date(2023, 12, 30)],
    )
    with pytest.raises(duckdb.Error):
        duck_conn.execute(
            """
            INSERT INTO filing_calendar (cik, accn, filed, form, report_date)
            VALUES (?, ?, ?, ?, ?)
            """,
            ["0000320193", "0000320193-24-000001", date(2024, 2, 3), "10-Q/A", date(2023, 12, 30)],
        )

    # ticker_segment: start_date <= end_date 与 UNIQUE(symbol, seg_no)
    duck_conn.execute(
        """
        INSERT INTO ticker_segment
            (symbol, ticker, seg_no, start_date, end_date, n_days, gap_before)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        ["SUN", "SUN~20100105", 0, date(2000, 1, 3), date(2010, 1, 5), 100, None],
    )
    with pytest.raises(duckdb.Error):
        duck_conn.execute(
            """
            INSERT INTO ticker_segment
                (symbol, ticker, seg_no, start_date, end_date, n_days, gap_before)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            ["SUN", "SUN", 0, date(2015, 1, 2), date(2020, 1, 2), 50, 200],
        )
    with pytest.raises(duckdb.Error):
        duck_conn.execute(
            """
            INSERT INTO ticker_segment
                (symbol, ticker, seg_no, start_date, end_date, n_days, gap_before)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            ["IBM", "IBM", 0, date(2020, 1, 5), date(2020, 1, 2), 1, None],
        )

    # market_calendar 和 universe 主键约束
    duck_conn.execute(
        "INSERT INTO market_calendar (date, weekday, is_open) VALUES (?, ?, ?)",
        [date(2024, 1, 2), "Tuesday", True],
    )
    with pytest.raises(duckdb.Error):
        duck_conn.execute(
            "INSERT INTO market_calendar (date, weekday, is_open) VALUES (?, ?, ?)",
            [date(2024, 1, 2), "Tuesday", False],
        )

    duck_conn.execute(
        """
        INSERT INTO universe (snapshot_date, ticker, cik, name)
        VALUES (?, ?, ?, ?)
        """,
        [date(2024, 1, 2), "AAPL", "0000320193", "Apple"],
    )
    with pytest.raises(duckdb.Error):
        duck_conn.execute(
            """
            INSERT INTO universe (snapshot_date, ticker, cik, name)
            VALUES (?, ?, ?, ?)
            """,
            [date(2024, 1, 2), "AAPL", "0000320193", "Apple Duplicate"],
        )


def test_duckdb_minute_bars_ddl_is_idempotent() -> None:
    ddl_sql = read_sql(DDL / "duckdb_minute_bars.sql")
    con = duckdb.connect()
    try:
        con.execute(ddl_sql)
        con.execute(ddl_sql)

        tables = {
            row[0]
            for row in con.execute(
                "SELECT table_name FROM duckdb_tables() WHERE NOT internal"
            ).fetchall()
        }
        views = {
            row[0]
            for row in con.execute(
                "SELECT view_name FROM duckdb_views() WHERE NOT internal"
            ).fetchall()
        }
        assert {
            "bars_1m",
            "companies",
            "companies_unmapped",
            "hf_downloads",
            "membership_spells",
            "stored_bar_identity",
            "ticker_map",
        }.issubset(tables)
        assert "bars_1m_in_index" in views
    finally:
        con.close()
