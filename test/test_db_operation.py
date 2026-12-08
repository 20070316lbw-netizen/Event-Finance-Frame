from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Self

import pandas as pd
import psycopg
import pytest

from event_finance_frame.config import DDL
from event_finance_frame.db import copy_df, get_pgsql, operation, read_sql
from event_finance_frame.db.tools import explain


class _FakeCopy:
    def __init__(self) -> None:
        self.chunks: list[str] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def write(self, data: str) -> None:
        self.chunks.append(data)


class _FakeCursor:
    def __init__(self, rows: list[tuple[object, ...]] | None = None) -> None:
        self.copy_stmts: list[object] = []
        self.copies: list[_FakeCopy] = []
        self.executed: list[tuple[object, object]] = []
        self._rows = rows or []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def copy(self, stmt: object) -> _FakeCopy:
        self.copy_stmts.append(stmt)
        fake_copy = _FakeCopy()
        self.copies.append(fake_copy)
        return fake_copy

    def execute(self, stmt: object, params: object = None) -> None:
        self.executed.append((stmt, params))

    def fetchall(self) -> list[tuple[object, ...]]:
        return list(self._rows)


class _FakeConn:
    def __init__(self, cursor: _FakeCursor | None = None) -> None:
        self.cursor_calls = 0
        self.cur = cursor or _FakeCursor()

    def cursor(self) -> _FakeCursor:
        self.cursor_calls += 1
        return self.cur


def test_read_sql_preserves_content_and_missing_raises(tmp_path: Path) -> None:
    sql_file = tmp_path / "sample.sql"
    content = "-- 中文注释\nSELECT 1 AS a,\n       2 AS b;\n"
    sql_file.write_text(content, encoding="utf-8")

    assert read_sql(sql_file) == content

    with pytest.raises(FileNotFoundError):
        read_sql(tmp_path / "missing.sql")


def test_copy_df_empty_returns_without_cursor() -> None:
    fake_conn = _FakeConn()
    empty = pd.DataFrame(columns=["ticker", "close"])

    copy_df(fake_conn, empty, "prices")  # type: ignore[arg-type]

    assert fake_conn.cursor_calls == 0


def test_copy_df_sql_and_chunking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(operation, "_COPY_CHUNK_SIZE", 2)
    df = pd.DataFrame(
        {
            "ticker": ["A", "B", "C", "D", "E"],
            "close": [10.0, pd.NA, 30.0, 40.0, 50.0],
        }
    )

    conn_no_schema = _FakeConn()
    copy_df(conn_no_schema, df, "prices")  # type: ignore[arg-type]
    assert conn_no_schema.cursor_calls == 1
    assert (
        conn_no_schema.cur.copy_stmts[0].as_string()  # type: ignore[attr-defined]
        == 'COPY "prices" ("ticker", "close") FROM STDIN (FORMAT csv)'
    )
    chunks = conn_no_schema.cur.copies[0].chunks
    assert len(chunks) == 3
    assert chunks[0] == "A,10.0\nB,\n"
    assert chunks[1] == "C,30.0\nD,40.0\n"
    assert chunks[2] == "E,50.0\n"

    conn_with_schema = _FakeConn()
    copy_df(conn_with_schema, df.iloc[:1], "prices", schema="s1")  # type: ignore[arg-type]
    assert (
        conn_with_schema.cur.copy_stmts[0].as_string()  # type: ignore[attr-defined]
        == 'COPY "s1"."prices" ("ticker", "close") FROM STDIN (FORMAT csv)'
    )


def test_explain_builds_statement_and_returns_lines() -> None:
    cursor = _FakeCursor(rows=[("Seq Scan on t",), ("Execution Time: 0.1 ms",)])
    fake_conn = _FakeConn(cursor)

    plan = explain(fake_conn, "SELECT * FROM t WHERE id = %s", params=(7,), label="T1")  # type: ignore[arg-type]

    assert plan == ["Seq Scan on t", "Execution Time: 0.1 ms"]
    stmt, params = cursor.executed[0]
    assert stmt.as_string() == "EXPLAIN (ANALYZE, BUFFERS) SELECT * FROM t WHERE id = %s"  # type: ignore[attr-defined]
    assert params == (7,)


def test_get_pgsql_read_only_and_writable_isolation(pg_dsn: str) -> None:
    with get_pgsql(pg_dsn, read_only=False) as conn:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO items (id, name) VALUES (1, 'ok')")

    with get_pgsql(pg_dsn) as ro_conn:
        assert ro_conn.read_only is True
        assert ro_conn.execute("SELECT id, name FROM items").fetchall() == [(1, "ok")]
        with pytest.raises(psycopg.Error):
            ro_conn.execute("INSERT INTO items (id, name) VALUES (2, 'blocked')")
        ro_conn.rollback()
        with pytest.raises(psycopg.Error):
            ro_conn.execute("CREATE TABLE forbidden (x INTEGER)")


def test_copy_df_postgres_roundtrip_and_chunking(
    pg_conn: psycopg.Connection, pg_schema: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(operation, "_COPY_CHUNK_SIZE", 2)
    pg_conn.execute(
        """
        CREATE TABLE copy_target (
            ticker TEXT NOT NULL,
            note TEXT,
            val DOUBLE PRECISION,
            vol BIGINT
        )
        """
    )

    df = pd.DataFrame(
        {
            "ticker": ["A", "B", "C"],
            "note": ["plain", 'has,comma and "quote"', None],
            "val": [1.5, float("nan"), 3.25],
            "vol": pd.Series([100, pd.NA, 300], dtype="Int64"),
        }
    )

    copy_df(pg_conn, df, "copy_target", schema=pg_schema)

    rows = pg_conn.execute(
        "SELECT ticker, note, val, vol FROM copy_target ORDER BY ticker"
    ).fetchall()
    assert rows == [
        ("A", "plain", 1.5, 100),
        ("B", 'has,comma and "quote"', None, None),
        ("C", None, 3.25, 300),
    ]


def test_explain_against_postgres(pg_conn: psycopg.Connection) -> None:
    pg_conn.execute("CREATE TABLE probe (id INTEGER PRIMARY KEY, label TEXT)")
    pg_conn.execute("INSERT INTO probe VALUES (1, 'a'), (2, 'b')")

    plan_no_params = explain(pg_conn, "SELECT id FROM probe", label="NO_PARAMS")
    assert plan_no_params
    assert any("Execution Time" in line for line in plan_no_params)

    plan_with_params = explain(
        pg_conn, "SELECT label FROM probe WHERE id = %s", params=(1,), label="WITH_PARAM"
    )
    assert plan_with_params
    assert any("Execution Time" in line for line in plan_with_params)


def test_all_ddl_scripts_are_idempotent_and_enforce_constraints(
    pg_conn: psycopg.Connection, pg_schema: str
) -> None:
    ddl_files = [
        "fundamental_instant.sql",
        "fundamental_period.sql",
        "market_calendar.sql",
        "prices.sql",
        "ticker_segment.sql",
        "universe.sql",
    ]
    for name in ddl_files:
        ddl_sql = read_sql(DDL / name)
        pg_conn.execute(ddl_sql)
        pg_conn.execute(ddl_sql)

    indexes = {
        row[0]
        for row in pg_conn.execute(
            "SELECT indexname FROM pg_indexes WHERE schemaname = %s",
            (pg_schema,),
        ).fetchall()
    }
    assert {
        "idx_fundamental_instant_pit",
        "idx_fundamental_period_pit",
        "idx_ticker_segment_symbol_start",
        "idx_universe_ticker_snapshot",
    }.issubset(indexes)

    # prices: 主键与 volume >= 0 约束
    pg_conn.execute(
        "INSERT INTO prices (date, ticker, close, volume) VALUES (%s, %s, %s, %s)",
        (date(2024, 1, 2), "AAPL", 185.0, 100),
    )
    with pytest.raises(psycopg.Error), pg_conn.transaction():
        pg_conn.execute(
            "INSERT INTO prices (date, ticker, close, volume) VALUES (%s, %s, %s, %s)",
            (date(2024, 1, 2), "AAPL", 186.0, 100),
        )
    with pytest.raises(psycopg.Error), pg_conn.transaction():
        pg_conn.execute(
            "INSERT INTO prices (date, ticker, close, volume) VALUES (%s, %s, %s, %s)",
            (date(2024, 1, 3), "AAPL", 186.0, -1),
        )

    # fundamental_period: start_date <= end_date 约束
    with pytest.raises(psycopg.Error), pg_conn.transaction():
        pg_conn.execute(
            """
            INSERT INTO fundamental_period
                (cik, taxonomy, tag, unit, start_date, end_date, val, accn, filed, form)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                "0000320193",
                "us-gaap",
                "Revenues",
                "USD",
                date(2024, 3, 31),
                date(2024, 1, 1),
                100.0,
                "accn-bad",
                date(2024, 5, 1),
                "10-Q",
            ),
        )

    # ticker_segment: start_date <= end_date 与 UNIQUE(symbol, seg_no)
    pg_conn.execute(
        """
        INSERT INTO ticker_segment
            (symbol, ticker, seg_no, start_date, end_date, n_days, gap_before)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        ("SUN", "SUN~20100105", 0, date(2000, 1, 3), date(2010, 1, 5), 100, None),
    )
    with pytest.raises(psycopg.Error), pg_conn.transaction():
        pg_conn.execute(
            """
            INSERT INTO ticker_segment
                (symbol, ticker, seg_no, start_date, end_date, n_days, gap_before)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            ("SUN", "SUN", 0, date(2015, 1, 2), date(2020, 1, 2), 50, 200),
        )
    with pytest.raises(psycopg.Error), pg_conn.transaction():
        pg_conn.execute(
            """
            INSERT INTO ticker_segment
                (symbol, ticker, seg_no, start_date, end_date, n_days, gap_before)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            ("IBM", "IBM", 0, date(2020, 1, 5), date(2020, 1, 2), 1, None),
        )

    # market_calendar 和 universe 主键约束
    pg_conn.execute(
        "INSERT INTO market_calendar (date, weekday, is_open) VALUES (%s, %s, %s)",
        (date(2024, 1, 2), "Tuesday", True),
    )
    with pytest.raises(psycopg.Error), pg_conn.transaction():
        pg_conn.execute(
            "INSERT INTO market_calendar (date, weekday, is_open) VALUES (%s, %s, %s)",
            (date(2024, 1, 2), "Tuesday", False),
        )

    pg_conn.execute(
        """
        INSERT INTO universe (snapshot_date, ticker, cik, name)
        VALUES (%s, %s, %s, %s)
        """,
        (date(2024, 1, 2), "AAPL", "0000320193", "Apple"),
    )
    with pytest.raises(psycopg.Error), pg_conn.transaction():
        pg_conn.execute(
            """
            INSERT INTO universe (snapshot_date, ticker, cik, name)
            VALUES (%s, %s, %s, %s)
            """,
            (date(2024, 1, 2), "AAPL", "0000320193", "Apple Duplicate"),
        )
