"""从 DuckDB 财报披露事件日历构造日频对齐特征"""

from __future__ import annotations

import duckdb

__all__ = ["build_filing_features"]


def build_filing_features(conn: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyRelation:
    """将财报披露事件按时间对齐到日频股票行情

    Args:
        conn: DuckDB 连接, 含 prices(date, ticker),
            universe(snapshot_date, ticker, cik) 和
            filing_calendar(cik, accn, filed, form, report_date)

    Returns:
        duckdb.DuckDBPyRelation: 按 date, ticker 升序排列, 包含列
        date, ticker, cik, last_filed, last_form, last_report_date,
        days_since_filing, is_filing_day
        其中 days_since_filing 为距最近一次披露的日历天数,
        is_filing_day 表示当日是否恰为披露日
        无 universe 映射时 cik 为空, 此前无披露时相关字段为空且 is_filing_day 为 False

    Raises:
        duckdb.Error: 缺少所需表或列

    Example:
        >>> with duckdb.connect() as conn:
        ...     _ = conn.execute("CREATE TABLE prices(date DATE, ticker VARCHAR)")
        ...     _ = conn.execute("CREATE TABLE universe(snapshot_date DATE, ticker VARCHAR, cik VARCHAR)")
        ...     _ = conn.execute(
        ...         "CREATE TABLE filing_calendar(cik VARCHAR, accn VARCHAR, filed DATE, form VARCHAR, report_date DATE)"
        ...     )
        ...     _ = conn.execute("INSERT INTO prices VALUES ('2024-02-01', 'AAPL'), ('2024-02-02', 'AAPL')")
        ...     _ = conn.execute("INSERT INTO universe VALUES ('2024-01-01', 'AAPL', '0000320193')")
        ...     _ = conn.execute(
        ...         "INSERT INTO filing_calendar VALUES ('0000320193', 'a1', '2024-02-02', '10-Q', '2023-12-30')"
        ...     )
        ...     build_filing_features(conn).select("days_since_filing, is_filing_day").fetchall()
        [(None, False), (0, True)]
    """
    return conn.sql(
        """
        WITH daily_filings AS (
            SELECT
                cik,
                filed,
                min(form) AS form,
                max(report_date) AS report_date
            FROM filing_calendar
            GROUP BY cik, filed
        ),
        stock_cik AS (
            SELECT
                p.date,
                p.ticker,
                u.cik
            FROM prices AS p
            ASOF LEFT JOIN universe AS u
              ON p.ticker = u.ticker
             AND p.date >= u.snapshot_date
        )
        SELECT
            s.date,
            s.ticker,
            s.cik,
            f.filed AS last_filed,
            f.form AS last_form,
            f.report_date AS last_report_date,
            CAST(s.date - f.filed AS INTEGER) AS days_since_filing,
            COALESCE(s.date = f.filed, FALSE) AS is_filing_day
        FROM stock_cik AS s
        ASOF LEFT JOIN daily_filings AS f
          ON s.cik = f.cik
         AND s.date >= f.filed
        ORDER BY s.date, s.ticker
        """
    )
