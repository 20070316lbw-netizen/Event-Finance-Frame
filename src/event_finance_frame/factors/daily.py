"""从 DuckDB 行情构造日频收益率标签与特征"""

from __future__ import annotations

import duckdb

# 使用全市场日期给每个交易日编号, 以便识别单只股票的缺行情
_SESSION_PRICES = """
sessions AS (
    SELECT date, row_number() OVER (ORDER BY date) AS session
    FROM (
        SELECT date FROM prices
        UNION
        SELECT date FROM sp500_index
    )
),
market AS (
    SELECT date, session, close
    FROM sessions
    LEFT JOIN sp500_index USING (date)
),
stock AS (
    SELECT
        p.date,
        p.ticker,
        m.session,
        CASE WHEN p.adj_close > 0 AND isfinite(p.adj_close) THEN p.adj_close END AS close,
        m.close AS market_close
    FROM prices AS p
    JOIN market AS m USING (date)
)
"""


def forward_return_labels(
    conn: duckdb.DuckDBPyConnection, horizon: int = 1
) -> duckdb.DuckDBPyRelation:
    """计算从 t 收盘到 t+h 收盘的个股收益以及相对标普 500 的超额收益

    Args:
        conn: DuckDB 连接, 含 prices(date, ticker, adj_close) 和 sp500_index(date, close)
            两张表分别按 (date, ticker) 和 date 唯一, 日期为交易日, 价格为正数
        horizon: 未来交易日数, 默认 1, 必须为正整数

    Returns:
        DuckDBPyRelation: date, ticker, label_end, forward_return,
        sp500_forward_return, excess_return, 收益率均为小数
        股票未来目标日缺行情或超出数据末尾时, label_end 和收益率为空
        原始复权价或基准收盘缺失时, 对应收益和超额收益为空
        无股票数据时返回同列空表, 调用 .df() 得到默认行索引的 DataFrame

    Raises:
        ValueError: horizon 不是正整数
        duckdb.Error: 缺少所需表或列

    Example:
        >>> with duckdb.connect() as conn:
        ...     _ = conn.execute("CREATE TABLE prices(date DATE, ticker TEXT, adj_close DOUBLE)")
        ...     _ = conn.execute("CREATE TABLE sp500_index(date DATE, close DOUBLE)")
        ...     _ = conn.execute("INSERT INTO prices VALUES ('2024-01-02', 'A', 100), ('2024-01-03', 'A', 125)")
        ...     _ = conn.execute("INSERT INTO sp500_index VALUES ('2024-01-02', 200), ('2024-01-03', 225)")
        ...     forward_return_labels(conn).select("excess_return").fetchall()
        [(0.125,), (None,)]
    """
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon 必须为正整数")

    return conn.sql(
        f"""
        WITH {_SESSION_PRICES},
        endpoints AS (
            SELECT
                *,
                first_value(date) OVER w AS label_end,
                first_value(close) OVER w AS end_close,
                first_value(market_close) OVER w AS end_market_close
            FROM stock
            WINDOW w AS (
                PARTITION BY ticker ORDER BY session
                RANGE BETWEEN $1 FOLLOWING AND $1 FOLLOWING
            )
        ),
        returns AS (
            SELECT
                date,
                ticker,
                label_end,
                end_close / close - 1 AS forward_return,
                end_market_close / market_close - 1 AS sp500_forward_return
            FROM endpoints
        )
        SELECT *, forward_return - sp500_forward_return AS excess_return
        FROM returns
        ORDER BY date, ticker
        """,
        params=[horizon],
    )


def build_daily_features(conn: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyRelation:
    """计算截至 t 收盘已知的基础价格特征

    Args:
        conn: DuckDB 连接, 含 prices(date, ticker, adj_close) 和 sp500_index(date, close)
            两张表分别按 (date, ticker) 和 date 唯一, 日期为交易日, 价格为正数

    Returns:
        DuckDBPyRelation: date, ticker, ret_1d, ret_5d, ret_20d, vol_20d,
        sp500_ret_1d, sp500_ret_5d
        收益率为收盘价简单收益率, vol_20d 为最近 20 个日收益的样本标准差
        数值均为小数, 未年化
        缺失端点或样本不足时相应值为空
        无股票数据时返回同列空表, 调用 .df() 得到默认行索引的 DataFrame

    Raises:
        duckdb.Error: 缺少所需表或列

    Example:
        >>> with duckdb.connect() as conn:
        ...     _ = conn.execute("CREATE TABLE prices(date DATE, ticker TEXT, adj_close DOUBLE)")
        ...     _ = conn.execute("CREATE TABLE sp500_index(date DATE, close DOUBLE)")
        ...     _ = conn.execute("INSERT INTO prices VALUES ('2024-01-02', 'A', 100), ('2024-01-03', 'A', 125)")
        ...     build_daily_features(conn).select("ret_1d").fetchall()
        [(None,), (0.25,)]
    """
    return conn.sql(
        f"""
        WITH {_SESSION_PRICES},
        stock_returns AS (
            SELECT
                date,
                ticker,
                session,
                close / first_value(close) OVER (w RANGE BETWEEN 1 PRECEDING AND 1 PRECEDING) - 1 AS ret_1d,
                close / first_value(close) OVER (w RANGE BETWEEN 5 PRECEDING AND 5 PRECEDING) - 1 AS ret_5d,
                close / first_value(close) OVER (w RANGE BETWEEN 20 PRECEDING AND 20 PRECEDING) - 1 AS ret_20d
            FROM stock
            WINDOW w AS (PARTITION BY ticker ORDER BY session)
        ),
        stock_features AS (
            SELECT
                date,
                ticker,
                ret_1d,
                ret_5d,
                ret_20d,
                CASE WHEN count(ret_1d) OVER w = 20 THEN stddev_samp(ret_1d) OVER w END AS vol_20d
            FROM stock_returns
            WINDOW w AS (PARTITION BY ticker ORDER BY session ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)
        ),
        market_returns AS (
            SELECT
                date,
                close / lag(close) OVER w - 1 AS sp500_ret_1d,
                close / lag(close, 5) OVER w - 1 AS sp500_ret_5d
            FROM market
            WINDOW w AS (ORDER BY session)
        )
        SELECT s.*, m.sp500_ret_1d, m.sp500_ret_5d
        FROM stock_features AS s
        JOIN market_returns AS m USING (date)
        ORDER BY date, ticker
        """
    )
