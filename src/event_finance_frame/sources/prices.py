"""从 Yahoo 下载行情, 清洗后返回 [date, ticker] 面板

核心函数: get_prices()

"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta
from itertools import batched
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd
from loguru import logger

from event_finance_frame.config import DDL
from event_finance_frame.db.operation import read_sql, write_transaction

__all__ = [
    "get_prices",
    "load_daily_prices",
    "refresh_market_calendar",
    "to_date_ticker_frame",
]

DateLike = str | date | datetime

# 一次并发下载几百只股票时, Yahoo 可能返回空行情, yfinance 会把它记成
# possibly delisted, 先缩小批次和线程数, 再重试整段缺失的证券
_CHUNK_SIZE = 40
_DOWNLOAD_THREADS = 4
_MAX_ATTEMPTS = 3
_CHUNK_PAUSE_SECONDS = 1.0
_RETRY_PAUSE_SECONDS = (2.0, 5.0)
_DOWNLOAD_TIMEOUT = 30
_DAILY_OVERLAP = timedelta(days=7)
_MARKET_TIMEZONE = ZoneInfo("America/New_York")

_COLUMN_MAP = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}

_OUTPUT_COLUMNS = [
    "date",
    "ticker",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
]
_NUMERIC_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]
_ACTION_COLUMNS = {"Dividends": "dividends", "Stock Splits": "stock_splits"}


def to_date_ticker_frame(*, df: pd.DataFrame) -> pd.DataFrame:
    """把 date 和 ticker 列设为索引, 得到 [date, ticker] 面板

    Args:
        df: 普通索引 DataFrame, 必需列为 date 和 ticker, 无默认值
            date 可转换为日期, ticker 为证券代码, 其余列沿用输入单位
            本函数会将输入 df 的 date 列转为日期类型

    Returns:
        按 [date, ticker] 升序排序的 MultiIndex DataFrame
        保留其余数据列及缺失值, 不补齐日期或删除记录
        空输入返回保留列结构的空 DataFrame

    Raises:
        KeyError: date 或 ticker 列不存在
        ValueError: date 无法转换为日期

    Example:
        >>> raw = pd.DataFrame({
        ...     "date": ["2024-01-03", "2024-01-02"],
        ...     "ticker": ["A", "A"], "close": [110.0, 100.0],
        ... })
        >>> prices = to_date_ticker_frame(df=raw)
        >>> list(prices.index.names)
        ['date', 'ticker']
        >>> prices["close"].tolist()
        [100.0, 110.0]
    """

    df["date"] = pd.to_datetime(df["date"], errors="raise")

    return df.set_index(["date", "ticker"]).sort_index()


def get_prices(
    tickers: str | Sequence[str],
    start: DateLike,
    end: DateLike | None = None,
    *,
    interval: str = "1d",
    auto_adjust: bool = False,
    actions: bool = False,
    progress: bool = True,
) -> pd.DataFrame:
    """抓取一批股票的历史行情, 返回标准 [date, ticker] 行情面板

    Args:
        tickers: 单个 ticker 或 ticker 列表, 如 "AAPL" 或 ["AAPL", "MSFT"]
        start: 起始日期(含), 如 "2020-01-01"
        end: 结束日期, 不含当天, 默认 None, 结束范围由 yfinance 决定
        interval: 行情周期, 默认 "1d", 也可传 yfinance 支持的 "1wk" 或 "1mo"
        auto_adjust: 原样传给 yfinance; True 时 yfinance 直接返回复权价并可能
            丢弃 Adj Close 列, False(默认)保留原始 close 与 adj_close 两列
        progress: 是否显示 yfinance 下载进度条, 默认 True, 仅限关键词传入
            证券较多时分批下载, 每批各有一条进度条
            进度按该批已处理的 ticker 数量推进, 包含失败任务, 不包括清洗和入库
        actions: 默认 False, True 时同时返回 dividends 和 stock_splits

    Returns:
        [date, ticker] MultiIndex DataFrame, 按索引升序排序
        列为 open, high, low, close, adj_close, volume, 单位沿用 Yahoo 行情
        close 缺失的记录删除, 其他缺失字段保留缺失值
        整段 close 都缺失时会降低并发再试, 仍没有则跳过该证券
        找不到数据时返回保留索引和列结构的空 DataFrame

    Raises:
        ValueError: 多证券响应缺少 ticker 列层级

    Example:
        下载示例需联网
        >>> prices = get_prices("AAPL", start="2024-01-01", end="2024-02-01", progress=False)
        >>> list(prices.index.names)
        ['date', 'ticker']
    """
    ticker_list = [tickers] if isinstance(tickers, str) else list(tickers)

    logger.info(
        f"Fetching prices for {len(ticker_list)} ticker(s) "
        f"from {start} to {end or 'today'} (interval={interval})"
    )

    import yfinance as yf

    frames: list[pd.DataFrame] = []
    pending = ticker_list
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        if not pending:
            break
        threads: bool | int = _DOWNLOAD_THREADS if attempt == 1 else False
        if attempt > 1:
            pause = _RETRY_PAUSE_SECONDS[attempt - 2]
            logger.warning(
                f"{len(pending)} 个 ticker 没有可用 close, {pause:g}s 后进行第 "
                f"{attempt} 次下载. Yahoo 限流时, yfinance 会把这些证券标成 "
                "possibly delisted"
            )
            _pause(pause)
        pending = _download_pending(
            yf.download,
            pending,
            frames,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=auto_adjust,
            actions=actions,
            progress=progress,
            threads=threads,
        )

    if pending:
        logger.warning(
            f"以下 {len(pending)} 个 ticker 多次下载后仍没有 close, 已跳过: "
            + ", ".join(pending)
        )
    if not frames:
        return _empty_frame(actions)
    return to_date_ticker_frame(df=pd.concat(frames, ignore_index=True))


def _download_pending(
    download: Callable[..., pd.DataFrame | None],
    tickers: list[str],
    frames: list[pd.DataFrame],
    *,
    start: DateLike,
    end: DateLike | None,
    interval: str,
    auto_adjust: bool,
    actions: bool,
    progress: bool,
    threads: bool | int,
) -> list[str]:
    """分批下载, 返回这一轮结束后仍然没有可用 close 的 ticker"""
    failed: list[str] = []
    for index, chunk in enumerate(_chunks(tickers, _CHUNK_SIZE)):
        if index > 0:
            _pause(_CHUNK_PAUSE_SECONDS)
        raw = download(
            chunk,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=auto_adjust,
            actions=actions,
            group_by="ticker",
            progress=progress,
            threads=threads,
            timeout=_DOWNLOAD_TIMEOUT,
        )
        ok, bad = _split_prices(raw, chunk, auto_adjust, actions)
        frames.extend(ok)
        failed.extend(bad)
    return failed


def _chunks(items: Sequence[str], size: int) -> list[list[str]]:
    return [list(items[index : index + size]) for index in range(0, len(items), size)]


def _pause(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)


def _split_prices(
    raw: pd.DataFrame | None,
    tickers: Sequence[str],
    auto_adjust: bool,
    actions: bool,
) -> tuple[list[pd.DataFrame], list[str]]:
    """拆出有 close 的证券, 整段缺失的留给重试"""
    if raw is None or raw.empty:
        return [], list(tickers)

    if isinstance(raw.columns, pd.MultiIndex):
        columns = {
            str(name).upper(): name
            for name in dict.fromkeys(raw.columns.get_level_values(0))
        }
        frames: list[pd.DataFrame] = []
        failed: list[str] = []
        for ticker in tickers:
            column = columns.get(ticker.upper())
            if column is None:
                failed.append(ticker)
                continue
            single = raw.loc[:, column].copy()
            if not isinstance(single, pd.DataFrame):
                raise TypeError(f"{ticker} 的行情必须是 DataFrame")
            cleaned = _clean_single(single, ticker, auto_adjust, actions)
            if cleaned.empty:
                failed.append(ticker)
            else:
                frames.append(cleaned)
        return frames, failed

    if len(tickers) != 1:
        raise ValueError("多证券行情缺少 ticker 列层级, 无法确认证券身份")
    cleaned = _clean_single(raw.copy(), tickers[0], auto_adjust, actions)
    if cleaned.empty:
        return [], list(tickers)
    return [cleaned], []


def _clean_single(
    df: pd.DataFrame, ticker: str, auto_adjust: bool, actions: bool
) -> pd.DataFrame:
    """把 yfinance 返回的单只证券行情整理成标准长表"""
    df = df.rename(columns=_COLUMN_MAP | _ACTION_COLUMNS)
    df = df.reset_index().rename(columns={"Date": "date", "Datetime": "date"})
    df["date"] = pd.to_datetime(df["date"])
    if df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_localize(None)
    df["ticker"] = ticker

    # 只有数据源明确已复权时, close 才能当作 adj_close; 缺少复权价时保留空值
    if "adj_close" not in df.columns and auto_adjust:
        df["adj_close"] = df.get("close")

    extra = list(_ACTION_COLUMNS.values()) if actions else []
    output_columns = [*_OUTPUT_COLUMNS, *extra]
    for col in output_columns:
        if col not in df.columns:
            df[col] = pd.NA
    df = df.loc[:, output_columns].copy()

    numeric = [*_NUMERIC_COLUMNS, *extra]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
    df["volume"] = df["volume"].where(df["volume"].mod(1).eq(0)).astype("Int64")

    before = len(df)
    df = df.dropna(subset=["close"])
    dropped = before - len(df)
    if dropped and not df.empty:
        logger.debug(f"{ticker}: 丢弃 {dropped} 行 close 缺失的记录")

    return df


def _empty_frame(actions: bool) -> pd.DataFrame:
    extra = list(_ACTION_COLUMNS.values()) if actions else []
    dtypes: dict[str, str] = {
        "date": "datetime64[ns]",
        "ticker": "string",
        "open": "float64",
        "high": "float64",
        "low": "float64",
        "close": "float64",
        "adj_close": "float64",
        "volume": "Int64",
        **dict.fromkeys(extra, "float64"),
    }
    empty = pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in dtypes.items()})
    return to_date_ticker_frame(df=empty)


def _to_date(value: DateLike) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


def refresh_market_calendar(
    conn: duckdb.DuckDBPyConnection,
    *,
    manage_transaction: bool = True,
) -> int:
    """根据 prices 表开盘日期区间重建连续自然日 market_calendar 表

    Args:
        conn: 可写的 DuckDB 连接, 需含 prices(date) 表
        manage_transaction: 是否由本函数管理写事务, 默认 True
            传入 False 时复用调用方外层事务

    Returns:
        int: 重建后 market_calendar 表的总行数
        prices 为空时清空 market_calendar 并返回 0

    Raises:
        duckdb.Error: 缺少 prices 表或数据库只读

    Example:
        >>> import duckdb
        >>> with duckdb.connect() as conn:
        ...     _ = conn.execute("CREATE TABLE prices(date DATE, ticker VARCHAR, close DOUBLE)")
        ...     _ = conn.execute("INSERT INTO prices VALUES ('2024-01-05', 'AAPL', 180.0), ('2024-01-08', 'AAPL', 185.0)")
        ...     refresh_market_calendar(conn)
        4
    """
    ddl_sql = read_sql(DDL / "market_calendar.sql")
    with write_transaction(conn, manage_transaction=manage_transaction):
        conn.execute(ddl_sql)
        conn.execute("DELETE FROM market_calendar")
        conn.execute(
            """
            WITH bounds AS (
                SELECT min(date) AS min_d, max(date) AS max_d
                FROM prices
            ),
            open_days AS (
                SELECT DISTINCT date
                FROM prices
            ),
            all_days AS (
                SELECT CAST(gs.dt AS DATE) AS date
                FROM bounds,
                generate_series(bounds.min_d, bounds.max_d, INTERVAL 1 DAY) AS gs(dt)
                WHERE bounds.min_d IS NOT NULL
            )
            INSERT INTO market_calendar (date, weekday, is_open)
            SELECT
                a.date,
                strftime(a.date, '%a') AS weekday,
                o.date IS NOT NULL AS is_open
            FROM all_days AS a
            LEFT JOIN open_days AS o USING (date)
            ORDER BY a.date
            """
        )
        row = conn.execute("SELECT COUNT(*) FROM market_calendar").fetchone()
    return int(row[0]) if row is not None else 0


def load_daily_prices(
    conn: duckdb.DuckDBPyConnection,
    tickers: str | Sequence[str],
    *,
    start: DateLike = date(2010, 1, 1),
    end: DateLike | None = None,
    progress: bool = True,
) -> int:
    """增量抓取 Yahoo 日频行情并按复权比例衔接写入 prices 与 market_calendar

    Args:
        conn: 可写的 DuckDB 连接
        tickers: 单个股票代码或代码序列
        start: 首次回填起始日期(含), 默认 2010-01-01
        end: 结束日期(不含), 默认 None 表示美东当天
        progress: 是否显示下载进度条, 默认 True

    Returns:
        int: 本次新增写入 prices 的行数
        同时会按 prices 最新日期区间刷新 market_calendar

    Raises:
        ValueError: start 不早于 end 或行情字段校验失败
        duckdb.Error: 数据库只读或写入失败

    Example:
        >>> import duckdb
        >>> with duckdb.connect() as conn:
        ...     load_daily_prices(conn, [], progress=False)
        0
    """
    raw_tickers = [tickers] if isinstance(tickers, str) else list(tickers)
    ticker_list = list(dict.fromkeys(t for t in raw_tickers if t))
    if not ticker_list:
        return 0

    start_day = _to_date(start)
    end_day = (
        _to_date(end) if end is not None else datetime.now(_MARKET_TIMEZONE).date()
    )
    if start_day >= end_day:
        raise ValueError("start 必须早于 end")

    conn.execute(read_sql(DDL / "prices.sql"))
    latest = dict(
        conn.execute(
            """
            SELECT ticker, max(date)
            FROM prices
            WHERE ticker IN (SELECT unnest(?::VARCHAR[]))
              AND date < ?
            GROUP BY ticker
            """,
            [ticker_list, end_day],
        ).fetchall()
    )
    groups: dict[date, list[str]] = {}
    for ticker in ticker_list:
        last = latest.get(ticker)
        batch_start = max(start_day, last - _DAILY_OVERLAP) if last else start_day
        groups.setdefault(batch_start, []).append(ticker)

    conn.execute(
        """
        CREATE OR REPLACE TEMP TABLE yahoo_daily AS
        SELECT *, NULL::DOUBLE AS dividends, NULL::DOUBLE AS stock_splits
        FROM prices
        LIMIT 0
        """
    )
    inserted = 0
    try:
        for batch_start, symbols in sorted(groups.items()):
            for batch in batched(symbols, _CHUNK_SIZE):
                bars = get_prices(
                    list(batch),
                    batch_start,
                    end_day,
                    actions=True,
                    progress=progress,
                )
                if bars.empty:
                    continue
                conn.register("_yahoo_batch", bars.reset_index())
                try:
                    conn.execute(
                        """
                        INSERT INTO yahoo_daily BY NAME
                        SELECT
                            CAST(date AS DATE) AS date,
                            CAST(ticker AS VARCHAR) AS ticker,
                            CAST(open AS DOUBLE) AS open,
                            CAST(high AS DOUBLE) AS high,
                            CAST(low AS DOUBLE) AS low,
                            CAST(close AS DOUBLE) AS close,
                            CAST(adj_close AS DOUBLE) AS adj_close,
                            CAST(volume AS BIGINT) AS volume,
                            CAST(dividends AS DOUBLE) AS dividends,
                            CAST(stock_splits AS DOUBLE) AS stock_splits
                        FROM _yahoo_batch
                        WHERE CAST(date AS DATE) >= ?
                          AND CAST(date AS DATE) < ?
                          AND close > 0
                          AND (volume IS NULL OR volume >= 0)
                        """,
                        [batch_start, end_day],
                    )
                finally:
                    conn.unregister("_yahoo_batch")

        row = conn.execute("SELECT COUNT(*) FROM yahoo_daily").fetchone()
        if not row or row[0] == 0:
            logger.warning("Yahoo 未返回任何可用日频行情")
            return 0

        with write_transaction(conn):
            conn.execute(
                """
                CREATE OR REPLACE TEMP TABLE new_yahoo_daily AS
                WITH scale AS (
                    SELECT
                        y.ticker,
                        arg_max(p.adj_close / y.adj_close, y.date) AS ratio
                    FROM yahoo_daily AS y
                    JOIN prices AS p USING (date, ticker)
                    WHERE y.adj_close > 0 AND p.adj_close > 0
                    GROUP BY y.ticker
                ),
                split_adjustment AS (
                    SELECT
                        *,
                        coalesce(
                            product(nullif(stock_splits, 0)) OVER (
                                PARTITION BY ticker ORDER BY date DESC
                                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                            ),
                            1.0
                        ) AS later_splits
                    FROM yahoo_daily
                )
                SELECT
                    y.date,
                    y.ticker,
                    y.open * y.later_splits AS open,
                    y.high * y.later_splits AS high,
                    y.low * y.later_splits AS low,
                    y.close * y.later_splits AS close,
                    y.adj_close * coalesce(s.ratio, 1.0) AS adj_close,
                    y.volume
                FROM split_adjustment AS y
                LEFT JOIN scale AS s USING (ticker)
                ANTI JOIN prices AS p USING (date, ticker)
                """
            )
            cnt_row = conn.execute("SELECT COUNT(*) FROM new_yahoo_daily").fetchone()
            inserted = int(cnt_row[0]) if cnt_row is not None else 0
            if inserted > 0:
                conn.execute(
                    """
                    INSERT INTO prices BY NAME
                    SELECT date, ticker, open, high, low, close, adj_close, volume
                    FROM new_yahoo_daily
                    """
                )
            refresh_market_calendar(conn, manage_transaction=False)
    finally:
        conn.execute("DROP TABLE IF EXISTS new_yahoo_daily")
        conn.execute("DROP TABLE IF EXISTS yahoo_daily")

    logger.info(f"日频行情写入完成: prices 新增 {inserted:,} 行")
    return inserted


if __name__ == "__main__":
    prices = get_prices(tickers="AAPL", start="2026-11-01", end="2026-11-05")
    print(prices)
