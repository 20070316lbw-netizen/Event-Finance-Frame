"""更新标普500 成分、Yahoo 日频行情和 HF 分钟行情

在线更新入口: main()
本地历史建库入口: build_lab()

步骤:
    1. prices + ticker_segment + calendar: 从 data/stocks_csv/*.csv 一步清洗、切段、复权入库
    2. universe: 标普500 历史成分快照, 代码映射到对应的段 (sources/sp500_history.py)
    3. fundamental_instant + fundamental_period: 从 data/companyfacts.zip 按 universe CIK 分批入库

重复执行结果不变: 日频表先清空再写入
日频数据源只读本地文件; 刷新成分调用 sources.sp500_history.download_sp500_sources(),
刷新基本面调用 sources.fundamental.download_company_facts()

分钟行情入口: update_minute_bars()
从 HF Data Library 更新 DuckDB 的 bars_1m 表
"""

from __future__ import annotations

import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from itertools import batched
from pathlib import Path
from threading import Lock
from typing import NamedTuple
from zoneinfo import ZoneInfo

import duckdb
from loguru import logger

from event_finance_frame.calendar import DateLike, load_calendar, normalize_date
from event_finance_frame.config import (
    COMPANY_FACTS_ZIP,
    DB_STORAGE,
    DDL,
    INSERT,
    MACRO,
    REUSED_TICKERS,
    SP500_DIR,
    STOCKS_CSV_DIR,
    VIEW,
)
from event_finance_frame.db.operation import (
    get_duckdb,
    operation_sql,
    read_sql,
    write_transaction,
)
from event_finance_frame.sources.fundamental import load_fundamentals_from_zip
from event_finance_frame.sources.minute_bars import (
    DEFAULT_MINUTE_START,
    MissingMinuteApiKeyError,
    fetch_minute_symbols,
    iter_minute_bars,
    normalize_minute_tickers,
    resolve_minute_api_key,
)
from event_finance_frame.sources.prices import get_prices
from event_finance_frame.sources.raw_prices import (
    DEFAULT_GAP_DAYS,
    export_reused_tickers,
    load_prices_from_csv,
)
from event_finance_frame.sources.sp500_history import build_universe_frame
from event_finance_frame.sources.universe import fetch_sp500_universe

__all__ = ["build_lab", "main", "update_minute_bars"]

_DAILY_START = date(2010, 1, 1)
_DAILY_OVERLAP = timedelta(days=7)
_MINUTE_RECHECK = timedelta(days=6)
_DAILY_BATCH_SIZE = 40
_MARKET_TIMEZONE = ZoneInfo("America/New_York")

# DuckDB 文件锁协调进程, 进程内的分钟批次按事务顺序写入
_MINUTE_WRITE_LOCK = Lock()


def build_lab(
    *,
    db_path: Path = DB_STORAGE,
    csv_dir: Path = STOCKS_CSV_DIR,
    sp500_dir: Path = SP500_DIR,
    facts_zip: Path | None = COMPANY_FACTS_ZIP,
    gap_days: int = DEFAULT_GAP_DAYS,
    reused_path: Path | None = REUSED_TICKERS,
) -> dict[str, int]:
    """在同一事务内构建行情、公司行动、成分、基本面与交易日历

    Args:
        db_path: 目标库, 默认 config.DB_STORAGE (data/lab.duckdb)
        csv_dir: Dolt 导出的 CSV 目录, 默认 config.STOCKS_CSV_DIR (data/stocks_csv)
        sp500_dir: 标普500 历史成分本地缓存目录
        facts_zip: SEC companyfacts.zip 路径, None 表示跳过基本面写入
        gap_days: 代码切段阈值 (交易日)
        reused_path: 代码复用名单输出路径, None 表示不导出

    Returns:
        dict[str, int]: 各表写入行数
    """
    with get_duckdb(path=db_path, read_only=False) as connection:
        with write_transaction(connection):
            n_prices = load_prices_from_csv(
                connection,
                csv_dir=csv_dir,
                gap_days=gap_days,
                reused_path=None,
                manage_transaction=False,
            )
            n_calendar = load_calendar(connection, manage_transaction=False)
            connection.execute(read_sql(MACRO / "returns.sql"))
            connection.execute(read_sql(MACRO / "volatility.sql"))

            start = connection.execute("SELECT min(date) FROM prices").fetchone()[0]
            df = build_universe_frame(sp500_dir, start=start)
            n_universe = operation_sql(
                read_sql(INSERT / "universe.sql"),
                read_sql(DDL / "universe.sql"),
                connection,
                df,
                manage_transaction=False,
            )
            logger.info(f"universe 写入 {n_universe} 行")

            counts = {
                "prices": n_prices,
                "market_calendar": n_calendar,
                "universe": n_universe,
            }
            if facts_zip is not None:
                counts.update(
                    load_fundamentals_from_zip(
                        connection, zip_path=facts_zip, manage_transaction=False
                    )
                )
                connection.execute(read_sql(MACRO / "pit_fundamentals.sql"))

        connection.execute("CHECKPOINT")
        if reused_path is not None:
            export_reused_tickers(connection, reused_path)

    return counts


def main(
    *,
    db_path: Path = DB_STORAGE,
    daily_start: DateLike = _DAILY_START,
    api_key: str | None = None,
    progress: bool = True,
) -> dict[str, object]:
    """依次更新当前标普500 快照、Yahoo 日线和有变化的 HF 分钟线

    Args:
        db_path: 目标 DuckDB, 默认 data/lab.duckdb
        daily_start: 日频首次回填起点, 默认 2010-01-01
        api_key: HF 密钥, 默认读取 HF_API_KEY 或 HF_DATA_API_KEY
        progress: 显示每一阶段的进度, 默认 True

    Returns:
        本次快照日期、成员数量、日线新增行数和分钟更新结果
        日线截至美东昨日, 分钟阶段缺少密钥时返回待下载代码数

    Raises:
        OSError: 请求失败或连接超时
        ValueError: 日期无效或成分快照为空
        duckdb.Error: 存储更新失败

    Example:
        >>> results = main(progress=False)  # doctest: +SKIP
        >>> results["universe"] > 0  # doctest: +SKIP
        True
    """
    today = datetime.now(_MARKET_TIMEZONE).date()
    first = normalize_date(daily_start)
    if first >= today:
        raise ValueError("daily_start 必须早于美东当天")

    with get_duckdb(path=db_path, read_only=False) as db:
        with _progress("标普 500 成分", 2, progress) as advance:
            snapshot = fetch_sp500_universe(snapshot_date=today)
            if snapshot.empty:
                raise ValueError("标普500 成分快照为空")
            advance(1)
            db.register("sp500_snapshot", snapshot)
            with write_transaction(db):
                db.execute(read_sql(DDL / "universe.sql"))
                db.execute("DELETE FROM universe WHERE snapshot_date = ?", [today])
                db.execute("INSERT INTO universe BY NAME SELECT * FROM sp500_snapshot")
            db.unregister("sp500_snapshot")
            advance(1)

        tickers = snapshot["ticker"].tolist()
        daily = _update_daily_prices(db, tickers, first, today, progress)
        minute = _update_current_minutes(db, tickers, today, api_key, progress)

    return {
        "snapshot_date": today.isoformat(),
        "universe": len(tickers),
        "daily_rows": daily,
        "minute": minute,
    }


@contextmanager
def _progress(label: str, total: int, enabled: bool) -> Iterator[Callable[[int], None]]:
    count = 0
    terminal = sys.stderr.isatty()
    last_step = -1

    def advance(amount: int) -> None:
        nonlocal count, last_step
        count += amount
        if not enabled:
            return
        step = 20 * count // total if total else 20
        if terminal or step != last_step:
            bar = "=" * step + "-" * (20 - step)
            ending = "\r" if terminal and count < total else "\n"
            print(
                f"{label} [{bar}] {count}/{total}",
                end=ending,
                file=sys.stderr,
                flush=True,
            )
            last_step = step

    advance(0)
    try:
        yield advance
    finally:
        if enabled and terminal and count < total:
            print(file=sys.stderr, flush=True)


def _update_daily_prices(
    db: duckdb.DuckDBPyConnection,
    tickers: list[str],
    first: date,
    end: date,
    progress: bool,
) -> int:
    db.execute(read_sql(DDL / "prices.sql"))
    latest = dict(
        db.execute(
            """
        SELECT ticker, max(date) FROM prices
        WHERE ticker IN (SELECT unnest(?::VARCHAR[])) AND date < ?
        GROUP BY ticker
    """,
            [tickers, end],
        ).fetchall()
    )
    groups: dict[date, list[str]] = defaultdict(list)
    for ticker in tickers:
        last = latest.get(ticker)
        groups[max(first, last - _DAILY_OVERLAP) if last else first].append(ticker)

    db.execute("""
        CREATE TEMP TABLE yahoo_daily AS
        SELECT *, NULL::DOUBLE AS dividends, NULL::DOUBLE AS stock_splits FROM prices LIMIT 0
    """)
    received = 0
    with _progress("yfinance 日频", len(tickers) + 1, progress) as advance:
        for start, symbols in sorted(groups.items()):
            for batch in batched(symbols, _DAILY_BATCH_SIZE):
                bars = get_prices(batch, start, end, actions=True, progress=False)
                if not bars.empty:
                    received += bars.index.get_level_values("ticker").nunique()
                    db.register("yahoo_batch", bars.reset_index())
                    try:
                        db.execute(
                            """
                            INSERT INTO yahoo_daily BY NAME
                            SELECT * FROM yahoo_batch WHERE date >= ? AND date < ? AND close > 0
                        """,
                            [start, end],
                        )
                    finally:
                        db.unregister("yahoo_batch")
                advance(len(batch))
        if received == 0:
            raise RuntimeError("yfinance 未返回任何可用日频行情")
        with write_transaction(db):
            inserted = _insert_daily_prices(db)
            db.execute(read_sql(VIEW / "calendar.sql"))
            load_calendar(db, manage_transaction=False)
            db.execute(read_sql(MACRO / "returns.sql"))
            db.execute(read_sql(MACRO / "volatility.sql"))
        advance(1)
    if received < len(tickers):
        logger.warning("yfinance 返回了 {}/{} 个代码的日线", received, len(tickers))
    return inserted


def _insert_daily_prices(db: duckdb.DuckDBPyConnection) -> int:
    # 用最近的共同交易日衔接复权序列, 保留已入库的行情
    db.execute("""
        CREATE TEMP TABLE new_yahoo_daily AS
        WITH scale AS (
            SELECT y.ticker, arg_max(p.adj_close / y.adj_close, y.date) AS ratio
            FROM yahoo_daily y JOIN prices p USING (date, ticker)
            WHERE y.adj_close > 0 AND p.adj_close > 0
            GROUP BY y.ticker
        ),
        split_adjustment AS (
            SELECT *, coalesce(nullif(stock_splits, 0), 1) AS share_multiplier,
                coalesce(product(nullif(stock_splits, 0)) OVER (
                    PARTITION BY ticker ORDER BY date DESC
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ), 1) AS later_splits
            FROM yahoo_daily
        )
        SELECT y.date, y.ticker, y.open * later_splits AS open, y.high * later_splits AS high,
               y.low * later_splits AS low, y.close * later_splits AS close,
               y.adj_close * coalesce(s.ratio, 1) AS adj_close, y.volume,
               y.share_multiplier,
               coalesce(y.dividends, 0) * later_splits * share_multiplier AS cash_dividend
        FROM split_adjustment y LEFT JOIN scale s USING (ticker)
        ANTI JOIN prices p USING (date, ticker)
    """)
    inserted = db.execute("""
        INSERT INTO prices BY NAME SELECT * EXCLUDE (share_multiplier, cash_dividend)
        FROM new_yahoo_daily
    """).fetchone()[0]
    if db.execute("""
        SELECT 1 FROM information_schema.tables
        WHERE table_catalog = current_database() AND table_schema = 'main'
          AND table_name = 'price_actions'
    """).fetchone():
        # 已有公司行动表的库继续按旧股计分红, 历史缺少行动表的库仍用复权价记账
        db.execute("""
            INSERT INTO price_actions BY NAME
            SELECT date, ticker, share_multiplier, cash_dividend FROM new_yahoo_daily
            WHERE share_multiplier <> 1 OR cash_dividend <> 0
            ON CONFLICT DO NOTHING
        """)
    return inserted


def update_minute_bars(
    tickers: str | Iterable[str],
    start: DateLike = DEFAULT_MINUTE_START,
    through: DateLike | None = None,
    *,
    db_path: Path = DB_STORAGE,
    api_key: str | None = None,
    progress: bool = False,
) -> dict[str, int]:
    """抓取 HF 一分钟行情并更新 DuckDB

    每次重新获取指定代码的 HF 文件, 仅写入与库内数据有差异的分钟线

    Args:
        tickers: 单个或一组 HF 代码
        start: 起始日(含), 默认 2022-03-07
        through: 结束日(含), 默认 None 表示读到源文件末尾
        db_path: 目标 DuckDB, 默认 data/lab.duckdb
        api_key: HF 密钥, 默认读取 HF_API_KEY 或 HF_DATA_API_KEY
        progress: 显示下载与入库进度, 默认 False

    Returns:
        tickers 为本次成功取得数据文件的代码数, changed_bars 为新增、更正
        和删除的分钟线条数
        bars_1m.datetime 是无时区的美东时间, hf_ticker 是供应商代码,
        OHLC 为 Clean 版价格, volume 为股数, 缺失的 source 保留为空值
        按交易日匹配已有证券身份, 无匹配时 ticker 采用 hf_ticker

    Raises:
        ValueError: 日期、密钥或源文件字段有误
        OSError: 下载失败
        duckdb.Error: 读取 Parquet 或更新数据库失败

    Example:
        >>> update_minute_bars(  # doctest: +SKIP
        ...     ["AAPL", "MSFT"], start="2026-12-01", through="2026-12-01"
        ... )["tickers"]
        2
    """
    start_day = normalize_date(start)
    through_day = normalize_date(through) if through is not None else None
    if through_day is not None and through_day < start_day:
        raise ValueError("through 不能早于 start")

    symbols = normalize_minute_tickers(tickers)
    with get_duckdb(path=db_path, read_only=False) as db:
        with _MINUTE_WRITE_LOCK, write_transaction(db):
            _setup_minute_storage(db)
        with _progress("HF 分钟行情", len(symbols) + 1, progress) as advance:
            result = _ingest_minute_bars(
                db, symbols, start_day, through_day, api_key, advance
            )
            advance(1)
    return result


def _update_current_minutes(
    db: duckdb.DuckDBPyConnection,
    tickers: list[str],
    through: date,
    api_key: str | None,
    progress: bool,
) -> dict[str, int]:
    symbols = normalize_minute_tickers(tickers)
    with _progress("HF 分钟行情", len(symbols) + 2, progress) as advance:
        with _MINUTE_WRITE_LOCK, write_transaction(db):
            _setup_minute_storage(db)
        catalog = fetch_minute_symbols()
        advance(1)
        previous = {
            row[0]: row[1:]
            for row in db.execute("""
                SELECT hf_ticker, remote_last_modified, remote_size_bytes,
                       through_date, available_last_date, first_date, last_bar_date
                FROM hf_downloads
            """).fetchall()
        }
        refreshes: dict[str, _MinuteRefresh] = {}
        unchanged = unavailable = 0
        for ticker in symbols:
            entry = catalog.get(ticker)
            if entry is None:
                unavailable += 1
                continue
            version = (entry.get("last_modified"), entry.get("size_bytes"))
            old = previous.get(ticker)
            first = DEFAULT_MINUTE_START
            replace_from = first
            if old is not None:
                previous_version = old[:2]
                checked, available, first, last = old[2:]
                covered = through <= checked or (
                    available is not None and available <= checked
                )
                if covered and None not in version and previous_version == version:
                    unchanged += 1
                    continue
                replace_from = max(first, (last or first) - _MINUTE_RECHECK)
            refreshes[ticker] = _MinuteRefresh(
                *version, first, min(through, replace_from)
            )
        advance(unchanged + unavailable)
        result = {
            "tickers": 0,
            "changed_bars": 0,
            "unchanged": unchanged,
            "unavailable": unavailable,
            "pending": 0,
        }
        if refreshes:
            try:
                key = resolve_minute_api_key(api_key)
            except MissingMinuteApiKeyError as error:
                logger.warning(
                    "HF 分钟行情有 {} 个代码待下载, {}", len(refreshes), error
                )
                advance(len(refreshes) + 1)
                return result | {"pending": len(refreshes)}
            result.update(
                _ingest_minute_bars(
                    db,
                    list(refreshes),
                    min(r.replace_from for r in refreshes.values()),
                    through,
                    key,
                    advance,
                    refreshes=refreshes,
                )
            )
            result["pending"] = len(refreshes) - result["tickers"]
        advance(1)
    return result


class _MinuteRefresh(NamedTuple):
    modified: object
    size: object
    first: date
    replace_from: date


def _ingest_minute_bars(
    db: duckdb.DuckDBPyConnection,
    tickers: list[str],
    start: date,
    through: date | None,
    api_key: str | None,
    advance: Callable[[int], None],
    *,
    refreshes: dict[str, _MinuteRefresh] | None = None,
) -> dict[str, int]:
    if not tickers:
        return {"tickers": 0, "changed_bars": 0}
    db.execute("""
        CREATE TEMP TABLE incoming_minute_bars AS
        SELECT datetime, hf_ticker, open, high, low, close, volume, source
        FROM bars_1m LIMIT 0;

        CREATE TEMP TABLE minute_refresh_windows (
            hf_ticker VARCHAR, start_date DATE
        );
    """)
    received = []
    checkpoints = []
    for ticker, bars in iter_minute_bars(tickers, start, through, api_key=api_key):
        refresh = refreshes[ticker] if refreshes is not None else None
        replace_from = refresh.replace_from if refresh is not None else start
        db.register("downloaded_minute_bars", bars.reset_index())
        try:
            db.execute(
                """
                INSERT INTO incoming_minute_bars
                SELECT datetime, ?, open, high, low, close, volume, source
                FROM downloaded_minute_bars WHERE datetime >= ?
            """,
                [ticker, replace_from],
            )
        finally:
            db.unregister("downloaded_minute_bars")
        received.append((ticker, replace_from))
        if refresh is not None:
            last = bars.index.max().date() if not bars.empty else None
            checkpoints.append(
                (
                    ticker,
                    refresh.modified,
                    refresh.size,
                    refresh.first,
                    through,
                    last,
                    bars.attrs.get("available_last_date"),
                )
            )
        advance(1)

    advance(len(tickers) - len(received))
    changed = 0
    if received:
        with _MINUTE_WRITE_LOCK, write_transaction(db):
            db.executemany("INSERT INTO minute_refresh_windows VALUES (?, ?)", received)
            changed = _merge_minute_bars(db, start, through)
            if checkpoints:
                db.executemany(
                    "INSERT OR REPLACE INTO hf_downloads VALUES (?, ?, ?, ?, ?, ?, ?)",
                    checkpoints,
                )
    db.execute("DROP TABLE incoming_minute_bars; DROP TABLE minute_refresh_windows")
    return {"tickers": len(received), "changed_bars": changed}


def _setup_minute_storage(db: duckdb.DuckDBPyConnection) -> None:
    for table in ("bars_1m", "stored_bar_identity", "hf_downloads"):
        db.execute(read_sql(DDL / f"{table}.sql"))
    columns = {row[0] for row in db.execute("DESCRIBE bars_1m").fetchall()}
    if "ticker" not in columns:
        db.execute(read_sql(DDL / "bars_1m_identity_upgrade.sql"))
        db.execute("UPDATE bars_1m SET ticker = hf_ticker")
    db.execute(read_sql(VIEW / "bars_1m_in_index.sql"))


def _merge_minute_bars(
    db: duckdb.DuckDBPyConnection,
    start: date,
    through: date | None,
) -> int:
    # 仅替换成功下载的代码和请求窗口, 包括供应商已删除的分钟线
    db.execute(
        """
        CREATE TEMP TABLE minute_bar_changes AS
        WITH previous AS (
            SELECT b.* FROM bars_1m b
            SEMI JOIN minute_refresh_windows w
              ON b.hf_ticker = w.hf_ticker AND b.datetime >= w.start_date
            WHERE b.datetime >= ?
              AND b.datetime < coalesce(?::DATE + INTERVAL 1 DAY, TIMESTAMP 'infinity')
        )
        SELECT datetime, hf_ticker,
               fresh.open, fresh.high, fresh.low, fresh.close, fresh.volume, fresh.source,
               fresh.datetime IS NULL AS removed,
               old.datetime IS NULL AS added
        FROM incoming_minute_bars fresh FULL OUTER JOIN previous old USING (datetime, hf_ticker)
        WHERE fresh.datetime IS NULL OR old.datetime IS NULL
           OR (fresh.open, fresh.high, fresh.low, fresh.close, fresh.volume, fresh.source)
              IS DISTINCT FROM (old.open, old.high, old.low, old.close, old.volume, old.source)
        """,
        [start, through],
    )
    changed, existing = db.execute("""
        SELECT count(*), count(*) FILTER (WHERE NOT added) FROM minute_bar_changes
    """).fetchone()

    if existing:
        db.execute(
            """
            MERGE INTO bars_1m AS b
            USING (FROM minute_bar_changes WHERE NOT added) AS c
            ON b.datetime = c.datetime AND b.hf_ticker = c.hf_ticker
               AND b.datetime >= ?
               AND b.datetime < coalesce(?::DATE + INTERVAL 1 DAY, TIMESTAMP 'infinity')
            WHEN MATCHED AND c.removed THEN DELETE
            WHEN MATCHED THEN UPDATE SET
                open = c.open, high = c.high, low = c.low, close = c.close,
                volume = c.volume, source = c.source
            """,
            [start, through],
        )
    db.execute("""
        INSERT INTO bars_1m BY NAME
        SELECT b.datetime, coalesce(i.ticker, b.hf_ticker) AS ticker, b.hf_ticker, i.cik, i.spell_id,
               b.open, b.high, b.low, b.close, b.volume, b.source
        FROM minute_bar_changes b
        LEFT JOIN stored_bar_identity i
          ON b.hf_ticker = i.hf_ticker AND b.datetime::DATE = i.bar_date
        WHERE b.added ORDER BY b.datetime, b.hf_ticker;

        DROP TABLE minute_bar_changes;
    """)
    return changed


if __name__ == "__main__":
    print(main())
