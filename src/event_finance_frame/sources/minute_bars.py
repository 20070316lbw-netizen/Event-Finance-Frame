"""从 HF Data Library 下载 Clean 版一分钟 OHLCV"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterable, Iterator
from datetime import date, datetime, timedelta
from http.client import IncompleteRead
from itertools import batched
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import duckdb
import pandas as pd
from loguru import logger

from event_finance_frame.config import DDL
from event_finance_frame.db.operation import read_sql, write_transaction

DateLike = date | str | pd.Timestamp

__all__ = [
    "DEFAULT_MINUTE_START",
    "MissingMinuteApiKeyError",
    "fetch_minute_symbols",
    "iter_minute_bars",
    "load_minute_bars",
    "normalize_minute_tickers",
    "resolve_minute_api_key",
]

DEFAULT_MINUTE_START = date(2022, 3, 7)
_API_URL = "https://api.hfdatalibrary.com/v1"
_USER_AGENT = "EventFinanceFrame/0.1"
_MARKET_TIMEZONE = "America/New_York"
_MAX_ATTEMPTS = 3
_DOWNLOAD_INTERVAL = 0.7
_MINUTE_RECHECK = timedelta(days=6)
_OHLCV = ["open", "high", "low", "close", "volume"]


class MissingMinuteApiKeyError(ValueError):
    """HF 下载缺少密钥"""


def fetch_minute_symbols() -> dict[str, dict[str, object]]:
    """读取 HF Data Library 的公开文件目录

    Returns:
        以 HF ticker 为键的字典, 值为供应商返回的文件元数据
        文件版本可用 last_modified 和 size_bytes 判断

    Raises:
        OSError: 请求失败或超时

    Example:
        >>> symbols = fetch_minute_symbols()  # doctest: +SKIP
        >>> symbols["AAPL"]["size_bytes"] > 0  # doctest: +SKIP
        True
    """
    request = Request(
        f"{_API_URL}/symbols",
        headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        return {entry["ticker"]: entry for entry in json.load(response)["symbols"]}


def iter_minute_bars(
    tickers: str | Iterable[str],
    start: DateLike = DEFAULT_MINUTE_START,
    through: DateLike | None = None,
    *,
    api_key: str | None = None,
) -> Iterator[tuple[str, pd.DataFrame]]:
    """逐只下载 HF Clean 版完整历史, 按美东交易日期裁剪

    Args:
        tickers: 单个代码或代码序列, 按输入顺序处理, 去重并统一成大写
            类股代码的点号转为连字符, 例如 BRK.B 转为 BRK-B
        start: 起始日期(含), 默认 2022-03-07, 即原研究使用的 IEX 行情起点
        through: 结束日期(含), 默认 None 时读到文件末尾
        api_key: HF 密钥, 默认依次读取 HF_API_KEY 和 HF_DATA_API_KEY

    Returns:
        迭代器, 每次返回 (ticker, DataFrame), HTTP 404 时跳过该代码
        索引 datetime 为无时区的美东时间, 升序排列, 重复分钟保留最后一条
        列为 open, high, low, close, volume, source
        OHLC 沿用 HF Clean 价格, volume 为股数, 缺失 source 保留空值
        attrs["available_last_date"] 为整份 HF 文件的最后行情日期
        日期窗口内没有行情时返回带相同索引和列的空表

    Raises:
        ValueError: 缺少密钥, 日期或代码无效, 或行情字段缺失或无效
        OSError: 请求失败或超时, 认证失败直接抛出
        duckdb.Error: 重试后仍无法读取 Parquet

    Example:
        >>> for ticker, bars in iter_minute_bars(  # doctest: +SKIP
        ...     ["AAPL", "MSFT"], "2024-01-02", "2024-01-02"
        ... ):
        ...     print(ticker, bars.index.name)
        AAPL datetime
        MSFT datetime
    """
    first_day = _normalize_date(start)
    last_day = _normalize_date(through) if through is not None else None
    if last_day is not None and last_day < first_day:
        raise ValueError("through 不能早于 start")

    symbols = normalize_minute_tickers(tickers)
    if not symbols:
        return

    key = resolve_minute_api_key(api_key)
    for index, ticker in enumerate(symbols):
        if index:
            time.sleep(_DOWNLOAD_INTERVAL)
        frame = _download_frame(ticker, key)
        if frame is not None:
            frame = _normalize_bars(frame, first_day, last_day)
            yield ticker, frame


def normalize_minute_tickers(tickers: str | Iterable[str]) -> list[str]:
    """去重并规范化 HF 代码, 保持传入顺序"""
    if isinstance(tickers, str):
        tickers = [tickers]
    symbols = list(
        dict.fromkeys(ticker.strip().upper().replace(".", "-") for ticker in tickers)
    )
    for ticker in symbols:
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9-]*", ticker):
            raise ValueError(f"无效的 HF ticker: {ticker!r}")
    return symbols


def resolve_minute_api_key(api_key: str | None) -> str:
    """优先使用显式密钥, 其次读取 HF 的环境变量"""
    for value in (api_key, os.getenv("HF_API_KEY"), os.getenv("HF_DATA_API_KEY")):
        if value and value.strip():
            return value.strip()
    raise MissingMinuteApiKeyError("请传入 api_key 或设置 HF_API_KEY / HF_DATA_API_KEY")


def _download_frame(ticker: str, api_key: str) -> pd.DataFrame | None:
    request = Request(
        f"{_API_URL}/bars/{ticker}?version=clean",
        headers={"User-Agent": _USER_AGENT},
    )
    request.add_unredirected_header("X-API-Key", api_key)
    with (
        TemporaryDirectory(prefix="eff-minute-bars-") as directory,
        duckdb.connect() as db,
    ):
        path = Path(directory) / "bars.parquet"
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            wait = 5 * attempt
            try:
                with (
                    urlopen(request, timeout=180) as response,
                    path.open("wb") as output,
                ):
                    copyfileobj(response, output, length=1024 * 1024)
                frame = db.read_parquet(str(path)).df()
                frame.columns = frame.columns.str.lower()
                if "datetime" not in frame:
                    raise ValueError(f"{ticker} 的 Parquet 缺少 datetime")
                return frame
            except HTTPError as error:
                error.close()
                if error.code == 404:
                    logger.warning("HF Data Library 没有 {} 的分钟行情", ticker)
                    return None
                if error.code in (401, 403) or attempt == _MAX_ATTEMPTS:
                    raise
                if error.code == 429:
                    delay = error.headers.get("Retry-After", "")
                    wait = int(delay) if delay.isdigit() else 60
            except (
                URLError,
                ConnectionError,
                TimeoutError,
                IncompleteRead,
                duckdb.Error,
                ValueError,
            ):
                if attempt == _MAX_ATTEMPTS:
                    raise
            logger.warning("{} 分钟行情下载失败, {} 秒后重试", ticker, wait)
            time.sleep(wait)


def _normalize_date(value: DateLike) -> date:
    """将常见日期表示 (date / datetime / pd.Timestamp / str) 规范为 datetime.date"""
    if value is pd.NaT:
        raise ValueError("日期不能为 NaT")
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError("日期不能为 NaT")
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("日期字符串不能为空")
        try:
            return date.fromisoformat(text)
        except ValueError:
            ts = pd.Timestamp(text)
            if pd.isna(ts):
                raise ValueError(f"无效的日期字符串: {value!r}") from None
            return ts.date()
    raise TypeError(f"不支持的日期类型: {type(value).__name__}")


def _normalize_bars(
    frame: pd.DataFrame, start: date, through: date | None
) -> pd.DataFrame:
    missing = set(_OHLCV).difference(frame.columns)
    if missing:
        raise ValueError(f"分钟行情缺少字段: {', '.join(sorted(missing))}")

    dates = pd.to_datetime(frame["datetime"])
    if dates.isna().any():
        raise ValueError("分钟行情包含空时间戳")
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert(_MARKET_TIMEZONE).dt.tz_localize(None)

    days = dates.dt.normalize()
    selected = days.ge(pd.Timestamp(start))
    if through is not None:
        selected &= days.le(pd.Timestamp(through))

    bars = frame.loc[selected].reindex(columns=[*_OHLCV, "source"])
    bars.index = pd.DatetimeIndex(dates[selected], name="datetime")
    bars = bars.loc[~bars.index.duplicated(keep="last")]
    bars[_OHLCV] = bars[_OHLCV].apply(pd.to_numeric, errors="raise")
    if bars[_OHLCV].isna().any().any():
        raise ValueError("分钟行情包含空 OHLCV 值")
    try:
        bars["volume"] = bars["volume"].astype("Int64")
    except TypeError as error:
        raise ValueError("分钟行情成交量必须是整数") from error
    bars["source"] = bars["source"].astype("string")
    bars = bars.sort_index()
    bars.attrs["available_last_date"] = dates.max().date() if not dates.empty else None
    return bars


def _ensure_minute_storage(conn: duckdb.DuckDBPyConnection) -> None:
    existing = {
        row[0]
        for row in conn.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_catalog = current_database()
              AND table_schema = 'main'
            """
        ).fetchall()
    }
    if {"bars_1m", "hf_downloads", "stored_bar_identity"}.issubset(existing):
        if "bars_1m_in_index" not in existing:
            conn.execute(
                """
                CREATE OR REPLACE VIEW bars_1m_in_index AS
                SELECT *
                FROM bars_1m
                WHERE spell_id IS NOT NULL
                """
            )
        return
    conn.execute(read_sql(DDL / "duckdb_minute_bars.sql"))


def load_minute_bars(
    conn: duckdb.DuckDBPyConnection,
    tickers: str | Iterable[str] | None = None,
    *,
    start: DateLike = DEFAULT_MINUTE_START,
    through: DateLike | None = None,
    api_key: str | None = None,
    only_changed: bool = True,
    batch_size: int = 20,
) -> dict[str, int]:
    """从 HF Data Library 增量或全量同步分钟行情到 DuckDB 的 bars_1m 与 hf_downloads

    Args:
        conn: 可写的分钟线 DuckDB 连接
        tickers: 单个或一组 HF 代码, 默认 None 时读取 hf_downloads 中已跟踪的全部代码
        start: 起始日期(含), 默认 2022-03-07
        through: 结束日期(含), only_changed 为 True 且传 None 时取美东当天
        api_key: HF 密钥, 默认依次读取 HF_API_KEY 与 HF_DATA_API_KEY
        only_changed: 是否依据远端文件版本跳过未更新代码, 默认 True
        batch_size: 单批合并写入的代码数, 默认 20

    Returns:
        dict[str, int]: 包含 tickers, changed_bars, unchanged, unavailable, pending 五个统计字段
        仅对有增删改的分钟线执行 MERGE/INSERT, 并通过 stored_bar_identity 补全身份字段

    Raises:
        ValueError: 日期范围, 代码格式, batch_size 或文件字段无效
        MissingMinuteApiKeyError: only_changed 为 False 且缺少 HF 密钥
        OSError: 请求失败或认证失败
        duckdb.Error: 读取 Parquet 或写入 DuckDB 失败

    Example:
        >>> import duckdb
        >>> with duckdb.connect() as conn:
        ...     load_minute_bars(conn, [])
        {'tickers': 0, 'changed_bars': 0, 'unchanged': 0, 'unavailable': 0, 'pending': 0}
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size 必须为正整数")

    _ensure_minute_storage(conn)

    if tickers is None:
        symbols = [
            row[0]
            for row in conn.execute(
                "SELECT hf_ticker FROM hf_downloads ORDER BY hf_ticker"
            ).fetchall()
        ]
    else:
        symbols = normalize_minute_tickers(tickers)

    if not symbols:
        return {
            "tickers": 0,
            "changed_bars": 0,
            "unchanged": 0,
            "unavailable": 0,
            "pending": 0,
        }

    start_day = _normalize_date(start)
    if through is not None:
        through_day: date | None = _normalize_date(through)
    elif only_changed:
        through_day = datetime.now(ZoneInfo(_MARKET_TIMEZONE)).date()
    else:
        through_day = None

    if through_day is not None and through_day < start_day:
        raise ValueError("through 不能早于 start")

    refreshes: dict[str, tuple[object, object, date, date]] | None = None
    unchanged = 0
    unavailable = 0

    if only_changed:
        assert through_day is not None
        catalog = fetch_minute_symbols()
        previous = {
            row[0]: row[1:]
            for row in conn.execute(
                """
                SELECT hf_ticker, remote_last_modified, remote_size_bytes,
                       through_date, available_last_date, first_date, last_bar_date
                FROM hf_downloads
                """
            ).fetchall()
        }
        refreshes = {}
        for ticker in symbols:
            entry = catalog.get(ticker)
            if entry is None:
                unavailable += 1
                continue
            version = (entry.get("last_modified"), entry.get("size_bytes"))
            old = previous.get(ticker)
            first = start_day
            replace_from = first
            if old is not None:
                previous_version = old[:2]
                checked, available, first, last = old[2:]
                covered = through_day <= checked or (
                    available is not None and available <= checked
                )
                if covered and None not in version and previous_version == version:
                    unchanged += 1
                    continue
                replace_from = max(first, (last or first) - _MINUTE_RECHECK)
            refreshes[ticker] = (
                version[0],
                version[1],
                first,
                min(through_day, replace_from),
            )

        if not refreshes:
            return {
                "tickers": 0,
                "changed_bars": 0,
                "unchanged": unchanged,
                "unavailable": unavailable,
                "pending": 0,
            }

        try:
            key = resolve_minute_api_key(api_key)
        except MissingMinuteApiKeyError as error:
            logger.warning("HF 分钟行情有 {} 个代码待下载, {}", len(refreshes), error)
            return {
                "tickers": 0,
                "changed_bars": 0,
                "unchanged": unchanged,
                "unavailable": unavailable,
                "pending": len(refreshes),
            }
        target_symbols = list(refreshes)
    else:
        key = resolve_minute_api_key(api_key)
        target_symbols = symbols

    total_tickers = 0
    total_changed = 0
    for batch in batched(target_symbols, batch_size):
        batch_list = list(batch)
        batch_start = (
            min(refreshes[t][3] for t in batch_list)
            if refreshes is not None
            else start_day
        )
        conn.execute(
            """
            CREATE OR REPLACE TEMP TABLE incoming_minute_bars AS
            SELECT datetime, hf_ticker, open, high, low, close, volume, source
            FROM bars_1m
            LIMIT 0;

            CREATE OR REPLACE TEMP TABLE minute_refresh_windows (
                hf_ticker VARCHAR,
                start_date DATE
            );
            """
        )
        try:
            received: list[tuple[str, date]] = []
            checkpoints: list[
                tuple[str, object, object, date, date | None, date | None, object]
            ] = []
            for ticker, bars in iter_minute_bars(
                batch_list, batch_start, through_day, api_key=key
            ):
                refresh = refreshes[ticker] if refreshes is not None else None
                replace_from = refresh[3] if refresh is not None else start_day
                conn.register("_downloaded_minute_bars", bars.reset_index())
                try:
                    conn.execute(
                        """
                        INSERT INTO incoming_minute_bars
                        SELECT
                            CAST(datetime AS TIMESTAMP),
                            ?,
                            CAST(open AS DOUBLE),
                            CAST(high AS DOUBLE),
                            CAST(low AS DOUBLE),
                            CAST(close AS DOUBLE),
                            CAST(volume AS BIGINT),
                            CAST(source AS VARCHAR)
                        FROM _downloaded_minute_bars
                        WHERE CAST(datetime AS TIMESTAMP) >= CAST(? AS TIMESTAMP)
                        """,
                        [ticker, replace_from],
                    )
                finally:
                    conn.unregister("_downloaded_minute_bars")
                received.append((ticker, replace_from))
                if refresh is not None:
                    last = bars.index.max().date() if not bars.empty else None
                    checkpoints.append(
                        (
                            ticker,
                            refresh[0],
                            refresh[1],
                            refresh[2],
                            through_day,
                            last,
                            bars.attrs.get("available_last_date"),
                        )
                    )

            if received:
                with write_transaction(conn):
                    conn.executemany(
                        "INSERT INTO minute_refresh_windows VALUES (?, ?)", received
                    )
                    changed = _merge_minute_bars(conn, batch_start, through_day)
                    if checkpoints:
                        conn.executemany(
                            "DELETE FROM hf_downloads WHERE hf_ticker = ?",
                            [(row[0],) for row in checkpoints],
                        )
                        conn.executemany(
                            "INSERT INTO hf_downloads VALUES (?, ?, ?, ?, ?, ?, ?)",
                            checkpoints,
                        )
                total_tickers += len(received)
                total_changed += changed
        finally:
            conn.execute("DROP TABLE IF EXISTS minute_bar_changes")
            conn.execute("DROP TABLE IF EXISTS minute_refresh_windows")
            conn.execute("DROP TABLE IF EXISTS incoming_minute_bars")

    return {
        "tickers": total_tickers,
        "changed_bars": total_changed,
        "unchanged": unchanged,
        "unavailable": unavailable,
        "pending": len(target_symbols) - total_tickers,
    }


def _merge_minute_bars(
    conn: duckdb.DuckDBPyConnection,
    start: date,
    through: date | None,
) -> int:
    conn.execute(
        """
        CREATE OR REPLACE TEMP TABLE minute_bar_changes AS
        WITH previous AS (
            SELECT b.*
            FROM bars_1m AS b
            SEMI JOIN minute_refresh_windows AS w
              ON b.hf_ticker = w.hf_ticker
             AND b.datetime >= CAST(w.start_date AS TIMESTAMP)
            WHERE b.datetime >= CAST(? AS TIMESTAMP)
              AND b.datetime < coalesce(CAST(? AS DATE) + INTERVAL 1 DAY, TIMESTAMP 'infinity')
        )
        SELECT
            datetime,
            hf_ticker,
            fresh.open,
            fresh.high,
            fresh.low,
            fresh.close,
            fresh.volume,
            fresh.source,
            fresh.datetime IS NULL AS removed,
            old.datetime IS NULL AS added
        FROM incoming_minute_bars AS fresh
        FULL OUTER JOIN previous AS old USING (datetime, hf_ticker)
        WHERE fresh.datetime IS NULL
           OR old.datetime IS NULL
           OR (fresh.open, fresh.high, fresh.low, fresh.close, fresh.volume, fresh.source)
              IS DISTINCT FROM (old.open, old.high, old.low, old.close, old.volume, old.source)
        """,
        [start, through],
    )
    count_row = conn.execute(
        "SELECT count(*), count(*) FILTER (WHERE NOT added) FROM minute_bar_changes"
    ).fetchone()
    changed = int(count_row[0]) if count_row is not None else 0
    existing = int(count_row[1]) if count_row is not None else 0

    if existing:
        conn.execute(
            """
            MERGE INTO bars_1m AS b
            USING (FROM minute_bar_changes WHERE NOT added) AS c
            ON b.datetime = c.datetime
               AND b.hf_ticker = c.hf_ticker
               AND b.datetime >= CAST(? AS TIMESTAMP)
               AND b.datetime < coalesce(CAST(? AS DATE) + INTERVAL 1 DAY, TIMESTAMP 'infinity')
            WHEN MATCHED AND c.removed THEN DELETE
            WHEN MATCHED THEN UPDATE SET
                open = c.open,
                high = c.high,
                low = c.low,
                close = c.close,
                volume = c.volume,
                source = c.source
            """,
            [start, through],
        )

    conn.execute(
        """
        INSERT INTO bars_1m BY NAME
        SELECT
            b.datetime,
            coalesce(i.ticker, b.hf_ticker) AS ticker,
            b.hf_ticker,
            i.cik,
            i.spell_id,
            b.open,
            b.high,
            b.low,
            b.close,
            b.volume,
            b.source
        FROM minute_bar_changes AS b
        LEFT JOIN stored_bar_identity AS i
          ON b.hf_ticker = i.hf_ticker
         AND CAST(b.datetime AS DATE) = i.bar_date
        WHERE b.added
        ORDER BY b.datetime, b.hf_ticker
        """
    )
    conn.execute("DROP TABLE IF EXISTS minute_bar_changes")
    return changed
