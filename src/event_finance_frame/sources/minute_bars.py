"""从 HF Data Library 下载 Clean 版一分钟 OHLCV"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterable, Iterator
from datetime import date, datetime
from http.client import IncompleteRead
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import duckdb
import pandas as pd
from loguru import logger

DateLike = date | str | pd.Timestamp

__all__ = [
    "DEFAULT_MINUTE_START",
    "MissingMinuteApiKeyError",
    "fetch_minute_symbols",
    "iter_minute_bars",
    "normalize_minute_tickers",
    "resolve_minute_api_key",
]

DEFAULT_MINUTE_START = date(2022, 3, 7)
_API_URL = "https://api.hfdatalibrary.com/v1"
_USER_AGENT = "EventFinanceFrame/0.1"
_MARKET_TIMEZONE = "America/New_York"
_MAX_ATTEMPTS = 3
_DOWNLOAD_INTERVAL = 0.7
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
