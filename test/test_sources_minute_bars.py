from __future__ import annotations

import json
from datetime import date, datetime
from email.message import Message
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError

import duckdb
import pandas as pd
import pytest

from event_finance_frame.sources import minute_bars
from event_finance_frame.sources.minute_bars import (
    MissingMinuteApiKeyError,
    fetch_minute_symbols,
    iter_minute_bars,
    normalize_minute_tickers,
    resolve_minute_api_key,
)


def _parquet_bytes(frame: pd.DataFrame, tmp_path: Path, name: str = "bars.parquet") -> bytes:
    out = tmp_path / name
    with duckdb.connect() as db:
        db.register("src_df", frame)
        db.execute(f"COPY src_df TO '{out.as_posix()}' (FORMAT parquet)")
    return out.read_bytes()


def test_normalize_minute_tickers_and_validation() -> None:
    assert normalize_minute_tickers(" brk.b ") == ["BRK-B"]
    assert normalize_minute_tickers(["aapl", " BRK.B ", "AAPL", "msft"]) == [
        "AAPL",
        "BRK-B",
        "MSFT",
    ]
    assert normalize_minute_tickers([]) == []

    for bad in ("", "   ", "$AAPL", "-AAPL", "AA BB"):
        with pytest.raises(ValueError, match="无效的 HF ticker"):
            normalize_minute_tickers([bad])


def test_resolve_minute_api_key_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_API_KEY", raising=False)
    monkeypatch.delenv("HF_DATA_API_KEY", raising=False)
    with pytest.raises(MissingMinuteApiKeyError):
        resolve_minute_api_key(None)
    assert issubclass(MissingMinuteApiKeyError, ValueError)

    monkeypatch.setenv("HF_DATA_API_KEY", " data-key ")
    assert resolve_minute_api_key("  ") == "data-key"

    monkeypatch.setenv("HF_API_KEY", " primary-key ")
    assert resolve_minute_api_key(None) == "primary-key"
    assert resolve_minute_api_key(" explicit-key ") == "explicit-key"


def test_fetch_minute_symbols(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "symbols": [
            {"ticker": "AAPL", "size_bytes": 1024, "last_modified": "2024-01-02"},
            {"ticker": "MSFT", "size_bytes": 2048, "last_modified": "2024-01-03"},
        ]
    }
    monkeypatch.setattr(
        minute_bars,
        "urlopen",
        lambda *args, **kwargs: BytesIO(json.dumps(payload).encode("utf-8")),
    )

    symbols = fetch_minute_symbols()

    assert set(symbols) == {"AAPL", "MSFT"}
    assert symbols["AAPL"]["size_bytes"] == 1024


def test_iter_minute_bars_normalizes_timezone_filters_and_attrs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 2024-01-03 00:30 UTC 对应美东 2024-01-02 19:30; 含重复分钟取最后一条
    raw = pd.DataFrame(
        {
            "DateTime": pd.to_datetime(
                [
                    "2024-01-03 14:31:00+00:00",
                    "2024-01-03 00:30:00+00:00",
                    "2024-01-03 00:30:00+00:00",
                    "2024-01-04 14:30:00+00:00",
                ]
            ),
            "open": [10.0, 20.0, 21.0, 30.0],
            "high": [11.0, 22.0, 23.0, 31.0],
            "low": [9.0, 19.0, 20.0, 29.0],
            "close": [10.5, 20.5, 22.5, 30.5],
            "volume": [100.0, 200.0, 250.0, 300.0],
            "source": ["iex", "iex", None, "iex"],
        }
    )
    pq_bytes = _parquet_bytes(raw, tmp_path)
    sleeps: list[float] = []
    seen_headers: list[tuple[str, str | None]] = []

    monkeypatch.setattr(minute_bars.time, "sleep", sleeps.append)

    def fake_urlopen(request: object, timeout: int = 180) -> BytesIO:
        seen_headers.append(
            (
                request.full_url,  # type: ignore[attr-defined]
                request.get_header("X-api-key"),  # type: ignore[attr-defined]
            )
        )
        return BytesIO(pq_bytes)

    monkeypatch.setattr(minute_bars, "urlopen", fake_urlopen)

    items = list(
        iter_minute_bars(
            "brk.b",
            start=datetime(2024, 1, 2),
            through=pd.Timestamp("2024-01-03"),
            api_key="test-key",
        )
    )
    assert len(items) == 1
    ticker, bars = items[0]
    assert ticker == "BRK-B"
    assert seen_headers == [
        ("https://api.hfdatalibrary.com/v1/bars/BRK-B?version=clean", "test-key")
    ]
    assert sleeps == []
    assert bars.index.name == "datetime"
    assert bars.index.tolist() == [
        pd.Timestamp("2024-01-02 19:30:00"),
        pd.Timestamp("2024-01-03 09:31:00"),
    ]
    assert bars["close"].tolist() == [22.5, 10.5]
    assert bars["volume"].tolist() == [250, 100]
    assert str(bars["volume"].dtype) == "Int64"
    assert pd.isna(bars["source"].iloc[0])
    assert bars["source"].iloc[1] == "iex"
    assert bars.attrs["available_last_date"] == date(2024, 1, 4)

    # 窗口内无数据时返回空表, 仍保留 available_last_date
    empty_window = list(
        iter_minute_bars(
            ["AAPL"], start="2024-02-01", through="2024-02-02", api_key="test-key"
        )
    )
    assert len(empty_window) == 1
    assert empty_window[0][1].empty
    assert empty_window[0][1].attrs["available_last_date"] == date(2024, 1, 4)


def test_iter_minute_bars_retries_and_http_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good_df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-01-02 09:30:00"]),
            "open": [10.0],
            "high": [11.0],
            "low": [9.0],
            "close": [10.5],
            "volume": [100],
            "source": ["iex"],
        }
    )
    pq_bytes = _parquet_bytes(good_df, tmp_path)
    sleeps: list[float] = []
    monkeypatch.setattr(minute_bars.time, "sleep", sleeps.append)

    calls = {"AAPL": 0}

    def fake_urlopen(request: object, timeout: int = 180) -> BytesIO:
        url: str = request.full_url  # type: ignore[attr-defined]
        if "/bars/MISS" in url:
            raise HTTPError(url, 404, "Not Found", Message(), None)
        if "/bars/AAPL" in url:
            calls["AAPL"] += 1
            if calls["AAPL"] == 1:
                hdr = Message()
                hdr["Retry-After"] = "7"
                raise HTTPError(url, 429, "Too Many", hdr, None)
            if calls["AAPL"] == 2:
                raise HTTPError(url, 429, "Too Many", Message(), None)
            return BytesIO(pq_bytes)
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(minute_bars, "urlopen", fake_urlopen)

    results = list(iter_minute_bars(["MISS", "AAPL"], start="2024-01-02", api_key="k"))
    assert [t for t, _ in results] == ["AAPL"]
    # 第 2 个 ticker 前停顿一个下载间隔, 两次 429 分别等待 7s 和默认 60s
    assert sleeps == [minute_bars._DOWNLOAD_INTERVAL, 7, 60]

    # 401/403 立即抛出不重试
    monkeypatch.setattr(
        minute_bars,
        "urlopen",
        lambda req, timeout=180: (_ for _ in ()).throw(
            HTTPError(req.full_url, 401, "Unauthorized", Message(), None)
        ),
    )
    with pytest.raises(HTTPError) as exc_401:
        list(iter_minute_bars(["AAPL"], start="2024-01-02", api_key="k"))
    assert exc_401.value.code == 401

    # URLError 重试 _MAX_ATTEMPTS 次后抛出
    url_attempts = 0
    sleeps.clear()

    def always_fail(req: object, timeout: int = 180) -> BytesIO:
        nonlocal url_attempts
        url_attempts += 1
        raise URLError("network down")

    monkeypatch.setattr(minute_bars, "urlopen", always_fail)
    with pytest.raises(URLError):
        list(iter_minute_bars(["AAPL"], start="2024-01-02", api_key="k"))
    assert url_attempts == minute_bars._MAX_ATTEMPTS
    assert sleeps == [5, 10]


def test_iter_minute_bars_input_and_data_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 空列表不需要密钥
    monkeypatch.delenv("HF_API_KEY", raising=False)
    monkeypatch.delenv("HF_DATA_API_KEY", raising=False)
    assert list(iter_minute_bars([], start="2024-01-02")) == []

    with pytest.raises(ValueError, match="through 不能早于 start"):
        list(iter_minute_bars(["AAPL"], start="2024-01-05", through="2024-01-02", api_key="k"))

    for bad_date in (pd.NaT, "", "NaT"):
        with pytest.raises(ValueError):
            list(iter_minute_bars(["AAPL"], start=bad_date, api_key="k"))  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        list(iter_minute_bars(["AAPL"], start=12345, api_key="k"))  # type: ignore[arg-type]

    monkeypatch.setattr(minute_bars.time, "sleep", lambda _: None)

    bad_frames = [
        pd.DataFrame({"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1]}),
        pd.DataFrame({"datetime": pd.to_datetime(["2024-01-02 09:30:00"]), "open": [1.0]}),
        pd.DataFrame(
            {
                "datetime": [pd.NaT],
                "open": [1.0],
                "high": [1.0],
                "low": [1.0],
                "close": [1.0],
                "volume": [1],
            }
        ),
        pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02 09:30:00"]),
                "open": [1.0],
                "high": [1.0],
                "low": [1.0],
                "close": [float("nan")],
                "volume": [1],
            }
        ),
        pd.DataFrame(
            {
                "datetime": pd.to_datetime(["2024-01-02 09:30:00"]),
                "open": [1.0],
                "high": [1.0],
                "low": [1.0],
                "close": [1.0],
                "volume": [100.5],
            }
        ),
    ]
    for idx, df in enumerate(bad_frames):
        pq_bytes = _parquet_bytes(df, tmp_path, name=f"bad_{idx}.parquet")
        monkeypatch.setattr(minute_bars, "urlopen", lambda *args, data=pq_bytes, **kwargs: BytesIO(data))
        with pytest.raises(ValueError):
            list(iter_minute_bars(["AAPL"], start="2024-01-02", api_key="k"))
