"""用模拟 HTTP 响应和真实 Parquet 检查分钟行情数据源"""

import json
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request

import duckdb
import pandas as pd
import pytest

from event_finance_frame.sources import minute_bars


def parquet_bytes(
    tmp_path: Path, times: list[str], *, include_source: bool = True
) -> bytes:
    prices = list(range(10, 10 + len(times)))
    frame = pd.DataFrame(
        {
            "Datetime": pd.to_datetime(times),
            "Open": prices,
            "HIGH": prices,
            "Low": prices,
            "Close": prices,
            "Volume": [100] * len(times),
        }
    )
    if include_source:
        frame["source"] = "iex"
    path = tmp_path / "bars.parquet"
    with duckdb.connect() as db:
        db.from_df(frame).write_parquet(str(path))
    return path.read_bytes()


def test_fetch_minute_symbols_uses_public_catalog(monkeypatch):
    entry = {
        "ticker": "AAPL",
        "last_modified": "2026-12-01T00:00:00Z",
        "size_bytes": 123,
    }

    def open_catalog(request: Request, *, timeout):
        assert request.full_url == "https://api.hfdatalibrary.com/v1/symbols"
        assert request.get_header("User-agent") == "EventFinanceFrame/0.1"
        assert timeout == 60
        return BytesIO(json.dumps({"symbols": [entry]}).encode())

    monkeypatch.setattr(minute_bars, "urlopen", open_catalog)

    assert minute_bars.fetch_minute_symbols() == {"AAPL": entry}


def test_minute_bars_normalizes_et_and_keeps_inclusive_dates(tmp_path, monkeypatch):
    payload = parquet_bytes(
        tmp_path,
        [
            "2026-07-07 03:59:00Z",
            "2026-07-06 13:30:00Z",
            "2026-07-06 03:59:00Z",
            "2026-07-06 13:30:00Z",
            "2026-07-07 04:00:00Z",
        ],
    )
    calls = []
    sleeps = []

    def open_bars(request: Request, *, timeout):
        calls.append(request.full_url)
        assert request.get_header("X-api-key") == "explicit"
        assert timeout == 180
        return BytesIO(payload)

    monkeypatch.setenv("HF_API_KEY", "environment")
    monkeypatch.setattr(minute_bars, "urlopen", open_bars)
    monkeypatch.setattr(minute_bars.time, "sleep", sleeps.append)

    result = list(
        minute_bars.iter_minute_bars(
            [" brk.b ", "BRK-B", "aapl"],
            "2026-07-06",
            "2026-07-06",
            api_key=" explicit ",
        )
    )

    assert calls == [
        "https://api.hfdatalibrary.com/v1/bars/BRK-B?version=clean",
        "https://api.hfdatalibrary.com/v1/bars/AAPL?version=clean",
    ]
    assert sleeps == [0.7]
    assert [ticker for ticker, _ in result] == ["BRK-B", "AAPL"]
    for _, bars in result:
        assert bars.columns.tolist() == [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "source",
        ]
        assert bars.index.name == "datetime"
        assert bars.index.tz is None
        assert bars.index.tolist() == [
            pd.Timestamp("2026-07-06 09:30"),
            pd.Timestamp("2026-07-06 23:59"),
        ]
        assert bars["close"].tolist() == [13, 10]
        assert bars["volume"].tolist() == [100, 100]
        assert str(bars["volume"].dtype) == "Int64"
        assert bars["source"].tolist() == ["iex", "iex"]


def test_minute_bars_default_window_and_missing_source(tmp_path, monkeypatch):
    payload = parquet_bytes(
        tmp_path, ["2022-03-04 09:30", "2022-03-07 09:30"], include_source=False
    )

    def open_bars(request, **kwargs):
        assert request.get_header("X-api-key") == "fallback-key"
        return BytesIO(payload)

    monkeypatch.setenv("HF_API_KEY", " ")
    monkeypatch.setenv("HF_DATA_API_KEY", "fallback-key")
    monkeypatch.setattr(minute_bars, "urlopen", open_bars)

    [(ticker, bars)] = minute_bars.iter_minute_bars("aapl")
    [(_, empty)] = minute_bars.iter_minute_bars("aapl", start="2024-01-01")

    assert ticker == "AAPL"
    assert bars.index.tolist() == [pd.Timestamp("2022-03-07 09:30")]
    assert bars["source"].isna().all()
    pd.testing.assert_frame_equal(empty, bars.iloc[:0])


def test_minute_bars_retries_rate_limit_and_bad_parquet(tmp_path, monkeypatch):
    payload = parquet_bytes(tmp_path, ["2024-01-02 09:30"])
    responses = iter([429, b"not parquet", payload])
    sleeps = []

    def open_bars(request, **kwargs):
        response = next(responses)
        if response == 429:
            raise HTTPError(
                request.full_url, 429, "limited", {"Retry-After": "7"}, None
            )
        return BytesIO(response)

    monkeypatch.setattr(minute_bars, "urlopen", open_bars)
    monkeypatch.setattr(minute_bars.time, "sleep", sleeps.append)

    [(_, bars)] = minute_bars.iter_minute_bars("AAPL", api_key="test-key")

    assert bars["close"].tolist() == [10]
    assert sleeps == [7, 10]


def test_minute_bars_skips_missing_ticker_and_aborts_on_auth_error(monkeypatch):
    calls = []
    sleeps = []
    statuses = iter([404, 401])

    def open_bars(request, **kwargs):
        calls.append(request.full_url)
        raise HTTPError(request.full_url, next(statuses), "failure", {}, None)

    monkeypatch.setattr(minute_bars, "urlopen", open_bars)
    monkeypatch.setattr(minute_bars.time, "sleep", sleeps.append)

    with pytest.raises(HTTPError) as error:
        list(
            minute_bars.iter_minute_bars(
                ["MISSING", "AAPL", "MSFT"], api_key="test-key"
            )
        )

    assert error.value.code == 401
    assert [url.split("/")[-1] for url in calls] == [
        "MISSING?version=clean",
        "AAPL?version=clean",
    ]
    assert sleeps == [0.7]


def test_minute_bars_reraises_exhausted_network_error(monkeypatch):
    sleeps = []

    def open_bars(*args, **kwargs):
        raise URLError("connection failed")

    monkeypatch.setattr(minute_bars, "urlopen", open_bars)
    monkeypatch.setattr(minute_bars.time, "sleep", sleeps.append)

    with pytest.raises(URLError, match="connection failed"):
        list(minute_bars.iter_minute_bars("AAPL", api_key="test-key"))

    assert sleeps == [5, 10]


def test_minute_bars_requires_credentials_before_download(monkeypatch):
    monkeypatch.delenv("HF_API_KEY", raising=False)
    monkeypatch.delenv("HF_DATA_API_KEY", raising=False)

    def unexpected_request(*args, **kwargs):
        pytest.fail("缺少密钥时发送了请求")

    monkeypatch.setattr(minute_bars, "urlopen", unexpected_request)

    with pytest.raises(ValueError, match="HF_API_KEY"):
        list(minute_bars.iter_minute_bars("AAPL"))
