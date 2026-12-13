from __future__ import annotations

import json
from datetime import date
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

from event_finance_frame.sources import sp500_history, universe


def test_fetch_sp500_universe_normalizes_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html = b"""<table id="constituents">
      <tr><th>Symbol</th><th>Security</th><th>GICS Sub-Industry</th><th>CIK</th></tr>
      <tr><td>BRK.B</td><td>Berkshire</td><td>Insurance</td><td>1067983</td></tr>
      <tr><td>AAPL</td><td>Apple</td><td>Hardware</td><td>0000320193</td></tr>
    </table>"""
    monkeypatch.setattr(universe, "urlopen", lambda *args, **kwargs: BytesIO(html))

    df = universe.fetch_sp500_universe(snapshot_date=date(2026, 11, 17))

    assert df.columns.tolist() == universe.UNIVERSE_COLUMNS
    assert df["ticker"].tolist() == ["AAPL", "BRK-B"]
    assert df["cik"].tolist() == ["0000320193", "0001067983"]
    assert df["name"].tolist() == ["Apple", "Berkshire"]
    assert (df["snapshot_date"] == pd.Timestamp("2026-11-17")).all()
    assert bool(df["exchange"].isna().all())
    assert bool(df["sic"].isna().all())
    assert df.index.tolist() == [0, 1]

    missing_cik_html = b"""<table id="constituents">
      <tr><th>Symbol</th><th>Security</th><th>GICS Sub-Industry</th><th>CIK</th></tr>
      <tr><td>MISS</td><td>Missing Co</td><td>Tech</td><td></td></tr>
    </table>"""
    monkeypatch.setattr(
        universe, "urlopen", lambda *args, **kwargs: BytesIO(missing_cik_html)
    )
    with pytest.raises(ValueError, match="MISS"):
        universe.fetch_sp500_universe(snapshot_date=date(2026, 11, 17))


def test_read_sp500_membership_expands_and_filters_start(tmp_path: Path) -> None:
    csv_path = tmp_path / "sp500_history.csv"
    csv_path.write_text(
        "date,tickers\n"
        '2020-01-01,"MSFT, AAPL, , AAPL"\n'
        '2020-06-01,"GOOG, AAPL"\n'
        '2021-01-01,"TSLA, AAPL"\n',
        encoding="utf-8",
    )

    all_rows = sp500_history.read_sp500_membership(csv_path)
    assert all_rows["snapshot_date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2020-01-01",
        "2020-01-01",
        "2020-06-01",
        "2020-06-01",
        "2021-01-01",
        "2021-01-01",
    ]
    assert all_rows["symbol"].tolist() == [
        "AAPL",
        "MSFT",
        "AAPL",
        "GOOG",
        "AAPL",
        "TSLA",
    ]

    # start=2020-07-01 应保留 2020-06-01 快照及之后快照
    from_mid = sp500_history.read_sp500_membership(csv_path, start="2020-07-01")
    assert from_mid["snapshot_date"].dt.strftime("%Y-%m-%d").unique().tolist() == [
        "2020-06-01",
        "2021-01-01",
    ]

    # start 早于最早快照时应保留全部快照
    from_early = sp500_history.read_sp500_membership(csv_path, start="2010-01-01")
    assert len(from_early) == len(all_rows)


def test_build_universe_frame_joins_wiki_and_sec(tmp_path: Path) -> None:
    (tmp_path / sp500_history.HISTORY_FILE).write_text(
        'date,tickers\n2024-01-02,"BRK.B,OLD,AAPL"\n',
        encoding="utf-8",
    )
    (tmp_path / sp500_history.WIKI_FILE).write_text(
        "ticker,cik,name,sub_industry\n"
        "AAPL,320193,Apple,\n"
        "BRK.B,1067983,Berkshire,Insurance\n",
        encoding="utf-8",
    )
    (tmp_path / sp500_history.SEC_FILE).write_text(
        json.dumps(
            {
                "0": {"cik_str": 320193, "ticker": "aapl", "title": "Apple Inc"},
                "1": {"cik_str": 999999, "ticker": "AAPL", "title": "Duplicate"},
                "2": {"cik_str": 1067983, "ticker": "BRK-B", "title": "Berkshire Hathaway"},
            }
        ),
        encoding="utf-8",
    )

    frame = sp500_history.build_universe_frame(sp500_dir=tmp_path)

    assert frame.columns.tolist() == [
        "snapshot_date",
        "symbol",
        "wiki_cik",
        "wiki_name",
        "sub_industry",
        "sec_cik",
        "sec_name",
    ]
    indexed = frame.set_index("symbol")
    assert indexed.loc["AAPL", "wiki_cik"] == "0000320193"
    assert pd.isna(indexed.loc["AAPL", "sub_industry"])
    assert indexed.loc["AAPL", "sec_name"] == "Apple Inc"
    assert indexed.loc["BRK.B", "sec_cik"] == "0001067983"
    assert pd.isna(indexed.loc["OLD", "wiki_cik"])
    assert pd.isna(indexed.loc["OLD", "sec_cik"])


def test_download_sp500_sources_writes_local_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_urlopen(request: object, timeout: int = 60) -> BytesIO:
        url = request.full_url  # type: ignore[attr-defined]
        if "company_tickers.json" in url:
            return BytesIO(b'{"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"}}')
        return BytesIO(b'date,tickers\n2024-01-02,"AAPL,BRK.B"\n')

    monkeypatch.setattr(sp500_history, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        universe,
        "fetch_sp500_universe",
        lambda: pd.DataFrame(
            [
                {
                    "snapshot_date": pd.Timestamp("2024-01-02"),
                    "ticker": "BRK-B",
                    "cik": "0001067983",
                    "name": "Berkshire",
                    "exchange": pd.NA,
                    "sic": pd.NA,
                    "sub_industry": "Insurance",
                }
            ]
        ),
    )

    dest = tmp_path / "cache"
    sp500_history.download_sp500_sources(dest=dest)

    assert (dest / sp500_history.HISTORY_FILE).is_file()
    assert (dest / sp500_history.SEC_FILE).is_file()
    wiki_df = pd.read_csv(dest / sp500_history.WIKI_FILE, dtype=str)
    assert wiki_df.columns.tolist() == ["ticker", "cik", "name", "sub_industry"]
    assert wiki_df["ticker"].tolist() == ["BRK.B"]
