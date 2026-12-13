from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from event_finance_frame import survival
from event_finance_frame.survival import (
    DEFAULT_FORMS,
    GRACE_DAYS,
    build_survival_table,
    check_identity,
    fit_survival,
    load_filing_span,
    plot_survival,
    survival_at,
)


def _seed_filings(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        """
        CREATE TABLE filing_calendar (
            cik VARCHAR, accn VARCHAR, filed DATE, form VARCHAR, report_date DATE
        )
        """
    )
    conn.executemany(
        "INSERT INTO filing_calendar VALUES (?, ?, ?, ?, ?)",
        [
            # 0000000001: 起点即存在 (左截断, 应被剔除)
            ("0000000001", "a1", date(2018, 1, 10), "10-K", date(2017, 12, 31)),
            ("0000000001", "a2", date(2024, 6, 1), "10-Q", date(2024, 3, 31)),
            # 0000000002: 新进入者, 停止披露 (event=1)
            ("0000000002", "b1", date(2019, 1, 10), "10-K", date(2018, 12, 31)),
            ("0000000002", "b2", date(2021, 1, 10), "10-K", date(2020, 12, 31)),
            # 0000000003: 新进入者, 仅披露一次即停止 (event=1, duration=0.0)
            ("0000000003", "c1", date(2020, 1, 10), "10-Q", date(2019, 12, 31)),
            # 0000000004: 新进入者, 截止日前仍活跃 (event=0, 删失)
            ("0000000004", "d1", date(2020, 6, 1), "10-Q", date(2020, 3, 31)),
            ("0000000004", "d2", date(2024, 5, 1), "10-Q", date(2024, 3, 31)),
            # 0000000005: 仅有修正件 10-K/A 和 8-K, 默认应被过滤
            ("0000000005", "e1", date(2020, 6, 1), "10-K/A", date(2020, 3, 31)),
            ("0000000005", "e2", date(2021, 6, 1), "8-K", date(2021, 5, 1)),
        ],
    )


def test_survival_package_exports() -> None:
    expected = {
        "DEFAULT_FORMS",
        "GRACE_DAYS",
        "build_survival_table",
        "check_identity",
        "fit_survival",
        "load_filing_span",
        "plot_survival",
        "survival_at",
    }
    assert expected.issubset(set(survival.__all__))
    for name in expected:
        assert hasattr(survival, name)
    assert GRACE_DAYS == 200
    assert DEFAULT_FORMS == ("10-K", "10-Q")


def test_load_filing_span_filters_forms_and_aggregates(
    duck_conn: duckdb.DuckDBPyConnection,
) -> None:
    _seed_filings(duck_conn)

    span = load_filing_span(duck_conn).set_index("cik").sort_index()
    assert span.index.tolist() == [
        "0000000001",
        "0000000002",
        "0000000003",
        "0000000004",
    ]
    assert pd.api.types.is_datetime64_any_dtype(span["first_filed"])
    assert pd.api.types.is_datetime64_any_dtype(span["last_filed"])
    assert span.loc["0000000002", "first_filed"] == pd.Timestamp("2019-01-10")
    assert span.loc["0000000002", "last_filed"] == pd.Timestamp("2021-01-10")
    assert int(span.loc["0000000002", "n_filings"]) == 2
    assert int(span.loc["0000000003", "n_filings"]) == 1

    # 自定义 forms 包含 10-K/A 时应纳入 0000000005
    span_amend = load_filing_span(duck_conn, forms=("10-K", "10-K/A"))
    assert "0000000005" in span_amend["cik"].tolist()


def test_build_survival_table_and_fit_metrics(
    duck_conn: duckdb.DuckDBPyConnection,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_filings(duck_conn)
    span = load_filing_span(duck_conn)

    table = build_survival_table(span, grace_days=200).set_index("cik").sort_index()
    assert table.attrs["data_start"] == pd.Timestamp("2018-01-10")
    assert table.attrs["data_end"] == pd.Timestamp("2024-06-01")
    # 剔除左截断的 0000000001
    assert table.index.tolist() == ["0000000002", "0000000003", "0000000004"]

    assert int(table.loc["0000000002", "event"]) == 1
    assert table.loc["0000000002", "duration"] == pytest.approx(
        (pd.Timestamp("2021-01-10") - pd.Timestamp("2019-01-10")).days / 365.25
    )

    assert int(table.loc["0000000003", "event"]) == 1
    assert table.loc["0000000003", "duration"] == pytest.approx(0.0)

    assert int(table.loc["0000000004", "event"]) == 0
    assert table.loc["0000000004", "duration"] == pytest.approx(
        (pd.Timestamp("2024-06-01") - pd.Timestamp("2020-06-01")).days / 365.25
    )

    kmf, naf = fit_survival(table)
    probs = survival_at(kmf, [1.0, 2.0, 3.0])
    assert set(probs) == {1.0, 2.0, 3.0}
    assert all(0.0 <= v <= 1.0 for v in probs.values())
    assert probs[1.0] >= probs[2.0] >= probs[3.0]

    s_t, exp_neg_h = check_identity(kmf, naf, 2.0)
    assert 0.0 <= s_t <= 1.0
    assert 0.0 <= exp_neg_h <= 1.0
    assert s_t == pytest.approx(exp_neg_h, abs=0.15)

    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    out_png = tmp_path / "km.png"
    plot_survival(kmf, naf, str(out_png))
    assert out_png.is_file()
    raw = out_png.read_bytes()
    assert len(raw) > 0
    assert raw.startswith(b"\x89PNG")
