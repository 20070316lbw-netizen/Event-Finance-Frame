from __future__ import annotations

from datetime import date
from io import BytesIO
from pathlib import Path

import duckdb
import pytest

from event_finance_frame.sources import sp500_index


def test_load_sp500_index_from_csv_filters_and_upserts(
    duck_conn: duckdb.DuckDBPyConnection,
    tmp_path: Path,
) -> None:
    csv_obs = tmp_path / "sp500_obs.csv"
    csv_obs.write_text(
        "observation_date,SP500\n"
        "2023-12-29,4769.83\n"
        "2024-01-01,.\n"
        "2024-01-02,4742.83\n"
        "2024-01-02,4745.00\n"
        "2024-01-03,-10\n"
        "2024-01-04,0\n"
        "2024-01-05,4697.24\n",
        encoding="utf-8",
    )

    written = sp500_index.load_sp500_index(
        duck_conn,
        start="2024-01-01",
        end="2024-01-04",
        csv_path=csv_obs,
    )
    assert written == 1
    assert duck_conn.execute("SELECT date, close FROM sp500_index ORDER BY date").fetchall() == [
        (date(2024, 1, 2), 4745.0)
    ]

    # DATE 列名格式且同一日期重复导入应更新 close 并追加新日期
    csv_date = tmp_path / "sp500_date.csv"
    csv_date.write_text(
        "DATE,SP500\n"
        "2024-01-02,4750.50\n"
        "2024-01-05,4697.24\n",
        encoding="utf-8",
    )
    written2 = sp500_index.load_sp500_index(
        duck_conn,
        start="2024-01-01",
        csv_path=csv_date,
    )
    assert written2 == 2
    assert duck_conn.execute("SELECT date, close FROM sp500_index ORDER BY date").fetchall() == [
        (date(2024, 1, 2), 4750.50),
        (date(2024, 1, 5), 4697.24),
    ]


def test_load_sp500_index_validation_errors(
    duck_conn: duckdb.DuckDBPyConnection,
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "sp500.csv"
    csv_path.write_text("observation_date,SP500\n2024-01-02,4742.83\n", encoding="utf-8")

    with pytest.raises(ValueError, match="end 必须不早于 start"):
        sp500_index.load_sp500_index(
            duck_conn, start="2024-01-05", end="2024-01-02", csv_path=csv_path
        )

    with pytest.raises(ValueError, match="没有 SP500 收盘点位"):
        sp500_index.load_sp500_index(
            duck_conn, start="2025-01-01", csv_path=csv_path
        )

    with pytest.raises(ValueError):
        sp500_index.load_sp500_index(
            duck_conn, start="not-a-date", csv_path=csv_path
        )


def test_load_sp500_index_downloads_table_and_extra_rows(
    duck_conn: duckdb.DuckDBPyConnection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html_bytes = b"""
    <html>
      <body>
        <table id="data-table-observations">
          <tbody>
            <tr><th>2024-01-02</th><td>4742.83</td></tr>
          </tbody>
        </table>
        <div id="extra-rows">#2024-01-03|4704.81#2024-01-04|.</div>
      </body>
    </html>
    """
    monkeypatch.setattr(sp500_index, "urlopen", lambda *args, **kwargs: BytesIO(html_bytes))

    written = sp500_index.load_sp500_index(duck_conn, start="2024-01-01")
    assert written == 2
    assert duck_conn.execute("SELECT date, close FROM sp500_index ORDER BY date").fetchall() == [
        (date(2024, 1, 2), 4742.83),
        (date(2024, 1, 3), 4704.81),
    ]
