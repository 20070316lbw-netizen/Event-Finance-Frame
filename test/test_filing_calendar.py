from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import duckdb
import pytest

from event_finance_frame.factors import filing
from event_finance_frame.sources.filing_calendar import (
    FILING_CALENDAR_COLUMNS,
    load_filing_calendar,
    read_filing_calendar,
)
from event_finance_frame.sources.sp500_history import CIK_PLACEHOLDER


def _write_companyfacts_zip(
    zip_path: Path, payloads: dict[str, dict[str, object]]
) -> None:
    with ZipFile(zip_path, "w") as archive:
        for cik, payload in payloads.items():
            archive.writestr(f"CIK{cik}.json", json.dumps(payload))


def test_read_filing_calendar_filters_and_report_date(tmp_path: Path) -> None:
    missing_zip = tmp_path / "missing.zip"
    with pytest.raises(FileNotFoundError):
        read_filing_calendar(missing_zip)

    zip_path = tmp_path / "companyfacts.zip"
    _write_companyfacts_zip(
        zip_path,
        {
            "0000320193": {
                "facts": {
                    "dei": {
                        "EntityCommonStockSharesOutstanding": {
                            "units": {
                                "shares": [
                                    # instant 行(无 start)不应污染 report_date
                                    {
                                        "form": "10-Q",
                                        "accn": "0000320193-24-000001",
                                        "filed": "2024-02-02",
                                        "end": "2024-01-19",
                                    },
                                    # 仅有 instant 行的申报应保留记录且 report_date 为空
                                    {
                                        "form": "10-K/A",
                                        "accn": "0000320193-24-000002",
                                        "filed": "2024-03-01",
                                        "end": "2024-02-20",
                                    },
                                ]
                            }
                        }
                    },
                    "us-gaap": {
                        "Revenues": {
                            "units": {
                                "USD": [
                                    {
                                        "form": "10-Q",
                                        "accn": "0000320193-24-000001",
                                        "filed": "2024-02-02",
                                        "start": "2023-10-01",
                                        "end": "2023-12-30",
                                    },
                                    # end > filed 的未来脏截止日不应作为 report_date
                                    {
                                        "form": "10-Q",
                                        "accn": "0000320193-24-000001",
                                        "filed": "2024-02-02",
                                        "start": "2024-01-01",
                                        "end": "2024-02-05",
                                    },
                                    # 非定期申报表单 8-K 应过滤
                                    {
                                        "form": "8-K",
                                        "accn": "0000320193-24-000099",
                                        "filed": "2024-02-10",
                                        "start": "2024-01-01",
                                        "end": "2024-01-31",
                                    },
                                    # 早于默认 min_filed=2021-01-01 应过滤
                                    {
                                        "form": "10-K",
                                        "accn": "0000320193-20-000096",
                                        "filed": "2020-10-30",
                                        "start": "2019-09-29",
                                        "end": "2020-09-26",
                                    },
                                ]
                            }
                        }
                    },
                }
            },
            "0000789019": {
                "facts": {
                    "us-gaap": {
                        "Assets": {
                            "units": {
                                "USD": [
                                    {
                                        "form": "10-Q",
                                        "accn": "0000789019-24-000010",
                                        "filed": "2024-01-30",
                                        "start": "2023-10-01",
                                        "end": "2023-12-31",
                                    }
                                ]
                            }
                        }
                    }
                }
            },
        },
    )

    df_all = read_filing_calendar(zip_path)
    assert df_all.columns.tolist() == FILING_CALENDAR_COLUMNS
    assert list(df_all.itertuples(index=False, name=None)) == [
        (
            "0000320193",
            "0000320193-24-000001",
            date(2024, 2, 2),
            "10-Q",
            date(2023, 12, 30),
        ),
        (
            "0000320193",
            "0000320193-24-000002",
            date(2024, 3, 1),
            "10-K/A",
            None,
        ),
        (
            "0000789019",
            "0000789019-24-000010",
            date(2024, 1, 30),
            "10-Q",
            date(2023, 12, 31),
        ),
    ]

    # 显式传入 ciks 时应跳过缺失 CIK 并支持 min_filed=None 不过滤早期申报
    df_unbounded = read_filing_calendar(
        zip_path, ["0000320193", "9999999999"], min_filed=None
    )
    assert df_unbounded["accn"].tolist() == [
        "0000320193-20-000096",
        "0000320193-24-000001",
        "0000320193-24-000002",
    ]


def test_load_filing_calendar_upsert_and_universe(
    duck_conn: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    missing = tmp_path / "missing.zip"
    with pytest.raises(FileNotFoundError):
        load_filing_calendar(duck_conn, zip_path=missing, ciks=["0000320193"])

    zip_path = tmp_path / "companyfacts.zip"
    _write_companyfacts_zip(
        zip_path,
        {
            "0000320193": {
                "facts": {
                    "us-gaap": {
                        "Revenues": {
                            "units": {
                                "USD": [
                                    {
                                        "form": "10-Q",
                                        "accn": "0000320193-24-000001",
                                        "filed": "2024-02-02",
                                        "start": "2023-10-01",
                                        "end": "2023-12-30",
                                    }
                                ]
                            }
                        }
                    }
                }
            },
            "0000789019": {
                "facts": {
                    "dei": {
                        "EntityCommonStockSharesOutstanding": {
                            "units": {
                                "shares": [
                                    {
                                        "form": "10-Q",
                                        "accn": "0000789019-24-000001",
                                        "filed": "2024-01-30",
                                        "end": "2024-01-26",
                                    }
                                ]
                            }
                        }
                    }
                }
            },
        },
    )

    duck_conn.execute(
        "CREATE TABLE universe (snapshot_date DATE, ticker VARCHAR, cik VARCHAR)"
    )
    duck_conn.executemany(
        "INSERT INTO universe VALUES (?, ?, ?)",
        [
            (date(2024, 1, 1), "AAPL", "0000320193"),
            (date(2024, 1, 1), "OLD", CIK_PLACEHOLDER),
        ],
    )

    # ciks=None 仅导入 universe 中的非占位 CIK
    assert load_filing_calendar(duck_conn, zip_path=zip_path, ciks=None) == 1

    # 新归档更新同一 accn 元数据并新增 0000789019, 应幂等 upsert
    _write_companyfacts_zip(
        zip_path,
        {
            "0000320193": {
                "facts": {
                    "us-gaap": {
                        "Revenues": {
                            "units": {
                                "USD": [
                                    {
                                        "form": "10-Q/A",
                                        "accn": "0000320193-24-000001",
                                        "filed": "2024-02-03",
                                        "start": "2023-10-01",
                                        "end": "2023-12-31",
                                    }
                                ]
                            }
                        }
                    }
                }
            },
            "0000789019": {
                "facts": {
                    "dei": {
                        "EntityCommonStockSharesOutstanding": {
                            "units": {
                                "shares": [
                                    {
                                        "form": "10-Q",
                                        "accn": "0000789019-24-000001",
                                        "filed": "2024-01-30",
                                        "end": "2024-01-26",
                                    }
                                ]
                            }
                        }
                    }
                }
            },
        },
    )
    assert (
        load_filing_calendar(
            duck_conn, zip_path=zip_path, ciks=["0000320193", "0000789019"]
        )
        == 2
    )
    rows = duck_conn.execute(
        """
        SELECT cik, accn, filed, form, report_date
        FROM filing_calendar
        ORDER BY cik, accn
        """
    ).fetchall()
    assert rows == [
        (
            "0000320193",
            "0000320193-24-000001",
            date(2024, 2, 3),
            "10-Q/A",
            date(2023, 12, 31),
        ),
        (
            "0000789019",
            "0000789019-24-000001",
            date(2024, 1, 30),
            "10-Q",
            None,
        ),
    ]


def test_build_filing_features_asof_alignment_and_pit(
    duck_conn: duckdb.DuckDBPyConnection,
) -> None:
    duck_conn.execute("CREATE TABLE prices(date DATE, ticker VARCHAR)")
    duck_conn.execute(
        "CREATE TABLE universe(snapshot_date DATE, ticker VARCHAR, cik VARCHAR)"
    )
    duck_conn.execute(
        """
        CREATE TABLE filing_calendar(
            cik VARCHAR, accn VARCHAR, filed DATE, form VARCHAR, report_date DATE
        )
        """
    )

    duck_conn.executemany(
        "INSERT INTO prices VALUES (?, ?)",
        [
            (date(2024, 2, 1), "AAPL"),
            (date(2024, 2, 2), "AAPL"),
            (date(2024, 2, 5), "AAPL"),
            (date(2024, 2, 2), "NO_UNI"),
        ],
    )
    duck_conn.execute(
        "INSERT INTO universe VALUES (?, ?, ?)",
        [date(2024, 1, 1), "AAPL", "0000320193"],
    )
    # 同一天多份 accn 应归并为一行, 且未来 2024-05-03 的披露不得泄露到 2 月
    duck_conn.executemany(
        "INSERT INTO filing_calendar VALUES (?, ?, ?, ?, ?)",
        [
            (
                "0000320193",
                "0000320193-24-000001",
                date(2024, 2, 2),
                "10-Q",
                date(2023, 12, 30),
            ),
            (
                "0000320193",
                "0000320193-24-000002",
                date(2024, 2, 2),
                "10-Q/A",
                date(2023, 9, 30),
            ),
            (
                "0000320193",
                "0000320193-24-000050",
                date(2024, 5, 3),
                "10-Q",
                date(2024, 3, 30),
            ),
        ],
    )

    result = filing.FilingFactor(duck_conn, strict=False, forms=None).align().fetchall()
    assert result == [
        # 首次披露前
        (date(2024, 2, 1), "AAPL", "0000320193", None, None, None, None, None, False),
        # 披露当日: 同一天多份 accn 归并为单行, 不重复
        (
            date(2024, 2, 2),
            "AAPL",
            "0000320193",
            date(2024, 2, 2),
            "10-Q",
            date(2023, 12, 30),
            0,
            None,
            True,
        ),
        # 无 universe 映射
        (date(2024, 2, 2), "NO_UNI", None, None, None, None, None, None, False),
        # 披露后数日: 仍指向 2024-02-02, 未受 2024-05-03 未来披露污染
        (
            date(2024, 2, 5),
            "AAPL",
            "0000320193",
            date(2024, 2, 2),
            "10-Q",
            date(2023, 12, 30),
            3,
            None,
            False,
        ),
    ]
    # 严格事前模式 (date > filed): 披露当日尚未可见
    strict_days = (
        filing.FilingFactor(duck_conn, strict=True)
        .align()
        .select("days_since_filing")
        .fetchall()
    )
    assert strict_days == [(None,), (None,), (None,), (3,)]
