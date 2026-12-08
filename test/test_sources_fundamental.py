from __future__ import annotations

import json
from datetime import date
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd
import psycopg
import pytest

from event_finance_frame.db import get_pgsql
from event_finance_frame.sources import fundamental
from event_finance_frame.sources.fundamental import (
    INSTANT_COLUMNS,
    PERIOD_COLUMNS,
    download_company_facts,
    load_fundamentals_from_zip,
    read_company_facts,
)
from event_finance_frame.sources.sp500_history import CIK_PLACEHOLDER


def _make_zip_bytes(files: dict[str, object]) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            raw = content if isinstance(content, str) else json.dumps(content)
            archive.writestr(name, raw)
    return buffer.getvalue()


def test_download_company_facts_validates_and_preserves_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "companyfacts.zip"
    with pytest.raises(ValueError, match="User-Agent"):
        download_company_facts(dest, user_agent="   ")

    seen_headers: list[str | None] = []
    valid_bytes = _make_zip_bytes({"CIK0000000001.json": {"facts": {}}})

    def fake_ok(request: object, timeout: int = 60) -> BytesIO:
        seen_headers.append(request.get_header("User-agent"))  # type: ignore[attr-defined]
        return BytesIO(valid_bytes)

    monkeypatch.setattr(fundamental, "urlopen", fake_ok)
    out = download_company_facts(dest, user_agent="Tester test@example.com")
    assert out == dest
    assert seen_headers == ["Tester test@example.com"]
    assert dest.read_bytes() == valid_bytes

    # 空 ZIP 与坏 ZIP 都不能覆盖已有文件
    empty_zip = _make_zip_bytes({})
    monkeypatch.setattr(fundamental, "urlopen", lambda *args, **kwargs: BytesIO(empty_zip))
    with pytest.raises(ValueError, match="归档为空"):
        download_company_facts(dest, user_agent="Tester test@example.com")
    assert dest.read_bytes() == valid_bytes

    monkeypatch.setattr(
        fundamental, "urlopen", lambda *args, **kwargs: BytesIO(b"not-a-zip")
    )
    with pytest.raises(BadZipFile):
        download_company_facts(dest, user_agent="Tester test@example.com")
    assert dest.read_bytes() == valid_bytes


@pytest.mark.parametrize("has_facts", [False, True])
def test_read_company_facts_splits_period_and_instant(
    tmp_path: Path, has_facts: bool
) -> None:
    fact = {
        "end": "2023-12-31",
        "val": 123.5,
        "accn": "accn-1",
        "form": "10-K",
        "filed": "2024-02-01",
    }
    payload: dict[str, object] = {"facts": {}}
    if has_facts:
        payload["facts"] = {
            "us-gaap": {
                "Assets": {"units": {"USD": [fact]}},
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                **fact,
                                "start": "2023-01-01",
                                "fy": 2023.5,
                                "fp": "FY",
                                "frame": "CY2023",
                            }
                        ]
                    }
                },
            }
        }
    zip_path = tmp_path / "facts.zip"
    zip_path.write_bytes(_make_zip_bytes({"CIK0000000001.json": payload}))

    period, instant = read_company_facts(zip_path, ["0000000001", "0000000001"])

    assert period.columns.tolist() == PERIOD_COLUMNS
    assert instant.columns.tolist() == INSTANT_COLUMNS
    for frame in (period, instant):
        assert len(frame) == int(has_facts)
        assert str(frame["val"].dtype) == "float64"
        assert str(frame["fy"].dtype) == "Int64"
    if has_facts:
        # 非整数 fy 应转为缺失值, 重复 CIK 应去重
        assert pd.isna(period["fy"].iloc[0])
        assert period["val"].tolist() == [123.5]
        assert instant["val"].tolist() == [123.5]


def test_read_company_facts_errors(tmp_path: Path) -> None:
    missing = tmp_path / "missing.zip"
    with pytest.raises(FileNotFoundError):
        read_company_facts(missing, ["0000000001"])

    bad_zip = tmp_path / "facts.zip"
    bad_zip.write_bytes(
        _make_zip_bytes(
            {
                "CIK0000000001.json": {
                    "facts": {
                        "us-gaap": {
                            "Assets": {
                                "units": {
                                    "USD": [
                                        {
                                            "end": "not-a-date",
                                            "val": 1.0,
                                            "accn": "a1",
                                            "form": "10-K",
                                            "filed": "2024-02-01",
                                        }
                                    ]
                                }
                            }
                        }
                    }
                }
            }
        )
    )
    with pytest.raises(KeyError):
        read_company_facts(bad_zip, ["9999999999"])
    with pytest.raises(ValueError):
        read_company_facts(bad_zip, ["0000000001"])


def test_load_fundamentals_validation_without_db(tmp_path: Path) -> None:
    zip_path = tmp_path / "facts.zip"
    zip_path.write_bytes(_make_zip_bytes({}))

    for bad_batch in (0, -1, 1.5):
        with pytest.raises(ValueError, match="正整数"):
            load_fundamentals_from_zip(
                None,  # type: ignore[arg-type]
                zip_path=zip_path,
                ciks=[],
                batch_size=bad_batch,  # type: ignore[arg-type]
            )

    with pytest.raises(FileNotFoundError):
        load_fundamentals_from_zip(
            None,  # type: ignore[arg-type]
            zip_path=tmp_path / "nonexistent.zip",
            ciks=[],
        )


def test_load_fundamentals_filters_dedups_and_is_idempotent(
    pg_conn: psycopg.Connection, tmp_path: Path
) -> None:
    zip_path = tmp_path / "companyfacts.zip"
    cik1 = {
        "facts": {
            "us-gaap": {
                "Assets": {
                    "units": {
                        "USD": [
                            # 主键重复: 保留 filed 最新、带 frame 优先
                            {
                                "end": "2023-12-31",
                                "val": 100.0,
                                "accn": "a1",
                                "filed": "2024-02-01",
                                "form": "10-K",
                                "fy": 2023,
                                "fp": "FY",
                                "frame": None,
                            },
                            {
                                "end": "2023-12-31",
                                "val": 105.0,
                                "accn": "a1",
                                "filed": "2024-02-05",
                                "form": "10-K",
                                "fy": 2023,
                                "fp": "FY",
                                "frame": "CY2023Q4I",
                            },
                            # 非有限值与非法日期应过滤
                            {
                                "end": "2023-12-31",
                                "val": float("nan"),
                                "accn": "a-nan",
                                "filed": "2024-02-01",
                                "form": "10-K",
                            },
                            {
                                "end": "2023-12-31",
                                "val": float("inf"),
                                "accn": "a-inf",
                                "filed": "2024-02-01",
                                "form": "10-K",
                            },
                            {
                                "end": "bad-date",
                                "val": 10.0,
                                "accn": "a-date",
                                "filed": "2024-02-01",
                                "form": "10-K",
                            },
                        ]
                    }
                },
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "val": 500.0,
                                "accn": "a1",
                                "filed": "2024-02-05",
                                "form": "10-K",
                                "fy": 2023,
                                "fp": "FY",
                                "frame": "CY2023",
                            },
                            # start > end 应过滤
                            {
                                "start": "2024-01-01",
                                "end": "2023-12-31",
                                "val": 1.0,
                                "accn": "a-bad-range",
                                "filed": "2024-02-05",
                                "form": "10-K",
                            },
                        ]
                    }
                },
            }
        }
    }
    cik2 = {
        "facts": {
            "us-gaap": {
                "Assets": {
                    "units": {
                        "USD": [
                            {
                                "end": "2023-12-31",
                                "val": 200.0,
                                "accn": "a2",
                                "filed": "2024-02-02",
                                "form": "10-K",
                            }
                        ]
                    }
                }
            }
        }
    }
    zip_path.write_bytes(
        _make_zip_bytes(
            {
                "CIK0000000001.json": cik1,
                "CIK0000000002.json": cik2,
            }
        )
    )

    counts = load_fundamentals_from_zip(
        pg_conn,
        zip_path=zip_path,
        ciks=["0000000001", "9999999999", "0000000002"],
        batch_size=1,
    )
    assert counts == {"fundamental_instant": 2, "fundamental_period": 1}

    inst_rows = pg_conn.execute(
        "SELECT cik, val, filed, frame FROM fundamental_instant ORDER BY cik"
    ).fetchall()
    assert inst_rows == [
        ("0000000001", 105.0, date(2024, 2, 5), "CY2023Q4I"),
        ("0000000002", 200.0, date(2024, 2, 2), None),
    ]
    per_rows = pg_conn.execute(
        "SELECT cik, start_date, end_date, val FROM fundamental_period"
    ).fetchall()
    assert per_rows == [("0000000001", date(2023, 1, 1), date(2023, 12, 31), 500.0)]

    # 幂等重跑: 清空旧数据只留新批次
    counts_second = load_fundamentals_from_zip(
        pg_conn,
        zip_path=zip_path,
        ciks=["0000000002"],
        batch_size=1,
    )
    assert counts_second == {"fundamental_instant": 1, "fundamental_period": 0}
    assert pg_conn.execute("SELECT cik FROM fundamental_instant").fetchall() == [
        ("0000000002",)
    ]


def test_load_fundamentals_ciks_none_commits_on_manual_conn(
    pg_dsn: str, tmp_path: Path
) -> None:
    with get_pgsql(pg_dsn, read_only=False) as setup_conn:
        setup_conn.execute(
            """
            CREATE TABLE universe (
                snapshot_date DATE NOT NULL,
                ticker TEXT NOT NULL,
                cik TEXT NOT NULL,
                name TEXT NOT NULL,
                PRIMARY KEY (snapshot_date, ticker)
            )
            """
        )
        setup_conn.execute(
            """
            INSERT INTO universe (snapshot_date, ticker, cik, name)
            VALUES (%s, %s, %s, %s), (%s, %s, %s, %s)
            """,
            (
                date(2024, 1, 2),
                "AAA",
                "0000000001",
                "Alpha",
                date(2024, 1, 2),
                "OLD",
                CIK_PLACEHOLDER,
                "Old Co",
            ),
        )

    zip_path = tmp_path / "facts.zip"
    zip_path.write_bytes(
        _make_zip_bytes(
            {
                "CIK0000000001.json": {
                    "facts": {
                        "us-gaap": {
                            "Assets": {
                                "units": {
                                    "USD": [
                                        {
                                            "end": "2023-12-31",
                                            "val": 42.0,
                                            "accn": "a1",
                                            "filed": "2024-02-01",
                                            "form": "10-K",
                                        }
                                    ]
                                }
                            }
                        }
                    }
                },
                f"CIK{CIK_PLACEHOLDER}.json": {
                    "facts": {
                        "us-gaap": {
                            "Assets": {
                                "units": {
                                    "USD": [
                                        {
                                            "end": "2023-12-31",
                                            "val": 99.0,
                                            "accn": "a0",
                                            "filed": "2024-02-01",
                                            "form": "10-K",
                                        }
                                    ]
                                }
                            }
                        }
                    }
                },
            }
        )
    )

    # 手动管理连接 (不包 with), 验证 ciks=None 时事务真实提交而非退化为 SAVEPOINT
    manual_conn = get_pgsql(pg_dsn, read_only=False)
    try:
        counts = load_fundamentals_from_zip(manual_conn, zip_path=zip_path, ciks=None)
    finally:
        manual_conn.close()

    assert counts == {"fundamental_instant": 1, "fundamental_period": 0}
    with get_pgsql(pg_dsn) as ro_conn:
        assert ro_conn.execute(
            "SELECT cik, val FROM fundamental_instant"
        ).fetchall() == [("0000000001", 42.0)]

        with pytest.raises(psycopg.Error):
            load_fundamentals_from_zip(
                ro_conn, zip_path=zip_path, ciks=["0000000001"]
            )
