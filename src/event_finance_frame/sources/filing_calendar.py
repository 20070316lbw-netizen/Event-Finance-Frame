"""从 SEC Company Facts ZIP 解析财报披露事件日历并写入 DuckDB"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import duckdb
import pandas as pd
from loguru import logger

from event_finance_frame.config import COMPANY_FACTS_ZIP, DDL
from event_finance_frame.db.operation import read_sql, write_transaction
from event_finance_frame.sources.sp500_history import CIK_PLACEHOLDER

__all__ = [
    "DEFAULT_MIN_FILED",
    "FILING_CALENDAR_COLUMNS",
    "VALID_FORMS",
    "load_filing_calendar",
    "read_filing_calendar",
]

DEFAULT_MIN_FILED = date(2021, 1, 1)
FILING_CALENDAR_COLUMNS = ["cik", "accn", "filed", "form", "report_date"]
VALID_FORMS = (
    "10-K",
    "10-Q",
    "10-K/A",
    "10-Q/A",
    "10-KT",
    "10-QT",
    "20-F",
    "20-F/A",
)
_VALID_FORM_SET = frozenset(VALID_FORMS)

_SELECT_CIKS_SQL = "SELECT DISTINCT cik FROM universe WHERE cik <> ? ORDER BY cik"
_UPSERT_SQL = """
INSERT INTO filing_calendar (cik, accn, filed, form, report_date)
SELECT
    CAST(cik AS VARCHAR),
    CAST(accn AS VARCHAR),
    CAST(filed AS DATE),
    CAST(form AS VARCHAR),
    CAST(report_date AS DATE)
FROM _stage_filing_calendar
ON CONFLICT (cik, accn) DO UPDATE SET
    filed = excluded.filed,
    form = excluded.form,
    report_date = excluded.report_date
"""
_COUNT_SQL = "SELECT COUNT(*) FROM filing_calendar"


def _parse_date(value: object) -> date | None:
    if not isinstance(value, str) or len(value) < 10:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _extract_cik_filings(
    payload: dict[str, object],
    *,
    min_filed_str: str | None,
) -> dict[str, list[str | None]]:
    seen: dict[str, list[str | None]] = {}
    facts_root = payload.get("facts")
    if not isinstance(facts_root, dict):
        return seen

    for tags in facts_root.values():
        if not isinstance(tags, dict):
            continue
        for node in tags.values():
            if not isinstance(node, dict):
                continue
            units = node.get("units")
            if not isinstance(units, dict):
                continue
            for facts in units.values():
                if not isinstance(facts, list):
                    continue
                for fact in facts:
                    form = fact.get("form")
                    if form not in _VALID_FORM_SET:
                        continue
                    accn = fact.get("accn")
                    raw_filed = fact.get("filed")
                    if not isinstance(accn, str) or not accn:
                        continue
                    if not isinstance(raw_filed, str) or len(raw_filed) < 10:
                        continue
                    filed_str = raw_filed[:10]
                    if min_filed_str is not None and filed_str < min_filed_str:
                        continue

                    raw_start = fact.get("start")
                    raw_end = fact.get("end")
                    cur = seen.get(accn)
                    if cur is None:
                        if _parse_date(filed_str) is None:
                            continue
                        rd_str: str | None = None
                        if (
                            raw_start is not None
                            and isinstance(raw_end, str)
                            and len(raw_end) >= 10
                        ):
                            end_str = raw_end[:10]
                            if (
                                end_str <= filed_str
                                and _parse_date(end_str) is not None
                            ):
                                rd_str = end_str
                        seen[accn] = [filed_str, form, rd_str]
                    else:
                        if filed_str > str(cur[0]) and _parse_date(filed_str) is not None:
                            cur[0] = filed_str
                            cur[1] = form
                        if (
                            raw_start is not None
                            and isinstance(raw_end, str)
                            and len(raw_end) >= 10
                        ):
                            end_str = raw_end[:10]
                            cur_rd = cur[2]
                            if (
                                end_str <= str(cur[0])
                                and (cur_rd is None or end_str > cur_rd)
                                and _parse_date(end_str) is not None
                            ):
                                cur[2] = end_str
    return seen


def read_filing_calendar(
    zip_path: str | Path = COMPANY_FACTS_ZIP,
    ciks: Iterable[str] | None = None,
    *,
    min_filed: date | None = DEFAULT_MIN_FILED,
) -> pd.DataFrame:
    """从 companyfacts.zip 解析指定 CIK 的财报披露事件日历

    Args:
        zip_path: companyfacts.zip 的本地路径, 默认 config.COMPANY_FACTS_ZIP
        ciks: 10 位 CIK 序列, 对应压缩包内的 CIK##########.json
            为 None 时读取压缩包内的全部 CIK 文件
        min_filed: 最小披露日期(含), 默认 2021-01-01, 为 None 时不限制

    Returns:
        pd.DataFrame: 列顺序固定为 FILING_CALENDAR_COLUMNS, 按 cik, filed, accn 升序
        仅保留 VALID_FORMS 中的定期财报申报
        report_date 取同一申报内 start 非空且 end <= filed 的最大 end 日期, 无匹配时为空
        未命中有效申报时返回带列名的空表

    Raises:
        FileNotFoundError: zip_path 不存在或不是文件
        json.JSONDecodeError: 压缩包内存在无效 JSON 文件

    Example:
        >>> import json
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory:
        ...     zp = Path(directory) / "companyfacts.zip"
        ...     payload = {
        ...         "facts": {
        ...             "us-gaap": {
        ...                 "Revenues": {
        ...                     "units": {
        ...                         "USD": [
        ...                             {
        ...                                 "form": "10-Q",
        ...                                 "accn": "0000320193-24-000001",
        ...                                 "filed": "2024-02-02",
        ...                                 "start": "2023-10-01",
        ...                                 "end": "2023-12-30",
        ...                             }
        ...                         ]
        ...                     }
        ...                 }
        ...             }
        ...         }
        ...     }
        ...     with ZipFile(zp, "w") as archive:
        ...         archive.writestr("CIK0000320193.json", json.dumps(payload))
        ...     read_filing_calendar(zp, ["0000320193"]).values.tolist()
        [['0000320193', '0000320193-24-000001', datetime.date(2024, 2, 2), '10-Q', datetime.date(2023, 12, 30)]]
    """
    source = Path(zip_path)
    if not source.is_file():
        raise FileNotFoundError(f"SEC Company Facts 归档不存在: {source}")

    min_filed_str = min_filed.isoformat() if min_filed is not None else None
    rows: list[tuple[str, str, date, str, date | None]] = []

    with ZipFile(source) as archive:
        available = set(archive.namelist())
        if ciks is None:
            present = sorted(
                name[3:-5]
                for name in available
                if name.startswith("CIK")
                and name.endswith(".json")
                and len(name) > 8
            )
        else:
            target_ciks = list(dict.fromkeys(ciks))
            present = [cik for cik in target_ciks if f"CIK{cik}.json" in available]
            missing = [
                cik for cik in target_ciks if f"CIK{cik}.json" not in available
            ]
            if missing:
                sample = ", ".join(missing[:10])
                suffix = " ..." if len(missing) > 10 else ""
                logger.warning(
                    f"companyfacts.zip 中缺少 {len(missing)} 个 CIK, 已跳过: {sample}{suffix}"
                )

        for cik in present:
            payload = json.loads(archive.read(f"CIK{cik}.json"))
            seen = _extract_cik_filings(payload, min_filed_str=min_filed_str)
            for accn, meta in seen.items():
                filed_str, form, rd_str = meta
                if filed_str is None or form is None:
                    continue
                rows.append(
                    (
                        cik,
                        accn,
                        date.fromisoformat(filed_str),
                        form,
                        date.fromisoformat(rd_str) if rd_str is not None else None,
                    )
                )

    if not rows:
        return pd.DataFrame(columns=FILING_CALENDAR_COLUMNS)

    df = pd.DataFrame(rows, columns=FILING_CALENDAR_COLUMNS)
    return df.sort_values(["cik", "filed", "accn"]).reset_index(drop=True)


def load_filing_calendar(
    conn: duckdb.DuckDBPyConnection,
    *,
    zip_path: str | Path = COMPANY_FACTS_ZIP,
    ciks: Iterable[str] | None = None,
    min_filed: date | None = DEFAULT_MIN_FILED,
) -> int:
    """直接从 companyfacts.zip 解析财报披露日历并幂等写入 DuckDB 的 filing_calendar 表

    Args:
        conn: 可写的 DuckDB 连接
        zip_path: companyfacts.zip 路径, 默认 config.COMPANY_FACTS_ZIP
        ciks: 要入库的 10 位 CIK 列表; 为 None 时从 universe 表读取全部非占位 CIK
        min_filed: 最小披露日期(含), 默认 2021-01-01, 为 None 时不限制

    Returns:
        int: 入库完成后 filing_calendar 表的总行数

    Raises:
        FileNotFoundError: zip_path 不存在或不是文件
        duckdb.Error: 数据库只读, 缺少 universe 表或写入失败

    Example:
        >>> import json
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory, duckdb.connect() as conn:
        ...     zp = Path(directory) / "companyfacts.zip"
        ...     payload = {
        ...         "facts": {
        ...             "us-gaap": {
        ...                 "Revenues": {
        ...                     "units": {
        ...                         "USD": [
        ...                             {
        ...                                 "form": "10-Q",
        ...                                 "accn": "0000320193-24-000001",
        ...                                 "filed": "2024-02-02",
        ...                                 "start": "2023-10-01",
        ...                                 "end": "2023-12-30",
        ...                             }
        ...                         ]
        ...                     }
        ...                 }
        ...             }
        ...         }
        ...     }
        ...     with ZipFile(zp, "w") as archive:
        ...         archive.writestr("CIK0000320193.json", json.dumps(payload))
        ...     load_filing_calendar(conn, zip_path=zp, ciks=["0000320193"])
        1
    """
    source = Path(zip_path)
    if not source.is_file():
        raise FileNotFoundError(f"SEC Company Facts 归档不存在: {source}")

    if ciks is None:
        rows = conn.execute(_SELECT_CIKS_SQL, [CIK_PLACEHOLDER]).fetchall()
        target_ciks: list[str] | None = [row[0] for row in rows]
    else:
        target_ciks = list(dict.fromkeys(ciks))

    calendar_df = read_filing_calendar(
        source, target_ciks, min_filed=min_filed
    )

    ddl_sql = read_sql(DDL / "filing_calendar.sql")
    with write_transaction(conn):
        conn.execute(ddl_sql)
        if not calendar_df.empty:
            conn.register("_stage_filing_calendar", calendar_df)
            try:
                conn.execute(_UPSERT_SQL)
            finally:
                conn.unregister("_stage_filing_calendar")
        count_rows = conn.execute(_COUNT_SQL).fetchall()
        total = int(count_rows[0][0]) if count_rows else 0

    logger.info(f"财报日历写入完成: filing_calendar {total:,} 行")
    return total
