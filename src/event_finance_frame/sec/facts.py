"""按报告期、披露日和首次入库时间保留 Company Facts 历史。"""

from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal
from zipfile import ZipFile

import duckdb
import pandas as pd

from event_finance_frame.db.operation import write_transaction
from event_finance_frame.sources.filing_calendar import VALID_FORMS


def _cik(value):
    digits = str(value).removeprefix("CIK")
    if not digits.isdigit() or len(digits) > 10 or int(digits) == 0:
        raise ValueError("Invalid CIK")
    return digits.zfill(10)


def _utc(t):
    if t is None:
        return datetime.now(UTC)
    if t.tzinfo is None:
        raise ValueError("Use an aware timestamp")
    return t.astimezone(UTC)


_ROOT = Path(__file__).parent
_INGEST = (_ROOT / "ingest.sql").read_text()
_VISIBLE = (_ROOT / "visible.sql").read_text()
_SNAPSHOT = (_ROOT / "snapshot.sql").read_text()
_FACTOR = (_ROOT / "factor.sql").read_text()


def _items(value):
    return [value] if pd.api.types.is_scalar(value) else list(value)


def _day(value):
    day = pd.Timestamp(value)
    if pd.isna(day):
        raise ValueError("Missing trading date")
    return day.date()


def _statement(rows, concepts):
    keys = [
        "as_of",
        "cik",
        "period_end",
        "period_start",
        "filed",
        "accn",
        "form",
        "taxonomy",
        "unit",
    ]
    columns = (
        _items(concepts) if concepts is not None else sorted(rows.concept.unique())
    )
    if rows.empty:
        return pd.DataFrame(columns=[*keys, "conflicts", *columns])
    # 同一份申报中多个原标签可能映射到同一科目，不静默取第一个不同的值。
    grouped = rows.groupby([*keys, "concept"], dropna=False, sort=False)
    values = grouped.value.first()
    conflicts = grouped.amount.nunique().gt(1)
    wide = values.mask(conflicts).unstack("concept").reindex(columns=columns)
    wide.insert(0, "conflicts", conflicts.groupby(level=keys, dropna=False).sum())
    return wide.rename_axis(columns=None).reset_index()


class FactStore:
    """使用调用方的 DuckDB 连接。每次导入一个公司的完整 JSON。"""

    def __init__(self, conn: duckdb.DuckDBPyConnection):
        self.conn = conn
        # 回测通常用只读连接，即使表已存在也不能执行 CREATE。
        if conn.execute(
            """
            SELECT 1 FROM information_schema.tables
            WHERE table_name = 'sec_facts'
              AND table_schema = current_schema()
              AND table_catalog = current_database()
            """
        ).fetchall():
            return
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sec_facts(
                cik VARCHAR NOT NULL,
                taxonomy VARCHAR NOT NULL,
                tag VARCHAR NOT NULL,
                unit VARCHAR NOT NULL,
                period_start DATE,
                period_end DATE NOT NULL,
                filed DATE NOT NULL,
                accn VARCHAR NOT NULL,
                form VARCHAR NOT NULL,
                amount VARCHAR NOT NULL,
                loaded_at TIMESTAMPTZ NOT NULL,
                source VARCHAR,
                source_name VARCHAR
                )
                """)

    def ingest(self, path, *, cik=None, loaded_at: datetime | None = None) -> int:
        """ZIP 需指定 CIK。返回新增记录数。loaded_at 仅用于有时间记录的历史导入。"""
        path = Path(path)
        source = str(path)
        if path.suffix.lower() == ".zip":
            member = f"CIK{_cik(cik)}.json"
            with ZipFile(path) as archive:
                raw = archive.read(member)
            source += "#" + member
        else:
            raw = path.read_bytes()
            if cik is None and path.stem.startswith("CIK") and path.stem[3:].isdigit():
                cik = path.stem
        identity, company, facts = self.conn.execute(
            """
            SELECT
            doc ->> 'cik',
            doc ->> 'entityName',
            doc -> 'facts'
            FROM (SELECT ?::JSON AS doc)
            """,
            [raw.decode("utf-8")],
        ).fetchone()
        identity = _cik(identity)
        if cik is not None and identity != _cik(cik):
            raise ValueError("CIK mismatch")
        if facts is None:
            raise ValueError("Missing Company Facts")
        with write_transaction(self.conn):
            return self.conn.execute(
                _INGEST,
                {
                    "facts": facts,
                    "cik": identity,
                    "forms": list(VALID_FORMS),
                    "loaded": _utc(loaded_at),
                    "source": source,
                    "company": company,
                },
            ).fetchone()[0]

    def _query(
        self,
        sql,
        cik,
        as_of,
        known_at,
        period_end,
        aliases,
        concepts,
        accn=None,
        **params,
    ):
        mapping = aliases or {}
        params.update(
            ids=[_cik(x) for x in _items(cik)],
            days=[None] if as_of is None else [_day(x) for x in _items(as_of)],
            cut=_utc(known_at),
            ending=_day(period_end) if period_end is not None else None,
            tags=list(mapping),
            labels=list(mapping.values()),
            concepts=[] if concepts is None else _items(concepts),
            accn=accn,
        )
        return self.conn.sql(_VISIBLE + sql, params=params).to_arrow_table().to_pandas()

    def history(
        self,
        cik,
        *,
        as_of=None,
        known_at: datetime | None = None,
        period_end: date | None = None,
        aliases: dict[str, str] | None = None,
        concepts=None,
        accn: str | None = None,
    ) -> pd.DataFrame:
        """全部申报版本。省略 as_of 时仅限制入库时间，可用 accn 追溯单份申报。"""
        return self._query(
            _SNAPSHOT,
            cik,
            as_of,
            known_at,
            period_end,
            aliases,
            concepts,
            accn,
            history=True,
        )

    def snapshot(
        self,
        cik,
        *,
        as_of,
        known_at: datetime | None = None,
        period_end: date | None = None,
        aliases: dict[str, str] | None = None,
        concepts=None,
        history: bool = False,
    ) -> pd.DataFrame:
        """单日或交易日序列的开盘可见科目长表，保留各报告期及同日并列值。

        cik 支持单个公司或公司序列。concepts 在应用别名后筛选。
        known_at 是全批次共用的数据库截止时间，默认使用当前库。
        """
        if as_of is None:
            raise ValueError("as_of is required")
        return self._query(
            _SNAPSHOT,
            cik,
            as_of,
            known_at,
            period_end,
            aliases,
            concepts,
            history=history,
        )

    def statement(
        self,
        cik,
        *,
        as_of=None,
        known_at: datetime | None = None,
        period_end: date | None = None,
        aliases: dict[str, str] | None = None,
        concepts=None,
        accn: str | None = None,
    ) -> pd.DataFrame:
        """每份申报各自展开成宽表。期间、分类和单位分行，冲突科目留空。"""
        rows = self.history(
            cik,
            as_of=as_of,
            known_at=known_at,
            period_end=period_end,
            aliases=aliases,
            concepts=concepts,
            accn=accn,
        )
        return _statement(rows, concepts)

    def factor(
        self,
        cik,
        *,
        as_of,
        numerator: str = "Liabilities",
        denominator: str = "Assets",
        policy: Literal["same_filing", "latest"] = "same_filing",
        known_at: datetime | None = None,
        period_end: date | None = None,
        aliases: dict[str, str] | None = None,
        taxonomy: str = "us-gaap",
        unit: str = "USD",
    ) -> pd.DataFrame:
        """批量计算时点科目比率（默认资产负债率），每公司每天一行。

        same_filing 选当期最近的完整申报，latest 允许两个科目取自不同申报。
        未指定 period_end 时使用两个科目中已披露的最新报告期，不跨期补值。
        """
        if as_of is None:
            raise ValueError("as_of is required")
        if policy not in ("same_filing", "latest"):
            raise ValueError("policy must be same_filing or latest")
        if not numerator or not denominator or numerator == denominator:
            raise ValueError("Two distinct concepts are required")
        return self._query(
            _FACTOR,
            cik,
            as_of,
            known_at,
            period_end,
            aliases,
            [numerator, denominator],
            taxonomy=taxonomy,
            unit=unit,
            strict=policy == "same_filing",
            num=numerator,
            den=denominator,
        )


def balance(snapshot, *, unit="USD", equity="StockholdersEquity", tolerance=0):
    """逐份申报勾稽。传 history=True 的结果可检查被覆盖的原报表。"""
    groups = {}
    for row in snapshot.itertuples():
        if (
            row.taxonomy != "us-gaap"
            or row.unit != unit
            or not pd.isna(row.period_start)
        ):
            continue
        if row.concept in ("Assets", "Liabilities", equity):
            key = (getattr(row, "as_of", None), row.cik, row.period_end, row.accn)
            groups.setdefault(key, {}).setdefault(row.concept, set()).add(
                Decimal(row.amount)
            )
    results = []
    for (as_of, cik, end, accn), values in groups.items():
        gap = None
        if any(len(v) > 1 for v in values.values()):
            status = "conflict"
        elif len(values) < 3:
            status = "incomplete"
        else:
            assets, liabilities, capital = (
                next(iter(values[k])) for k in ("Assets", "Liabilities", equity)
            )
            gap = assets - liabilities - capital
            status = "balanced" if abs(gap) <= tolerance else "mismatch"
        results.append(
            {
                "as_of": as_of,
                "cik": cik,
                "period_end": end,
                "accn": accn,
                "gap": gap,
                "status": status,
            }
        )
    return results


def disclosure_status(
    *,
    present: bool,
    as_of: date,
    applicable: bool | None = None,
    expected_on: date | None = None,
) -> str:
    """对单个已筛选指标分类。预期披露日和适用性由研究者提供。"""
    if present:
        return "disclosed"
    if applicable is False:
        return "not_applicable"
    if expected_on is None:
        return "unknown"
    if as_of <= expected_on:
        return "not_due"
    return "undisclosed" if applicable else "unknown"
