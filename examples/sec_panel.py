"""在仓库根目录运行 .venv/bin/python examples/sec_panel.py。只读行情库，财报放内存。"""

import duckdb

from event_finance_frame.config import COMPANY_FACTS_ZIP, DATA
from event_finance_frame.db.operation import get_duckdb
from event_finance_frame.sec import FactStore


def main():
    with get_duckdb() as market:
        days = (
            market.sql("""
            SELECT date FROM market_calendar
            WHERE is_open AND year(date) = 2024 ORDER BY date
        """)
            .to_arrow_table()
            .to_pandas()
            .date
        )

    with duckdb.connect() as conn:
        sec = FactStore(conn)
        companies = ["0000320193", "0000789019"]
        for cik in companies:
            path = DATA / "companyfacts" / f"CIK{cik}.json"
            sec.ingest(path if path.exists() else COMPANY_FACTS_ZIP, cik=cik)

        strict = sec.factor(companies, as_of=days)
        latest = sec.factor(companies, as_of=days, policy="latest")
        comparison = strict.merge(
            latest[["as_of", "cik", "value", "status"]],
            on=["as_of", "cik"],
            suffixes=("_same_filing", "_latest"),
            validate="1:1",
        )
        print("交易日 × 公司", len(comparison))
        print(comparison.tail(2).to_string(index=False))

        # 从当日因子追溯原申报，再看该报告期在历史上出现过的所有版本。
        apple = strict.loc[strict.cik == companies[0]].iloc[-1]
        concepts = ["Assets", "Liabilities"]
        report = sec.statement(
            apple.cik, as_of=apple.as_of, accn=apple.denominator_accn, concepts=concepts
        )
        print(report.to_string(index=False))
        history = sec.history(apple.cik, period_end=apple.period_end, concepts=concepts)
        print(
            history[["concept", "filed", "accn", "amount", "change_type"]].to_string(
                index=False
            )
        )

        # 对照年报披露当天开盘和下个交易日开盘。
        around = days[days >= apple.denominator_filed].head(2)
        snapshot = sec.snapshot(apple.cik, as_of=around, concepts=concepts)
        print(
            snapshot.loc[
                snapshot.period_end
                == snapshot.groupby("as_of").period_end.transform("max"),
                ["as_of", "period_end", "filed", "concept", "amount"],
            ]
        )


if __name__ == "__main__":
    main()
