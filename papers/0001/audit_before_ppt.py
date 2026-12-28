"""只读核验已保存的样本外预测。运行方式为项目根目录 .venv/bin/python papers/0001/audit_before_ppt.py。"""

from pathlib import Path

import duckdb
import numpy as np

HERE = Path(__file__).resolve().parent


def report(name, frame):
    frame.to_csv(HERE / "tables" / f"audit_{name}.csv", index=False)
    print(frame.to_string(index=False))


def main(db_path=HERE / "results.duckdb"):
    with duckdb.connect(str(db_path), read_only=True) as db:
        lab = HERE.parents[1] / "data/lab.duckdb"
        escaped_lab = str(lab).replace("'", "''")
        db.execute(f"ATTACH '{escaped_lab}' AS lab (READ_ONLY)")
        db.execute("""
            CREATE TEMP VIEW audit_paths AS
            SELECT ticker, date, label_end, filing_regime,
                actual BETWEEN m3_base_term_lower AND m3_base_term_upper AS terminal_ok,
                path_min_rx >= m3_base_term_lower AND path_max_rx <= m3_base_term_upper AS path_ok,
                path_min_rx >= m3_filing_em_ps_lower AND path_max_rx <= m3_filing_em_ps_upper AS em_ok
            FROM exp2_key_intervals WHERE label_end<=DATE '2026-10-08'
        """)
        report(
            "annual",
            db.sql("""
            SELECT year(date) AS yr, count(*) AS n, count(distinct (ticker,date)) AS keys,
                   avg(terminal_ok::int) AS terminal, avg(path_ok::int) AS path,
                   avg(em_ok::int) AS em, avg(em_ok::int) FILTER (filing_regime=2) AS due
            FROM audit_paths GROUP BY ROLLUP(1) ORDER BY yr
        """).df(),
        )
        # 未来实际申报日只用于检验窗口命中率，不参与训练或状态定义。
        report(
            "sec_hits",
            db.sql("""
            WITH mapped AS (
                SELECT a.*, u.cik FROM audit_paths a
                ASOF LEFT JOIN lab.universe u
                ON a.ticker=u.ticker AND a.date>=u.snapshot_date
                WHERE label_end <= DATE '2026-10-08'
            ), filings AS (
                SELECT DISTINCT cik, filed FROM lab.filing_calendar WHERE form IN ('10-K','10-Q')
            )
            SELECT filing_regime, count(*) AS n, count(m.cik) AS mapped_n,
                   countif(f.filed<=m.label_end) AS hits, countif(f.filed<=m.label_end)/count(m.cik) AS filing_rate,
                   avg(em_ok::int) AS em, avg(terminal_ok::int)-avg(path_ok::int) AS gap
            FROM mapped m ASOF LEFT JOIN filings f
            ON m.cik=f.cik AND m.date<f.filed
            GROUP BY 1 ORDER BY 1
        """).df(),
        )
        # 每次重采样整日横截面，保留原有行权重。区间以已拟合预测为条件。
        daily = db.sql("""
            SELECT count(*), sum(terminal_ok::int-path_ok::int), sum(em_ok::int)
            FROM audit_paths GROUP BY date ORDER BY date
        """).fetchnumpy()
        x = np.column_stack(list(daily.values()))
        rng = np.random.default_rng(1)
        grid = str(HERE / "raw_features.parquet").replace("'", "''")
        db.execute(f"""CREATE TEMP VIEW grid_days AS SELECT date,median(n_obs_buckets) as med,
            max(n_obs_buckets) as max_buckets FROM read_parquet('{grid}')
            WHERE date between '2023-07-03' and '2026-10-08' GROUP BY date""")
        report(
            "sparse_days",
            db.sql("select * from grid_days where med<70 order by date").df(),
        )
        report(
            "clean_grid",
            db.sql("""
            WITH q AS (select a.ticker,a.date,min(g.med) as worst from audit_paths a
             join grid_days g on a.date<g.date and g.date<=a.label_end group by a.ticker,a.date)
            select threshold,count(*) as n,avg(terminal_ok::int) as terminal,avg(path_ok::int) as path,
              avg(em_ok::int) as em,avg(em_ok::int) filter(filing_regime=2) as em_due
            from audit_paths join q using(ticker,date) cross join (values (0),(42),(70),(78)) t(threshold)
            where worst>=threshold group by 1 order by 1""").df(),
        )
        ci = []
        for block in (5, 21, 63):
            n = len(x)
            starts = rng.integers(n, size=(2000, (n + block - 1) // block))
            idx = (starts[:, :, None] + np.arange(block)).reshape(2000, -1)[:, :n] % n
            totals = x[idx].sum(axis=1)
            bounds = np.quantile(
                100 * totals[:, 1:] / totals[:, :1], [0.025, 0.975], axis=0
            )
            ci.append(
                {
                    "block": block,
                    "gap_low": bounds[0, 0],
                    "gap_high": bounds[1, 0],
                    "em_low": bounds[0, 1],
                    "em_high": bounds[1, 1],
                }
            )
        import pandas as pd

        report("bootstrap", pd.DataFrame(ci))


if __name__ == "__main__":
    main()
