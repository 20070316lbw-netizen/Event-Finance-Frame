"""固定预测，在新旧申报快照上验证时钟，并剔除依赖补录信息的预测。"""

import duckdb
import pandas as pd

from event_finance_frame.factors.filing import FILING_FEATURES, FilingFactor

from . import FILING_CUTOFF, LAB_DB, PAPER_DIR, RESULTS_DB, TABLES_DIR


def audit(results=RESULTS_DB):
    with duckdb.connect(str(results), read_only=True) as db:
        d = db.execute(
            """select k.ticker,k.date,k.label_end,k.filing_regime,
          actual between m3_base_term_lower and m3_base_term_upper as terminal_ok,
          k.path_min_rx>=m3_base_term_lower and k.path_max_rx<=m3_base_term_upper as base_ok,
          k.path_min_rx>=m3_filing_em_ps_lower and k.path_max_rx<=m3_filing_em_ps_upper as em_ok,
          p.total_vol_5d from exp2_key_intervals k join complete_panel p using(date,ticker)
          where label_end<=? order by date,ticker""",
            [FILING_CUTOFF],
        ).df()
    with duckdb.connect(str(LAB_DB), read_only=True) as db:
        uni = db.sql(
            "select snapshot_date,ticker,cast(cik as varchar) cik from universe"
        ).df()
        old = db.sql(
            "select cast(cik as varchar) cik,filed,form,report_date from filing_calendar where form in ('10-Q','10-K')"
        ).df()
    facts = pd.read_parquet(PAPER_DIR / "companyfacts_dates.parquet")
    added = facts[
        facts.folder & ~facts.lab & facts.filed.between("2023-07-03", FILING_CUTOFF)
    ][["cik", "form", "filed"]].copy()
    added["cik"] = added.cik.map({int(c): c for c in uni.cik.dropna()})
    added["filed"] = pd.to_datetime(added.filed)
    added["report_date"] = pd.NaT
    new = pd.concat([old, added.dropna(subset=["cik"])], ignore_index=True)

    def recompute(filings):
        factor = FilingFactor(d[["ticker", "date"]], uni, filings, strict=True)
        factor.init_filing()
        return factor.cycle_features(vol_w=d.total_vol_5d)

    before, after = recompute(old), recompute(new)
    assert (before.filing_regime == d.filing_regime).all()
    changed = (before[FILING_FEATURES] != after[FILING_FEATURES]).any(axis=1)
    rows = []
    for label, group, mask, filings in [
        ("original", before.filing_regime, ~changed | changed, old),
        ("updated_dates_only", before.filing_regime, ~changed | changed, new),
        ("reclassified", after.filing_regime, ~changed | changed, new),
        ("unchanged_features", before.filing_regime, ~changed, old),
    ]:
        inp = d.loc[mask].assign(state=group[mask])
        with duckdb.connect() as db:
            db.register("inp", inp)
            db.register("uni", uni)
            db.register("filings", filings)
            r = db.sql("""with m as (select i.*,u.cik from inp i asof left join uni u
                on i.ticker=u.ticker and i.date>=u.snapshot_date)
                select state,count(*) n,count(m.cik) mapped,countif(f.filed<=m.label_end) hits,
                    avg(terminal_ok::int) terminal,avg(base_ok::int) path,avg(em_ok::int) em
                from m asof left join filings f on m.cik=f.cik and m.date<f.filed
                group by rollup(state) order by state""").df()
        r["version"] = label
        r["changed_features"] = changed.sum()
        r["changed_regime"] = (before.filing_regime != after.filing_regime).sum()
        rows.append(r)
    frame = pd.concat(rows, ignore_index=True)
    frame.to_csv(TABLES_DIR / "calendar_revision.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    audit()
