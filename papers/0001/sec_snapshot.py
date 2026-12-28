"""可选。只读本地 submissions.zip，对照截止样本，绝不覆盖原申报库。"""

import json
import re
from pathlib import Path
from zipfile import ZipFile

import duckdb
import pandas as pd

from src import FILING_CUTOFF, LAB_DB, RESULTS_DB, TABLES_DIR


def events(archive, ciks):
    """兼容主 CIK 文件与历史分片。只收集定期申报与含 2.02 的 8-K。"""
    with ZipFile(archive) as z:
        for name in z.namelist():
            m = re.fullmatch(r"CIK(\d+)(?:-submissions-\d+)?\.json", Path(name).name)
            if not m or int(m[1]) not in ciks:
                continue
            doc = json.loads(z.read(name))
            f = doc["filings"]["recent"] if "filings" in doc else doc
            for i, form in enumerate(f["form"]):
                items = (f["items"][i] or "") if "items" in f else ""
                if form not in ("10-Q", "10-K") and not (
                    form == "8-K" and "2.02" in re.split(r"[,;\s]+", items)
                ):
                    continue
                yield (
                    int(m[1]),
                    f["accessionNumber"][i],
                    form,
                    f["filingDate"][i],
                    f["acceptanceDateTime"][i] if "acceptanceDateTime" in f else None,
                )


def main():
    source = LAB_DB.parent / "submissions.zip"
    with duckdb.connect(str(RESULTS_DB), read_only=True) as db:
        db.execute(f"""ATTACH '{str(LAB_DB).replace("'", "''")}' AS lab (READ_ONLY)""")
        panel = db.sql("""select k.ticker,k.date,k.label_end,k.filing_regime,try_cast(u.cik as bigint) as cik
                from exp2_key_intervals k asof left join lab.universe u
                on k.ticker=u.ticker and k.date>=u.snapshot_date""").df()
        assert panel.label_end.max() <= pd.Timestamp(FILING_CUTOFF)
        filings = pd.DataFrame(
            events(source, set(panel.cik.dropna())),
            columns=["cik", "accession", "form", "filed", "accepted"],
        )
        if filings.empty:
            raise ValueError("没有匹配的申报记录，请核对 ZIP 与 CIK")
        filings = filings.drop_duplicates(["cik", "accession"])
        filings["filed"] = pd.to_datetime(filings.filed)
        filings = filings.loc[filings.filed <= pd.Timestamp(FILING_CUTOFF)].copy()
        filings["accepted_utc"] = pd.to_datetime(
            filings.accepted, utc=True, errors="coerce", format="mixed"
        )
        filings["kind"] = filings.form.map(
            {"8-K": "8K_2.02", "10-K": "periodic", "10-Q": "periodic"}
        )
        filings.to_parquet(TABLES_DIR.parent / "sec_snapshot.parquet", index=False)
        out = db.sql("""with groups as (select distinct kind from filings),
        targets as (select * from panel cross join groups where cik is not null)
        select t.kind,t.filing_regime,count(*) as mapped_n,countif(f.filed<=t.label_end) as hits,
               countif(f.filed<=t.label_end)/count(*) as rate
        from targets t asof left join filings f on t.cik=f.cik and t.kind=f.kind and t.date<f.filed
        group by 1,2 order by 1,2""").df()
        out.to_csv(TABLES_DIR / "sec_snapshot_validation.csv", index=False)
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
