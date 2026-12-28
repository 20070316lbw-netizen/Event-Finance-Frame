"""比较历史 ZIP 与新快照的申报日覆盖。新数据仅供事后核验。"""

import json
from zipfile import ZipFile

import duckdb
import pandas as pd

from src import COMPANYFACTS_ZIP, FILING_CUTOFF, LAB_DB, TABLES_DIR


def dates(data):
    doc = json.loads(data)
    return {
        (r["form"], r["filed"])
        for tax in doc["facts"].values()
        for c in tax.values()
        for unit in c["units"].values()
        for r in unit
        if r.get("form") in ("10-K", "10-Q") and r.get("filed", "") >= "2011-01-01"
    }


def main():
    folder = COMPANYFACTS_ZIP.with_suffix("")
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    with duckdb.connect(str(LAB_DB), read_only=True) as db:
        ciks = (
            db.sql("""select distinct cast(cik as bigint) cik from universe
                     where snapshot_date>='2013-01-01' and cik is not null""")
            .df()
            .cik
        )
        hist = set(
            db.sql("""select distinct cast(cik as bigint) cik from universe
                     where snapshot_date between '2013-01-01' and '2022-01-15' and cik is not null""")
            .df()
            .cik
        )
        lab = set(
            db.sql("""select distinct cast(cik as bigint),form,strftime(filed,'%Y-%m-%d')
                 from filing_calendar where form in ('10-Q','10-K') and filed>='2023-07-03'""").fetchall()
        )
    rows = []
    with ZipFile(COMPANYFACTS_ZIP) as z:
        names = set(z.namelist())
        for cik in sorted(ciks):
            name = f"CIK{cik:010d}.json"
            f = folder / name
            old = dates(z.read(name)) if name in names else set()
            current = dates(f.read_bytes()) if f.exists() else set()
            for form, day in old | current:
                rows.append(
                    (
                        cik,
                        form,
                        day,
                        (form, day) in old,
                        (form, day) in current,
                        (cik, form, day) in lab,
                        cik in hist,
                    )
                )
    data = pd.DataFrame(
        rows, columns=["cik", "form", "filed", "zip", "folder", "lab", "historical_cik"]
    )
    data = data.sort_values(["cik", "filed", "form"])
    data.to_parquet(TABLES_DIR.parent / "companyfacts_dates.parquet", index=False)
    summary = []
    for label, mask in [
        ("history", data.historical_cik & (data.filed <= "2022-06-01")),
        ("evaluation", data.filed.between("2023-07-03", FILING_CUTOFF)),
        ("excluded_tail", data.filed.between("2026-10-09", "2026-11-24")),
    ]:
        d = data.loc[mask]
        summary.append(
            {
                "period": label,
                "zip_n": d.zip.sum(),
                "folder_n": d.folder.sum(),
                "only_folder": (d.folder & ~d.zip).sum(),
                "only_zip": (d.zip & ~d.folder).sum(),
                "folder_not_lab": (d.folder & ~d.lab).sum()
                if label == "evaluation"
                else None,
                "last_folder_day": d.loc[d.folder, "filed"].max(),
            }
        )
    out = pd.DataFrame(summary)
    out.to_csv(TABLES_DIR / "companyfacts_versions.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
