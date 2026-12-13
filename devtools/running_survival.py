"""devtools 里跑一遍生存分析

用法(在项目根目录):
    uv run python devtools/running_survival.py
"""

from __future__ import annotations

from pathlib import Path

from event_finance_frame.config import DUCKDB_PATH
from event_finance_frame.db import get_duckdb
from event_finance_frame.survival.simple_survive import (
    GRACE_DAYS,
    build_survival_table,
    check_identity,
    fit_survival,
    load_filing_span,
    plot_survival,
    survival_at,
)


def main(
    db_path: str | Path = DUCKDB_PATH,
    grace_days: int = GRACE_DAYS,
    out_path: str | Path = "km_demo.png",
) -> None:
    with get_duckdb(db_path, read_only=True) as con:
        span = load_filing_span(con)

    table = build_survival_table(span, grace_days=grace_days)
    print(
        f"数据区间: {table.attrs['data_start'].date()} ~ {table.attrs['data_end'].date()}"
    )
    print(
        f"新进入公司: {len(table)}, 停止披露: {table['event'].sum()}, 删失: {(1 - table['event']).sum()}"
    )

    kmf, naf = fit_survival(table)
    print(f"中位生存时间(年): {kmf.median_survival_time_}")
    for t, s in survival_at(kmf, [1, 3, 5, 8]).items():
        print(f"  S({t}) = {s:.3f}")
    s3, e3 = check_identity(kmf, naf, 3)
    print(f"验证: S(3)={s3:.3f}, exp(-H(3))={e3:.3f}")

    # 敏感性: GRACE_DAYS 换几个值, 结论稳不稳
    print("\nGRACE_DAYS 敏感性:")
    for g in (120, 200, 365):
        tb = build_survival_table(span, grace_days=g)
        k, _ = fit_survival(tb)
        print(
            f"  grace={g:>3}: 事件 {int(tb['event'].sum()):>5} / {len(tb):>5}, S(3)={float(k.predict(3)):.3f}"
        )

    plot_survival(kmf, naf, str(out_path))
    print(f"\n图已保存: {out_path}")


if __name__ == "__main__":
    main()
