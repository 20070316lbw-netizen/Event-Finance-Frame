"""独立回放 H5 预测与校准, 原数据库仅供读取"""

import subprocess

import duckdb
import pandas as pd

from event_finance_frame.conformal import ConformalCalibrator
from src import (
    ALPHA,
    EVAL_START,
    LAB_DB,
    MINUTE_DB,
    PAPER_0001_DB,
    PAPER_DIR,
    REGIME_NAMES,
    RESULTS_DB,
    WARMUP_START,
    WINDOW_DAYS,
)

KEY = ["date", "ticker"]
OUT = PAPER_DIR / "exploration" / "001_fixed_oof"


def _snapshot():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "snapshot.txt").open("w") as f:
        for args in [["rev-parse", "HEAD"], ["status", "--short", "-uall"]]:
            subprocess.run(
                ["git", *args], cwd=PAPER_DIR.parents[1], stdout=f, check=True
            )
        print("model,date,ticker", WARMUP_START, EVAL_START, ALPHA, WINDOW_DAYS, file=f)
        for db in [RESULTS_DB, PAPER_0001_DB, LAB_DB, MINUTE_DB]:
            with duckdb.connect(str(db), read_only=True) as c:
                print(
                    db.name,
                    db.stat().st_size,
                    db.stat().st_mtime_ns,
                    len(c.sql("show tables").fetchall()),
                    file=f,
                )


def _audit(c, cold_days=20):
    days = c.sql("""select date, max(label_end_date) as settled, count(*) as paths
                  from complete_panel group by date order by date""").df()
    dates = days.date

    def ready(start, n):
        ends = days.loc[dates >= start, "settled"].sort_values()
        return dates[dates > ends.iloc[n - 1]].min()

    short = ready(dates.min(), WINDOW_DAYS)
    rows = []
    for plan, start, n in [
        ("A", pd.Timestamp(WARMUP_START), 1),
        ("B", short, WINDOW_DAYS),
        ("C", short, cold_days),
        ("D", ready(dates.min(), 21), 21),
    ]:
        first = dates[dates >= start].min()
        fit = start if plan == "A" else first
        score = (
            max(ready(first, n), pd.Timestamp(EVAL_START))
            if plan == "A"
            else ready(first, n)
        )
        score = dates[dates >= score].min()
        rows.append(
            {
                "plan": plan,
                "panel_start": dates.min(),
                "fit_cutoff": fit,
                "train_days": (days.settled < fit).sum(),
                "prediction": first,
                "first_calibration": ready(first, 1),
                "full_window": ready(first, WINDOW_DAYS),
                "score": score,
                "available_days": ((dates >= first) & (days.settled < score)).sum(),
                "score_settled": days.loc[dates == score, "settled"].iloc[0],
                "eligible_paths": days.loc[dates >= score, "paths"].sum(),
            }
        )
    return pd.DataFrame(rows)


def _intervals(c, model):
    raw = c.execute(
        "select * from exp1_oof_h5 where model=? order by date,ticker", [model]
    ).df()
    cal = ConformalCalibrator(raw, alpha=ALPHA, window_days=WINDOW_DAYS)
    group = {"group_col": "filing_regime", "min_group_size": 100}
    parts = [cal.data, cal.norm_cqr(prefix="group_term", **group)]
    for name, kw in [("pool_sym", {}), ("group_sym", group)]:
        parts.append(
            cal.path_supremum(min_col="actual", max_col="actual", prefix=name, **kw)
        )
    computed = pd.concat(parts, axis=1).set_index(KEY)
    computed = computed.loc[
        computed.index.get_level_values("date") >= pd.Timestamp(EVAL_START)
    ].sort_index()
    old = (
        c.sql("""select * from exp2_key_intervals order by date,ticker""")
        .df()
        .set_index(KEY)
    )
    assert computed.index.is_unique and old.index.is_unique
    pd.testing.assert_index_equal(computed.index, old.index)
    for name in ["actual", "path_min_rx", "path_max_rx", "filing_regime"]:
        pd.testing.assert_series_equal(computed[name], old[name], check_dtype=False)
    return computed.join(old.filter(regex="^" + model.lower() + "_")).reset_index()


def _summary(df, methods):
    rows = []
    for method in methods:
        lo, hi = df[method + "_lower"], df[method + "_upper"]
        assert (lo <= hi).all()
        down = lo - df.path_min_rx
        up = df.path_max_rx - hi
        terminal = df.actual.between(lo, hi)
        path = (down <= 0) & (up <= 0)
        metrics = pd.DataFrame(
            {
                "terminal": terminal,
                "path": path,
                "returned": terminal & ~path,
                "width": hi - lo,
                "lower_hit": down > 0,
                "upper_hit": up > 0,
                "winkler": hi
                - lo
                + 2
                / ALPHA
                * ((lo - df.actual).clip(lower=0) + (df.actual - hi).clip(lower=0)),
                "path_score": hi
                - lo
                + 2 / ALPHA * (down.clip(lower=0) + up.clip(lower=0)),
            }
        )
        for group, m in [("All", metrics), *metrics.groupby(df.filing_regime)]:
            rows.append(
                dict(
                    method=method,
                    group=REGIME_NAMES.get(group, group),
                    n=len(m),
                    returned_n=m.returned.sum(),
                    **m.mean(),
                )
            )
    return pd.DataFrame(rows)


def _run():
    _snapshot()
    with duckdb.connect(str(RESULTS_DB), read_only=True) as c:
        audit = _audit(c)
        audit.to_csv(OUT / "dates.csv", index=False)
        print(audit.to_string(index=False))
        old = c.table("exp2_key_intervals").df()
        print(
            old.date.min(),
            old.date.max(),
            old.date.nunique(),
            old.ticker.nunique(),
            len(old),
            old.label_end.max(),
        )
        base = _summary(old, ["m3_base_term"])
        df = _intervals(c, "M3_Filing")
        methods = [
            "m3_filing_term",
            "group_term",
            "m3_filing_ps",
            "m3_filing_em_ps",
            "pool_sym",
            "group_sym",
        ]
        results = pd.concat([base, _summary(df, methods)])
        print(results.query("group in ['All','Event_Due']").to_string(index=False))
        results.to_csv(OUT / "summary.csv", index=False)
        apple = df[(df.ticker == "AAPL") & (df.date == pd.Timestamp("2026-06-23"))]
        assert len(apple) == 1
        apple.to_csv(OUT / "apple.csv", index=False)
        df.to_parquet(OUT / "intervals.parquet", index=False)


if __name__ == "__main__":
    _run()
