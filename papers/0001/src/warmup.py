"""21 日初训后按季度扩展, 独立比较 21 日滚动校准与冷启动后扩至 63 日"""

import duckdb
import pandas as pd

from event_finance_frame.conformal import ConformalCalibrator
from src import ALPHA, PAPER_DIR, RESULTS_DB, WARMUP_START, WINDOW_DAYS
from src.models import fit_predict_expanding
from src.path_lab import KEY, _audit, _summary

OUT = PAPER_DIR / "exploration" / "002_warmup"


def _predict(c, start):
    # 从原版首次季度重训起, 扩展训练集完全相同
    panel = c.execute(
        "select * from complete_panel where date<? order by date,ticker", [WARMUP_START]
    ).df()
    assert panel.loc[panel.label_end_date < start, "date"].nunique() == 21
    early = fit_predict_expanding(
        panel, model_names=["M3_Filing"], min_start=str(start.date())
    )
    old = c.sql(
        "select * from exp1_oof_h5 where model='M3_Filing' order by date,ticker"
    ).df()
    return pd.concat([early, old], ignore_index=True)


def _run():
    OUT.mkdir(exist_ok=True, parents=True)
    with duckdb.connect(str(RESULTS_DB), read_only=True) as c:
        dates = _audit(c).set_index("plan")
        print(dates.to_string())
        dates.to_csv(OUT / "dates.csv")
        raw = _predict(c, dates.loc["D", "prediction"])
        ref = c.sql("select * from exp2_key_intervals order by date,ticker").df()
    raw.to_parquet(OUT / "oof.parquet", index=False)
    _evaluate(raw, dates, ref)


def _evaluate(raw, dates, ref):
    start = dates.loc["D", "score"]
    full = dates.loc["D", "full_window"]
    original = dates.loc["A", "score"]
    rows = []

    def report(df, window, period, methods):
        rows.append(_summary(df, methods).assign(window=window, period=period))

    report(ref, "original", "common", ["m3_filing_term", "m3_filing_em_ps"])
    for window in [21, WINDOW_DAYS]:
        cal = ConformalCalibrator(raw, alpha=ALPHA, window_days=window)
        df = pd.concat(
            [
                cal.data,
                cal.norm_cqr(prefix="term"),
                cal.path_supremum(
                    group_col="filing_regime", min_group_size=100, prefix="em_ps"
                ),
            ],
            axis=1,
        )
        df = df[df.date >= start].copy()
        assert (
            not df.duplicated(KEY).any() and len(df) == dates.loc["D", "eligible_paths"]
        )
        common = df[df.date >= original]
        pd.testing.assert_frame_equal(
            common[KEY].reset_index(drop=True), ref[KEY], check_dtype=False
        )
        for period, part in [
            ("cold", df[df.date < full]),
            ("early", df[df.date < original]),
            ("common", common),
            ("all", df),
        ]:
            report(part, window, period, ["term", "em_ps"])
        df.to_parquet(OUT / f"intervals_{window}.parquet", index=False)
    summary = pd.concat(rows, ignore_index=True)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(
        summary[summary.group == "All"][
            [
                "window",
                "period",
                "method",
                "n",
                "terminal",
                "path",
                "width",
                "path_score",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    _run()
