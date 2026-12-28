"""在编辑器内选择单例, 先运行 python -m src.path_lab 生成固定预测对照"""

import duckdb
import pandas as pd
from src.path_lab import LAB_DB, MINUTE_DB, OUT, RESULTS_DB, WINDOW_DAYS

from event_finance_frame.metrics.path import monitor_path

TICKER = "AAPL"
DATE = "2026-06-23"
MODEL = "M3_Filing"
METHOD = "term"  # term, ps, em_ps, em_asym 或 group_term, pool_sym, group_sym
MINUTES = 5
REPLAY = True


def _lookup(ticker, date, model, method):
    with duckdb.connect(str(RESULTS_DB), read_only=True) as c:
        row = (
            c.execute(
                """select r.*, k.* exclude(ticker,date,actual,label_end,filing_regime,path_min_rx,path_max_rx)
            from exp1_oof_h5 r join exp2_key_intervals k using(ticker,date)
            where r.ticker=? and r.date=? and r.model=?""",
                [ticker, date, model],
            )
            .df()
            .iloc[0]
        )
        history = c.execute(
            """select * from exp1_oof_h5 where model=? and label_end<?
            qualify dense_rank() over(order by label_end desc)<=?
            order by label_end,ticker""",
            [model, date, WINDOW_DAYS],
        ).df()
    prefix = model.lower() + "_" + method
    if method in ("group_term", "pool_sym", "group_sym"):
        if model != "M3_Filing":
            raise ValueError("补算边界仅适用于 M3_Filing")
        prefix = method
        extra = pd.read_parquet(
            OUT / "intervals.parquet",
            filters=[("date", "==", pd.Timestamp(date)), ("ticker", "==", ticker)],
        )
        for side in ["_lower", "_upper"]:
            row[prefix + side] = extra[prefix + side].iloc[0]
    same = history.filing_regime == row.filing_regime
    if method.startswith(("em_", "group_")) and same.sum() >= 100:
        history = history[same]
    return row, history, row[prefix + "_lower"], row[prefix + "_upper"]


def _bars(row):
    from event_finance_frame.factors.intraday import IntradayFactor

    start, end = row.date, row.label_end
    with duckdb.connect(str(LAB_DB), read_only=True) as c:
        cal = c.execute(
            "select date from market_calendar where is_open and date between ? and ? order by date",
            [start, end],
        ).df()
        daily = c.execute(
            "select date,ticker,open,high,low,close,adj_close from prices where date between ? and ?",
            [start, end],
        ).df()
    with duckdb.connect(str(MINUTE_DB), read_only=True) as c:
        mins = c.sql(
            "select datetime,ticker,open,high,low,close from bars_1m where datetime>=? and datetime<?",
            params=[start, end + pd.Timedelta(days=1)],
        ).to_arrow_table()
    bars = IntradayFactor(daily, mins, cal).init_path_bars()
    path = (
        bars[(bars.ticker == row.ticker) & (bars.day_idx > 1)]
        .sort_values(["day_idx", "step"])
        .copy()
    )
    path.index = pd.RangeIndex(1, 396, name="path_step")
    path["cum_rx"] = path.rx.astype(float).cumsum()
    path["date"] = path.day_idx.map(dict(enumerate(cal.date, 1)))
    gaps = cal.date.diff().dt.days
    path["gap_days"] = path.day_idx.map(dict(enumerate(gaps, 1))).where(
        path.step == 0, 0
    )
    return path


if __name__ == "__main__":
    row, history, lo, hi = _lookup(TICKER, DATE, MODEL, METHOD)
    print(
        row[["raw_lower", "raw_median", "raw_upper", "actual"]],
        lo,
        hi,
        len(history),
        history.label_end.max(),
    )
    if REPLAY:
        path = _bars(row)
        sampled, stats = monitor_path(path, lo, hi, MINUTES)
        print(stats, path.cum_rx.idxmin(), path.cum_rx.min(), path.cum_rx.iloc[-1])
