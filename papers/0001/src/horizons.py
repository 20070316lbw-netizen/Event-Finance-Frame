"""从未按未来完整性筛选的行情面板独立构造各期限标签。"""

import duckdb
import numpy as np
import pandas as pd

from event_finance_frame.conformal import ConformalCalibrator
from event_finance_frame.labels.horizon import HorizonLabel

from . import (
    EVAL_START,
    F_BASE,
    F_DAILY,
    F_FULL,
    FILING_CUTOFF,
    FILING_FEATURES,
    MINUTE_DB,
    PAPER_DIR,
)
from .models import fit_predict_expanding
from .stats import eval_terminal_metrics, pairwise_dm_row

DAILY = [c for c in F_DAILY if not c.startswith("market_intraday")]
FEATURES = {
    "Daily": DAILY,
    "DailyMarketHF": F_DAILY,
    "Base": F_BASE,
    "DailyClock": DAILY + list(FILING_FEATURES)[:-3],
    "Filing": F_FULL,
    "BaseClock": F_BASE + list(FILING_FEATURES)[:-3],
}
PAIRS = [
    ("DailyMarketHF", "Daily"),
    ("Base", "DailyMarketHF"),
    ("Base", "Daily"),
    ("DailyClock", "Daily"),
    ("BaseClock", "Base"),
    ("Filing", "Base"),
    ("Filing", "BaseClock"),
]


def raw_panel():
    f = PAPER_DIR / "raw_features.parquet"
    if not f.exists():
        from build_panel import build_data

        build_data(before_labels=True, tracked_benchmark=True).to_parquet(f)
    return pd.read_parquet(f).sort_values(["ticker", "date"]).reset_index(drop=True)


def horizon_panels(horizons):
    raw = raw_panel()
    hl = HorizonLabel(raw)
    # 先构造标签，再按预测时点的成分资格和特征筛选。
    origins = raw[["date", "ticker"]].reset_index()
    with duckdb.connect(str(MINUTE_DB), read_only=True) as db:
        db.register("origins", origins)
        member = db.sql("""select o.index from origins o semi join membership_spells s
          on o.ticker=s.ticker and o.date between s.spell_start and s.spell_end""").df()
    eligible = raw.index.isin(member["index"]) & raw[F_FULL].notna().all(axis=1)
    for h in horizons:
        end = hl.label_end(h)
        y = hl.future_log_return("rx_daily", h)
        mask = eligible & end.le(pd.Timestamp(FILING_CUTOFF)) & y.notna()
        d = raw.loc[mask].copy()
        d["label_end_date"] = end[mask]
        d["target"] = y[mask]
        d["path_min_rx"] = d["path_max_rx"] = np.nan
        d = d.sort_values(["date", "ticker"]).reset_index(drop=True)
        yield h, d


def run_horizons():
    rows, tests = [], []
    for h, d in horizon_panels([1, 5, 10, 21]):
        losses = {}
        for name, cols in FEATURES.items():
            print(h, name, len(d), flush=True)
            oof = fit_predict_expanding(
                d,
                ["B5_Base"],
                target_col="target",
                horizon=h,
                feature_override={"B5_Base": cols},
            )
            cal = ConformalCalibrator(oof, alpha=0.1, window_days=63)
            pred = pd.concat(
                [cal.data, cal.norm_cqr(mode="pooled", prefix="pool")], axis=1
            )
            ev = pred[pred.date >= pd.Timestamp(EVAL_START)].reset_index(drop=True)
            met, losses[name] = eval_terminal_metrics(
                ev, "pool_lower", "pool_upper", alpha=0.1
            )
            rows.append(
                dict(
                    horizon=h,
                    model=name,
                    features=len(cols),
                    last_origin=ev.date.max(),
                    last_end=ev.label_end.max(),
                    **met,
                )
            )
        for a, b in PAIRS:
            test = pairwise_dm_row(
                ev, losses[a], losses[b], label=f"{a} vs {b}", max_lag=h
            )
            tests.append(
                dict(
                    horizon=h,
                    gain_pct=100 * (1 - losses[a].mean() / losses[b].mean()),
                    **test,
                )
            )

    return pd.DataFrame(rows), pd.DataFrame(tests)


def hybrid_check():
    """在最长预测期保持混合架构固定，单独检验申报变量块。"""
    h, d = next(horizon_panels([21]))
    pairs = fit_predict_expanding(
        d, ["M3_Base", "M3_Filing"], target_col="target", horizon=h
    )
    losses = {}
    for name, sub in pairs.groupby("model"):
        cal = ConformalCalibrator(sub.reset_index(drop=True), alpha=0.1, window_days=63)
        pred = pd.concat([cal.data, cal.norm_cqr(mode="pooled", prefix="pool")], axis=1)
        ev = pred[pred.date >= pd.Timestamp(EVAL_START)].reset_index(drop=True)
        _, losses[name] = eval_terminal_metrics(
            ev, "pool_lower", "pool_upper", alpha=0.1
        )
    a, b = losses["M3_Filing"], losses["M3_Base"]
    test = pairwise_dm_row(ev, a, b, label="M3_Filing vs M3_Base", max_lag=h)
    return pd.DataFrame(
        [
            {
                "horizon": h,
                "n": len(a),
                "base_is": b.mean(),
                "filing_is": a.mean(),
                "gain_pct": 100 * (1 - a.mean() / b.mean()),
                **test,
            }
        ]
    )


if __name__ == "__main__":
    summary, comparisons = run_horizons()
    print(summary.to_string(index=False))
    print(comparisons.to_string(index=False))
