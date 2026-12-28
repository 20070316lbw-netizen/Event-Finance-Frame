"""事后配平的风险诊断。仅用于比较，不代表可实时交易的规则。"""

import numpy as np
import pandas as pd

from .data import save_table
from .exp_3_first_passage_survival import _build_eval_path_bars
from .horizons import raw_panel


def run_matched(con):
    d = con.sql("""select k.*, p.day_idx,p.market_vol_22d from exp2_key_intervals k
        join complete_panel p using(ticker,date) order by ticker,date""").df()
    assert len(d) == 378509
    raw = raw_panel()[["ticker", "day_idx", "n_obs_buckets"]]
    raw["short_day"] = raw.groupby("day_idx").n_obs_buckets.transform("median").lt(78)
    quality = con.sql("""select d.ticker,d.day_idx,count(*) as days,sum(n_obs_buckets) as observed,
      bool_or(short_day) as short_day from d join raw r on d.ticker=r.ticker
      and r.day_idx between d.day_idx+1 and d.day_idx+5 group by d.ticker,d.day_idx""").df()
    d = d.merge(quality, how="left", on=["ticker", "day_idx"], validate="1:1")
    assert d.days.eq(5).all()
    d["quality"] = np.select(
        [d.short_day, d.observed.eq(390)],
        ["market_median_below_78", "all_390"],
        default="missing_buckets",
    )
    d["vol"] = pd.qcut(d.market_vol_22d, 3, labels=["low", "middle", "high"])
    bars = _build_eval_path_bars().sort_values(["ticker", "day_idx", "step"])
    assert len(bars) % 79 == 0
    index = pd.MultiIndex.from_frame(bars.iloc[::79][["ticker", "day_idx"]])
    start = index.get_indexer(pd.MultiIndex.from_arrays([d.ticker, d.day_idx + 1]))
    assert (start >= 0).all() and index.take(start + 4).equals(
        pd.MultiIndex.from_arrays([d.ticker, d.day_idx + 5])
    )
    rx = bars.rx.to_numpy(dtype=float)
    del bars
    # 仅保留每条路径向下刷新低点的时刻，便于反复查询不同止损位的真实首触收益。
    row, values = [], []
    for i in range(0, len(d), 3000):
        paths = np.cumsum(rx[start[i : i + 3000, None] * 79 + np.arange(395)], axis=1)
        np.testing.assert_allclose(
            paths.min(1), d.path_min_rx.iloc[i : i + 3000], atol=1e-6
        )
        low = np.minimum.accumulate(paths, axis=1)
        r, c = np.where(np.diff(low, axis=1, prepend=np.inf) < 0)
        row.append(i + r)
        values.append(paths[r, c])
    r = np.concatenate(row)
    v = np.concatenate(values)
    y = d.actual.to_numpy()
    due = d.filing_regime.eq(2).to_numpy()
    quiet = d.filing_regime.eq(1).to_numpy()
    ref = "m3_filing_em_asym"
    target = (d[ref + "_upper"] - d[ref + "_lower"]).mean()
    target_rate = (d.path_min_rx <= d[ref + "_lower"]).mean()

    def es(x):
        return x[x <= np.quantile(x, 0.05)].mean()

    def simulate(lo):
        hits = np.flatnonzero(v <= lo[r])
        ids, first = np.unique(r[hits], return_index=True)
        stopped = y.copy()
        stopped[ids] = v[hits[first]] - 0.001
        return stopped

    target_es = es(simulate(d[ref + "_lower"].to_numpy()))
    rows, groups = [], []
    for model in [
        "b5_base_term",
        "m3_base_term",
        "m3_base_ps",
        "m3_filing_term",
        "m3_filing_ps",
        "m3_filing_em_ps",
        ref,
    ]:
        lower = d[model + "_lower"].to_numpy()
        upper = d[model + "_upper"].to_numpy()
        mid = (lower + upper) / 2
        half = (upper - lower) / 2
        rate_scale = np.quantile((mid - d.path_min_rx) / half, 1 - target_rate)
        scales = {
            "original": 1.0,
            "equal_width": target / (2 * half.mean()),
            "equal_stop_rate": rate_scale,
        }
        # 在明确的区间内搜索相同已实现 ES 的可比点，保留实际误差。
        left, right = 0.4, 2.5
        if (
            es(simulate(mid - left * half))
            >= target_es
            >= es(simulate(mid - right * half))
        ):
            for _ in range(14):
                x = (left + right) / 2
                if es(simulate(mid - x * half)) > target_es:
                    left = x
                else:
                    right = x
            scales["equal_ES5"] = (left + right) / 2
        for rule, scale in scales.items():
            lo, hi = mid - scale * half, mid + scale * half
            hit = d.path_min_rx.to_numpy() <= lo
            ok = ~hit & (d.path_max_rx.to_numpy() < hi)
            ret = simulate(lo)
            rows.append(
                {
                    "model": model,
                    "rule": rule,
                    "scale": scale,
                    "width": (hi - lo).mean(),
                    "path_cov": ok.mean(),
                    "stop": hit.mean(),
                    "due": hit[due].mean(),
                    "quiet": hit[quiet].mean(),
                    "false_stop": (hit & (y >= lo)).mean(),
                    "ES5": es(ret),
                    "ES_gap_bps": (es(ret) - target_es) * 1e4,
                    "net_bps": (ret - y).mean() * 1e4,
                }
            )
            if rule == "original":
                for col in ["quality", "vol", "filing_regime"]:
                    for key, ix in d.groupby(col, observed=True).indices.items():
                        groups.append(
                            {
                                "model": model,
                                "group": col,
                                "level": str(key),
                                "n": len(ix),
                                "observed": d.observed.to_numpy()[ix].mean(),
                                "path_cov": ok[ix].mean(),
                                "terminal_cov": (
                                    (y[ix] >= lo[ix]) & (y[ix] <= hi[ix])
                                ).mean(),
                            }
                        )
    save_table(con, "matched_risk", pd.DataFrame(rows))
    save_table(con, "grid_and_volatility", pd.DataFrame(groups))
