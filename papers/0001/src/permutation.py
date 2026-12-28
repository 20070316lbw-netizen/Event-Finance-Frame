"""对已生成的预测做日内随机重分配，检验风险预算分配与公司是否匹配。"""

import numpy as np
import pandas as pd

from event_finance_frame.metrics.interval import path_interval_score

from .data import save_table


def permutation_controls(con):
    d = con.sql("select * from exp2_key_intervals order by date,ticker").df()
    cuts = np.flatnonzero(d.date.ne(d.date.shift()))
    rng = np.random.default_rng(20261225)
    lower, upper = d.path_min_rx.to_numpy(), d.path_max_rx.to_numpy()
    rows = []
    for base, alt, draws in [
        ("m3_filing_ps", "m3_filing_em_ps", 999),
        ("m3_base_ps", "m3_filing_ps", 199),
    ]:
        lo = d[base + "_lower"].to_numpy()
        hi = d[base + "_upper"].to_numpy()
        width = hi - lo
        dl = (d[alt + "_lower"].to_numpy() - lo) / width
        du = (d[alt + "_upper"].to_numpy() - hi) / width

        def score(ix, lo=lo, hi=hi, dl=dl, du=du, width=width):
            left = lo + dl[ix] * width
            right = hi + du[ix] * width
            assert (right > left).all()
            return path_interval_score(lower, upper, left, right, alpha=0.1).mean()

        real = score(slice(None))
        base_loss = path_interval_score(lower, upper, lo, hi, alpha=0.1).mean()
        ids = np.arange(len(d))
        parts = np.split(ids, cuts[1:])
        for k in range(draws):
            for part in parts:
                rng.shuffle(part)
            rows.append(
                {
                    "base": base,
                    "alternative": alt,
                    "draw": k + 1,
                    "base_loss": base_loss,
                    "actual": real,
                    "permuted": score(ids),
                }
            )
    out = pd.DataFrame(rows)
    save_table(con, "allocation_draws", out)
    out["beats"] = out.permuted <= out.actual
    summary = (
        out.groupby(["base", "alternative"])
        .agg(
            draws=("draw", "size"),
            beats=("beats", "sum"),
            actual=("actual", "first"),
            base_loss=("base_loss", "first"),
            mean_perm=("permuted", "mean"),
        )
        .reset_index()
    )
    summary["p"] = (1 + summary.beats) / (1 + summary.draws)
    save_table(con, "allocation_permutation", summary)
