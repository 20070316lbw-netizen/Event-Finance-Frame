"""固定预测，用逐格历史成分均值重算超额路径，单独衡量市场基准选择的影响。"""

import numpy as np
import pandas as pd

from .data import save_table
from .exp_3_first_passage_survival import _build_eval_path_bars


def run_benchmark(con):
    d = con.sql("""select k.*,p.day_idx from exp2_key_intervals k join complete_panel p
        using(ticker,date) order by date,ticker""").df()
    bars = _build_eval_path_bars(pit_benchmark=True)
    bars = bars.sort_values(["ticker", "day_idx", "step"])
    days = pd.MultiIndex.from_frame(bars.iloc[::79][["ticker", "day_idx"]])
    ix = days.get_indexer(pd.MultiIndex.from_arrays([d.ticker, d.day_idx + 1]))
    assert (ix >= 0).all() and days.take(ix + 4).equals(
        pd.MultiIndex.from_arrays([d.ticker, d.day_idx + 5])
    )
    rx = bars.rx.to_numpy(dtype=float)
    del bars
    pieces = []
    for i in range(0, len(ix), 3000):
        x = np.cumsum(rx[ix[i : i + 3000, None] * 79 + np.arange(395)], axis=1)
        pieces.append(np.column_stack([x.min(1), x.max(1), x[:, -1]]))
    data = np.vstack(pieces)
    rows = []
    for name, (mi, ma, y) in [
        ("tracked", (d.path_min_rx, d.path_max_rx, d.actual)),
        ("PIT", data.T),
    ]:
        for model in ["m3_base_term", "m3_filing_em_ps", "m3_filing_em_asym"]:
            lo, hi = d[model + "_lower"], d[model + "_upper"]
            path = (mi >= lo) & (ma <= hi)
            rows.append(
                {
                    "benchmark": name,
                    "model": model,
                    "n": len(d),
                    "terminal": ((y >= lo) & (y <= hi)).mean(),
                    "path": path.mean(),
                    "due": path[d.filing_regime.eq(2)].mean(),
                }
            )
    save_table(con, "benchmark_sensitivity", pd.DataFrame(rows))
