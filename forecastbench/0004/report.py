"""Compare the fixed preview or the complete panel, never mix partial dates."""

import numpy as np
import pandas as pd
from infer import NAMES, OUT

from event_finance_frame.pretrain.data import MarketData


def linear(df):
    # OLS on the last 20 daily log returns with intercept
    train = MarketData("dist/kaggle")
    test = MarketData("dist/kaggle", "test")
    x = np.column_stack((np.ones(len(train)), train.x[:, 182:202, 0]))
    beta = np.linalg.lstsq(x, train.samples["target"][:, 0], rcond=None)[0]
    keys = pd.MultiIndex.from_arrays(
        [test.samples["ticker"], pd.to_datetime(test.samples["date"])]
    )
    pred = pd.Series(beta[0] + test.x[:, 182:202, 0] @ beta[1:], index=keys)
    return pred.loc[pd.MultiIndex.from_frame(df[["ticker", "date"]])].to_numpy()


def report():
    files = sorted(OUT.glob("chunk_*.parquet"))
    full = len(files) == 101
    df = pd.concat(
        [pd.read_parquet(f) for f in (files if full else files[:1])], ignore_index=True
    )
    assert not df.duplicated(["date", "ticker"]).any()
    if full:
        assert len(df) == len(np.load("dist/kaggle/test.npy"))
    tag = "full" if full else "preview"
    print(
        tag,
        len(df),
        df.date.nunique(),
        df.date.min(),
        df.date.max(),
        (df.ret > 0).mean(),
    )
    df["ols"] = linear(df)
    result = {}
    nav = {}
    for name in (*NAMES, "mom20", "ols"):
        s = df[name + "_q50"] if name in NAMES else df[name]
        rank = s.groupby(df.date).rank()
        ic = rank.groupby(df.date).corr(df.ret.groupby(df.date).rank())
        groups = (5 * (rank - 1) // df.groupby("date").ret.transform("size")).astype(
            int
        )
        q = np.expm1(df.ret / 100).groupby([df.date, groups]).mean().unstack() * 100
        # Five-day non-overlapping cohorts at signal close, before costs
        nav[name] = (1 + (q[4] - q[0]).iloc[:: 5 if full else 1] / 100).cumprod()
        row = {
            "IC": ic.mean(),
            "ICIR": ic.mean() / ic.std(),
            "direction": ((s > 0) == (df.ret > 0)).mean(),
            "spread": (q[4] - q[0]).mean(),
        }
        row.update({f"Q{i + 1}": q[i].mean() for i in range(5)})
        if name in NAMES:
            p = df.filter(like=name + "_").rename(
                columns=lambda k, prefix=name + "_": k.removeprefix(prefix)
            )
            row.update(
                coverage=df.ret.between(p.q05, p.q95).mean(),
                width=(p.q95 - p.q05).mean(),
                vol_mae=(p.vol - df.vol).abs().mean(),
                path_coverage=((p.low <= df.low) & (p.high >= df.high)).mean(),
            )
        result[name] = row
    pd.DataFrame(nav).to_csv(OUT / f"{tag}_nav.csv")
    table = pd.DataFrame(result).T
    print(table.round(5).to_string())
    table.to_csv(OUT / f"{tag}.csv")


if __name__ == "__main__":
    report()
