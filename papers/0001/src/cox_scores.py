"""按相同触界时间聚合 Efron 风险集，产生逐日的系数影响量。"""

import numpy as np
import pandas as pd


def daily_influence(fit, features, time, event, dates):
    x = features.to_numpy(dtype=float)
    w = np.exp((x - x.mean(axis=0)) @ fit.params_.to_numpy())
    event = np.asarray(event, dtype=bool)
    t, g = np.unique(time, return_inverse=True)
    n = len(t)

    def totals(a):
        return np.bincount(g, weights=a, minlength=n)

    def risk(a):
        return np.cumsum(totals(a)[::-1])[::-1]

    d = totals(event).astype(int)
    sw = risk(w)
    sx = np.column_stack([risk(w * col) for col in x.T])
    ew = totals(w * event)
    ex = np.column_stack([totals(w * event * col) for col in x.T])
    # 每个事件时间的分母项与事件个体的 Efron 折减项。
    a = np.zeros(n)
    b = np.zeros_like(sx)
    corr = np.zeros(n)
    corr_x = np.zeros_like(sx)
    center = np.zeros_like(sx)
    for k in np.flatnonzero(d):
        f = np.arange(d[k]) / d[k]
        den = sw[k] - f * ew[k]
        mu = (sx[k] - f[:, None] * ex[k]) / den[:, None]
        center[k] = mu.mean(axis=0)
        a[k] = (1 / den).sum()
        b[k] = (mu / den[:, None]).sum(axis=0)
        corr[k] = (f / den).sum()
        corr_x[k] = (mu * (f / den)[:, None]).sum(axis=0)
    scores = -w[:, None] * (x * a.cumsum()[g, None] - b.cumsum(axis=0)[g])
    scores[event] += (
        x[event]
        - center[g[event]]
        + w[event, None] * (x[event] * corr[g[event], None] - corr_x[g[event]])
    )
    delta = scores @ fit.variance_matrix_.to_numpy()
    return pd.DataFrame(delta).groupby(np.asarray(dates), sort=True).sum().to_numpy()


def hac_p(fit, features, time, event, dates, lag):
    from scipy.stats import norm

    data = daily_influence(fit, features, time, event, dates)
    v = data.T @ data
    for j in range(1, lag + 1):
        cross = data[j:].T @ data[:-j]
        v += (1 - j / (lag + 1)) * (cross + cross.T)
    return 2 * norm.sf(
        np.abs(fit.params_.to_numpy()) / np.sqrt(np.maximum(np.diag(v), 1e-18))
    )
