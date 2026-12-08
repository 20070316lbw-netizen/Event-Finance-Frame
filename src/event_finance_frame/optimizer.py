from __future__ import annotations

import numpy as np


def nelder_mead(f, x0, step=0.1, max_iter=4000, tol=1e-9):
    """Nelder-Mead 优化器"""
    n = len(x0)
    simplex = np.vstack([x0] + [x0 + step * np.eye(n)[i] for i in range(n)])
    fvals = np.array([f(p) for p in simplex])
    for _ in range(max_iter):
        order = np.argsort(fvals)
        simplex, fvals = simplex[order], fvals[order]
        if abs(fvals[-1] - fvals[0]) < tol * (abs(fvals[0]) + tol):
            break
        centroid = simplex[:-1].mean(axis=0)
        xr = centroid + (centroid - simplex[-1])  # 反射
        fr = f(xr)
        if fr < fvals[0]:
            xe = centroid + 2 * (centroid - simplex[-1])  # 扩张
            fe = f(xe)
            simplex[-1], fvals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fvals[-2]:
            simplex[-1], fvals[-1] = xr, fr
        else:
            xc = centroid + 0.5 * (
                (xr if fr < fvals[-1] else simplex[-1]) - centroid
            )  # 收缩
            fc = f(xc)
            if fc < min(fr, fvals[-1]):
                simplex[-1], fvals[-1] = xc, fc
            else:  # 整体向最优点收缩
                simplex[1:] = simplex[0] + 0.5 * (simplex[1:] - simplex[0])
                fvals[1:] = [f(p) for p in simplex[1:]]
    best = np.argmin(fvals)
    return simplex[best], fvals[best]
