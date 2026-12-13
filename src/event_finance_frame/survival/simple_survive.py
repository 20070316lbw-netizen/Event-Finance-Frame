"""简易生存分析: 公司首次披露后, 多久会停止披露

数据来源: filing_calendar 表 (cik, accn, filed, form, report_date)
时间轴一律用 filed (市场真正知道的时刻), 不用 report_date, 避免前视偏差

起点: 公司第一次出现的披露日
事件: 最后一次披露离数据截止日超过 grace_days 天 -> 视为"停止披露"
删失: 数据截止日仍在正常披露的公司
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter, NelsonAalenFitter

if TYPE_CHECKING:
    import duckdb

__all__ = [
    "DEFAULT_FORMS",
    "GRACE_DAYS",
    "build_survival_table",
    "check_identity",
    "fit_survival",
    "load_filing_span",
    "plot_survival",
    "survival_at",
]

GRACE_DAYS = 200  # 超过这么久没披露, 就算"停止披露" (季报约 90 天, 留出迟交余量)
DEFAULT_FORMS = ("10-K", "10-Q")  # 只看定期报告, 排除 10-K/A 等修正件


def load_filing_span(
    con: duckdb.DuckDBPyConnection,
    forms: tuple[str, ...] = DEFAULT_FORMS,
) -> pd.DataFrame:
    """每家公司压缩成一行: 首次披露, 最后披露, 披露次数"""
    placeholders = ", ".join("?" for _ in forms)
    sql = f"""
        SELECT cik,
               MIN(filed) AS first_filed,
               MAX(filed) AS last_filed,
               COUNT(*)   AS n_filings
        FROM filing_calendar
        WHERE form IN ({placeholders})
        GROUP BY cik
    """
    span = con.execute(sql, list(forms)).df()
    span["first_filed"] = pd.to_datetime(span["first_filed"])
    span["last_filed"] = pd.to_datetime(span["last_filed"])
    return span


def build_survival_table(
    span: pd.DataFrame, grace_days: int = GRACE_DAYS
) -> pd.DataFrame:
    """把每公司一行的 span 变成生存分析表, 新增 event 和 duration(年)

    span 需要列: cik, first_filed, last_filed
    """
    data_start = span["first_filed"].min()
    data_end = span["last_filed"].max()
    grace = pd.Timedelta(days=grace_days)

    # 只保留"新进入者": 数据开始前就存在的公司存在左截断,
    # 不知道它们真实活了多久, 留着会让结果偏乐观
    g = span[span["first_filed"] > data_start + grace].copy()

    g["event"] = ((data_end - g["last_filed"]) > grace).astype(int)
    end_time = g["last_filed"].where(g["event"] == 1, data_end)
    g["duration"] = (end_time - g["first_filed"]).dt.days / 365.25

    g.attrs["data_start"] = data_start
    g.attrs["data_end"] = data_end
    return g


def fit_survival(table: pd.DataFrame) -> tuple[KaplanMeierFitter, NelsonAalenFitter]:
    """返回 (KM 估计的 S(t), Nelson-Aalen 估计的 H(t))"""
    kmf = KaplanMeierFitter().fit(table["duration"], table["event"], label="S(t)")
    naf = NelsonAalenFitter().fit(table["duration"], table["event"], label="H(t)")
    return kmf, naf


def plot_survival(kmf: KaplanMeierFitter, naf: NelsonAalenFitter, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    kmf.plot_survival_function(ax=ax[0])
    ax[0].set_title("Survival S(t)")
    ax[0].set_xlabel("years since first filing")
    naf.plot_cumulative_hazard(ax=ax[1])
    ax[1].set_title("Cumulative hazard H(t)")
    ax[1].set_xlabel("years since first filing")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def survival_at(kmf: KaplanMeierFitter, years: list[float]) -> dict[float, float]:
    return {t: float(kmf.predict(t)) for t in years}


def check_identity(
    kmf: KaplanMeierFitter, naf: NelsonAalenFitter, t: float
) -> tuple[float, float]:
    """验证 S(t) ≈ exp(-H(t))"""
    return float(kmf.predict(t)), float(np.exp(-naf.predict(t)))
