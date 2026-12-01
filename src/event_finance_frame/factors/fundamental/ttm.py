"""SEC XBRL PIT 财务事实口径对齐工具 (时点提取、YTD->TTM 还原与拆股免疫市值)"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from event_finance_frame.factors import FundamentalInput

__all__ = [
    "compute_pit_market_cap",
    "compute_ttm_period",
    "extract_latest_instant",
    "to_factor_series",
]

_DEFAULT_MAX_AGE_DAYS = 550


def _to_date_series(col: pd.Series) -> pd.Series:
    return pd.to_datetime(col, errors="coerce").dt.date


def to_factor_series(values: pd.Series, as_of_date: date, name: str) -> pd.Series:
    """将 ticker 索引的截面 Series 封装为 (date, ticker) MultiIndex Series"""
    clean = values.replace([np.inf, -np.inf], np.nan).dropna().astype("float64")
    if clean.empty:
        empty_idx = pd.MultiIndex.from_arrays(
            [
                pd.DatetimeIndex([], dtype="datetime64[ns]", name="date"),
                pd.Index([], dtype="object", name="ticker"),
            ],
            names=["date", "ticker"],
        )
        return pd.Series(dtype="float64", index=empty_idx, name=name)

    ts = pd.Timestamp(as_of_date)
    idx = pd.MultiIndex.from_arrays(
        [
            pd.DatetimeIndex([ts] * len(clean), dtype="datetime64[ns]", name="date"),
            pd.Index(clean.index.astype(str), dtype="object", name="ticker"),
        ],
        names=["date", "ticker"],
    )
    out = pd.Series(clean.to_numpy(dtype="float64"), index=idx, name=name)
    return out.sort_index()


def extract_latest_instant(
    fundamentals: pd.DataFrame,
    tags: Sequence[str],
    *,
    unit: str = "USD",
    as_of_date: date,
    max_age_days: int = _DEFAULT_MAX_AGE_DAYS,
) -> pd.DataFrame:
    """提取截至 as_of_date 最新一期资产负债表存量事实 (按 tags 列表顺序作为同日优先级)"""
    cols = ["val", "end_date", "filed", "tag"]
    if fundamentals.empty or not tags:
        return pd.DataFrame(columns=cols, index=pd.Index([], dtype="object", name="ticker"))

    tag_rank = {t: i for i, t in enumerate(tags)}
    sub = fundamentals[
        (fundamentals["fact_kind"] == "instant")
        & (fundamentals["tag"].isin(tag_rank))
        & (fundamentals["unit"] == unit)
    ]
    if sub.empty:
        return pd.DataFrame(columns=cols, index=pd.Index([], dtype="object", name="ticker"))

    work = pd.DataFrame(
        {
            "ticker": sub["ticker"].astype(str),
            "tag": sub["tag"].astype(str),
            "tag_rank": sub["tag"].map(tag_rank).astype("int64"),
            "end_date": _to_date_series(sub["end_date"]),
            "filed": _to_date_series(sub["filed"]),
            "accn": sub["accn"].astype(str),
            "val": pd.to_numeric(sub["val"], errors="coerce").astype("float64"),
        }
    )
    work = work.dropna(subset=["end_date", "filed", "val"])
    work = work[np.isfinite(work["val"])]
    if work.empty:
        return pd.DataFrame(columns=cols, index=pd.Index([], dtype="object", name="ticker"))

    cutoff = as_of_date - timedelta(days=max_age_days)
    work = work[(work["end_date"] <= as_of_date) & (work["end_date"] >= cutoff)]
    if work.empty:
        return pd.DataFrame(columns=cols, index=pd.Index([], dtype="object", name="ticker"))

    work = work.sort_values(
        by=["ticker", "end_date", "tag_rank", "filed", "accn"],
        ascending=[True, False, True, False, False],
    )
    best = work.drop_duplicates(subset=["ticker"], keep="first").set_index("ticker")
    return best.loc[:, cols]


def _pick_ttm_for_ticker(
    records: list[tuple[date, date, int, float]],
    *,
    as_of_date: date,
    max_age_days: int,
    offset_years: int,
) -> float:
    """对单一 ticker + 单一主 tag 的去重期间记录列表计算 TTM (支持 FY / YTD 拆分 / 4Q 连加)"""
    if not records:
        return math.nan

    latest_end = max(r[1] for r in records)
    if (as_of_date - latest_end).days > max_age_days:
        return math.nan

    if offset_years == 0:
        anchor_end = latest_end
    else:
        target = latest_end - timedelta(days=365 * offset_years)
        candidates = sorted({r[1] for r in records if abs((r[1] - target).days) <= 40})
        if not candidates:
            return math.nan
        anchor_end = min(candidates, key=lambda d: (abs((d - target).days), -d.toordinal()))

    at_anchor = [r for r in records if r[1] == anchor_end and r[2] <= 400]
    if not at_anchor:
        return math.nan

    cur_start, _, cur_dur, cur_val = max(at_anchor, key=lambda r: r[2])
    if 330 <= cur_dur <= 400:
        return cur_val

    if 60 <= cur_dur <= 300:
        fy_rec = max(
            (
                r for r in records
                if 330 <= r[2] <= 400 and 1 <= (cur_start - r[1]).days <= 7
            ),
            key=lambda r: r[1],
            default=None,
        )
        if fy_rec is not None:
            prior_rec = min(
                (
                    r for r in records
                    if abs((r[0] - fy_rec[0]).days) <= 7
                    and 330 <= (anchor_end - r[1]).days <= 400
                    and abs(r[2] - cur_dur) <= 20
                ),
                key=lambda r: (abs(r[2] - cur_dur), abs((anchor_end - r[1]).days - 365)),
                default=None,
            )
            if prior_rec is not None:
                return fy_rec[3] + cur_val - prior_rec[3]

    # 回退方案: 连续 4 个独立单季相加 (允许季末/季初最多 7 天会计日历差异)
    q_by_end: dict[date, tuple[date, date, int, float]] = {}
    for r in records:
        if r[1] <= anchor_end and 60 <= r[2] <= 120:
            prev = q_by_end.get(r[1])
            if prev is None or abs(r[2] - 91) < abs(prev[2] - 91):
                q_by_end[r[1]] = r

    if anchor_end not in q_by_end or len(q_by_end) < 4:
        return math.nan

    q_list = sorted(q_by_end.values(), key=lambda r: r[1], reverse=True)
    # 从 anchor_end 连续回溯 4 个季报
    for idx in range(len(q_list)):
        if q_list[idx][1] == anchor_end:
            if idx + 3 >= len(q_list):
                return math.nan
            seq = q_list[idx : idx + 4]
            contiguous = all(
                abs((seq[i][0] - seq[i + 1][1]).days) <= 7 for i in range(3)
            )
            span = (seq[0][1] - seq[3][0]).days
            if contiguous and 330 <= span <= 400:
                return float(sum(item[3] for item in seq))
            break

    return math.nan


def compute_ttm_period(
    fundamentals: pd.DataFrame,
    tags: Sequence[str],
    *,
    unit: str = "USD",
    as_of_date: date,
    max_age_days: int = _DEFAULT_MAX_AGE_DAYS,
    offset_years: int = 0,
) -> pd.Series:
    """计算最近十二个月的期间指标, 按完整财年、累计期间或四个独立单季计算

    Args:
        fundamentals: PIT 财报长表, 需要 ticker、fact_kind、tag、unit、start_date、
            end_date、filed、accn、val 列, 每行保留可见的事实记录
        tags: 候选标签, 同期结果优先取靠前的标签
        unit: val 的计量单位, 默认 USD
        as_of_date: 当前交易日
        max_age_days: 最新报告期末距当前日的最大自然日数, 默认 550
        offset_years: 向前对齐的财年数, 默认 0

    Returns:
        pd.Series: ticker 索引, 单位同 unit, 省略无法组成十二个月的证券

    Raises:
        KeyError: 输入缺少必需列

    Example:
        >>> facts = pd.DataFrame({
        ...     "ticker": ["AAA"], "fact_kind": ["period"], "tag": ["NetIncomeLoss"],
        ...     "unit": ["USD"], "start_date": ["2023-01-01"], "end_date": ["2023-12-31"],
        ...     "filed": ["2024-02-01"], "accn": ["a1"], "val": [100.0],
        ... })
        >>> float(compute_ttm_period(facts, ["NetIncomeLoss"], as_of_date=date(2024, 3, 1))["AAA"])
        100.0
    """
    if fundamentals.empty or not tags:
        return pd.Series(dtype="float64", index=pd.Index([], dtype="object", name="ticker"))

    tag_rank = {t: i for i, t in enumerate(tags)}
    sub = fundamentals[
        (fundamentals["fact_kind"] == "period")
        & (fundamentals["tag"].isin(tag_rank))
        & (fundamentals["unit"] == unit)
    ]
    if sub.empty:
        return pd.Series(dtype="float64", index=pd.Index([], dtype="object", name="ticker"))

    work = pd.DataFrame(
        {
            "ticker": sub["ticker"].astype(str),
            "tag": sub["tag"].astype(str),
            "tag_rank": sub["tag"].map(tag_rank).astype("int64"),
            "start_date": _to_date_series(sub["start_date"]),
            "end_date": _to_date_series(sub["end_date"]),
            "filed": _to_date_series(sub["filed"]),
            "accn": sub["accn"].astype(str),
            "val": pd.to_numeric(sub["val"], errors="coerce").astype("float64"),
        }
    )
    work = work.dropna(subset=["start_date", "end_date", "filed", "val"])
    work = work[np.isfinite(work["val"]) & (work["end_date"] <= as_of_date)]
    if work.empty:
        return pd.Series(dtype="float64", index=pd.Index([], dtype="object", name="ticker"))

    work["dur"] = (
        pd.to_datetime(work["end_date"]) - pd.to_datetime(work["start_date"])
    ).dt.days
    work = work[(work["dur"] >= 45) & (work["dur"] <= 405)]
    if work.empty:
        return pd.Series(dtype="float64", index=pd.Index([], dtype="object", name="ticker"))

    # 同一 (ticker, tag, start_date, end_date) 取最新披露版本
    work = work.sort_values(
        by=["ticker", "tag_rank", "end_date", "start_date", "filed", "accn"],
        ascending=[True, True, False, False, False, False],
    ).drop_duplicates(subset=["ticker", "tag", "start_date", "end_date"], keep="first")

    # 按 ticker -> tag_rank 分组组织记录, 每只标的选取最新 end_date 最靠前(平局按 tag_rank)的 tag
    grouped: dict[str, dict[int, list[tuple[date, date, int, float]]]] = {}
    for row in work.itertuples(index=False):
        by_tag = grouped.setdefault(row.ticker, {})
        by_tag.setdefault(int(row.tag_rank), []).append(
            (row.start_date, row.end_date, int(row.dur), float(row.val))
        )

    results: dict[str, float] = {}
    for ticker, by_tag in grouped.items():
        # 按 (最新 end_date DESC, tag_rank ASC) 排序候选 tag
        ordered_tags = sorted(
            by_tag.items(),
            key=lambda kv: (-max(r[1] for r in kv[1]).toordinal(), kv[0]),
        )
        val = math.nan
        for _, recs in ordered_tags:
            val = _pick_ttm_for_ticker(
                recs,
                as_of_date=as_of_date,
                max_age_days=max_age_days,
                offset_years=offset_years,
            )
            if math.isfinite(val):
                break
        if math.isfinite(val):
            results[ticker] = val

    if not results:
        return pd.Series(dtype="float64", index=pd.Index([], dtype="object", name="ticker"))
    out = pd.Series(results, dtype="float64")
    out.index.name = "ticker"
    return out


def _lookup_anchor_prices(
    px_by_ticker: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    ticker: str,
    target_ord: int,
    *,
    max_gap_days: int = 15,
) -> tuple[float, float] | None:
    """查找目标日及之前且相距不超过 max_gap_days 的收盘价和累计拆股倍数"""
    entry = px_by_ticker.get(ticker)
    if entry is None:
        return None
    ords, closes, multipliers = entry
    pos = int(np.searchsorted(ords, target_ord, side="right")) - 1
    if pos < 0:
        return None
    if target_ord - int(ords[pos]) > max_gap_days:
        return None
    return float(closes[pos]), float(multipliers[pos])


def compute_pit_market_cap(
    data: FundamentalInput,
    *,
    max_age_days: int = _DEFAULT_MAX_AGE_DAYS,
) -> pd.Series:
    """用截至当日的拆股倍数更新已披露股本, 再乘当日原始收盘价

    Args:
        data: FundamentalInput, 包含 PIT 财报与 (date, ticker) 索引的行情面板
            行情必需列为 close, share_multiplier 为当日拆股倍数, 缺省取 1
            财报股本单位为 shares, EntityPublicFloat 单位为 USD
        max_age_days: 股本数据允许的自然日龄, 默认 550

    Returns:
        pd.Series: ticker 索引的美元市值, 缺少当前报价或对应财务事实时省略标的

    Raises:
        KeyError: 财报缺少必需列

    Example:
        >>> facts = pd.DataFrame({
        ...     "ticker": ["AAA"], "fact_kind": ["instant"], "unit": ["shares"],
        ...     "tag": ["CommonStockSharesOutstanding"], "end_date": ["2024-01-02"],
        ...     "filed": ["2024-01-03"], "accn": ["a1"], "val": [100.0],
        ... })
        >>> idx = pd.MultiIndex.from_product(
        ...     [pd.to_datetime(["2024-01-02", "2024-01-04"]), ["AAA"]], names=["date", "ticker"],
        ... )
        >>> prices = pd.DataFrame({"close": [100.0, 49.0], "share_multiplier": [1.0, 2.0]}, index=idx)
        >>> float(compute_pit_market_cap(FundamentalInput(date(2024, 1, 4), facts, prices))["AAA"])
        9800.0
    """
    if data.prices is None or data.prices.empty or data.fundamentals.empty:
        return pd.Series(dtype="float64", index=pd.Index([], dtype="object", name="ticker"))

    px = data.prices
    if "close" not in px.columns:
        return pd.Series(dtype="float64", index=pd.Index([], dtype="object", name="ticker"))

    as_of_ord = data.as_of_date.toordinal()

    px_reset = px[["close"]].assign(
        share_multiplier=px.get("share_multiplier", 1.0)
    ).reset_index()
    px_reset["date_ord"] = pd.to_datetime(px_reset["date"]).dt.date.map(date.toordinal)
    px_reset = px_reset[
        (px_reset["date_ord"] <= as_of_ord) & (px_reset["close"] > 0)
    ].sort_values(["ticker", "date_ord"])

    if px_reset.empty:
        return pd.Series(dtype="float64", index=pd.Index([], dtype="object", name="ticker"))

    px_by_ticker: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    today_prices: dict[str, tuple[float, float]] = {}
    for ticker, grp in px_reset.groupby("ticker", sort=False):
        t_str = str(ticker)
        ords = grp["date_ord"].to_numpy(dtype=np.int64)
        closes = grp["close"].to_numpy(dtype=np.float64)
        multipliers = grp["share_multiplier"].cumprod().to_numpy(dtype=np.float64)
        px_by_ticker[t_str] = (ords, closes, multipliers)
        if int(ords[-1]) == as_of_ord:
            today_prices[t_str] = (float(closes[-1]), float(multipliers[-1]))

    if not today_prices:
        return pd.Series(dtype="float64", index=pd.Index([], dtype="object", name="ticker"))

    # 1. 优先使用 instant 股本 (EntityCommonStockSharesOutstanding / CommonStockSharesOutstanding)
    shares_df = extract_latest_instant(
        data.fundamentals,
        ("EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding"),
        unit="shares",
        as_of_date=data.as_of_date,
        max_age_days=max_age_days,
    )
    shares_df = shares_df[shares_df["val"] > 0]

    # 2. 对缺少 instant 股本的标的, 用期间加权股数兜底
    missing_tickers = set(today_prices) - set(shares_df.index)
    period_shares_map: dict[str, tuple[float, date]] = {}
    if missing_tickers:
        sub_p = data.fundamentals[
            (data.fundamentals["fact_kind"] == "period")
            & (data.fundamentals["tag"] == "WeightedAverageNumberOfDilutedSharesOutstanding")
            & (data.fundamentals["unit"] == "shares")
            & (data.fundamentals["ticker"].isin(missing_tickers))
        ]
        if not sub_p.empty:
            p_work = pd.DataFrame(
                {
                    "ticker": sub_p["ticker"].astype(str),
                    "end_date": _to_date_series(sub_p["end_date"]),
                    "filed": _to_date_series(sub_p["filed"]),
                    "accn": sub_p["accn"].astype(str),
                    "val": pd.to_numeric(sub_p["val"], errors="coerce").astype("float64"),
                }
            ).dropna(subset=["end_date", "filed", "val"])
            cutoff = data.as_of_date - timedelta(days=max_age_days)
            p_work = p_work[
                (p_work["val"] > 0)
                & (p_work["end_date"] <= data.as_of_date)
                & (p_work["end_date"] >= cutoff)
            ].sort_values(
                by=["ticker", "end_date", "filed", "accn"],
                ascending=[True, False, False, False],
            )
            for row in p_work.drop_duplicates("ticker", keep="first").itertuples(index=False):
                period_shares_map[row.ticker] = (float(row.val), row.end_date)

    mcaps: dict[str, float] = {}
    for ticker, (close_now, multiplier_now) in today_prices.items():
        sh_val: float | None = None
        sh_date: date | None = None
        if ticker in shares_df.index:
            row_s: Any = shares_df.loc[ticker]
            sh_val = float(row_s["val"])
            sh_date = row_s["end_date"]
        elif ticker in period_shares_map:
            sh_val, sh_date = period_shares_map[ticker]

        if sh_val is not None and sh_date is not None:
            anchor = _lookup_anchor_prices(px_by_ticker, ticker, sh_date.toordinal())
            if anchor is not None:
                _, multiplier_then = anchor
                mcap = sh_val * close_now * (multiplier_now / multiplier_then)
                if math.isfinite(mcap) and mcap > 0:
                    mcaps[ticker] = mcap

    # 3. 仍缺失时用 EntityPublicFloat 按拆股后的价格变动估算
    rem_tickers = set(today_prices) - set(mcaps)
    if rem_tickers:
        pf_df = extract_latest_instant(
            data.fundamentals[data.fundamentals["ticker"].isin(rem_tickers)],
            ("EntityPublicFloat",),
            unit="USD",
            as_of_date=data.as_of_date,
            max_age_days=730,
        )
        pf_df = pf_df[pf_df["val"] > 0]
        for ticker, row_pf in pf_df.iterrows():
            t_str = str(ticker)
            anchor = _lookup_anchor_prices(px_by_ticker, t_str, row_pf["end_date"].toordinal())
            if anchor is not None:
                close_then, multiplier_then = anchor
                close_now, multiplier_now = today_prices[t_str]
                mcap = float(row_pf["val"]) * (close_now / close_then) * (multiplier_now / multiplier_then)
                if math.isfinite(mcap) and mcap > 0:
                    mcaps[t_str] = mcap

    if not mcaps:
        return pd.Series(dtype="float64", index=pd.Index([], dtype="object", name="ticker"))
    out = pd.Series(mcaps, dtype="float64")
    out.index.name = "ticker"
    return out
