"""日频与 5 分钟路径风险及首次触界标签工具"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from .horizon import HorizonLabel

__all__ = ["PathLabel"]


def _path_summary(
    con: duckdb.DuckDBPyConnection,
    entries: pd.DataFrame,
    bars: duckdb.DuckDBPyRelation,
    horizon: int,
    event_columns: str = "",
) -> pd.DataFrame:
    """在 DuckDB 中聚合 5 分钟路径的终值、极值与可选首次触界事件

    entries_view & bars_view -> steps -> 最终聚合:
        1. 把入场点 entries 和 79 步路径 bars 注册为临时视图 (执行完在 finally 中注销)
        2. steps: 关联未来第 1..horizon 个交易日的所有路径步, 把 (day_idx, step) 摊平为 1..horizon*79,
                  用窗口函数 SUM(b.rx) 计算每一步的累计超额对数收益 cumulative_rx
        3. 按 row_id 聚合终值 terminal_cum_rx、最低 path_min_rx、最高 path_max_rx 及可选 event_columns;
           仅保留完整凑齐 horizon * 79 步的路径 (HAVING COUNT = horizon * 79), 否则返回 NaN
    """
    entries_view = f"_path_entries_{id(entries)}"
    bars_view = f"_path_bars_{id(bars)}"
    con.register(entries_view, entries)
    con.register(bars_view, bars)
    try:
        return (
            con.sql(
                f"""
                WITH steps AS (
                    SELECT e.row_id,
                           e.* EXCLUDE (row_id),
                           (b.day_idx - e.day_idx - 1) * 79 + b.step + 1 AS step,
                           SUM(b.rx) OVER (
                               PARTITION BY e.row_id ORDER BY b.day_idx, b.step
                               ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                           ) AS cumulative_rx
                    FROM {entries_view} AS e
                    JOIN {bars_view} AS b
                      ON e.ticker = b.ticker
                     AND b.day_idx BETWEEN e.day_idx + 1 AND e.day_idx + {horizon}
                )
                SELECT row_id,
                       arg_max(cumulative_rx, step) AS terminal_cum_rx,
                       MIN(cumulative_rx) AS path_min_rx,
                       MAX(cumulative_rx) AS path_max_rx
                       {event_columns}
                FROM steps
                GROUP BY row_id
                HAVING COUNT(cumulative_rx) = {horizon * 79}
                """
            )
            .df()
            .set_index("row_id")
            .reindex(entries["row_id"])
        )
    finally:
        con.unregister(entries_view)
        con.unregister(bars_view)


class PathLabel:
    """日频与 5 分钟路径极值、最大回撤及首次触界竞争风险标签计算器

    处理流程:
        - 日频路径 (daily_path): 若初始化 data 含 date 列, 内部构建 HorizonLabel,
          逐日向前累加收益并实时更新路径最高/最低、峰值回撤与可选下跌触界日
        - 5 分钟高频路径 (intraday_path / first_passage): 调用 _path_summary() 在 DuckDB 中
          展开未来 horizon 天共 horizon * 79 步的累计超额收益, 计算终值极值与首次触界竞争风险事件

    方法:
        daily_path(ret, horizon, drop_threshold=None): 计算日频路径终值、极值、最大回撤及可选下跌触界标签
        intraday_path(con, bars, horizon): 基于 79 步日内+隔夜路径计算终值与极值
        first_passage(con, bars, lower, upper, horizon): 计算首次触及上下界的步数、越界幅度、竞争风险事件类型与持续天数
    """

    def __init__(
        self,
        data: pd.DataFrame,
        calendar: pd.DataFrame | None = None,
        *,
        anomaly_col: str | None = "is_corp_action_anomaly",
    ) -> None:
        self._orig_index = data.index
        self.raw = data
        self._horizon = (
            HorizonLabel(data, calendar=calendar, anomaly_col=anomaly_col)
            if "date" in data.columns
            else None
        )

    def daily_path(
        self,
        ret: pd.Series | str = "rx_daily",
        horizon: int = 5,
        *,
        drop_threshold: float | None = None,
    ) -> pd.DataFrame:
        """计算未来 horizon 交易日的日频路径终值, 极值, 最大回撤及可选下跌触界标签

        Args:
            ret: 单日对数收益率 Series 或列名, 默认 "rx_daily"
            horizon: 持有期交易日数, 默认 5
            drop_threshold: 可选下跌阈值 (如 -0.05), 指定时输出触界标记与首次触界天数

        Returns:
            pd.DataFrame: 原索引宽表, 含 y_{h}d, path_min_rx, path_max_rx,
            max_drawdown_{h}d, label_end_{h}d, is_complete_{h}d;
            指定 drop_threshold 时额外含 hit_drop_{h}d 与 first_hit_day_{h}d

        Raises:
            ValueError: horizon 非正或初始化数据缺少 date 列

        Example:
            >>> df = pd.DataFrame({"date": pd.date_range("2024-01-02", periods=3), "ticker": "A", "rx_daily": [0.0, 0.02, -0.05]})
            >>> out = PathLabel(df).daily_path(horizon=2, drop_threshold=-0.02)
            >>> out[["y_2d", "path_min_rx", "first_hit_day_2d"]].iloc[0].round(4).tolist()
            [-0.03, -0.03, 2.0]
        """
        if self._horizon is None:
            raise ValueError("daily_path 需要初始化 data 包含 date 列")
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")

        hl = self._horizon
        clean_ret = hl._to_work(ret)
        n = len(hl.data)
        cum = np.zeros(n, dtype=np.float64)
        low = np.full(n, np.inf)
        high = np.full(n, -np.inf)
        peak = np.zeros(n, dtype=np.float64)
        max_dd = np.zeros(n, dtype=np.float64)
        first_hit = np.full(n, np.nan)
        valid = np.ones(n, dtype=bool)

        for k in range(1, horizon + 1):
            r_k = hl._lead(clean_ret, k).to_numpy(dtype=float)
            valid &= np.isfinite(r_k)
            cum = np.where(valid, cum + r_k, np.nan)
            low = np.minimum(low, cum)
            high = np.maximum(high, cum)
            peak = np.maximum(peak, cum)
            max_dd = np.minimum(max_dd, cum - peak)
            if drop_threshold is not None:
                newly_hit = valid & np.isnan(first_hit) & (cum <= drop_threshold)
                first_hit = np.where(newly_hit, float(k), first_hit)

        end = hl.label_end(horizon).reindex(hl.data.index)
        complete = hl.is_complete(horizon).reindex(hl.data.index).to_numpy(dtype=bool)
        cols: dict[str, object] = {
            f"y_{horizon}d": np.where(valid, cum, np.nan),
            "path_min_rx": np.where(valid, low, np.nan),
            "path_max_rx": np.where(valid, high, np.nan),
            f"max_drawdown_{horizon}d": np.where(valid, max_dd, np.nan),
            f"label_end_{horizon}d": end.where(valid),
            f"is_complete_{horizon}d": complete,
        }
        if drop_threshold is not None:
            cols[f"hit_drop_{horizon}d"] = np.where(
                valid, np.isfinite(first_hit).astype(float), np.nan
            )
            cols[f"first_hit_day_{horizon}d"] = np.where(valid, first_hit, np.nan)
        return hl._align_frame(pd.DataFrame(cols, index=hl.data.index))

    def intraday_path(
        self,
        con: duckdb.DuckDBPyConnection,
        bars: duckdb.DuckDBPyRelation,
        horizon: int = 5,
    ) -> pd.DataFrame:
        """基于 79 步日内+隔夜超额收益路径计算未来路径终值与极值

        Args:
            con: 读取 bars 的 DuckDB 连接
            bars: 同一连接的 79 步路径关系, 含 ticker, day_idx, step (0..78), rx
            horizon: 持有期交易日数, 默认 5

        Returns:
            pd.DataFrame: 原索引宽表, 含 terminal_cum_rx, path_min_rx, path_max_rx

        Raises:
            KeyError: data 缺少 ticker 或 day_idx
            duckdb.Error: bars 缺少必需列

        Example:
            >>> with duckdb.connect() as con:
            ...     bars = con.sql("SELECT 'A' AS ticker, 2 AS day_idx, step, 0.001 AS rx FROM range(79) t(step)")
            ...     entries = pd.DataFrame({"ticker": ["A"], "day_idx": [1]})
            ...     PathLabel(entries).intraday_path(con, bars, horizon=1).round(3).values.tolist()
            [[0.079, 0.001, 0.079]]
        """
        entries = self.raw[["ticker", "day_idx"]].assign(row_id=np.arange(len(self.raw)))
        result = _path_summary(con, entries, bars, horizon)
        return result.set_axis(self._orig_index)

    def first_passage(
        self,
        con: duckdb.DuckDBPyConnection,
        bars: duckdb.DuckDBPyRelation,
        lower: pd.Series,
        upper: pd.Series,
        horizon: int = 5,
    ) -> pd.DataFrame:
        """计算 5 分钟路径触及上下界的首次时间, 越界幅度与竞争风险事件

        Args:
            con: 读取 bars 的 DuckDB 连接
            bars: 同一连接的 79 步路径关系
            lower: 区间下界序列 (累计对数超额收益小数)
            upper: 区间上界序列 (累计对数超额收益小数)
            horizon: 持有期交易日数, 默认 5

        Returns:
            pd.DataFrame: 原索引宽表, 含:
            - 基础极值: terminal_cum_rx, path_min_rx, path_max_rx
            - 触界步数与幅度: first_lower_step, first_upper_step, first_lower_cum_rx, first_upper_cum_rx, first_any_step
            - 竞争风险与时间: first_breach_type (0=删失, 1=先下触, 2=先上触), duration_days, is_any_overnight

        Raises:
            KeyError: data 缺少 ticker 或 day_idx
            duckdb.Error: bars 缺少必需列

        Example:
            >>> with duckdb.connect() as con:
            ...     bars = con.sql("SELECT 'A' AS ticker, 2 AS day_idx, step, 0.001 AS rx FROM range(79) t(step)")
            ...     entries = pd.DataFrame({"ticker": ["A"], "day_idx": [1]})
            ...     out = PathLabel(entries).first_passage(con, bars, pd.Series([-0.02]), pd.Series([0.001]), horizon=1)
            ...     out["first_breach_type"].tolist()
            [2]
        """
        entries = pd.DataFrame(
            {
                "row_id": np.arange(len(self.raw)),
                "ticker": self.raw["ticker"].to_numpy(),
                "day_idx": self.raw["day_idx"].to_numpy(),
                "lower": lower.to_numpy(dtype=float),
                "upper": upper.to_numpy(dtype=float),
            }
        )
        result = _path_summary(
            con,
            entries,
            bars,
            horizon,
            """
            , MIN(step) FILTER (WHERE cumulative_rx <= lower) AS first_lower_step
            , MIN(step) FILTER (WHERE cumulative_rx >= upper) AS first_upper_step
            , arg_min(cumulative_rx, step) FILTER (WHERE cumulative_rx <= lower) AS first_lower_cum_rx
            , arg_min(cumulative_rx, step) FILTER (WHERE cumulative_rx >= upper) AS first_upper_cum_rx
            """,
        )
        lo = result["first_lower_step"]
        hi = result["first_upper_step"]
        first = np.fmin(
            lo.to_numpy(dtype=float, na_value=np.nan),
            hi.to_numpy(dtype=float, na_value=np.nan),
        )
        complete = result["terminal_cum_rx"].notna()
        result["first_any_step"] = pd.array(first, dtype="Int64")
        result["first_breach_type"] = pd.Series(
            np.select(
                [lo.le(hi).fillna(False) | (lo.notna() & hi.isna()), hi.notna()],
                [1, 2],
            ),
            index=result.index,
            dtype="Int8",
        ).where(complete)
        result["duration_days"] = (
            result["first_any_step"].fillna(horizon * 79) / 79.0
        ).where(complete)
        result["is_any_overnight"] = (
            (result["first_any_step"].fillna(0) - 1) % 79 == 0
        ).where(complete)
        return result.set_axis(self._orig_index)
