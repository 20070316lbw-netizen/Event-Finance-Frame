"""日频与 5 分钟路径风险及首次触界标签工具"""

from __future__ import annotations

from typing import TYPE_CHECKING

import duckdb
import numpy as np
import pandas as pd

from .horizon import HorizonLabel

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = ["PathLabel"]


def _path_summary(
    entries: pd.DataFrame,
    path_bars_df: pd.DataFrame | pa.Table,
    horizon: int,
    event_columns: str = "",
) -> pd.DataFrame:
    """在内存 DuckDB 中聚合 5 分钟路径的终值, 极值与可选首次触界事件"""
    sql = f"""
        WITH steps AS (
            SELECT e.row_id,
                   e.* EXCLUDE (row_id),
                   (b.day_idx - e.day_idx - 1) * 79 + b.step + 1 AS step,
                   SUM(b.rx) OVER (
                       PARTITION BY e.row_id ORDER BY b.day_idx, b.step
                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   ) AS cumulative_rx
            FROM entries AS e
            JOIN bars AS b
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
    with duckdb.connect() as con:
        con.register("entries", entries)
        con.register("bars", path_bars_df)
        out = con.execute(sql).df()
    return out.set_index("row_id").reindex(entries["row_id"])


class PathLabel:
    """日频与 5 分钟路径极值, 最大回撤及首次触界竞争风险标签计算器

    处理流程:
        - 日频路径 (daily_path): 内部借助 HorizonLabel 补齐交易日历,
          在内存 DuckDB 中展开未来 horizon 天累计对数收益, 计算终值, 极值, 最大回撤与可选下跌触界标签
        - 5 分钟高频路径 (intraday_path / first_passage): 直接接收 path_bars_df DataFrame/Arrow Table,
          在内存 DuckDB 中展开未来 horizon 天共 horizon * 79 步路径, 计算终值极值与首次触界事件

    方法:
        daily_path(ret, horizon, drop_threshold=None): 计算日频路径终值, 极值, 最大回撤及可选下跌触界标签
        intraday_path(horizon=5, path_bars_df=None): 基于 79 步日内+隔夜路径计算终值与极值
        first_passage(lower, upper, horizon=5, path_bars_df=None): 计算首次触及上下界的步数, 越界幅度与竞争风险事件
    """

    def __init__(
        self,
        entries_df: pd.DataFrame,
        path_bars_df: pd.DataFrame | pa.Table | None = None,
        calendar_df: pd.DataFrame | None = None,
        *,
        anomaly_col: str | None = "is_corp_action_anomaly",
    ) -> None:
        self._orig_index = entries_df.index
        self.entries_df = entries_df
        self.path_bars_df = path_bars_df
        self.calendar_df = calendar_df
        self.anomaly_col = anomaly_col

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
            ValueError: horizon 非正或输入缺少 date 列

        Example:
            >>> df = pd.DataFrame({"date": pd.date_range("2024-01-02", periods=3), "ticker": "A", "rx_daily": [0.0, 0.02, -0.05]})
            >>> out = PathLabel(df).daily_path(horizon=2, drop_threshold=-0.02)
            >>> out[["y_2d", "path_min_rx", "first_hit_day_2d"]].iloc[0].round(4).tolist()
            [-0.03, -0.03, 2.0]
        """
        if "date" not in self.entries_df.columns:
            raise ValueError("daily_path 需要初始化 entries_df 包含 date 列")
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")

        hl = HorizonLabel(
            self.entries_df,
            calendar_df=self.calendar_df,
            anomaly_col=self.anomaly_col,
        )
        if hl.calendar is None:
            hl.init_panel()

        src = hl._extract_col_df(ret, mask_anomaly=True)
        has_ticker = "ticker" in src.columns
        t_sel = "ticker," if has_ticker else ""
        t_join = "f.ticker = b.ticker AND " if has_ticker else ""
        hit_col = (
            f", MIN(k) FILTER (WHERE cum <= {float(drop_threshold)}) AS first_hit_day"
            if drop_threshold is not None
            else ""
        )

        sql = f"""
        WITH base AS (
            SELECT _row_id, {t_sel} CAST(day_idx AS INTEGER) AS day_idx,
                   CASE WHEN isfinite(val) THEN val ELSE NULL END AS val
            FROM src
        ),
        lookup AS (
            SELECT {t_sel} day_idx, val
            FROM base
            WHERE day_idx IS NOT NULL AND val IS NOT NULL
        ),
        path_steps AS (
            SELECT b._row_id,
                   f.day_idx - b.day_idx AS k,
                   SUM(f.val) OVER (
                       PARTITION BY b._row_id ORDER BY f.day_idx
                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   ) AS cum
            FROM base AS b
            JOIN lookup AS f
              ON {t_join}f.day_idx BETWEEN b.day_idx + 1 AND b.day_idx + {horizon}
        ),
        running AS (
            SELECT _row_id, k, cum,
                   GREATEST(
                       0.0,
                       MAX(cum) OVER (
                           PARTITION BY _row_id ORDER BY k
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                       )
                   ) AS peak
            FROM path_steps
        ),
        agg AS (
            SELECT _row_id,
                   arg_max(cum, k) AS y,
                   MIN(cum) AS path_min_rx,
                   MAX(cum) AS path_max_rx,
                   LEAST(0.0, MIN(cum - peak)) AS max_dd
                   {hit_col}
            FROM running
            GROUP BY _row_id
            HAVING COUNT(*) = {horizon}
        )
        SELECT a.y, a.path_min_rx, a.path_max_rx, a.max_dd
               {", a.first_hit_day" if drop_threshold is not None else ""}
        FROM base AS b
        LEFT JOIN agg AS a USING (_row_id)
        ORDER BY b._row_id
        """
        with duckdb.connect() as con:
            con.register("src", src)
            res = con.execute(sql).df()

        y = res["y"].to_numpy(dtype=np.float64)
        valid = np.isfinite(y)
        end = hl.label_end(horizon)
        complete = hl.is_complete(horizon).to_numpy(dtype=bool)
        cols: dict[str, object] = {
            f"y_{horizon}d": y,
            "path_min_rx": res["path_min_rx"].to_numpy(dtype=np.float64),
            "path_max_rx": res["path_max_rx"].to_numpy(dtype=np.float64),
            f"max_drawdown_{horizon}d": res["max_dd"].to_numpy(dtype=np.float64),
            f"label_end_{horizon}d": end.where(valid).to_numpy(),
            f"is_complete_{horizon}d": complete,
        }
        if drop_threshold is not None:
            fh = res["first_hit_day"].to_numpy(dtype=np.float64)
            cols[f"hit_drop_{horizon}d"] = np.where(
                valid, np.isfinite(fh).astype(np.float64), np.nan
            )
            cols[f"first_hit_day_{horizon}d"] = np.where(valid, fh, np.nan)
        return pd.DataFrame(cols, index=self._orig_index)

    def intraday_path(
        self,
        horizon: int = 5,
        *,
        path_bars_df: pd.DataFrame | pa.Table | None = None,
    ) -> pd.DataFrame:
        """基于 79 步日内+隔夜超额收益路径计算未来路径终值与极值

        Args:
            horizon: 持有期交易日数, 默认 5
            path_bars_df: 可选 79 步路径表 (含 ticker, day_idx, step, rx), 为 None 时使用初始化传入表

        Returns:
            pd.DataFrame: 原索引宽表, 含 terminal_cum_rx, path_min_rx, path_max_rx

        Raises:
            ValueError: horizon 非正或缺少 path_bars_df
            KeyError: entries_df 缺少 ticker 或 day_idx
            duckdb.Error: path_bars_df 缺少必需列

        Example:
            >>> bars = pd.DataFrame({"ticker": "A", "day_idx": 2, "step": range(79), "rx": 0.001})
            >>> entries = pd.DataFrame({"ticker": ["A"], "day_idx": [1]})
            >>> PathLabel(entries, bars).intraday_path(horizon=1).round(3).values.tolist()
            [[0.079, 0.001, 0.079]]
        """
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")
        bars = self.path_bars_df if path_bars_df is None else path_bars_df
        if bars is None:
            raise ValueError("intraday_path 需要传入 path_bars_df")
        entries = self.entries_df[["ticker", "day_idx"]].assign(
            row_id=np.arange(len(self.entries_df))
        )
        result = _path_summary(entries, bars, horizon)
        return result.set_axis(self._orig_index)

    def first_passage(
        self,
        lower: pd.Series,
        upper: pd.Series,
        horizon: int = 5,
        *,
        path_bars_df: pd.DataFrame | pa.Table | None = None,
    ) -> pd.DataFrame:
        """计算 5 分钟路径触及上下界的首次时间, 越界幅度与竞争风险事件

        Args:
            lower: 区间下界序列 (累计对数超额收益小数)
            upper: 区间上界序列 (累计对数超额收益小数)
            horizon: 持有期交易日数, 默认 5
            path_bars_df: 可选 79 步路径表, 为 None 时使用初始化传入表

        Returns:
            pd.DataFrame: 原索引宽表, 含:
            - 基础极值: terminal_cum_rx, path_min_rx, path_max_rx
            - 触界步数与幅度: first_lower_step, first_upper_step, first_lower_cum_rx, first_upper_cum_rx, first_any_step
            - 竞争风险与时间: first_breach_type (0=删失, 1=先下触, 2=先上触), duration_days, is_any_overnight

        Raises:
            ValueError: horizon 非正或缺少 path_bars_df
            KeyError: entries_df 缺少 ticker 或 day_idx
            duckdb.Error: path_bars_df 缺少必需列

        Example:
            >>> bars = pd.DataFrame({"ticker": "A", "day_idx": 2, "step": range(79), "rx": 0.001})
            >>> entries = pd.DataFrame({"ticker": ["A"], "day_idx": [1]})
            >>> out = PathLabel(entries, bars).first_passage(pd.Series([-0.02]), pd.Series([0.001]), horizon=1)
            >>> out["first_breach_type"].tolist()
            [2]
        """
        if horizon < 1:
            raise ValueError("horizon 必须为正整数")
        bars = self.path_bars_df if path_bars_df is None else path_bars_df
        if bars is None:
            raise ValueError("first_passage 需要传入 path_bars_df")
        entries = pd.DataFrame(
            {
                "row_id": np.arange(len(self.entries_df)),
                "ticker": self.entries_df["ticker"].to_numpy(),
                "day_idx": self.entries_df["day_idx"].to_numpy(),
                "lower": lower.to_numpy(dtype=float),
                "upper": upper.to_numpy(dtype=float),
            }
        )
        result = _path_summary(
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
