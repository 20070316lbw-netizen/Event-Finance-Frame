"""AI 插件业务服务层: 目录发现、入参校验、参数冻结、提交与结果读取"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import time
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from event_finance_frame.ai.artifacts import (
    ARTIFACT_KINDS,
    read_artifact_page,
    validate_artifact_dir,
)
from event_finance_frame.ai.config import (
    DatasetSnapshot,
    PresetSpec,
    RuntimeLimits,
    SnapshotRegistry,
    collect_engine_info,
    load_presets,
    resolve_state_dir,
)
from event_finance_frame.ai.errors import AIPluginError, AIPluginErrorCode
from event_finance_frame.ai.store import RunRecord, RunStore
from event_finance_frame.calendar import TradingCalendar
from event_finance_frame.clock import Clock
from event_finance_frame.db.operation import get_duckdb
from event_finance_frame.error import ClockErrorCode, EventFinanceError
from event_finance_frame.factors import (
    combine_factor_scores,
    compute_factors_from_pit,
    get_factor,
)
from event_finance_frame.factors.expr import FactorSpecError
from event_finance_frame.factors.spec import (
    ValidatedFactorBundle,
    build_factor_catalog,
    canonicalize_factor_bundle_config,
    validate_and_normalize_factor_bundle,
)
from event_finance_frame.pit import PITDataView

__all__ = [
    "BacktestService",
]

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_VALID_REBALANCE_FREQS = frozenset({"daily", "weekly", "monthly"})
_VALID_STATUSES = frozenset({"queued", "running", "succeeded", "failed"})

# eff_compare_runs 展示与求差值的绩效指标
_COMPARE_METRICS: tuple[str, ...] = (
    "total_return",
    "cagr",
    "annualized_volatility",
    "sharpe_ratio",
    "max_drawdown",
    "annualized_turnover",
    "n_trades",
    "total_commission",
    "total_slippage",
    "final_equity",
)

# 指标 -> 取最优方向 (最大回撤为负值, 越接近 0 越好, 故取 max)
_COMPARE_BEST_BY: tuple[tuple[str, str], ...] = (
    ("total_return", "max"),
    ("cagr", "max"),
    ("sharpe_ratio", "max"),
    ("max_drawdown", "max"),
    ("annualized_volatility", "min"),
)


_RETURN_BASED_SOURCES = frozenset(
    {"log_returns", "realized_volatility", "downside_volatility"}
)


def _estimate_runtime_seconds(
    preset_id: str,
    rebalance_freq: str,
    n_trading_days: int,
) -> float:
    base_overhead = 1.5
    if preset_id == "equal_weight_all":
        per_day_map = {"monthly": 0.008, "weekly": 0.025, "daily": 0.10}
    else:
        per_day_map = {"monthly": 0.012, "weekly": 0.045, "daily": 0.18}
    rate = per_day_map.get(rebalance_freq, 0.012)
    return round(base_overhead + rate * max(0, n_trading_days), 1)


def _is_finite_real(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)


def _canonical_json(value: Any) -> str:
    """把任意配置值规范化为可比较的字符串 (忽略字典键序)"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _require_non_empty_str(val: Any, *, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise AIPluginError(
            AIPluginErrorCode.INVALID_REQUEST,
            f"{name} 必须是非空字符串, 实际为 {val!r}",
            capability="BacktestService",
        )
    return val.strip()


def _parse_strict_iso_date(val: Any, *, name: str) -> tuple[str, date]:
    if not isinstance(val, str) or not _DATE_RE.match(val):
        raise AIPluginError(
            AIPluginErrorCode.INVALID_REQUEST,
            f"{name} 必须是 YYYY-MM-DD 格式字符串, 实际为 {val!r}",
            capability="BacktestService",
        )
    try:
        dt = date.fromisoformat(val)
    except ValueError as exc:
        raise AIPluginError(
            AIPluginErrorCode.INVALID_REQUEST,
            f"{name} 不是有效日历日期: {val!r}",
            capability="BacktestService",
        ) from exc
    return val, dt


def _validate_and_normalize_overrides(
    overrides: Mapping[str, Any] | None,
    *,
    preset: PresetSpec,
) -> dict[str, Any]:
    if overrides is None:
        return {}
    if not isinstance(overrides, Mapping):
        raise AIPluginError(
            AIPluginErrorCode.INVALID_REQUEST,
            "overrides 必须是对象 (JSON object) 或 null",
            capability="BacktestService.submit_backtest",
        )

    allowed = set(preset.allowed_overrides)
    unknown = sorted(set(overrides.keys()) - allowed)
    if unknown:
        hint = (
            f"预设 {preset.preset_id!r} 允许覆盖的参数为: {list(preset.allowed_overrides)}。"
        )
        if "top_k" in unknown and preset.preset_id == "equal_weight_all":
            hint = "equal_weight_all 为全池等权基准, 不接受 top_k 参数; 如需对比请省略 top_k。"
        raise AIPluginError(
            AIPluginErrorCode.INVALID_REQUEST,
            f"overrides 包含未知或不支持的参数: {unknown}",
            hint=hint,
            capability="BacktestService.submit_backtest",
        )

    normalized: dict[str, Any] = {}
    for key in sorted(overrides.keys()):
        val = overrides[key]
        if key == "top_k":
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise AIPluginError(
                    AIPluginErrorCode.INVALID_REQUEST,
                    f"top_k 必须是 >= 1 的整数, 实际为 {val!r}",
                    capability="BacktestService.submit_backtest",
                )
            normalized[key] = int(val)
        elif key == "rebalance_freq":
            if not isinstance(val, str) or val not in _VALID_REBALANCE_FREQS:
                raise AIPluginError(
                    AIPluginErrorCode.INVALID_REQUEST,
                    f"rebalance_freq 仅支持 {sorted(_VALID_REBALANCE_FREQS)}, 实际为 {val!r}",
                    capability="BacktestService.submit_backtest",
                )
            normalized[key] = val
        elif key == "initial_cash":
            if not _is_finite_real(val) or float(val) <= 0.0:
                raise AIPluginError(
                    AIPluginErrorCode.INVALID_REQUEST,
                    f"initial_cash 必须是 > 0 的有限实数, 实际为 {val!r}",
                    capability="BacktestService.submit_backtest",
                )
            normalized[key] = float(val)
        elif key == "commission_rate":
            if not _is_finite_real(val) or not (0.0 <= float(val) < 1.0):
                raise AIPluginError(
                    AIPluginErrorCode.INVALID_REQUEST,
                    f"commission_rate 必须在 [0, 1) 范围内, 实际为 {val!r}",
                    capability="BacktestService.submit_backtest",
                )
            normalized[key] = float(val)
        elif key == "slippage_bps":
            if not _is_finite_real(val) or not (0.0 <= float(val) < 10_000.0):
                raise AIPluginError(
                    AIPluginErrorCode.INVALID_REQUEST,
                    f"slippage_bps 必须在 [0, 10000) 范围内, 实际为 {val!r}",
                    capability="BacktestService.submit_backtest",
                )
            normalized[key] = float(val)
    return normalized


class BacktestService:
    """面向本地 Python 调用与 MCP 适配器的回测任务管理服务"""

    def __init__(
        self,
        state_dir: str | Path | None = None,
        *,
        limits: RuntimeLimits | None = None,
        auto_start_worker: bool = True,
    ) -> None:
        self._state_dir = resolve_state_dir(state_dir)
        self._limits = limits or RuntimeLimits()
        self._auto_start_worker = auto_start_worker
        self._registry = SnapshotRegistry(self._state_dir)
        self._store = RunStore(self._state_dir / "runs.sqlite3")

    @property
    def state_dir(self) -> Path:
        return self._state_dir

    @property
    def limits(self) -> RuntimeLimits:
        return self._limits

    @property
    def registry(self) -> SnapshotRegistry:
        return self._registry

    @property
    def store(self) -> RunStore:
        return self._store

    @staticmethod
    def list_factor_operators() -> dict[str, Any]:
        """返回可配置因子算子清单: 数据源、参数类型/范围/默认值、合成方式与表达式节点"""
        return build_factor_catalog()

    def _factor_catalog_with_limits(self) -> dict[str, Any]:
        return build_factor_catalog(
            max_lookback=self._limits.max_factor_lookback,
            max_factors_per_bundle=self._limits.max_factors_per_bundle,
            max_expr_nodes=self._limits.max_expr_nodes,
            max_expr_depth=self._limits.max_expr_depth,
        )

    def _validate_factor_bundle(self, raw_bundle: Any) -> ValidatedFactorBundle:
        try:
            return validate_and_normalize_factor_bundle(
                raw_bundle,
                field_prefix="factor_bundle",
                max_lookback=self._limits.max_factor_lookback,
                max_factors=self._limits.max_factors_per_bundle,
                max_expr_nodes=self._limits.max_expr_nodes,
                max_expr_depth=self._limits.max_expr_depth,
            )
        except FactorSpecError as exc:
            details = {"field": exc.field} if exc.field else None
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                exc.message,
                hint="请先调用 eff_backtest_catalog 或 eff_list_factors 检查算子、参数约束与合成方式。",
                details=details,
                capability="BacktestService.validate_factor_bundle",
            ) from exc
        except EventFinanceError as exc:
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                str(exc),
                hint="请检查 factor_bundle 结构与字段取值。",
                capability="BacktestService.validate_factor_bundle",
            ) from exc

    def catalog(self) -> dict[str, Any]:
        """返回可用数据集快照、策略预设、开放因子算子、允许覆盖参数与运行上限"""
        presets = load_presets()
        snapshots = self._registry.list_snapshots()
        dataset_items: list[dict[str, Any]] = []
        for snap in snapshots:
            available = True
            unavailable_reason: str | None = None
            try:
                self._registry.verify_snapshot(snap)
            except AIPluginError as exc:
                available = False
                unavailable_reason = exc.message
            item = {
                "dataset_id": snap.dataset_id,
                "start_date": snap.start_date,
                "end_date": snap.end_date,
                "trading_days": snap.trading_days,
                "sha256": snap.sha256,
                "description": snap.description,
                "available": available,
            }
            if unavailable_reason is not None:
                item["unavailable_reason"] = unavailable_reason
            dataset_items.append(item)

        return {
            "datasets": dataset_items,
            "presets": [p.to_catalog_dict() for p in presets.values()],
            "factors": self._factor_catalog_with_limits(),
            "limits": self._limits.to_dict(),
            "artifact_kinds": list(ARTIFACT_KINDS),
        }

    def preview_factor(
        self,
        *,
        dataset_id: str,
        as_of: str,
        factor_bundle: Mapping[str, Any],
        tickers: list[str] | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """在指定交易日预览结构化因子组合的完整横截面有效样本、覆盖率与得分明细"""
        clean_dataset_id = _require_non_empty_str(dataset_id, name="dataset_id")
        as_of_str, as_of_dt = _parse_strict_iso_date(as_of, name="as_of")

        norm_tickers: list[str] | None = None
        if tickers is not None:
            if not isinstance(tickers, list) or len(tickers) == 0:
                raise AIPluginError(
                    AIPluginErrorCode.INVALID_REQUEST,
                    "tickers 必须是非空字符串数组或 null",
                    details={"field": "tickers"},
                    capability="BacktestService.preview_factor",
                )
            seen_tickers: dict[str, None] = {}
            for idx, raw_t in enumerate(tickers):
                if not isinstance(raw_t, str) or not raw_t.strip():
                    raise AIPluginError(
                        AIPluginErrorCode.INVALID_REQUEST,
                        f"tickers[{idx}] 必须是非空字符串",
                        details={"field": f"tickers[{idx}]"},
                        capability="BacktestService.preview_factor",
                    )
                seen_tickers[raw_t.strip()] = None
            norm_tickers = list(seen_tickers.keys())

        eff_limit = self._limits.default_preview_limit if limit is None else limit
        if (
            isinstance(eff_limit, bool)
            or not isinstance(eff_limit, int)
            or eff_limit < 1
            or eff_limit > self._limits.max_preview_limit
        ):
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                f"limit 必须是 1..{self._limits.max_preview_limit} 之间的整数, 实际为 {eff_limit!r}",
                details={"field": "limit"},
                capability="BacktestService.preview_factor",
            )

        validated = self._validate_factor_bundle(factor_bundle)
        snapshot = self._registry.get_snapshot(clean_dataset_id)
        db_file = self._registry.verify_snapshot(snapshot)

        if as_of_str < snapshot.start_date or as_of_str > snapshot.end_date:
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                (
                    f"as_of={as_of_str} 超出快照 {snapshot.dataset_id!r} "
                    f"覆盖范围 [{snapshot.start_date}, {snapshot.end_date}]"
                ),
                hint=f"请将 as_of 限制在 [{snapshot.start_date}, {snapshot.end_date}] 内。",
                details={"field": "as_of"},
                capability="BacktestService.preview_factor",
            )

        price_col = load_presets()["custom_factor"].defaults["price_col"]
        try:
            with get_duckdb(path=db_file, read_only=True) as con:
                cal = TradingCalendar.from_duckdb(con)
                if not cal.is_trading_day(as_of_dt):
                    raise AIPluginError(
                        AIPluginErrorCode.INVALID_REQUEST,
                        f"as_of={as_of_str} 不是快照 {snapshot.dataset_id!r} 的有效开盘交易日",
                        hint="请选择交易日历内的开盘日作为 as_of。",
                        details={"field": "as_of"},
                        capability="BacktestService.preview_factor",
                    )
                available_history_days = cal.index_of(as_of_dt) + 1
                clock = Clock(cal, start=as_of_dt, end=as_of_dt)
                pit = PITDataView(con, clock)
                univ_df = pit.universe()
                universe_tickers = (
                    sorted(univ_df["ticker"].astype(str).tolist()) if not univ_df.empty else []
                )
                panel = compute_factors_from_pit(
                    pit,
                    validated.config.factors,
                    price_col=price_col,
                )
        except AIPluginError:
            raise
        except Exception as exc:
            raise AIPluginError(
                AIPluginErrorCode.DATA_UNAVAILABLE,
                f"计算因子预览失败: {exc}",
                capability="BacktestService.preview_factor",
            ) from exc

        universe_size = len(universe_tickers)
        factor_cols = [fc.output_name for fc in validated.config.factors]
        ts = pd.Timestamp(as_of_dt)
        if not panel.empty and ts in panel.index.get_level_values("date"):
            raw_today = panel.xs(ts, level="date")
            today_df = raw_today.reindex(universe_tickers).loc[:, factor_cols]
        else:
            today_df = pd.DataFrame(
                index=pd.Index(universe_tickers, name="ticker"),
                columns=factor_cols,
                dtype="float64",
            )
        today_df = today_df.replace([float("inf"), float("-inf")], float("nan"))

        groups: pd.Series | None = None
        if validated.config.neutralize == "sub_industry" and not univ_df.empty:
            groups = univ_df.set_index("ticker")["sub_industry"]

        combined = combine_factor_scores(today_df, validated.config, groups=groups)
        ranks_series = combined.rank(method="min", ascending=False)

        factor_cov: dict[str, dict[str, Any]] = {}
        for col in factor_cols:
            col_s = today_df[col]
            valid_n = int(col_s.notna().sum()) if universe_size > 0 else 0
            missing_n = universe_size - valid_n
            factor_cov[col] = {
                "valid_count": valid_n,
                "missing_count": missing_n,
                "coverage": round(valid_n / universe_size, 6) if universe_size > 0 else 0.0,
            }
        comp_valid = int(combined.notna().sum()) if universe_size > 0 else 0
        comp_missing = universe_size - comp_valid
        coverage = {
            "universe_size": universe_size,
            "composite": {
                "valid_count": comp_valid,
                "missing_count": comp_missing,
                "coverage": round(comp_valid / universe_size, 6) if universe_size > 0 else 0.0,
            },
            "factors": factor_cov,
        }

        min_price_days_needed = 0
        for fc in validated.config.factors:
            op_spec = get_factor(fc.name)
            src = (op_spec.metadata or {}).get("source")
            req_lb = validated.factor_lookbacks[fc.output_name]
            need_days = req_lb + 1 if src in _RETURN_BASED_SOURCES else req_lb
            min_price_days_needed = max(min_price_days_needed, need_days)

        warnings: list[dict[str, Any]] = []
        if universe_size == 0:
            warnings.append(
                {
                    "code": "EMPTY_UNIVERSE",
                    "message": f"截至 {as_of_str} 没有可用 PIT 成分股快照",
                }
            )
        if available_history_days < min_price_days_needed:
            warnings.append(
                {
                    "code": "INSUFFICIENT_HISTORY",
                    "message": (
                        f"截至 {as_of_str} 可用历史交易日为 {available_history_days} 天, "
                        f"少于因子预热所需的 {min_price_days_needed} 个交易日"
                    ),
                }
            )
        if universe_size > 0 and comp_valid == 0:
            warnings.append(
                {
                    "code": "NO_VALID_SCORES",
                    "message": "当日全部成分股综合因子得分为缺失 (null)",
                }
            )
        elif universe_size > 0 and (
            comp_missing > 0 or any(v["missing_count"] > 0 for v in factor_cov.values())
        ):
            warnings.append(
                {
                    "code": "PARTIAL_MISSING",
                    "message": (
                        f"综合分有效样本 {comp_valid}/{universe_size}, "
                        f"缺失 {comp_missing} 只成分股 (已记为 null)"
                    ),
                }
            )

        universe_set = set(universe_tickers)
        if norm_tickers is not None:
            absent = [t for t in norm_tickers if t not in universe_set]
            if absent:
                warnings.append(
                    {
                        "code": "TICKERS_NOT_IN_UNIVERSE",
                        "message": f"部分指定标的在 {as_of_str} 的 PIT 成分股中不存在: {absent}",
                        "tickers": absent,
                    }
                )
            candidate_tickers = [t for t in norm_tickers if t in universe_set]
        else:
            candidate_tickers = universe_tickers

        univ_meta: dict[str, tuple[str | None, str | None]] = {}
        if not univ_df.empty:
            for row in univ_df.itertuples(index=False):
                name_val = row.name if pd.notna(row.name) else None
                sub_val = row.sub_industry if pd.notna(row.sub_industry) else None
                univ_meta[str(row.ticker)] = (
                    str(name_val) if name_val is not None else None,
                    str(sub_val) if sub_val is not None else None,
                )

        rows: list[dict[str, Any]] = []
        for ticker in candidate_tickers:
            row_vals = today_df.loc[ticker]
            f_vals: dict[str, float | None] = {}
            for col in factor_cols:
                raw_v = row_vals[col]
                if pd.notna(raw_v) and math.isfinite(float(raw_v)):
                    f_vals[col] = float(raw_v)
                else:
                    f_vals[col] = None

            comp_score: float | None = None
            if ticker in combined.index:
                raw_c = combined.loc[ticker]
                if pd.notna(raw_c) and math.isfinite(float(raw_c)):
                    comp_score = float(raw_c)

            rank_val: int | None = None
            if ticker in ranks_series.index and pd.notna(ranks_series.loc[ticker]):
                rank_val = int(ranks_series.loc[ticker])

            meta_name, meta_sub = univ_meta.get(ticker, (None, None))
            rows.append(
                {
                    "ticker": ticker,
                    "name": meta_name,
                    "sub_industry": meta_sub,
                    "factor_values": f_vals,
                    "composite_score": comp_score,
                    "rank": rank_val,
                }
            )

        rows.sort(key=lambda item: (item["rank"] is None, item["rank"] or 0, item["ticker"]))
        items = rows[:eff_limit]

        return {
            "dataset_id": snapshot.dataset_id,
            "dataset_sha256": snapshot.sha256,
            "as_of": as_of_str,
            "price_col": price_col,
            "universe_size": universe_size,
            "available_history_days": available_history_days,
            "required_lookback": validated.required_lookback,
            "factor_lookbacks": dict(validated.factor_lookbacks),
            "factor_bundle": validated.normalized,
            "factor_bundle_sha256": validated.sha256,
            "coverage": coverage,
            "warnings": warnings,
            "total_matched": len(rows),
            "count": len(items),
            "items": items,
        }

    def _resolve_actual_trading_range(
        self,
        snapshot: DatasetSnapshot,
        start_str: str,
        end_str: str,
    ) -> tuple[str, str, int]:
        db_file = self._registry.verify_snapshot(snapshot)
        if start_str < snapshot.start_date or end_str > snapshot.end_date:
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                (
                    f"请求区间 [{start_str}, {end_str}] 超出快照 {snapshot.dataset_id!r} "
                    f"覆盖范围 [{snapshot.start_date}, {snapshot.end_date}]"
                ),
                hint=f"请将 start_date 与 end_date 限制在 [{snapshot.start_date}, {snapshot.end_date}] 内。",
                capability="BacktestService.submit_backtest",
            )

        try:
            with get_duckdb(path=db_file, read_only=True) as con:
                cal = TradingCalendar.from_duckdb(con, start=start_str, end=end_str)
        except EventFinanceError as exc:
            if exc.code == ClockErrorCode.EMPTY_CALENDAR:
                raise AIPluginError(
                    AIPluginErrorCode.NO_TRADING_DAYS,
                    f"请求区间 [{start_str}, {end_date_str(end_str)}] 内没有有效开盘交易日",
                    hint="请扩大日期区间或避开全休市周末/节假日区间。",
                    capability="BacktestService.submit_backtest",
                ) from exc
            raise AIPluginError(
                AIPluginErrorCode.DATA_UNAVAILABLE,
                f"查询数据快照交易日历失败: {exc}",
                capability="BacktestService.submit_backtest",
            ) from exc
        except Exception as exc:
            raise AIPluginError(
                AIPluginErrorCode.DATA_UNAVAILABLE,
                f"打开只读 DuckDB 快照失败: {exc}",
                capability="BacktestService.submit_backtest",
            ) from exc

        n_days = len(cal)
        if n_days > self._limits.max_trading_days:
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                (
                    f"请求区间包含 {n_days} 个交易日, 超过单次上限 "
                    f"{self._limits.max_trading_days} 个交易日"
                ),
                hint="请缩小日期区间后分批提交。",
                capability="BacktestService.submit_backtest",
            )
        return cal.start_date.isoformat(), cal.end_date.isoformat(), n_days

    def submit_backtest(
        self,
        *,
        request_id: str,
        dataset_id: str,
        preset_id: str,
        start_date: str,
        end_date: str,
        overrides: Mapping[str, Any] | None = None,
        factor_bundle: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """校验、冻结参数并入队回测任务 (支持 request_id 幂等去重)"""
        clean_req_id = _require_non_empty_str(request_id, name="request_id")
        clean_dataset_id = _require_non_empty_str(dataset_id, name="dataset_id")
        clean_preset_id = _require_non_empty_str(preset_id, name="preset_id")

        req_start_str, req_start_dt = _parse_strict_iso_date(start_date, name="start_date")
        req_end_str, req_end_dt = _parse_strict_iso_date(end_date, name="end_date")
        if req_start_dt > req_end_dt:
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                f"start_date ({req_start_str}) 不能晚于 end_date ({req_end_str})",
                capability="BacktestService.submit_backtest",
            )

        presets = load_presets()
        preset = presets.get(clean_preset_id)
        if preset is None:
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                f"未知的 preset_id: {clean_preset_id!r}, 可选值: {list(presets.keys())}",
                hint="请先调用 eff_backtest_catalog 查看可用预设。",
                capability="BacktestService.submit_backtest",
            )

        frozen_bundle: dict[str, Any] | None = None
        bundle_sha256: str | None = None
        if preset.requires_factor_bundle:
            if factor_bundle is None:
                raise AIPluginError(
                    AIPluginErrorCode.INVALID_REQUEST,
                    f"preset_id={clean_preset_id!r} 时必须提供 factor_bundle",
                    hint="请传入结构化 factor_bundle (或先用 eff_preview_factor 验证后再提交)。",
                    details={"field": "factor_bundle"},
                    capability="BacktestService.submit_backtest",
                )
            validated = self._validate_factor_bundle(factor_bundle)
            frozen_bundle = validated.normalized
            bundle_sha256 = validated.sha256
        else:
            if factor_bundle is not None:
                raise AIPluginError(
                    AIPluginErrorCode.INVALID_REQUEST,
                    f"preset_id={clean_preset_id!r} 不接受自定义 factor_bundle",
                    hint="如需使用自定义因子组合, 请将 preset_id 设为 'custom_factor'。",
                    details={"field": "factor_bundle"},
                    capability="BacktestService.submit_backtest",
                )
            if preset.factor_bundle is not None:
                validated = canonicalize_factor_bundle_config(
                    preset.factor_bundle,
                    max_lookback=10_000_000,
                    max_factors=10_000,
                    max_expr_nodes=10_000,
                    max_expr_depth=100,
                )
                frozen_bundle = validated.normalized
                bundle_sha256 = validated.sha256

        norm_overrides = _validate_and_normalize_overrides(overrides, preset=preset)
        snapshot = self._registry.get_snapshot(clean_dataset_id)
        actual_start_str, actual_end_str, n_trading_days = self._resolve_actual_trading_range(
            snapshot,
            req_start_str,
            req_end_str,
        )

        canonical_request: dict[str, Any] = {
            "dataset_id": clean_dataset_id,
            "preset_id": clean_preset_id,
            "start_date": req_start_str,
            "end_date": req_end_str,
            "overrides": norm_overrides,
        }
        if preset.requires_factor_bundle:
            canonical_request["factor_bundle_sha256"] = bundle_sha256
        fingerprint = hashlib.sha256(
            json.dumps(canonical_request, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        effective_config: dict[str, Any] = {
            "strategy_name": preset.strategy_name,
            "factor_config": preset.factor_config,
            **preset.defaults,
            **norm_overrides,
        }
        if preset.strategy_name == "equal_weight_all":
            effective_config["top_k"] = None

        frozen_payload = {
            "dataset_snapshot": snapshot.to_dict(),
            "effective_config": effective_config,
            "factor_bundle": frozen_bundle,
            "factor_bundle_sha256": bundle_sha256,
            "engine_info": collect_engine_info(),
        }

        outcome = self._store.enqueue_run(
            request_id=clean_req_id,
            request_fingerprint=fingerprint,
            request_payload=canonical_request,
            dataset_id=clean_dataset_id,
            dataset_sha256=snapshot.sha256,
            preset_id=clean_preset_id,
            requested_start_date=req_start_str,
            requested_end_date=req_end_str,
            actual_start_date=actual_start_str,
            actual_end_date=actual_end_str,
            n_trading_days=n_trading_days,
            frozen_payload=frozen_payload,
            max_queued_runs=self._limits.max_queued_runs,
        )
        rec = outcome.record

        if rec.status == "queued" and self._auto_start_worker:
            from event_finance_frame.ai.worker import ensure_worker_running

            ensure_worker_running(self._state_dir, limits=self._limits)

        resp: dict[str, Any] = {
            "run_id": rec.run_id,
            "request_id": rec.request_id,
            "status": rec.status,
            "deduplicated": outcome.deduplicated,
            "dataset_id": rec.dataset_id,
            "preset_id": rec.preset_id,
            "factor_bundle_sha256": bundle_sha256,
            "requested_range": {
                "start_date": rec.requested_start_date,
                "end_date": rec.requested_end_date,
            },
            "actual_range": {
                "start_date": rec.actual_start_date,
                "end_date": rec.actual_end_date,
                "n_trading_days": rec.n_trading_days,
            },
            "estimated_seconds": _estimate_runtime_seconds(
                rec.preset_id,
                effective_config["rebalance_freq"],
                rec.n_trading_days,
            ),
        }
        if rec.status in {"queued", "running"}:
            resp["poll_after_seconds"] = self._limits.default_poll_after_seconds
        return resp

    def _format_run_response(self, rec: RunRecord) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "run_id": rec.run_id,
            "request_id": rec.request_id,
            "status": rec.status,
            "dataset_id": rec.dataset_id,
            "dataset_sha256": rec.dataset_sha256,
            "preset_id": rec.preset_id,
            "requested_range": {
                "start_date": rec.requested_start_date,
                "end_date": rec.requested_end_date,
            },
            "actual_range": {
                "start_date": rec.actual_start_date,
                "end_date": rec.actual_end_date,
                "n_trading_days": rec.n_trading_days,
            },
            "timestamps": {
                "created_at": rec.created_at,
                "started_at": rec.started_at,
                "finished_at": rec.finished_at,
            },
        }

        if rec.status in {"queued", "running"}:
            payload["poll_after_seconds"] = self._limits.default_poll_after_seconds
            return payload

        if rec.status == "failed":
            payload["error"] = {
                "code": rec.error_code or str(AIPluginErrorCode.RUN_FAILED),
                "message": rec.error_message or "回测运行失败",
                "hint": rec.error_hint,
            }
            return payload

        if rec.artifact_dir is None or not validate_artifact_dir(rec.artifact_dir):
            raise AIPluginError(
                AIPluginErrorCode.RUN_FAILED,
                f"回测 {rec.run_id} 产物目录缺失或损坏",
                capability="BacktestService.get_run",
            )
        art_dir = Path(rec.artifact_dir)
        manifest = json.loads((art_dir / "manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((art_dir / "summary.json").read_text(encoding="utf-8"))
        warnings = summary.pop("warnings", [])
        available_artifacts = summary.pop("available_artifacts", list(ARTIFACT_KINDS))
        payload["effective_config"] = manifest["effective_config"]
        payload["factor_bundle"] = manifest.get("factor_bundle")
        payload["factor_bundle_sha256"] = manifest.get("factor_bundle_sha256")
        payload["dataset"] = manifest["dataset"]
        payload["methodology"] = manifest["methodology"]
        payload["engine"] = manifest["engine"]
        payload["summary"] = summary
        payload["warnings"] = warnings
        payload["available_artifacts"] = available_artifacts
        return payload

    def get_run(self, run_id: str, *, wait_seconds: float = 0.0) -> dict[str, Any]:
        """查询运行状态与结果 (支持可选 wait_seconds 短等待以减少空转轮询)"""
        clean_run_id = _require_non_empty_str(run_id, name="run_id")
        if (
            not _is_finite_real(wait_seconds)
            or float(wait_seconds) < 0.0
            or float(wait_seconds) > self._limits.max_wait_seconds
        ):
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                f"wait_seconds 必须在 [0, {self._limits.max_wait_seconds}] 范围内, 实际为 {wait_seconds!r}",
                capability="BacktestService.get_run",
            )

        rec = self._store.get_run(clean_run_id)
        wait_s = float(wait_seconds)
        if rec.status in {"queued", "running"}:
            if self._auto_start_worker:
                from event_finance_frame.ai.worker import ensure_worker_running

                ensure_worker_running(self._state_dir, limits=self._limits)
            deadline = time.monotonic() + wait_s
            while rec.status in {"queued", "running"} and time.monotonic() < deadline:
                time.sleep(min(0.15, max(0.01, deadline - time.monotonic())))
                rec = self._store.get_run(clean_run_id)

        return self._format_run_response(rec)

    def list_runs(
        self,
        *,
        limit: int = 20,
        status: str | None = None,
        preset_id: str | None = None,
        dataset_id: str | None = None,
    ) -> dict[str, Any]:
        """列出最近的回测运行记录"""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 100:
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                f"limit 必须是 1..100 之间的整数, 实际为 {limit!r}",
                capability="BacktestService.list_runs",
            )
        if status is not None and status not in _VALID_STATUSES:
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                f"status 仅支持 {sorted(_VALID_STATUSES)}, 实际为 {status!r}",
                capability="BacktestService.list_runs",
            )
        if preset_id is not None:
            preset_id = _require_non_empty_str(preset_id, name="preset_id")
        if dataset_id is not None:
            dataset_id = _require_non_empty_str(dataset_id, name="dataset_id")

        rows = self._store.list_runs(
            limit=limit,
            status=status,
            preset_id=preset_id,
            dataset_id=dataset_id,
        )
        items = [
            {
                "run_id": r.run_id,
                "request_id": r.request_id,
                "status": r.status,
                "dataset_id": r.dataset_id,
                "preset_id": r.preset_id,
                "requested_range": {
                    "start_date": r.requested_start_date,
                    "end_date": r.requested_end_date,
                },
                "actual_range": {
                    "start_date": r.actual_start_date,
                    "end_date": r.actual_end_date,
                    "n_trading_days": r.n_trading_days,
                },
                "created_at": r.created_at,
                "finished_at": r.finished_at,
            }
            for r in rows
        ]
        return {"runs": items, "count": len(items)}

    def compare_runs(
        self,
        run_ids: list[str],
        *,
        baseline_run_id: str | None = None,
        benchmark_run_id: str | None = None,
    ) -> dict[str, Any]:
        """并排对比多个已完成回测: 绩效摘要、配置差异、相对基准差值与可比性提示

        额外传入 benchmark_run_id 时, 每个 run 还会得到相对该基准的超额收益、跟踪误差、
        信息比率与逐年超额 (全部按两者共同交易日对齐, 不要求区间完全一致)。
        """
        if not isinstance(run_ids, list) or not 2 <= len(run_ids) <= 10:
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                f"run_ids 必须是 2~10 个 run_id 组成的数组, 实际为 {run_ids!r}",
                capability="BacktestService.compare_runs",
            )
        cleaned = [_require_non_empty_str(item, name="run_ids[]") for item in run_ids]
        if len(set(cleaned)) != len(cleaned):
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                "run_ids 中存在重复的 run_id",
                capability="BacktestService.compare_runs",
            )
        baseline = (
            cleaned[0]
            if baseline_run_id is None
            else _require_non_empty_str(baseline_run_id, name="baseline_run_id")
        )
        if baseline not in cleaned:
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                f"baseline_run_id {baseline!r} 不在 run_ids 中",
                capability="BacktestService.compare_runs",
            )

        records: dict[str, tuple[RunRecord, Path]] = {}
        runs: list[dict[str, Any]] = []
        for run_id in cleaned:
            rec, art_dir = self._require_succeeded_artifact(run_id)
            records[run_id] = (rec, art_dir)
            manifest = json.loads((art_dir / "manifest.json").read_text(encoding="utf-8"))
            summary = json.loads((art_dir / "summary.json").read_text(encoding="utf-8"))
            summary.pop("warnings", None)
            summary.pop("available_artifacts", None)
            raw_bundle = manifest.get("factor_bundle")
            if isinstance(raw_bundle, Mapping) and raw_bundle:
                norm_bundle_view: dict[str, Any] | None = {
                    "name": raw_bundle.get("name"),
                    "combine": raw_bundle.get("combine"),
                    "winsorize": raw_bundle.get("winsorize"),
                    "neutralize": raw_bundle.get("neutralize") or "none",
                    "factors": [
                        {
                            "name": factor.get("name"),
                            "alias": factor.get("alias"),
                            "weight": factor.get("weight"),
                            "params": dict(factor.get("params") or {}),
                        }
                        for factor in raw_bundle.get("factors") or []
                    ],
                }
            else:
                norm_bundle_view = None
            runs.append(
                {
                    "run_id": run_id,
                    "request_id": rec.request_id,
                    "preset_id": rec.preset_id,
                    "dataset_id": rec.dataset_id,
                    "dataset_sha256": rec.dataset_sha256,
                    "actual_range": {
                        "start_date": rec.actual_start_date,
                        "end_date": rec.actual_end_date,
                        "n_trading_days": rec.n_trading_days,
                    },
                    "summary": summary,
                    "effective_config": manifest["effective_config"],
                    "factor_bundle": norm_bundle_view,
                    "factor_bundle_sha256": manifest.get("factor_bundle_sha256"),
                }
            )

        # 可比性: 数据快照与实际交易区间必须一致, 否则收益/风险指标不能横向比较
        first = runs[0]
        notes: list[str] = []
        for item in runs[1:]:
            if item["dataset_sha256"] != first["dataset_sha256"]:
                notes.append(
                    f"{item['run_id']} 的数据快照 ({item['dataset_id']}) 与 "
                    f"{first['run_id']} 不同, 收益/风险指标不可直接比较。"
                )
            same_range = (
                item["actual_range"]["start_date"] == first["actual_range"]["start_date"]
                and item["actual_range"]["end_date"] == first["actual_range"]["end_date"]
                and item["actual_range"]["n_trading_days"]
                == first["actual_range"]["n_trading_days"]
            )
            if not same_range:
                notes.append(
                    f"{item['run_id']} 的实际区间 {item['actual_range']['start_date']}~"
                    f"{item['actual_range']['end_date']} 与 {first['run_id']} 的 "
                    f"{first['actual_range']['start_date']}~{first['actual_range']['end_date']} "
                    "不同, 收益/风险指标不可直接比较。"
                )

        # 配置差异: 只列出各 run 取值不一致的字段 (因子组合按名称+权重比较)
        config_values: dict[str, dict[str, Any]] = {}
        for item in runs:
            for key, val in item["effective_config"].items():
                config_values.setdefault(key, {})[item["run_id"]] = val
            config_values.setdefault("factor_bundle", {})[item["run_id"]] = item["factor_bundle"]
        config_diff = [
            {"field": key, "values": values}
            for key, values in config_values.items()
            if len({_canonical_json(val) for val in values.values()}) > 1
        ]

        baseline_summary = next(
            item["summary"] for item in runs if item["run_id"] == baseline
        )
        deltas: dict[str, dict[str, float]] = {}
        for item in runs:
            if item["run_id"] == baseline:
                continue
            row: dict[str, float] = {}
            for key in _COMPARE_METRICS:
                base_val = baseline_summary.get(key)
                cur_val = item["summary"].get(key)
                if _is_finite_real(base_val) and _is_finite_real(cur_val):
                    row[key] = round(float(cur_val) - float(base_val), 10)
            deltas[item["run_id"]] = row

        best_by: dict[str, dict[str, Any]] = {}
        for key, direction in _COMPARE_BEST_BY:
            candidates = [
                (item["run_id"], item["summary"][key])
                for item in runs
                if _is_finite_real(item["summary"].get(key))
            ]
            if not candidates:
                continue
            pick_max = direction == "max"
            winner = (max if pick_max else min)(candidates, key=lambda pair: pair[1])
            best_by[key] = {"run_id": winner[0], "value": winner[1]}

        # 基准对比: 按共同交易日对齐, 给出超额收益/跟踪误差/信息比率与逐年超额
        benchmark_payload: dict[str, Any] | None = None
        if benchmark_run_id is not None:
            bench_id = _require_non_empty_str(benchmark_run_id, name="benchmark_run_id")
            if bench_id in records:
                bench_rec, bench_dir = records[bench_id]
            else:
                bench_rec, bench_dir = self._require_succeeded_artifact(bench_id)
            bench_manifest = json.loads(
                (bench_dir / "manifest.json").read_text(encoding="utf-8")
            )
            bench_series = self._load_equity_series(bench_rec.run_id, bench_dir)
            benchmark_payload = {
                "run_id": bench_id,
                "preset_id": bench_rec.preset_id,
                "dataset_id": bench_rec.dataset_id,
                "actual_range": {
                    "start_date": bench_rec.actual_start_date,
                    "end_date": bench_rec.actual_end_date,
                    "n_trading_days": bench_rec.n_trading_days,
                },
                "effective_config": bench_manifest["effective_config"],
            }
            for item in runs:
                series = self._load_equity_series(item["run_id"], records[item["run_id"]][1])
                item["excess_vs_benchmark"] = self._excess_metrics(
                    series,
                    bench_series,
                    run_initial_cash=item["summary"]["initial_cash"],
                    bench_initial_cash=bench_manifest["effective_config"]["initial_cash"],
                )

        return {
            "baseline_run_id": baseline,
            "comparable": not notes,
            "comparability_notes": notes,
            "benchmark": benchmark_payload,
            "runs": runs,
            "config_diff": config_diff,
            "deltas_vs_baseline": deltas,
            "best_by": best_by,
        }

    def _require_succeeded_artifact(self, run_id: str) -> tuple[RunRecord, Path]:
        """取回已成功完成且产物完整的运行记录与产物目录"""
        rec = self._store.get_run(run_id)
        if rec.status in {"queued", "running"}:
            raise AIPluginError(
                AIPluginErrorCode.RESULT_NOT_READY,
                f"回测 {run_id} 尚未完成 (当前状态: {rec.status}), 无法参与对比",
                hint="请先用 eff_get_run 等到该 run 变为 succeeded 再对比。",
                capability="BacktestService.compare_runs",
            )
        if rec.status == "failed":
            raise AIPluginError(
                AIPluginErrorCode.RUN_FAILED,
                f"回测 {run_id} 运行失败 ({rec.error_code}): {rec.error_message}",
                hint=rec.error_hint,
                capability="BacktestService.compare_runs",
            )
        if rec.artifact_dir is None or not validate_artifact_dir(rec.artifact_dir):
            raise AIPluginError(
                AIPluginErrorCode.RUN_FAILED,
                f"回测 {run_id} 产物目录缺失或损坏",
                capability="BacktestService.compare_runs",
            )
        return rec, Path(rec.artifact_dir)

    def _load_equity_series(self, run_id: str, art_dir: Path) -> dict[str, float]:
        """读取完整每日净值序列 (自动翻页), 用于基准对比"""
        series: dict[str, float] = {}
        cursor: str | None = None
        guard = 0
        while True:
            page = read_artifact_page(
                art_dir,
                run_id=run_id,
                kind="equity_curve",
                cursor=cursor,
                limit=self._limits.max_page_limit,
                max_limit=self._limits.max_page_limit,
            )
            for item in page["items"]:
                series[item["date"]] = float(item["equity"])
            guard += 1
            if not page["has_more"] or guard >= 200:
                break
            cursor = page["next_cursor"]
        return series

    @staticmethod
    def _excess_metrics(
        run_series: dict[str, float],
        bench_series: dict[str, float],
        *,
        run_initial_cash: float,
        bench_initial_cash: float,
    ) -> dict[str, Any]:
        """按共同交易日对齐, 计算超额收益、跟踪误差、信息比率与逐年超额"""
        dates = sorted(set(run_series) & set(bench_series))
        if len(dates) < 2:
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                "基准与待对比 run 的共同交易日不足 2 天, 无法计算超额指标",
                hint="请换一个与该 run 区间有重叠的基准 run。",
                capability="BacktestService.compare_runs",
            )
        first_date = dates[0]
        run_base, bench_base = run_series[first_date], bench_series[first_date]
        levels = [(run_series[dt], bench_series[dt]) for dt in dates]
        if first_date == min(run_series) == min(bench_series):
            run_base, bench_base = run_initial_cash, bench_initial_cash
            levels.insert(0, (run_base, bench_base))
        active = [
            run_now / run_prev - bench_now / bench_prev
            for (run_prev, bench_prev), (run_now, bench_now) in itertools.pairwise(levels)
        ]
        mean_active = sum(active) / len(active)
        if len(active) > 1:
            var = sum((x - mean_active) ** 2 for x in active) / (len(active) - 1)
            tracking_error = math.sqrt(var) * math.sqrt(252.0)
        else:
            tracking_error = 0.0
        annualized_excess = mean_active * 252.0
        information_ratio = (
            round(annualized_excess / tracking_error, 4) if tracking_error > 0.0 else None
        )
        run_total = run_series[dates[-1]] / run_base - 1.0
        bench_total = bench_series[dates[-1]] / bench_base - 1.0
        cumulative_excess = (1.0 + run_total) / (1.0 + bench_total) - 1.0

        by_year: dict[str, list[str]] = {}
        for dt in dates:
            by_year.setdefault(dt[:4], []).append(dt)
        yearly: list[dict[str, Any]] = []
        run_prev, bench_prev = run_base, bench_base
        for year in sorted(by_year):
            last = by_year[year][-1]
            year_run = run_series[last] / run_prev - 1.0
            year_bench = bench_series[last] / bench_prev - 1.0
            yearly.append(
                {
                    "year": year,
                    "portfolio_return": round(year_run, 6),
                    "benchmark_return": round(year_bench, 6),
                    "excess_return": round(year_run - year_bench, 6),
                }
            )
            run_prev, bench_prev = run_series[last], bench_series[last]

        return {
            "common_trading_days": len(dates),
            "cumulative_excess_return": round(cumulative_excess, 6),
            "annualized_excess_return": round(annualized_excess, 6),
            "tracking_error": round(tracking_error, 6),
            "information_ratio": information_ratio,
            "yearly": yearly,
        }

    def read_artifact(
        self,
        run_id: str,
        kind: str,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        ticker: str | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """分页读取已完成运行的明细产物"""
        clean_run_id = _require_non_empty_str(run_id, name="run_id")
        rec = self._store.get_run(clean_run_id)
        if rec.status in {"queued", "running"}:
            raise AIPluginError(
                AIPluginErrorCode.RESULT_NOT_READY,
                f"回测 {clean_run_id} 尚未完成 (当前状态: {rec.status})",
                hint="请先通过 eff_get_run 等待状态变为 succeeded 后再读取明细产物。",
                capability="BacktestService.read_artifact",
            )
        if rec.status == "failed":
            raise AIPluginError(
                AIPluginErrorCode.RUN_FAILED,
                f"回测 {clean_run_id} 运行失败 ({rec.error_code}): {rec.error_message}",
                hint=rec.error_hint,
                capability="BacktestService.read_artifact",
            )
        if rec.artifact_dir is None:
            raise AIPluginError(
                AIPluginErrorCode.RUN_FAILED,
                f"回测 {clean_run_id} 缺少产物目录记录",
                capability="BacktestService.read_artifact",
            )

        page_limit = self._limits.default_page_limit if limit is None else limit
        return read_artifact_page(
            rec.artifact_dir,
            run_id=clean_run_id,
            kind=kind,
            start_date=start_date,
            end_date=end_date,
            ticker=ticker,
            cursor=cursor,
            limit=page_limit,
            max_limit=self._limits.max_page_limit,
        )


def end_date_str(val: str) -> str:
    return val
