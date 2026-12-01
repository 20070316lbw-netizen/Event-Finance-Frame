"""固定 JSON 表达式树因子算子 (支持 log_return / lag / rolling_sum / rolling_std / div)"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from event_finance_frame.error import EventFinanceError, FactorErrorCode
from event_finance_frame.factors import factor

__all__ = [
    "DEFAULT_MAX_EXPR_DEPTH",
    "DEFAULT_MAX_EXPR_LOOKBACK",
    "DEFAULT_MAX_EXPR_NODES",
    "EXPR_OPS",
    "FactorSpecError",
    "expr_factor",
    "expr_node_catalog",
    "infer_expr_lookback",
    "validate_and_normalize_expr",
]

EXPR_OPS: frozenset[str] = frozenset(
    {"log_return", "lag", "rolling_sum", "rolling_std", "div"}
)
DEFAULT_MAX_EXPR_NODES = 15
DEFAULT_MAX_EXPR_DEPTH = 6
DEFAULT_MAX_EXPR_LOOKBACK = 504
_ZERO_TOL = 1e-12


class FactorSpecError(EventFinanceError):
    """因子配置、算子参数或表达式树校验失败 (携带精确字段路径)"""

    def __init__(
        self,
        message: str,
        *,
        field: str | None = None,
        code: FactorErrorCode = FactorErrorCode.INVALID_CONFIG,
        capability: str | None = None,
    ) -> None:
        super().__init__(code, message, capability=capability)
        self.message = message
        self.field = field


def _require_int_field(
    val: Any,
    *,
    field: str,
    min_value: int,
    label: str,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_value:
        raise FactorSpecError(
            f"{field} ({label}) 必须是 >= {min_value} 的整数, 实际为 {val!r}",
            field=field,
            code=FactorErrorCode.INVALID_ARGUMENT,
            capability="expr",
        )
    return int(val)


def _check_allowed_keys(
    node: Mapping[str, Any],
    allowed: set[str],
    *,
    field_path: str,
    op: str,
) -> None:
    for raw_key in node:
        if not isinstance(raw_key, str) or raw_key not in allowed:
            raise FactorSpecError(
                f"{field_path} ({op}) 包含未知字段 {raw_key!r}, 允许字段: {sorted(allowed)}",
                field=f"{field_path}.{raw_key}",
                capability="expr",
            )


def validate_and_normalize_expr(
    node: Any,
    *,
    field_path: str = "expr",
    max_nodes: int = DEFAULT_MAX_EXPR_NODES,
    max_depth: int = DEFAULT_MAX_EXPR_DEPTH,
    max_lookback: int = DEFAULT_MAX_EXPR_LOOKBACK,
) -> tuple[dict[str, Any], int]:
    """递归校验、规范化表达式树并推导所需最小对数收益率历史长度"""
    node_count = [0]

    def _walk(cur: Any, path: str, depth: int) -> tuple[dict[str, Any], int]:
        if depth > max_depth:
            raise FactorSpecError(
                f"{path} 嵌套深度 {depth} 超过上限 {max_depth}",
                field=path,
                capability="expr",
            )
        if not isinstance(cur, Mapping):
            raise FactorSpecError(
                f"{path} 必须是 JSON 对象, 实际为 {type(cur).__name__}",
                field=path,
                capability="expr",
            )

        node_count[0] += 1
        if node_count[0] > max_nodes:
            raise FactorSpecError(
                f"{field_path} 节点总数超过上限 {max_nodes}",
                field=path,
                capability="expr",
            )

        op = cur.get("op")
        if not isinstance(op, str) or op not in EXPR_OPS:
            raise FactorSpecError(
                f"{path}.op 必须是 {sorted(EXPR_OPS)} 之一, 实际为 {op!r}",
                field=f"{path}.op",
                capability="expr",
            )

        if op == "log_return":
            _check_allowed_keys(cur, {"op"}, field_path=path, op=op)
            return {"op": "log_return"}, 1

        if op == "lag":
            _check_allowed_keys(cur, {"op", "input", "periods"}, field_path=path, op=op)
            if "input" not in cur:
                raise FactorSpecError(f"{path}.input 缺失", field=f"{path}.input", capability="expr")
            if "periods" not in cur:
                raise FactorSpecError(
                    f"{path}.periods 缺失", field=f"{path}.periods", capability="expr"
                )
            periods = _require_int_field(
                cur["periods"],
                field=f"{path}.periods",
                min_value=0,
                label="lag.periods",
            )
            child_norm, child_lb = _walk(cur["input"], f"{path}.input", depth + 1)
            return {"input": child_norm, "op": "lag", "periods": periods}, child_lb + periods

        if op in {"rolling_sum", "rolling_std"}:
            _check_allowed_keys(cur, {"op", "input", "window"}, field_path=path, op=op)
            if "input" not in cur:
                raise FactorSpecError(f"{path}.input 缺失", field=f"{path}.input", capability="expr")
            if "window" not in cur:
                raise FactorSpecError(
                    f"{path}.window 缺失", field=f"{path}.window", capability="expr"
                )
            min_win = 2 if op == "rolling_std" else 1
            window = _require_int_field(
                cur["window"],
                field=f"{path}.window",
                min_value=min_win,
                label=f"{op}.window",
            )
            child_norm, child_lb = _walk(cur["input"], f"{path}.input", depth + 1)
            return (
                {"input": child_norm, "op": op, "window": window},
                child_lb + window - 1,
            )

        # op == "div"
        _check_allowed_keys(cur, {"op", "left", "right"}, field_path=path, op=op)
        if "left" not in cur:
            raise FactorSpecError(f"{path}.left 缺失", field=f"{path}.left", capability="expr")
        if "right" not in cur:
            raise FactorSpecError(f"{path}.right 缺失", field=f"{path}.right", capability="expr")
        left_norm, left_lb = _walk(cur["left"], f"{path}.left", depth + 1)
        right_norm, right_lb = _walk(cur["right"], f"{path}.right", depth + 1)
        return (
            {"left": left_norm, "op": "div", "right": right_norm},
            max(left_lb, right_lb),
        )

    normalized, lookback = _walk(node, field_path, 1)
    if lookback > max_lookback:
        raise FactorSpecError(
            f"{field_path} 推导回看长度 {lookback} 超过上限 {max_lookback}",
            field=field_path,
            capability="expr",
        )
    return normalized, lookback


def infer_expr_lookback(
    expr: Mapping[str, Any],
    *,
    max_nodes: int = DEFAULT_MAX_EXPR_NODES,
    max_depth: int = DEFAULT_MAX_EXPR_DEPTH,
    max_lookback: int = DEFAULT_MAX_EXPR_LOOKBACK,
) -> int:
    """校验表达式树并推导所需最小对数收益率历史期数"""
    _, lookback = validate_and_normalize_expr(
        expr,
        field_path="expr",
        max_nodes=max_nodes,
        max_depth=max_depth,
        max_lookback=max_lookback,
    )
    return lookback


def expr_node_catalog() -> list[dict[str, Any]]:
    """返回开放给 AI 的 JSON 表达式节点目录"""
    return [
        {
            "op": "log_return",
            "arity": 0,
            "fields": ["op"],
            "description": "从 PITDataView.log_returns() 读取单日对数收益率",
        },
        {
            "op": "lag",
            "arity": 1,
            "fields": ["op", "input", "periods"],
            "constraints": {"periods": {"type": "int", "min": 0}},
            "description": "按标的沿交易日序列滞后 periods 期 (回看增加 periods)",
        },
        {
            "op": "rolling_sum",
            "arity": 1,
            "fields": ["op", "input", "window"],
            "constraints": {"window": {"type": "int", "min": 1}},
            "description": "逐标的滚动求和 (window >= 1, 窗口内全部有效才计算, 回看增加 window - 1)",
        },
        {
            "op": "rolling_std",
            "arity": 1,
            "fields": ["op", "input", "window"],
            "constraints": {"window": {"type": "int", "min": 2}},
            "description": "逐标的样本标准差 ddof=1 (window >= 2, 窗口内全部有效才计算, 回看增加 window - 1)",
        },
        {
            "op": "div",
            "arity": 2,
            "fields": ["op", "left", "right"],
            "description": "逐点除法 left / right (除零或非有限结果记为缺失 NaN, 回看取左右最大值)",
        },
    ]


def _eval_node(node: Mapping[str, Any], base_lr: pd.Series) -> pd.Series:
    op = node["op"]
    if op == "log_return":
        return base_lr

    if op == "lag":
        child = _eval_node(node["input"], base_lr)
        periods = int(node["periods"])
        if periods == 0:
            return child
        out = child.groupby(level="ticker", sort=False).shift(periods).reindex(base_lr.index)
        return out.replace([np.inf, -np.inf], np.nan)

    if op == "rolling_sum":
        child = _eval_node(node["input"], base_lr)
        window = int(node["window"])
        out = (
            child.groupby(level="ticker", sort=False)
            .rolling(window=window, min_periods=window)
            .sum()
            .droplevel(0)
            .reindex(base_lr.index)
        )
        return out.replace([np.inf, -np.inf], np.nan)

    if op == "rolling_std":
        child = _eval_node(node["input"], base_lr)
        window = int(node["window"])
        out = (
            child.groupby(level="ticker", sort=False)
            .rolling(window=window, min_periods=window)
            .std(ddof=1)
            .droplevel(0)
            .reindex(base_lr.index)
        )
        return out.replace([np.inf, -np.inf], np.nan)

    # op == "div"
    left = _eval_node(node["left"], base_lr)
    right = _eval_node(node["right"], base_lr)
    denom = right.where(right.abs() > _ZERO_TOL)
    out = (left / denom).reindex(base_lr.index)
    return out.replace([np.inf, -np.inf], np.nan)


@factor(
    "expr",
    source="log_returns",
    lookback=lambda expr, **_: infer_expr_lookback(expr),
    description="基于固定 JSON 表达式树的自定义对数收益率因子 (支持 log_return / lag / rolling_sum / rolling_std / div)",
)
def expr_factor(
    log_returns: pd.DataFrame | pd.Series,
    expr: Mapping[str, Any],
    *,
    col: str = "log_return",
) -> pd.Series:
    """按给定 JSON 表达式树逐标的滚动求值 (窗口全有效才计算, 除零记为 NaN)"""
    cap = "expr"
    norm_expr, _ = validate_and_normalize_expr(expr, field_path="expr")

    if isinstance(log_returns, pd.DataFrame):
        if col not in log_returns.columns:
            raise EventFinanceError(
                FactorErrorCode.MISSING_COLUMN,
                f"输入 DataFrame 缺少对数收益率列 {col!r}",
                capability=cap,
            )
        series = log_returns[col]
    else:
        series = log_returns

    if series.empty:
        return pd.Series(dtype="float64", index=series.index, name="expr")

    base_lr = series.astype("float64").replace([np.inf, -np.inf], np.nan)
    result = _eval_node(norm_expr, base_lr).astype("float64")
    result.name = "expr"
    return result
