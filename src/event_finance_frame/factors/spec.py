"""因子算子参数 Schema 目录、因子组合校验、规范化与稳定哈希"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from event_finance_frame.error import FactorErrorCode
from event_finance_frame.factors import (
    _VALID_COMBINE_METHODS,
    _VALID_NEUTRALIZE_MODES,
    FactorBundleConfig,
    FactorConfig,
    list_factors,
    resolve_factor_lookback,
    resolve_factor_source_params,
)
from event_finance_frame.factors.expr import (
    DEFAULT_MAX_EXPR_DEPTH,
    DEFAULT_MAX_EXPR_NODES,
    FactorSpecError,
    expr_node_catalog,
    validate_and_normalize_expr,
)
from event_finance_frame.register import MethodSpec

__all__ = [
    "DEFAULT_MAX_FACTORS_PER_BUNDLE",
    "DEFAULT_MAX_LOOKBACK",
    "FACTOR_BUNDLE_SCHEMA_VERSION",
    "FactorSpecError",
    "OperatorSchema",
    "ParamSpec",
    "ValidatedFactorBundle",
    "build_factor_catalog",
    "canonicalize_factor_bundle_config",
    "compute_factor_bundle_sha256",
    "validate_and_normalize_factor_bundle",
]

FACTOR_BUNDLE_SCHEMA_VERSION = 1
DEFAULT_MAX_LOOKBACK = 504
DEFAULT_MAX_FACTORS_PER_BUNDLE = 20

_ALLOWED_BUNDLE_KEYS = frozenset(
    {"schema_version", "name", "description", "combine", "winsorize", "neutralize", "factors"}
)
_ALLOWED_FACTOR_KEYS = frozenset({"name", "alias", "weight", "params"})


@dataclass(frozen=True)
class ParamSpec:
    name: str
    type: str
    required: bool
    default: Any = None
    has_default: bool = False
    nullable: bool = False
    min_value: float | None = None
    max_value: float | None = None
    exclusive_min: float | None = None
    max_ref: str | None = None
    description: str = ""

    def to_catalog_dict(self, *, resolved_max: float | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "type": self.type,
            "required": self.required,
        }
        if self.has_default:
            out["default"] = self.default
        if self.nullable:
            out["nullable"] = True
        if self.min_value is not None:
            out["min"] = self.min_value
        eff_max = resolved_max if resolved_max is not None else self.max_value
        if eff_max is not None:
            out["max"] = eff_max
        if self.exclusive_min is not None:
            out["exclusive_min"] = self.exclusive_min
        if self.max_ref is not None:
            out["max_ref"] = self.max_ref
        if self.description:
            out["description"] = self.description
        return out


@dataclass(frozen=True)
class OperatorSchema:
    params: tuple[ParamSpec, ...]
    lookback_fn: Callable[[dict[str, Any]], int]
    cross_check_fn: Callable[[dict[str, Any], str], None] | None = None
    max_bounds_fn: Callable[[int], dict[str, int]] | None = None


@dataclass(frozen=True)
class ValidatedFactorBundle:
    config: FactorBundleConfig
    normalized: dict[str, Any]
    sha256: str
    required_lookback: int
    factor_lookbacks: dict[str, int]


def _check_sharpe_mom(params: dict[str, Any], prefix: str) -> None:
    vw = params["vol_window"]
    if vw is None and params["window"] < 2:
        raise FactorSpecError(
            f"{prefix}.window 在未指定 vol_window 时必须 >= 2, 实际为 {params['window']!r}",
            field=f"{prefix}.window",
            code=FactorErrorCode.INVALID_ARGUMENT,
            capability="sharpe_mom_base",
        )


def _check_max_ret(params: dict[str, Any], prefix: str) -> None:
    if params["top_n"] > params["window"]:
        raise FactorSpecError(
            f"{prefix}.top_n ({params['top_n']}) 不能大于 window ({params['window']})",
            field=f"{prefix}.top_n",
            code=FactorErrorCode.INVALID_ARGUMENT,
            capability="max_ret_base",
        )


def _build_operator_schemas() -> dict[str, OperatorSchema]:
    win_req = ParamSpec("window", "int", True, min_value=1, description="滚动窗口交易日数")
    skip_opt = ParamSpec(
        "skip", "int", False, default=0, has_default=True, min_value=0, description="跳过的最近交易日数"
    )
    annualize_opt = ParamSpec(
        "annualize", "bool", False, default=True, has_default=True, description="是否按 252 日年化"
    )

    return {
        "mom_base": OperatorSchema(
            params=(win_req, skip_opt),
            lookback_fn=lambda p: p["window"] + p["skip"],
            max_bounds_fn=lambda mlb: {"window": mlb, "skip": mlb - 1},
        ),
        "rev_base": OperatorSchema(
            params=(win_req, skip_opt),
            lookback_fn=lambda p: p["window"] + p["skip"],
            max_bounds_fn=lambda mlb: {"window": mlb, "skip": mlb - 1},
        ),
        "mom_smooth_base": OperatorSchema(
            params=(win_req, skip_opt),
            lookback_fn=lambda p: p["window"] + p["skip"],
            max_bounds_fn=lambda mlb: {"window": mlb, "skip": mlb - 1},
        ),
        "sharpe_mom_base": OperatorSchema(
            params=(
                win_req,
                skip_opt,
                ParamSpec(
                    "vol_window",
                    "int",
                    False,
                    default=None,
                    has_default=True,
                    nullable=True,
                    min_value=2,
                    description="波动率估计窗口 (null 时复用 window)",
                ),
            ),
            lookback_fn=lambda p: max(p["window"], p["window"] if p["vol_window"] is None else p["vol_window"]) + p["skip"],
            cross_check_fn=_check_sharpe_mom,
            max_bounds_fn=lambda mlb: {"window": mlb, "skip": mlb - 2, "vol_window": mlb},
        ),
        "max_ret_base": OperatorSchema(
            params=(
                ParamSpec("window", "int", False, default=21, has_default=True, min_value=1),
                ParamSpec(
                    "top_n",
                    "int",
                    False,
                    default=1,
                    has_default=True,
                    min_value=1,
                    max_ref="window",
                    description="窗口内取前 top_n 大单日收益求均值",
                ),
            ),
            lookback_fn=lambda p: p["window"],
            cross_check_fn=_check_max_ret,
            max_bounds_fn=lambda mlb: {"window": mlb},
        ),
        "vol_base": OperatorSchema(
            params=(
                ParamSpec("window", "int", False, default=20, has_default=True, min_value=2),
                skip_opt,
                annualize_opt,
            ),
            lookback_fn=lambda p: p["window"] + p["skip"],
            max_bounds_fn=lambda mlb: {"window": mlb, "skip": mlb - 2},
        ),
        "downside_vol_base": OperatorSchema(
            params=(
                ParamSpec("window", "int", False, default=20, has_default=True, min_value=2),
                skip_opt,
                annualize_opt,
            ),
            lookback_fn=lambda p: p["window"] + p["skip"],
            max_bounds_fn=lambda mlb: {"window": mlb, "skip": mlb - 2},
        ),
        "parkinson_vol_base": OperatorSchema(
            params=(
                ParamSpec("window", "int", False, default=20, has_default=True, min_value=1),
                skip_opt,
                annualize_opt,
            ),
            lookback_fn=lambda p: p["window"] + p["skip"],
            max_bounds_fn=lambda mlb: {"window": mlb, "skip": mlb - 1},
        ),
        "high_52w": OperatorSchema(
            params=(ParamSpec("window", "int", False, default=252, has_default=True, min_value=1),),
            lookback_fn=lambda p: p["window"],
            max_bounds_fn=lambda mlb: {"window": mlb},
        ),
        "amihud_base": OperatorSchema(
            params=(
                ParamSpec("window", "int", False, default=21, has_default=True, min_value=1),
                ParamSpec("scale", "float", False, default=1e9, has_default=True, exclusive_min=0.0),
            ),
            lookback_fn=lambda p: p["window"] + 1,
            max_bounds_fn=lambda mlb: {"window": mlb - 1},
        ),
        "dollar_vol_ratio_base": OperatorSchema(
            params=(
                ParamSpec("short_window", "int", False, default=5, has_default=True, min_value=1),
                ParamSpec("long_window", "int", False, default=60, has_default=True, min_value=1),
            ),
            lookback_fn=lambda p: max(p["short_window"], p["long_window"]),
            max_bounds_fn=lambda mlb: {"short_window": mlb, "long_window": mlb},
        ),
        "pv_corr_base": OperatorSchema(
            params=(ParamSpec("window", "int", False, default=20, has_default=True, min_value=2),),
            lookback_fn=lambda p: p["window"] + 1,
            max_bounds_fn=lambda mlb: {"window": mlb - 1},
        ),
        "expr": OperatorSchema(
            params=(
                ParamSpec(
                    "expr",
                    "expr_tree",
                    True,
                    description="JSON 表达式树 (节点支持 log_return / lag / rolling_sum / rolling_std / div)",
                ),
            ),
            lookback_fn=lambda p: 1,  # 实际由 validate_and_normalize_expr 动态推导
        ),
    }


_OPERATOR_SCHEMAS = _build_operator_schemas()
_VOLATILITY_SOURCES = frozenset(
    {"realized_volatility", "downside_volatility", "parkinson_volatility"}
)


def _preset_operator_lookback(spec: MethodSpec) -> int:
    source = (spec.metadata or {}).get("source")
    if source in _VOLATILITY_SOURCES:
        src_params = resolve_factor_source_params(spec, {})
        n_periods = int(src_params.get("n_periods", 1))
        return max(n_periods, resolve_factor_lookback(spec, {}))
    return resolve_factor_lookback(spec, {})


def build_factor_catalog(
    *,
    max_lookback: int = DEFAULT_MAX_LOOKBACK,
    max_factors_per_bundle: int = DEFAULT_MAX_FACTORS_PER_BUNDLE,
    max_expr_nodes: int = DEFAULT_MAX_EXPR_NODES,
    max_expr_depth: int = DEFAULT_MAX_EXPR_DEPTH,
) -> dict[str, Any]:
    """生成开放给 AI 的因子算子、参数约束、合成方式与表达式节点目录"""
    operators: list[dict[str, Any]] = []
    for spec in list_factors():
        metadata = spec.metadata or {}
        schema = _OPERATOR_SCHEMAS.get(spec.name)
        if schema is None:
            lookback_default: int | None = _preset_operator_lookback(spec)
            params_payload: list[dict[str, Any]] = []
        else:
            bounds = schema.max_bounds_fn(max_lookback) if schema.max_bounds_fn else {}
            params_payload = [
                p.to_catalog_dict(resolved_max=bounds.get(p.name))
                for p in schema.params
            ]
            if any(p.required for p in schema.params):
                lookback_default = None
            else:
                defaults = {p.name: p.default for p in schema.params if p.has_default}
                lookback_default = int(schema.lookback_fn(defaults))

        operators.append(
            {
                "name": spec.name,
                "source": metadata.get("source"),
                "description": spec.description,
                "lookback_default": lookback_default,
                "params": params_payload,
            }
        )

    return {
        "schema_version": FACTOR_BUNDLE_SCHEMA_VERSION,
        "count": len(operators),
        "combine_methods": sorted(_VALID_COMBINE_METHODS),
        "neutralize_modes": sorted(_VALID_NEUTRALIZE_MODES),
        "winsorize": "按 MAD 倍数截尾 (如 3.0), 仅作用于多因子/加权的组合层",
        "limits": {
            "max_lookback": max_lookback,
            "max_factors_per_bundle": max_factors_per_bundle,
            "max_expr_nodes": max_expr_nodes,
            "max_expr_depth": max_expr_depth,
        },
        "expr_nodes": expr_node_catalog(),
        "operators": operators,
    }


def compute_factor_bundle_sha256(normalized: Mapping[str, Any]) -> str:
    """对规范化后的 factor_bundle 生成确定性 SHA-256 摘要"""
    canonical = json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_param_value(
    spec: ParamSpec,
    raw_val: Any,
    *,
    field: str,
    max_expr_nodes: int,
    max_expr_depth: int,
    max_lookback: int,
) -> tuple[Any, int | None]:
    if raw_val is None:
        if spec.nullable:
            return None, None
        raise FactorSpecError(
            f"{field} 不能为 null",
            field=field,
            code=FactorErrorCode.INVALID_ARGUMENT,
        )

    if spec.type == "int":
        if isinstance(raw_val, bool) or not isinstance(raw_val, int):
            raise FactorSpecError(
                f"{field} 必须是整数, 实际为 {raw_val!r}",
                field=field,
                code=FactorErrorCode.INVALID_ARGUMENT,
            )
        val = int(raw_val)
        if spec.min_value is not None and val < spec.min_value:
            raise FactorSpecError(
                f"{field} 必须 >= {spec.min_value}, 实际为 {val}",
                field=field,
                code=FactorErrorCode.INVALID_ARGUMENT,
            )
        return val, None

    if spec.type == "float":
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)) or not math.isfinite(raw_val):
            raise FactorSpecError(
                f"{field} 必须是有限实数, 实际为 {raw_val!r}",
                field=field,
                code=FactorErrorCode.INVALID_ARGUMENT,
            )
        val_f = float(raw_val)
        if spec.exclusive_min is not None and val_f <= spec.exclusive_min:
            raise FactorSpecError(
                f"{field} 必须 > {spec.exclusive_min}, 实际为 {val_f}",
                field=field,
                code=FactorErrorCode.INVALID_ARGUMENT,
            )
        return val_f, None

    if spec.type == "bool":
        if not isinstance(raw_val, bool):
            raise FactorSpecError(
                f"{field} 必须是布尔值 (true/false), 实际为 {raw_val!r}",
                field=field,
                code=FactorErrorCode.INVALID_ARGUMENT,
            )
        return raw_val, None

    if spec.type == "expr_tree":
        norm_expr, expr_lb = validate_and_normalize_expr(
            raw_val,
            field_path=field,
            max_nodes=max_expr_nodes,
            max_depth=max_expr_depth,
            max_lookback=max_lookback,
        )
        return norm_expr, expr_lb

    raise FactorSpecError(f"未知参数类型 {spec.type!r}", field=field)


def validate_and_normalize_factor_bundle(
    raw: Any,
    *,
    field_prefix: str = "factor_bundle",
    max_lookback: int = DEFAULT_MAX_LOOKBACK,
    max_factors: int = DEFAULT_MAX_FACTORS_PER_BUNDLE,
    max_expr_nodes: int = DEFAULT_MAX_EXPR_NODES,
    max_expr_depth: int = DEFAULT_MAX_EXPR_DEPTH,
) -> ValidatedFactorBundle:
    """校验结构化因子组合定义, 展开全部默认值并生成规范字典与哈希"""
    if not isinstance(raw, Mapping):
        raise FactorSpecError(
            f"{field_prefix} 必须是 JSON 对象",
            field=field_prefix,
        )

    for raw_key in raw:
        if not isinstance(raw_key, str) or raw_key not in _ALLOWED_BUNDLE_KEYS:
            raise FactorSpecError(
                f"{field_prefix} 包含未知字段 {raw_key!r}, 允许字段: {sorted(_ALLOWED_BUNDLE_KEYS)}",
                field=f"{field_prefix}.{raw_key}",
            )

    schema_version = raw.get("schema_version", FACTOR_BUNDLE_SCHEMA_VERSION)
    if isinstance(schema_version, bool) or schema_version != FACTOR_BUNDLE_SCHEMA_VERSION:
        raise FactorSpecError(
            f"{field_prefix}.schema_version 必须是 {FACTOR_BUNDLE_SCHEMA_VERSION}, 实际为 {schema_version!r}",
            field=f"{field_prefix}.schema_version",
        )

    raw_name = raw.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise FactorSpecError(
            f"{field_prefix}.name 必须是非空字符串",
            field=f"{field_prefix}.name",
        )
    bundle_name = raw_name.strip()

    raw_desc = raw.get("description", "")
    if raw_desc is None:
        description = ""
    elif isinstance(raw_desc, str):
        description = raw_desc.strip()
    else:
        raise FactorSpecError(
            f"{field_prefix}.description 必须是字符串或 null",
            field=f"{field_prefix}.description",
        )

    combine = raw.get("combine", "zscore_weighted")
    if not isinstance(combine, str) or combine not in _VALID_COMBINE_METHODS:
        raise FactorSpecError(
            f"{field_prefix}.combine 必须是 {sorted(_VALID_COMBINE_METHODS)} 之一, 实际为 {combine!r}",
            field=f"{field_prefix}.combine",
        )

    raw_winsorize = raw.get("winsorize")
    winsorize: float | None
    if raw_winsorize is None:
        winsorize = None
    elif (
        isinstance(raw_winsorize, bool)
        or not isinstance(raw_winsorize, (int, float))
        or not math.isfinite(raw_winsorize)
        or float(raw_winsorize) <= 0.0
    ):
        raise FactorSpecError(
            f"{field_prefix}.winsorize 必须是 > 0 的有限实数或 null, 实际为 {raw_winsorize!r}",
            field=f"{field_prefix}.winsorize",
        )
    else:
        winsorize = float(raw_winsorize)

    raw_neutralize = raw.get("neutralize")
    neutralize = "none" if raw_neutralize is None else raw_neutralize
    if not isinstance(neutralize, str) or neutralize not in _VALID_NEUTRALIZE_MODES:
        raise FactorSpecError(
            f"{field_prefix}.neutralize 必须是 {sorted(_VALID_NEUTRALIZE_MODES)} 之一, 实际为 {neutralize!r}",
            field=f"{field_prefix}.neutralize",
        )

    raw_factors = raw.get("factors")
    if (
        not isinstance(raw_factors, Sequence)
        or isinstance(raw_factors, (str, bytes))
        or len(raw_factors) == 0
    ):
        raise FactorSpecError(
            f"{field_prefix}.factors 必须是非空数组",
            field=f"{field_prefix}.factors",
        )
    if len(raw_factors) > max_factors:
        raise FactorSpecError(
            f"{field_prefix}.factors 数量 ({len(raw_factors)}) 超过上限 {max_factors}",
            field=f"{field_prefix}.factors",
        )

    available_specs = {spec.name: spec for spec in list_factors()}
    parsed_configs: list[FactorConfig] = []
    norm_factors: list[dict[str, Any]] = []
    factor_lookbacks: dict[str, int] = {}
    seen_outputs: set[str] = set()

    for idx, item in enumerate(raw_factors):
        item_field = f"{field_prefix}.factors[{idx}]"
        if not isinstance(item, Mapping):
            raise FactorSpecError(f"{item_field} 必须是 JSON 对象", field=item_field)

        for raw_key in item:
            if not isinstance(raw_key, str) or raw_key not in _ALLOWED_FACTOR_KEYS:
                raise FactorSpecError(
                    f"{item_field} 包含未知字段 {raw_key!r}, 允许字段: {sorted(_ALLOWED_FACTOR_KEYS)}",
                    field=f"{item_field}.{raw_key}",
                )

        op_name = item.get("name")
        if not isinstance(op_name, str) or not op_name.strip():
            raise FactorSpecError(f"{item_field}.name 必须是非空字符串", field=f"{item_field}.name")
        op_name = op_name.strip()
        if op_name not in available_specs:
            raise FactorSpecError(
                f"{item_field}.name 引用了未开放的因子算子 {op_name!r}",
                field=f"{item_field}.name",
            )

        raw_alias = item.get("alias")
        alias: str | None
        if raw_alias is None:
            alias = None
        elif isinstance(raw_alias, str) and raw_alias.strip():
            alias = raw_alias.strip()
        else:
            raise FactorSpecError(
                f"{item_field}.alias 必须是非空字符串或 null",
                field=f"{item_field}.alias",
            )

        raw_weight = item.get("weight", 1.0)
        if (
            isinstance(raw_weight, bool)
            or not isinstance(raw_weight, (int, float))
            or not math.isfinite(raw_weight)
        ):
            raise FactorSpecError(
                f"{item_field}.weight 必须是有限实数, 实际为 {raw_weight!r}",
                field=f"{item_field}.weight",
            )
        weight = float(raw_weight)

        raw_params = item.get("params")
        if raw_params is None:
            raw_params_map: Mapping[str, Any] = {}
        elif isinstance(raw_params, Mapping):
            raw_params_map = raw_params
        else:
            raise FactorSpecError(
                f"{item_field}.params 必须是 JSON 对象或 null",
                field=f"{item_field}.params",
            )

        params_field = f"{item_field}.params"
        schema = _OPERATOR_SCHEMAS.get(op_name)
        norm_params: dict[str, Any] = {}
        expr_lookback: int | None = None

        if schema is None:
            if raw_params_map:
                first_bad = next(iter(raw_params_map))
                raise FactorSpecError(
                    f"{params_field}.{first_bad}: 因子 {op_name!r} 不接受自定义参数",
                    field=f"{params_field}.{first_bad}",
                )
            req_lb = _preset_operator_lookback(available_specs[op_name])
        else:
            param_specs = {p.name: p for p in schema.params}
            for p_key in raw_params_map:
                if not isinstance(p_key, str) or p_key not in param_specs:
                    raise FactorSpecError(
                        f"{params_field}.{p_key} 不是因子 {op_name!r} 支持的参数, 允许参数: {list(param_specs.keys())}",
                        field=f"{params_field}.{p_key}",
                    )
            for p_spec in schema.params:
                p_field = f"{params_field}.{p_spec.name}"
                if p_spec.name not in raw_params_map:
                    if p_spec.required:
                        raise FactorSpecError(
                            f"{p_field} 为必填参数",
                            field=p_field,
                            code=FactorErrorCode.INVALID_ARGUMENT,
                        )
                    norm_params[p_spec.name] = p_spec.default
                else:
                    val, maybe_lb = _validate_param_value(
                        p_spec,
                        raw_params_map[p_spec.name],
                        field=p_field,
                        max_expr_nodes=max_expr_nodes,
                        max_expr_depth=max_expr_depth,
                        max_lookback=max_lookback,
                    )
                    norm_params[p_spec.name] = val
                    if maybe_lb is not None:
                        expr_lookback = maybe_lb

            if schema.cross_check_fn is not None:
                schema.cross_check_fn(norm_params, params_field)

            req_lb = int(expr_lookback if expr_lookback is not None else schema.lookback_fn(norm_params))
            norm_params = {k: norm_params[k] for k in sorted(norm_params)}

        if req_lb > max_lookback:
            overflow_field = f"{params_field}.expr" if op_name == "expr" else params_field
            raise FactorSpecError(
                f"{overflow_field} 所需历史长度 {req_lb} 超过上限 {max_lookback}",
                field=overflow_field,
                code=FactorErrorCode.INVALID_ARGUMENT,
            )

        fc = FactorConfig(name=op_name, params=norm_params, alias=alias, weight=weight)
        if fc.output_name in seen_outputs:
            raise FactorSpecError(
                f"{item_field} 输出列名 {fc.output_name!r} 与前序因子重复 (请通过 alias 区分)",
                field=f"{item_field}.alias",
            )
        seen_outputs.add(fc.output_name)
        parsed_configs.append(fc)
        factor_lookbacks[fc.output_name] = req_lb
        norm_factors.append(
            {
                "name": fc.name,
                "alias": fc.alias,
                "weight": fc.weight,
                "params": norm_params,
            }
        )

    bundle_cfg = FactorBundleConfig(
        name=bundle_name,
        factors=tuple(parsed_configs),
        combine=combine,  # type: ignore[arg-type]
        description=description,
        winsorize=winsorize,
        neutralize=neutralize,  # type: ignore[arg-type]
    )
    normalized: dict[str, Any] = {
        "schema_version": FACTOR_BUNDLE_SCHEMA_VERSION,
        "name": bundle_cfg.name,
        "description": bundle_cfg.description,
        "combine": bundle_cfg.combine,
        "winsorize": bundle_cfg.winsorize,
        "neutralize": bundle_cfg.neutralize,
        "factors": norm_factors,
    }
    sha256 = compute_factor_bundle_sha256(normalized)
    required_lookback = max(factor_lookbacks.values())
    return ValidatedFactorBundle(
        config=bundle_cfg,
        normalized=normalized,
        sha256=sha256,
        required_lookback=required_lookback,
        factor_lookbacks=factor_lookbacks,
    )


def canonicalize_factor_bundle_config(
    bundle: FactorBundleConfig,
    *,
    max_lookback: int = DEFAULT_MAX_LOOKBACK,
    max_factors: int = DEFAULT_MAX_FACTORS_PER_BUNDLE,
    max_expr_nodes: int = DEFAULT_MAX_EXPR_NODES,
    max_expr_depth: int = DEFAULT_MAX_EXPR_DEPTH,
) -> ValidatedFactorBundle:
    """将已有 FactorBundleConfig 转换为规范化字典与 SHA-256"""
    raw = {
        "schema_version": FACTOR_BUNDLE_SCHEMA_VERSION,
        "name": bundle.name,
        "description": bundle.description,
        "combine": bundle.combine,
        "winsorize": bundle.winsorize,
        "neutralize": bundle.neutralize,
        "factors": [
            {
                "name": fc.name,
                "alias": fc.alias,
                "weight": fc.weight,
                "params": dict(fc.params),
            }
            for fc in bundle.factors
        ],
    }
    return validate_and_normalize_factor_bundle(
        raw,
        max_lookback=max_lookback,
        max_factors=max_factors,
        max_expr_nodes=max_expr_nodes,
        max_expr_depth=max_expr_depth,
    )
