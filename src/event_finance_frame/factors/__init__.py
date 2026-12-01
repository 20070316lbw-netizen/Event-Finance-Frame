"""因子注册、自动发现、因子组合 YAML 加载与 PIT 计算框架"""

from __future__ import annotations

import importlib
import inspect
import math
import pkgutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal, ParamSpec, TypeVar

import numpy as np
import pandas as pd
import yaml

from event_finance_frame.config import FACTOR_CONFIGS, ROOT
from event_finance_frame.error import (
    EventFinanceError,
    FactorErrorCode,
    RegistryErrorCode,
    ValidationErrorCode,
)
from event_finance_frame.pit import PRICE_COLUMNS, PITDataView
from event_finance_frame.register import (
    MethodSpec,
    get_method,
    list_methods,
    register,
    run,
    validate_panel_index,
)
from event_finance_frame.register.validators import Validator

__all__ = [
    "FactorBundleConfig",
    "FactorConfig",
    "FundamentalInput",
    "combine_factor_scores",
    "compute_factors_from_pit",
    "discover_factors",
    "factor",
    "get_factor",
    "list_factors",
    "load_factor_bundle",
    "resolve_factor_config_path",
    "resolve_factor_lookback",
    "resolve_factor_source_params",
    "validate_fundamental_input",
]

P = ParamSpec("P")
R = TypeVar("R")

_VOLATILITY_SOURCES = frozenset(
    {"realized_volatility", "downside_volatility", "parkinson_volatility"}
)
_FUNDAMENTAL_SOURCES = frozenset({"fundamentals", "fundamentals_prices"})
_VALID_SOURCES = (
    frozenset({"log_returns", "prices"}) | _VOLATILITY_SOURCES | _FUNDAMENTAL_SOURCES
)
_VALID_COMBINE_METHODS = frozenset({"zscore_weighted", "rank_weighted", "raw_weighted"})
_VALID_NEUTRALIZE_MODES = frozenset({"none", "sub_industry"})
_FACTOR_GROUP = "factors"


@dataclass(frozen=True)
class FundamentalInput:
    """基本面因子输入容器 (绑定当前时点、PIT 基本面表与可选历史行情面板)"""

    as_of_date: date
    fundamentals: pd.DataFrame
    prices: pd.DataFrame | None = None


def validate_fundamental_input(data: Any, *, capability: str | None = None) -> None:
    """校验基本面因子输入是否满足 FundamentalInput 契约"""
    if not isinstance(data, FundamentalInput):
        raise EventFinanceError(
            ValidationErrorCode.INVALID_INPUT_TYPE,
            f"期望输入为 FundamentalInput, 实际为 {type(data).__name__}",
            capability=capability,
        )
    if not isinstance(data.as_of_date, date):
        raise EventFinanceError(
            ValidationErrorCode.INVALID_INPUT_TYPE,
            f"FundamentalInput.as_of_date 必须是 date, 实际为 {type(data.as_of_date).__name__}",
            capability=capability,
        )
    if not isinstance(data.fundamentals, pd.DataFrame):
        raise EventFinanceError(
            ValidationErrorCode.INVALID_INPUT_TYPE,
            f"FundamentalInput.fundamentals 必须是 DataFrame, 实际为 {type(data.fundamentals).__name__}",
            capability=capability,
        )
    if data.prices is not None and not isinstance(data.prices, pd.DataFrame):
        raise EventFinanceError(
            ValidationErrorCode.INVALID_INPUT_TYPE,
            f"FundamentalInput.prices 必须是 DataFrame 或 None, 实际为 {type(data.prices).__name__}",
            capability=capability,
        )


@dataclass(frozen=True)
class FactorConfig:
    """单个因子的运行配置"""

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    alias: str | None = None
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise EventFinanceError(
                FactorErrorCode.INVALID_CONFIG,
                f"因子名称必须是非空字符串, 实际为 {self.name!r}",
                capability="FactorConfig",
            )
        if not isinstance(self.params, Mapping):
            raise EventFinanceError(
                FactorErrorCode.INVALID_CONFIG,
                f"因子 {self.name} 的 params 必须是 mapping 类型",
                capability="FactorConfig",
            )
        if self.alias is not None and (not isinstance(self.alias, str) or not self.alias.strip()):
            raise EventFinanceError(
                FactorErrorCode.INVALID_CONFIG,
                f"因子 {self.name} 的 alias 必须是非空字符串或 None",
                capability="FactorConfig",
            )
        if (
            isinstance(self.weight, bool)
            or not isinstance(self.weight, (int, float))
            or not math.isfinite(self.weight)
        ):
            raise EventFinanceError(
                FactorErrorCode.INVALID_CONFIG,
                f"因子 {self.name} 的 weight 必须是有限实数, 实际为 {self.weight!r}",
                capability="FactorConfig",
            )
        object.__setattr__(self, "params", dict(self.params))
        object.__setattr__(self, "weight", float(self.weight))

    @property
    def output_name(self) -> str:
        return self.alias or self.name


@dataclass(frozen=True)
class FactorBundleConfig:
    """因子组合 YAML 配置 (描述多个子因子及其横截面合成方式)"""

    name: str
    factors: tuple[FactorConfig, ...]
    combine: Literal["zscore_weighted", "rank_weighted", "raw_weighted"] = "zscore_weighted"
    description: str = ""
    winsorize: float | None = None
    neutralize: Literal["none", "sub_industry"] = "none"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise EventFinanceError(
                FactorErrorCode.INVALID_CONFIG,
                f"因子组合 name 必须是非空字符串, 实际为 {self.name!r}",
                capability="FactorBundleConfig",
            )
        if not self.factors:
            raise EventFinanceError(
                FactorErrorCode.INVALID_CONFIG,
                f"因子组合 {self.name} 至少需要包含一个因子",
                capability="FactorBundleConfig",
            )
        if self.combine not in _VALID_COMBINE_METHODS:
            raise EventFinanceError(
                FactorErrorCode.INVALID_CONFIG,
                f"不支持的合成方式 {self.combine!r}, 允许值: {sorted(_VALID_COMBINE_METHODS)}",
                capability="FactorBundleConfig",
            )
        if self.winsorize is not None:
            if (
                isinstance(self.winsorize, bool)
                or not isinstance(self.winsorize, (int, float))
                or not math.isfinite(self.winsorize)
                or self.winsorize <= 0
            ):
                raise EventFinanceError(
                    FactorErrorCode.INVALID_CONFIG,
                    f"因子组合 {self.name} 的 winsorize 必须是正有限实数或 None, 实际为 {self.winsorize!r}",
                    capability="FactorBundleConfig",
                )
            object.__setattr__(self, "winsorize", float(self.winsorize))
        if self.neutralize not in _VALID_NEUTRALIZE_MODES:
            raise EventFinanceError(
                FactorErrorCode.INVALID_CONFIG,
                f"不支持的中性化模式 {self.neutralize!r}, 允许值: {sorted(_VALID_NEUTRALIZE_MODES)}",
                capability="FactorBundleConfig",
            )
        seen: set[str] = set()
        for f in self.factors:
            if f.output_name in seen:
                raise EventFinanceError(
                    FactorErrorCode.INVALID_CONFIG,
                    f"因子组合 {self.name} 中存在重复的输出列名: {f.output_name}",
                    capability="FactorBundleConfig",
                )
            seen.add(f.output_name)


def resolve_factor_config_path(ref: str | Path) -> Path:
    """解析因子组合 YAML 路径 (支持直接路径、相对仓库路径或 factors/configs 下的短名)"""
    raw = Path(ref)
    candidates: list[Path] = [raw]
    if not raw.is_absolute():
        candidates.extend([ROOT / raw, FACTOR_CONFIGS / raw])
        if raw.suffix not in {".yaml", ".yml"}:
            candidates.extend(
                [
                    FACTOR_CONFIGS / f"{raw}.yaml",
                    FACTOR_CONFIGS / f"{raw}.yml",
                ]
            )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"找不到因子组合配置文件: {ref} (已搜索当前路径、{ROOT} 与 {FACTOR_CONFIGS})"
    )


def load_factor_bundle(ref: str | Path) -> FactorBundleConfig:
    """加载并校验因子组合 YAML 配置文件"""
    path = resolve_factor_config_path(ref)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, Mapping):
        raise EventFinanceError(
            FactorErrorCode.INVALID_CONFIG,
            f"因子组合配置文件顶层必须是 YAML mapping: {path}",
            capability="load_factor_bundle",
        )

    raw_factors = raw.get("factors")
    if not isinstance(raw_factors, Sequence) or isinstance(raw_factors, (str, bytes)):
        raise EventFinanceError(
            FactorErrorCode.INVALID_CONFIG,
            f"因子组合配置 {path} 中的 factors 必须是列表",
            capability="load_factor_bundle",
        )

    parsed_factors: list[FactorConfig] = []
    for item in raw_factors:
        if not isinstance(item, Mapping):
            raise EventFinanceError(
                FactorErrorCode.INVALID_CONFIG,
                f"因子组合配置 {path} 中的 factors 元素必须是 mapping",
                capability="load_factor_bundle",
            )
        parsed_factors.append(FactorConfig(**item))

    name = str(raw.get("name") or path.stem)
    combine = raw.get("combine", "zscore_weighted")
    description = str(raw.get("description") or "")
    winsorize = raw.get("winsorize")
    neutralize = raw.get("neutralize") or "none"
    return FactorBundleConfig(
        name=name,
        factors=tuple(parsed_factors),
        combine=combine,
        description=description,
        winsorize=winsorize,
        neutralize=neutralize,
    )


def _winsorize_mad(col: pd.Series, n_mad: float) -> pd.Series:
    med = float(col.median())
    mad = float((col - med).abs().median())
    if mad <= 1e-12:
        return col
    limit = n_mad * 1.4826 * mad
    return col.clip(lower=med - limit, upper=med + limit)


def _demean_by_group(col: pd.Series, groups: pd.Series) -> pd.Series:
    aligned = groups.reindex(col.index).astype("object")
    overall_mean = float(col.mean())
    counts = aligned.groupby(aligned, dropna=True).transform("count")
    means = col.groupby(aligned, dropna=True).transform("mean")
    valid_group = aligned.notna() & counts.notna() & (counts >= 2)
    baseline = means.where(valid_group, overall_mean)
    return col - baseline


def combine_factor_scores(
    cross_section: pd.DataFrame,
    bundle: FactorBundleConfig,
    *,
    groups: pd.Series | None = None,
) -> pd.Series:
    """对单日横截面各子因子列做无前视去极值、中性化、标准化与加权合成, 返回以 ticker 为索引的 Series"""
    cols = [f.output_name for f in bundle.factors]
    missing = [c for c in cols if c not in cross_section.columns]
    if missing:
        raise EventFinanceError(
            FactorErrorCode.MISSING_COLUMN,
            f"横截面数据缺少因子列: {missing}",
            capability="combine_factor_scores",
        )

    sub = cross_section.loc[:, cols].replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if sub.empty:
        return pd.Series(
            dtype="float64",
            index=pd.Index([], name=cross_section.index.name or "ticker"),
            name=bundle.name,
        )

    if (
        len(bundle.factors) == 1
        and bundle.combine == "raw_weighted"
        and bundle.factors[0].weight == 1.0
        and bundle.winsorize is None
        and bundle.neutralize == "none"
    ):
        return sub[cols[0]].astype("float64").rename(bundle.name)

    total = pd.Series(0.0, index=sub.index, dtype="float64")
    for cfg in bundle.factors:
        col = sub[cfg.output_name].astype("float64")
        if bundle.winsorize is not None:
            col = _winsorize_mad(col, bundle.winsorize)
        if bundle.neutralize == "sub_industry" and groups is not None:
            col = _demean_by_group(col, groups)

        if bundle.combine == "zscore_weighted":
            std = float(col.std(ddof=1)) if len(col) > 1 else 0.0
            if std > 1e-12:
                norm = (col - float(col.mean())) / std
            else:
                norm = pd.Series(0.0, index=col.index, dtype="float64")
        elif bundle.combine == "rank_weighted":
            norm = col.rank(method="average", pct=True)
        else:
            norm = col
        total = total + cfg.weight * norm

    return total.rename(bundle.name)


def factor(
    name: str | None = None,
    *,
    source: Literal[
        "log_returns",
        "prices",
        "realized_volatility",
        "downside_volatility",
        "parkinson_volatility",
        "fundamentals",
        "fundamentals_prices",
    ] = "log_returns",
    lookback: int | Callable[..., int] | None = None,
    source_params: Mapping[str, Any] | Callable[..., Mapping[str, Any]] | None = None,
    description: str = "",
    validator: Validator | None = validate_panel_index,
    data_arg: int | str = 0,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """因子注册装饰器: 登记到全局注册表并记录数据源、回看窗口与额外取数参数元信息"""
    if source not in _VALID_SOURCES:
        raise EventFinanceError(
            FactorErrorCode.UNSUPPORTED_SOURCE,
            f"不支持的因子数据源 {source!r}, 允许值: {sorted(_VALID_SOURCES)}",
            capability=name,
        )
    if lookback is None:
        if source in _FUNDAMENTAL_SOURCES:
            resolved_lookback: int | Callable[..., int] = (
                400 if source == "fundamentals_prices" else 1
            )
        else:
            raise EventFinanceError(
                FactorErrorCode.INVALID_CONFIG,
                f"数据源 {source!r} 的因子必须显式指定 lookback",
                capability=name,
            )
    else:
        resolved_lookback = lookback

    if not callable(resolved_lookback) and (
        isinstance(resolved_lookback, bool)
        or not isinstance(resolved_lookback, int)
        or resolved_lookback < 1
    ):
        raise EventFinanceError(
            FactorErrorCode.INVALID_CONFIG,
            f"lookback 必须是 >= 1 的整数或可调用对象, 实际为 {resolved_lookback!r}",
            capability=name,
        )

    metadata: dict[str, Any] = {"source": source, "lookback": resolved_lookback}
    if source_params is not None:
        metadata["source_params"] = source_params

    return register(
        name,
        description=description,
        group=_FACTOR_GROUP,
        validator=validator,
        data_arg=data_arg,
        metadata=metadata,
    )


def discover_factors(package_name: str = __name__) -> list[str]:
    """自动扫描并导入 factors 包下的全部子模块, 触发 @factor 注册 (幂等)"""
    package = importlib.import_module(package_name)
    if hasattr(package, "__path__"):
        for mod_info in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}."):
            importlib.import_module(mod_info.name)
    return sorted(spec.name for spec in list_methods(group=_FACTOR_GROUP))


def get_factor(name: str) -> MethodSpec:
    """按名称获取已注册因子的 MethodSpec"""
    discover_factors()
    spec = get_method(name)
    if spec.group != _FACTOR_GROUP:
        raise EventFinanceError(
            RegistryErrorCode.METHOD_NOT_FOUND,
            f"因子尚未注册: {name}",
            capability=name,
        )
    return spec


def list_factors() -> list[MethodSpec]:
    """列出全部已注册的因子 (按名称升序)"""
    discover_factors()
    return sorted(list_methods(group=_FACTOR_GROUP), key=lambda spec: spec.name)


def resolve_factor_lookback(
    spec: MethodSpec,
    params: Mapping[str, Any] | None = None,
) -> int:
    """解析因子在给定参数下所需的 PIT 最小历史交易日数量"""
    raw = spec.metadata.get("lookback")
    if callable(raw):
        try:
            val = raw(**dict(params or {}))
        except (TypeError, ValueError) as exc:
            raise EventFinanceError(
                FactorErrorCode.INVALID_ARGUMENT,
                f"解析因子 {spec.name} 的 lookback 参数失败: {exc}",
                capability=spec.name,
            ) from exc
    else:
        val = raw

    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"因子 {spec.name} 解析出的 lookback 必须是 >= 1 的整数, 实际为 {val!r}",
            capability=spec.name,
        )
    return val


def resolve_factor_source_params(
    spec: MethodSpec,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """解析因子在给定参数下的 PITDataView 附加取数参数"""
    raw = spec.metadata.get("source_params")
    if raw is None:
        return {}
    if callable(raw):
        try:
            val = raw(**dict(params or {}))
        except (TypeError, ValueError) as exc:
            raise EventFinanceError(
                FactorErrorCode.INVALID_ARGUMENT,
                f"解析因子 {spec.name} 的 source_params 参数失败: {exc}",
                capability=spec.name,
            ) from exc
    else:
        val = raw

    if not isinstance(val, Mapping):
        raise EventFinanceError(
            FactorErrorCode.INVALID_ARGUMENT,
            f"因子 {spec.name} 解析出的 source_params 必须是 mapping, 实际为 {type(val).__name__}",
            capability=spec.name,
        )
    return dict(val)


def _empty_factor_panel(columns: Sequence[str]) -> pd.DataFrame:
    empty_index = pd.MultiIndex.from_arrays(
        [
            pd.DatetimeIndex([], dtype="datetime64[ns]", name="date"),
            pd.Index([], dtype="object", name="ticker"),
        ],
        names=["date", "ticker"],
    )
    return pd.DataFrame(columns=list(columns), index=empty_index)


def compute_factors_from_pit(
    pit: PITDataView,
    factor_configs: Sequence[FactorConfig],
    *,
    price_col: Literal["adj_close", "close"] = "adj_close",
    tickers: str | Sequence[str] | None = None,
    universe_only: bool | None = None,
) -> pd.DataFrame:
    """批量读取 PIT 数据并计算因子, 默认用全收益复权价计算价格与收益因子

    Args:
        pit: 绑定当前交易日的 PITDataView
        factor_configs: 因子配置序列, 以配置别名或因子名作为输出列
        price_col: 价格口径, 默认 adj_close, 也可用原始 close
        tickers: 可选单个证券代码或代码序列, 默认读取当前成分
        universe_only: 为 True 时限制在当前成分股内, 默认按 tickers 确定

    Returns:
        pd.DataFrame: (date, ticker) 索引的因子面板, 每列单位随因子定义
        输入为空时保留输出列, 样本不足的因子值为缺失

    Raises:
        EventFinanceError: 因子未注册、输出列重名或计算参数不合法

    Example:
        >>> import duckdb
        >>> from event_finance_frame.calendar import TradingCalendar
        >>> from event_finance_frame.clock import Clock
        >>> with duckdb.connect(":memory:") as con:
        ...     pit = PITDataView(con, Clock(TradingCalendar(["2024-01-02"])))
        ...     compute_factors_from_pit(pit, []).empty
        True
    """
    if not factor_configs:
        return _empty_factor_panel([])

    discover_factors()
    resolved: list[tuple[FactorConfig, MethodSpec, str, int, dict[str, Any]]] = []
    seen_names: set[str] = set()
    panel_lookbacks: dict[str, int] = {}
    vol_lookbacks: dict[tuple[str, int, bool], int] = {}
    has_fundamentals = False
    has_fund_prices = False
    fund_max_reports = 16
    fund_tags: set[str] = set()
    fund_all_tags = False
    fund_prices_lookback = 0

    for cfg in factor_configs:
        if cfg.output_name in seen_names:
            raise EventFinanceError(
                FactorErrorCode.INVALID_CONFIG,
                f"因子输出列名重复: {cfg.output_name}",
                capability="compute_factors_from_pit",
            )
        seen_names.add(cfg.output_name)

        spec = get_factor(cfg.name)
        source = spec.metadata.get("source")
        if source not in _VALID_SOURCES:
            raise EventFinanceError(
                FactorErrorCode.UNSUPPORTED_SOURCE,
                f"因子 {cfg.name} 声明了不支持的数据源: {source!r}",
                capability=cfg.name,
            )
        lookback = resolve_factor_lookback(spec, cfg.params)
        src_params = resolve_factor_source_params(spec, cfg.params)
        resolved.append((cfg, spec, source, lookback, src_params))

        if source in {"log_returns", "prices"}:
            panel_lookbacks[source] = max(panel_lookbacks.get(source, 0), lookback)
        elif source in _VOLATILITY_SOURCES:
            n_periods = int(src_params.get("n_periods", 20))
            annualize = bool(src_params.get("annualize", True))
            vkey = (source, n_periods, annualize)
            vol_lookbacks[vkey] = max(vol_lookbacks.get(vkey, 0), lookback)
        elif source in _FUNDAMENTAL_SOURCES:
            has_fundamentals = True
            n_reports = int(src_params.get("n_reports", 16))
            fund_max_reports = max(fund_max_reports, n_reports)
            tags = src_params.get("tags")
            if tags is None:
                fund_all_tags = True
            else:
                fund_tags.update(str(t) for t in tags)
            if source == "fundamentals_prices":
                has_fund_prices = True
                fund_prices_lookback = max(fund_prices_lookback, lookback)

    source_frames: dict[str, pd.DataFrame] = {}
    if "log_returns" in panel_lookbacks:
        source_frames["log_returns"] = pit.log_returns(
            tickers=tickers,
            lookback=panel_lookbacks["log_returns"],
            price_col=price_col,
            universe_only=universe_only,
        )

    prices_needed_lb = max(panel_lookbacks.get("prices", 0), fund_prices_lookback if has_fund_prices else 0)
    if "prices" in panel_lookbacks:
        source_frames["prices"] = pit.prices(
            tickers=tickers,
            lookback=prices_needed_lb,
            columns=[*PRICE_COLUMNS, "share_multiplier"] if has_fund_prices else None,
            universe_only=universe_only,
        )

    vol_frames: dict[tuple[str, int, bool], pd.DataFrame] = {}
    for (vsource, n_periods, annualize), max_lb in vol_lookbacks.items():
        if vsource == "realized_volatility":
            vol_frames[(vsource, n_periods, annualize)] = pit.realized_volatility(
                n_periods=n_periods,
                tickers=tickers,
                lookback=max_lb,
                price_col=price_col,
                annualize=annualize,
                universe_only=universe_only,
            )
        elif vsource == "downside_volatility":
            vol_frames[(vsource, n_periods, annualize)] = pit.downside_volatility(
                n_periods=n_periods,
                tickers=tickers,
                lookback=max_lb,
                price_col=price_col,
                annualize=annualize,
                universe_only=universe_only,
            )
        elif vsource == "parkinson_volatility":
            vol_frames[(vsource, n_periods, annualize)] = pit.parkinson_volatility(
                n_periods=n_periods,
                tickers=tickers,
                lookback=max_lb,
                annualize=annualize,
                universe_only=universe_only,
            )

    fund_inputs: dict[str, FundamentalInput] = {}
    if has_fundamentals:
        tag_arg = None if fund_all_tags else (sorted(fund_tags) if fund_tags else None)
        fund_df = pit.fundamentals(
            tickers=tickers,
            tags=tag_arg,
            n_reports=fund_max_reports,
        )
        fund_inputs["fundamentals"] = FundamentalInput(
            as_of_date=pit.now,
            fundamentals=fund_df,
            prices=None,
        )
        if has_fund_prices:
            fp_prices = source_frames.get("prices")
            if fp_prices is None:
                fp_prices = pit.prices(
                    tickers=tickers,
                    lookback=fund_prices_lookback,
                    columns=["close", "share_multiplier"],
                    universe_only=universe_only,
                )
            fund_inputs["fundamentals_prices"] = FundamentalInput(
                as_of_date=pit.now,
                fundamentals=fund_df,
                prices=fp_prices,
            )

    columns: dict[str, pd.Series] = {}
    for cfg, spec, source, _, src_params in resolved:
        if source in {"log_returns", "prices"}:
            data_obj: Any = source_frames[source]
        elif source in _VOLATILITY_SOURCES:
            vkey = (
                source,
                int(src_params.get("n_periods", 20)),
                bool(src_params.get("annualize", True)),
            )
            data_obj = vol_frames[vkey]
        else:
            data_obj = fund_inputs[source]

        params = cfg.params
        if source == "prices" and "price_col" in inspect.signature(spec.func).parameters:
            params = {"price_col": price_col, **params}
        series = run(cfg.name, data_obj, **params)
        if not isinstance(series, pd.Series):
            raise EventFinanceError(
                FactorErrorCode.INVALID_ARGUMENT,
                f"因子 {cfg.name} 必须返回 pd.Series, 实际为 {type(series).__name__}",
                capability=cfg.name,
            )
        columns[cfg.output_name] = series

    out = pd.DataFrame(columns)
    if out.empty:
        return _empty_factor_panel(list(columns.keys()))
    out.index.names = ["date", "ticker"]
    return out.sort_index()
