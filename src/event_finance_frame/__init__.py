"""Event Finance Frame: 基于 DuckDB 的标普500时点数据与回测框架"""

from importlib import import_module
from typing import TYPE_CHECKING

from event_finance_frame import (
    broker,
    calendar,
    clock,
    db,
    engine,
    error,
    factors,
    journal,
    metrics,
    models,
    pit,
    portfolio,
    rebalance,
    register,
    runner,
)
from event_finance_frame.broker import Broker, Fill, Order, OrderSide
from event_finance_frame.calendar import TradingCalendar, build_calendar, load_calendar
from event_finance_frame.clock import Clock
from event_finance_frame.db import get_duckdb, operation_sql, read_sql
from event_finance_frame.engine import BacktestEngine, BacktestResult, Strategy
from event_finance_frame.error import (
    BaseErrorCode,
    BrokerErrorCode,
    ClockErrorCode,
    DatabaseErrorCode,
    EventFinanceError,
    FactorErrorCode,
    PITErrorCode,
    PortfolioErrorCode,
    RegistryErrorCode,
    SourcesErrorCode,
    ValidationErrorCode,
)
from event_finance_frame.factors import (
    FactorBundleConfig,
    FactorConfig,
    FundamentalInput,
    combine_factor_scores,
    compute_factors_from_pit,
    discover_factors,
    factor,
    get_factor,
    list_factors,
    load_factor_bundle,
    resolve_factor_config_path,
    validate_fundamental_input,
)
from event_finance_frame.journal import (
    BacktestJournal,
    PendingDecision,
    RebalanceEvent,
    TickerContext,
    format_backtest_log,
    write_backtest_log,
)
from event_finance_frame.metrics import PerformanceMetrics, evaluate_backtest
from event_finance_frame.pit import PITDataView
from event_finance_frame.portfolio import Portfolio, PortfolioSnapshot, Position
from event_finance_frame.rebalance import (
    equal_weight_targets,
    rebalance_to_weights,
    select_top_k,
)
from event_finance_frame.register import (
    REGISTRY,
    MethodSpec,
    get_method,
    list_methods,
    run,
    validate_panel_index,
)
from event_finance_frame.runner import (
    BacktestRunConfig,
    EqualWeightUniverseStrategy,
    FactorEqualWeightStrategy,
    load_backtest_config,
    run_backtest_from_config,
)

if TYPE_CHECKING:
    from event_finance_frame import pipeline
    from event_finance_frame.pipeline import build_lab


def __getattr__(name: str):
    if name in {"pipeline", "build_lab"}:
        module = import_module(".pipeline", __name__)
        return module if name == "pipeline" else module.build_lab
    raise AttributeError(f"{__name__!r} has no attribute {name!r}")


__all__ = [
    "REGISTRY",
    "BacktestEngine",
    "BacktestJournal",
    "BacktestResult",
    "BacktestRunConfig",
    "BaseErrorCode",
    "Broker",
    "BrokerErrorCode",
    "Clock",
    "ClockErrorCode",
    "DatabaseErrorCode",
    "EqualWeightUniverseStrategy",
    "EventFinanceError",
    "FactorBundleConfig",
    "FactorConfig",
    "FactorEqualWeightStrategy",
    "FactorErrorCode",
    "Fill",
    "FundamentalInput",
    "MethodSpec",
    "Order",
    "OrderSide",
    "PITDataView",
    "PITErrorCode",
    "PendingDecision",
    "PerformanceMetrics",
    "Portfolio",
    "PortfolioErrorCode",
    "PortfolioSnapshot",
    "Position",
    "RebalanceEvent",
    "RegistryErrorCode",
    "SourcesErrorCode",
    "Strategy",
    "TickerContext",
    "TradingCalendar",
    "ValidationErrorCode",
    "broker",
    "build_calendar",
    "build_lab",
    "calendar",
    "clock",
    "combine_factor_scores",
    "compute_factors_from_pit",
    "db",
    "discover_factors",
    "engine",
    "equal_weight_targets",
    "error",
    "evaluate_backtest",
    "factor",
    "factors",
    "format_backtest_log",
    "get_duckdb",
    "get_factor",
    "get_method",
    "journal",
    "list_factors",
    "list_methods",
    "load_backtest_config",
    "load_calendar",
    "load_factor_bundle",
    "metrics",
    "models",
    "operation_sql",
    "pipeline",
    "pit",
    "portfolio",
    "read_sql",
    "rebalance",
    "rebalance_to_weights",
    "register",
    "resolve_factor_config_path",
    "run",
    "run_backtest_from_config",
    "runner",
    "select_top_k",
    "validate_fundamental_input",
    "validate_panel_index",
    "write_backtest_log",
]
