"""AI 插件配置、数据快照登记与策略预设解析"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from event_finance_frame.ai.errors import AIPluginError, AIPluginErrorCode
from event_finance_frame.calendar import TradingCalendar
from event_finance_frame.config import CONFIG, ROOT
from event_finance_frame.db.operation import get_duckdb
from event_finance_frame.factors import (
    FactorBundleConfig,
    FactorConfig,
    load_factor_bundle,
)
from event_finance_frame.factors.expr import FactorSpecError
from event_finance_frame.factors.spec import (
    FACTOR_BUNDLE_SCHEMA_VERSION,
    canonicalize_factor_bundle_config,
)
from event_finance_frame.runner import (
    BacktestDataConfig,
    BacktestRunConfig,
    BrokerRunConfig,
    OutputRunConfig,
    PortfolioRunConfig,
    StrategyConfig,
    load_backtest_config,
)

__all__ = [
    "DEFAULT_AI_STATE_DIR",
    "DatasetSnapshot",
    "PresetSpec",
    "RuntimeLimits",
    "SnapshotRegistry",
    "build_backtest_run_config",
    "collect_engine_info",
    "deserialize_factor_bundle",
    "load_presets",
    "resolve_state_dir",
    "serialize_factor_bundle",
]

DEFAULT_AI_STATE_DIR = ROOT / ".eff_ai"
_HASH_CHUNK_SIZE = 8 * 1024 * 1024

_MOMENTUM_ALLOWED_OVERRIDES: tuple[str, ...] = (
    "top_k",
    "rebalance_freq",
    "initial_cash",
    "commission_rate",
    "slippage_bps",
)
_EQUAL_WEIGHT_ALLOWED_OVERRIDES: tuple[str, ...] = (
    "rebalance_freq",
    "initial_cash",
    "commission_rate",
    "slippage_bps",
)


def resolve_state_dir(state_dir: str | Path | None = None) -> Path:
    """解析 AI 插件状态目录 (优先显式参数, 其次 EFF_AI_HOME, 默认仓库 .eff_ai)"""
    if state_dir is not None:
        return Path(state_dir).expanduser().resolve()
    env_dir = os.environ.get("EFF_AI_HOME")
    if env_dir and env_dir.strip():
        return Path(env_dir).expanduser().resolve()
    return DEFAULT_AI_STATE_DIR


@dataclass(frozen=True)
class RuntimeLimits:
    """AI 插件运行与分页上限配置"""

    max_trading_days: int = 2600
    max_queued_runs: int = 20
    run_timeout_seconds: float = 300.0
    default_page_limit: int = 100
    max_page_limit: int = 500
    default_poll_after_seconds: float = 1.0
    max_wait_seconds: float = 45.0
    worker_idle_timeout_seconds: float = 300.0
    max_factor_lookback: int = 504
    max_factors_per_bundle: int = 20
    max_expr_nodes: int = 15
    max_expr_depth: int = 6
    default_preview_limit: int = 20
    max_preview_limit: int = 500

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetSnapshot:
    """已登记的只读 DuckDB 数据快照元信息"""

    dataset_id: str
    db_path: str
    sha256: str
    file_size: int
    mtime_ns: int
    start_date: str
    end_date: str
    trading_days: int
    registered_at: str
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DatasetSnapshot:
        return cls(
            dataset_id=str(raw["dataset_id"]),
            db_path=str(raw["db_path"]),
            sha256=str(raw["sha256"]),
            file_size=int(raw["file_size"]),
            mtime_ns=int(raw["mtime_ns"]),
            start_date=str(raw["start_date"]),
            end_date=str(raw["end_date"]),
            trading_days=int(raw["trading_days"]),
            registered_at=str(raw["registered_at"]),
            description=str(raw.get("description") or ""),
        )


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


class SnapshotRegistry:
    """管理本地 snapshots.json 快照登记表"""

    def __init__(self, state_dir: str | Path | None = None) -> None:
        self._state_dir = resolve_state_dir(state_dir)
        self._path = self._state_dir / "snapshots.json"

    @property
    def path(self) -> Path:
        return self._path

    def _load_raw(self) -> dict[str, DatasetSnapshot]:
        if not self._path.exists():
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AIPluginError(
                AIPluginErrorCode.DATA_UNAVAILABLE,
                f"读取快照配置失败: {self._path} ({exc})",
                hint="请检查 snapshots.json 格式或重新运行 eff-ai-init 注册快照。",
                capability="SnapshotRegistry",
            ) from exc
        if not isinstance(data, Mapping) or not isinstance(data.get("snapshots"), Mapping):
            raise AIPluginError(
                AIPluginErrorCode.DATA_UNAVAILABLE,
                f"快照配置结构无效: {self._path}",
                hint="请重新运行 eff-ai-init 注册快照。",
                capability="SnapshotRegistry",
            )
        out: dict[str, DatasetSnapshot] = {}
        for k, v in data["snapshots"].items():
            if not isinstance(v, Mapping):
                continue
            snap = DatasetSnapshot.from_dict(v)
            out[str(k)] = snap
        return out

    def _save_raw(self, snapshots: Mapping[str, DatasetSnapshot]) -> None:
        self._state_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "snapshots": {k: v.to_dict() for k, v in sorted(snapshots.items())},
        }
        tmp_path = self._path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, self._path)

    def list_snapshots(self) -> list[DatasetSnapshot]:
        return list(self._load_raw().values())

    def get_snapshot(self, dataset_id: str) -> DatasetSnapshot:
        snapshots = self._load_raw()
        snap = snapshots.get(dataset_id)
        if snap is None:
            raise AIPluginError(
                AIPluginErrorCode.DATA_UNAVAILABLE,
                f"未找到已登记的数据快照: {dataset_id!r}",
                hint="请先调用 eff_backtest_catalog 查看可用 dataset_id, 或运行 eff-ai-init 登记快照。",
                capability="SnapshotRegistry.get_snapshot",
            )
        return snap

    def register_snapshot(
        self,
        dataset_id: str,
        db_path: str | Path,
        *,
        description: str = "",
    ) -> DatasetSnapshot:
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                "dataset_id 必须是非空字符串",
                capability="SnapshotRegistry.register_snapshot",
            )
        clean_id = dataset_id.strip()
        raw_path = Path(db_path).expanduser()
        if not raw_path.is_absolute():
            raw_path = (ROOT / raw_path).resolve()
        else:
            raw_path = raw_path.resolve()

        if not raw_path.is_file():
            raise AIPluginError(
                AIPluginErrorCode.DATA_UNAVAILABLE,
                f"数据库文件不存在: {raw_path}",
                hint="请确认 DuckDB 文件路径是否存在且可读。",
                capability="SnapshotRegistry.register_snapshot",
            )

        try:
            with get_duckdb(path=raw_path, read_only=True) as con:
                cal = TradingCalendar.from_duckdb(con)
        except Exception as exc:
            raise AIPluginError(
                AIPluginErrorCode.DATA_UNAVAILABLE,
                f"读取 DuckDB 交易日历失败: {raw_path} ({exc})",
                hint="请确认文件是有效的 Event-Finance-Frame DuckDB 数据库且未损坏。",
                capability="SnapshotRegistry.register_snapshot",
            ) from exc

        stat = raw_path.stat()
        sha256 = _compute_file_sha256(raw_path)
        snap = DatasetSnapshot(
            dataset_id=clean_id,
            db_path=str(raw_path),
            sha256=sha256,
            file_size=int(stat.st_size),
            mtime_ns=int(stat.st_mtime_ns),
            start_date=cal.start_date.isoformat(),
            end_date=cal.end_date.isoformat(),
            trading_days=len(cal),
            registered_at=datetime.now(UTC).isoformat(),
            description=description.strip(),
        )
        snapshots = self._load_raw() if self._path.exists() else {}
        snapshots[clean_id] = snap
        self._save_raw(snapshots)
        return snap

    @staticmethod
    def verify_snapshot(snapshot: DatasetSnapshot) -> Path:
        """O(1) 快速一致性检查: 校验文件存在且 size/mtime 与登记时一致"""
        db_file = Path(snapshot.db_path)
        if not db_file.is_file():
            raise AIPluginError(
                AIPluginErrorCode.DATA_UNAVAILABLE,
                f"数据快照文件缺失: {db_file}",
                hint="请确认数据文件位置或重新运行 eff-ai-init 登记快照。",
                capability="SnapshotRegistry.verify_snapshot",
            )
        stat = db_file.stat()
        if stat.st_size != snapshot.file_size or stat.st_mtime_ns != snapshot.mtime_ns:
            raise AIPluginError(
                AIPluginErrorCode.DATA_UNAVAILABLE,
                f"数据快照 {snapshot.dataset_id!r} 自登记后已被修改 (大小或修改时间变化)",
                hint="为保证实验可复现, 请运行 eff-ai-init 登记新快照版本或重新登记当前文件。",
                capability="SnapshotRegistry.verify_snapshot",
            )
        return db_file


@dataclass(frozen=True)
class PresetSpec:
    """回测策略预设定义"""

    preset_id: str
    strategy_name: Literal["factor_equal_weight", "equal_weight_all"]
    factor_config: str | None
    description: str
    allowed_overrides: tuple[str, ...]
    defaults: dict[str, Any]
    factor_bundle: FactorBundleConfig | None = None
    requires_factor_bundle: bool = False

    def to_catalog_dict(self) -> dict[str, Any]:
        return {
            "preset_id": self.preset_id,
            "strategy_name": self.strategy_name,
            "factor_config": self.factor_config,
            "description": self.description,
            "allowed_overrides": list(self.allowed_overrides),
            "defaults": dict(self.defaults),
            "requires_factor_bundle": self.requires_factor_bundle,
            "factor_bundle": serialize_factor_bundle(self.factor_bundle),
        }


def serialize_factor_bundle(bundle: FactorBundleConfig | None) -> dict[str, Any] | None:
    if bundle is None:
        return None
    try:
        return canonicalize_factor_bundle_config(
            bundle,
            max_lookback=10_000_000,
            max_factors=10_000,
            max_expr_nodes=10_000,
            max_expr_depth=100,
        ).normalized
    except FactorSpecError:
        return {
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


def deserialize_factor_bundle(raw: Mapping[str, Any] | None) -> FactorBundleConfig | None:
    if raw is None:
        return None
    factors = tuple(
        FactorConfig(
            name=str(item["name"]),
            alias=item.get("alias"),
            weight=float(item.get("weight", 1.0)),
            params=dict(item.get("params") or {}),
        )
        for item in raw["factors"]
    )
    return FactorBundleConfig(
        name=str(raw["name"]),
        factors=factors,
        combine=raw["combine"],
        description=str(raw.get("description") or ""),
        winsorize=raw.get("winsorize"),
        neutralize=raw.get("neutralize") or "none",
    )


def load_presets() -> dict[str, PresetSpec]:
    """从仓库基础配置与因子 YAML 构建首版策略预设"""
    base = load_backtest_config(CONFIG / "mom_equal_weight.yaml")
    common_fixed = {
        "price_col": base.data.price_col,
        "ascending": base.strategy.ascending,
        "min_trade_value": float(base.strategy.min_trade_value),
        "allow_fractional": bool(base.strategy.allow_fractional),
        "cash_buffer": float(base.strategy.cash_buffer),
        "min_commission": float(base.broker.min_commission),
        "per_share_commission": float(base.broker.per_share_commission),
    }

    mom_12_1_bundle = load_factor_bundle("mom_12_1.yaml")
    mom_blend_bundle = load_factor_bundle("mom_blend.yaml")

    mom_defaults = {
        "top_k": int(base.strategy.top_k),
        "rebalance_freq": base.strategy.rebalance_freq,
        "initial_cash": float(base.portfolio.initial_cash),
        "commission_rate": float(base.broker.commission_rate),
        "slippage_bps": float(base.broker.slippage_bps),
        **common_fixed,
    }
    eq_defaults = {
        "top_k": None,
        "rebalance_freq": base.strategy.rebalance_freq,
        "initial_cash": float(base.portfolio.initial_cash),
        "commission_rate": float(base.broker.commission_rate),
        "slippage_bps": float(base.broker.slippage_bps),
        **common_fixed,
    }

    return {
        "mom_12_1": PresetSpec(
            preset_id="mom_12_1",
            strategy_name="factor_equal_weight",
            factor_config="mom_12_1.yaml",
            description=mom_12_1_bundle.description or "经典 12-1 月单因子等权 Top-K 策略",
            allowed_overrides=_MOMENTUM_ALLOWED_OVERRIDES,
            defaults=dict(mom_defaults),
            factor_bundle=mom_12_1_bundle,
        ),
        "mom_blend": PresetSpec(
            preset_id="mom_blend",
            strategy_name="factor_equal_weight",
            factor_config="mom_blend.yaml",
            description=mom_blend_bundle.description or "多期限复合动量 Z-score 加权 Top-K 策略",
            allowed_overrides=_MOMENTUM_ALLOWED_OVERRIDES,
            defaults=dict(mom_defaults),
            factor_bundle=mom_blend_bundle,
        ),
        "equal_weight_all": PresetSpec(
            preset_id="equal_weight_all",
            strategy_name="equal_weight_all",
            factor_config=None,
            description="全标普 500 PIT 成分股 1/N 等权基准策略",
            allowed_overrides=_EQUAL_WEIGHT_ALLOWED_OVERRIDES,
            defaults=dict(eq_defaults),
            factor_bundle=None,
        ),
        "custom_factor": PresetSpec(
            preset_id="custom_factor",
            strategy_name="factor_equal_weight",
            factor_config=None,
            description="自定义因子组合等权 Top-K 策略 (提交时必须提供 factor_bundle)",
            allowed_overrides=_MOMENTUM_ALLOWED_OVERRIDES,
            defaults=dict(mom_defaults),
            factor_bundle=None,
            requires_factor_bundle=True,
        ),
    }


def build_backtest_run_config(
    *,
    db_path: str | Path,
    start_date: str,
    end_date: str,
    effective_config: Mapping[str, Any],
    factor_bundle_data: Mapping[str, Any] | None,
) -> BacktestRunConfig:
    """由冻结参数与冻结因子配置构造 BacktestRunConfig"""
    strategy_name = effective_config["strategy_name"]
    bundle = deserialize_factor_bundle(factor_bundle_data)
    top_k_val = effective_config.get("top_k")
    top_k = int(top_k_val) if top_k_val is not None else 30

    return BacktestRunConfig(
        data=BacktestDataConfig(
            db_path=str(db_path),
            start_date=start_date,
            end_date=end_date,
            price_col=effective_config["price_col"],
        ),
        strategy=StrategyConfig(
            name=strategy_name,
            factor_config=effective_config.get("factor_config"),
            factor_bundle=bundle,
            top_k=top_k,
            rebalance_freq=effective_config["rebalance_freq"],
            ascending=bool(effective_config["ascending"]),
            min_trade_value=float(effective_config["min_trade_value"]),
            allow_fractional=bool(effective_config["allow_fractional"]),
            cash_buffer=float(effective_config["cash_buffer"]),
        ),
        broker=BrokerRunConfig(
            commission_rate=float(effective_config["commission_rate"]),
            min_commission=float(effective_config["min_commission"]),
            per_share_commission=float(effective_config["per_share_commission"]),
            slippage_bps=float(effective_config["slippage_bps"]),
        ),
        portfolio=PortfolioRunConfig(
            initial_cash=float(effective_config["initial_cash"]),
        ),
        output=OutputRunConfig(log_path=None),
    )


def collect_engine_info() -> dict[str, Any]:
    """收集当前引擎版本、Git 提交与 uv.lock 指纹"""
    try:
        pkg_version = importlib.metadata.version("event-finance-frame")
    except importlib.metadata.PackageNotFoundError:
        pkg_version = "0.1.0"

    git_commit: str | None = None
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0:
            git_commit = proc.stdout.strip() or None
    except OSError:
        git_commit = None

    uv_lock_path = ROOT / "uv.lock"
    uv_lock_sha256 = _compute_file_sha256(uv_lock_path) if uv_lock_path.is_file() else None

    return {
        "package_name": "event-finance-frame",
        "package_version": pkg_version,
        "git_commit": git_commit,
        "uv_lock_sha256": uv_lock_sha256,
    }
