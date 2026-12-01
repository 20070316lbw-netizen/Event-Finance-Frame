"""Event-Finance-Frame 本地 AI 插件运行层 (不强制依赖 mcp 包)"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from event_finance_frame.ai.config import (
    DEFAULT_AI_STATE_DIR,
    DatasetSnapshot,
    PresetSpec,
    RuntimeLimits,
    SnapshotRegistry,
    load_presets,
    resolve_state_dir,
)
from event_finance_frame.ai.errors import AIPluginError, AIPluginErrorCode
from event_finance_frame.ai.service import BacktestService

if TYPE_CHECKING:
    from event_finance_frame.ai.worker import (
        RunWorker,
        ensure_worker_running,
        is_worker_running,
    )

_WORKER_EXPORTS = frozenset({"RunWorker", "ensure_worker_running", "is_worker_running"})

__all__ = [
    "DEFAULT_AI_STATE_DIR",
    "AIPluginError",
    "AIPluginErrorCode",
    "BacktestService",
    "DatasetSnapshot",
    "PresetSpec",
    "RunWorker",
    "RuntimeLimits",
    "SnapshotRegistry",
    "ensure_worker_running",
    "is_worker_running",
    "load_presets",
    "resolve_state_dir",
]


def __getattr__(name: str) -> Any:
    if name in _WORKER_EXPORTS:
        # 延迟导入 worker, 避免 python -m event_finance_frame.ai.worker 触发 runpy RuntimeWarning
        from event_finance_frame.ai import worker

        return getattr(worker, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
