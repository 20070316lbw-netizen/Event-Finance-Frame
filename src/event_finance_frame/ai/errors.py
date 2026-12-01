"""AI 插件统一错误码与异常定义"""

from __future__ import annotations

from typing import Any

from event_finance_frame.error import BaseErrorCode, EventFinanceError

__all__ = [
    "AIPluginError",
    "AIPluginErrorCode",
]


class AIPluginErrorCode(BaseErrorCode):
    INVALID_REQUEST = "INVALID_REQUEST"
    REQUEST_ID_CONFLICT = "REQUEST_ID_CONFLICT"
    DATA_UNAVAILABLE = "DATA_UNAVAILABLE"
    NO_TRADING_DAYS = "NO_TRADING_DAYS"
    QUEUE_FULL = "QUEUE_FULL"
    RUN_NOT_FOUND = "RUN_NOT_FOUND"
    RESULT_NOT_READY = "RESULT_NOT_READY"
    RUN_TIMEOUT = "RUN_TIMEOUT"
    RUN_INTERRUPTED = "RUN_INTERRUPTED"
    RUN_FAILED = "RUN_FAILED"


class AIPluginError(EventFinanceError):
    """面向 AI 宿主与运行服务的统一结构化异常"""

    def __init__(
        self,
        code: AIPluginErrorCode,
        message: str,
        *,
        hint: str | None = None,
        details: dict[str, Any] | None = None,
        capability: str | None = None,
    ) -> None:
        super().__init__(code, message, capability=capability)
        self.message = message
        self.hint = hint
        self.details = dict(details) if details is not None else None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": str(self.code),
            "message": self.message,
            "hint": self.hint,
        }
        if self.details:
            payload["details"] = self.details
        return payload
