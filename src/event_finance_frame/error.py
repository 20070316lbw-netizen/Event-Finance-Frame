"""统一制作项目的自定义错误与错误码"""

from __future__ import annotations

from enum import StrEnum

__all__ = [
    "BaseErrorCode",
    "DatabaseErrorCode",
    "EventFinanceError",
    "SourcesErrorCode",
]


class BaseErrorCode(StrEnum): ...


class SourcesErrorCode(BaseErrorCode): ...


class DatabaseErrorCode(BaseErrorCode): ...


class EventFinanceError(Exception):
    """项目统一异常

    调用方法:
    ```python
    raise EventFinanceError(
        SourcesErrorCode.INVALID_FORMAT,
        "SEC 数据缺少 facts 字段",
        capability="load_companyfacts",
    )
    ```
    """

    def __init__(
        self,
        code: BaseErrorCode,
        message: str,
        *,
        capability: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.capability = capability

    def __str__(self) -> str:
        text = f"[{self.code}] {super().__str__()}"
        if self.capability:
            text += f" (capability={self.capability})"
        return text
