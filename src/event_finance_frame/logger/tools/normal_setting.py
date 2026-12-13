from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from loguru import logger

from event_finance_frame.config import LOGS


@contextmanager
def file_logger(
    log_path: str | Path | None = None,
    *,
    level: str = "INFO",
    fmt: str | None = None,
    mode: str = "a",
) -> Iterator[None]:
    """临时将日志保存到指定文件, 退出 with 块后自动清理

    with 块内任何模块的 logger 输出都会写入该文件, 块内抛出的异常也会记录

    Args:
        log_path: 日志文件路径, 默认 LOGS / "app_{time:YYYY-MM-DD}.log"
        level: 写入文件的最低日志级别
        fmt: 日志格式, 默认沿用 loguru 默认格式, 只存正文可传 "{message}"
        mode: "a" 追加到已有文件, "w" 每次覆盖
    """
    path = log_path or LOGS / "app_{time:YYYY-MM-DD}.log"
    extra = {"format": fmt} if fmt else {}

    sink_id = logger.add(
        path,
        level=level,
        mode=mode,
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        encoding="utf-8",
        enqueue=True,
        **extra,
    )
    try:
        yield
    except Exception:
        logger.exception("with 块内出现异常")
        raise
    finally:
        logger.remove(sink_id)
