from __future__ import annotations

from pathlib import Path

import pytest
from loguru import logger

from event_finance_frame import config
from event_finance_frame.error import (
    BaseErrorCode,
    DatabaseErrorCode,
    EventFinanceError,
    SourcesErrorCode,
)
from event_finance_frame.logger.tools import normal_setting


class _DemoErrorCode(BaseErrorCode):
    INVALID_FORMAT = "INVALID_FORMAT"
    MISSING_FIELD = "MISSING_FIELD"


def test_error_codes_inherit_base_error_code() -> None:
    assert issubclass(SourcesErrorCode, BaseErrorCode)
    assert issubclass(DatabaseErrorCode, BaseErrorCode)
    assert issubclass(_DemoErrorCode, str)


def test_event_finance_error_formatting() -> None:
    err_plain = EventFinanceError(_DemoErrorCode.INVALID_FORMAT, "数据格式错误")
    assert err_plain.code == _DemoErrorCode.INVALID_FORMAT
    assert err_plain.capability is None
    assert err_plain.args == ("数据格式错误",)
    assert str(err_plain) == "[INVALID_FORMAT] 数据格式错误"

    err_with_cap = EventFinanceError(
        _DemoErrorCode.MISSING_FIELD,
        "缺少必填字段",
        capability="load_filing_calendar",
    )
    assert err_with_cap.code == _DemoErrorCode.MISSING_FIELD
    assert err_with_cap.capability == "load_filing_calendar"
    assert (
        str(err_with_cap)
        == "[MISSING_FIELD] 缺少必填字段 (capability=load_filing_calendar)"
    )


def test_file_logger_writes_filters_and_detaches(tmp_path: Path) -> None:
    log_file = tmp_path / "nested" / "app.log"

    with normal_setting.file_logger(log_file, level="INFO", fmt="{level}:{message}"):
        logger.debug("debug ignored")
        logger.info("info kept")

    logger.info("after exit ignored")

    content = log_file.read_text(encoding="utf-8")
    assert "debug ignored" not in content
    assert "info kept" in content
    assert "after exit ignored" not in content


def test_file_logger_modes_and_default_logs_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_file = tmp_path / "mode.log"

    with normal_setting.file_logger(
        log_file, level="INFO", fmt="{message}", mode="w"
    ):
        logger.info("first")
    with normal_setting.file_logger(
        log_file, level="INFO", fmt="{message}", mode="w"
    ):
        logger.info("second")
    assert log_file.read_text(encoding="utf-8").splitlines() == ["second"]

    with normal_setting.file_logger(
        log_file, level="INFO", fmt="{message}", mode="a"
    ):
        logger.info("third")
    assert log_file.read_text(encoding="utf-8").splitlines() == ["second", "third"]

    default_dir = tmp_path / "default_logs"
    monkeypatch.setattr(normal_setting, "LOGS", default_dir)
    with normal_setting.file_logger(level="INFO", fmt="{message}"):
        logger.info("default path")
    created = list(default_dir.glob("app_*.log"))
    assert len(created) == 1
    assert "default path" in created[0].read_text(encoding="utf-8")


def test_file_logger_logs_exception_and_reraises(tmp_path: Path) -> None:
    log_file = tmp_path / "error.log"

    with (
        pytest.raises(RuntimeError, match="boom"),
        normal_setting.file_logger(log_file, level="INFO", fmt="{level}:{message}"),
    ):
        raise RuntimeError("boom")

    content = log_file.read_text(encoding="utf-8")
    assert "ERROR:with 块内出现异常" in content
    assert "RuntimeError: boom" in content


def test_config_paths_and_ddl_files() -> None:
    assert config.ROOT.is_dir()
    for path in (
        config.CONFIG,
        config.SCRIPTS,
        config.CHECKPOINTS,
        config.LOGS,
        config.SRC,
        config.DB,
        config.DDL,
        config.INSERT,
        config.MACRO,
        config.VIEW,
        config.SOURCES,
        config.DATA,
        config.DUCKDB_PATH,
        config.PARQUET_DIR,
        config.COMPANY_FACTS_ZIP,
        config.MINUTE_BARS_DB,
        config.LOGGER_DIR,
    ):
        assert path.is_relative_to(config.ROOT)

    assert config.DDL.is_dir()
    expected_ddls = {
        "duckdb_minute_bars.sql",
        "filing_calendar.sql",
        "market_calendar.sql",
        "prices.sql",
        "sp500_index.sql",
        "ticker_segment.sql",
        "universe.sql",
    }
    actual_ddls = {p.name for p in config.DDL.glob("*.sql")}
    assert expected_ddls.issubset(actual_ddls)
