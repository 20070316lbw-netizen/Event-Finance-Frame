from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import duckdb
import pytest

from event_finance_frame.db.operation import get_duckdb


@pytest.fixture
def duck_path(tmp_path: Path) -> Path:
    """返回隔离的临时 DuckDB 数据库路径"""
    return tmp_path / "test.duckdb"


@pytest.fixture
def duck_conn(duck_path: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    """提供可写的隔离 DuckDB 连接"""
    with get_duckdb(duck_path, read_only=False) as conn:
        yield conn
