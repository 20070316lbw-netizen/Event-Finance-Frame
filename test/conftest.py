from __future__ import annotations

from collections.abc import Iterator
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql

from event_finance_frame.config import TEST_DB
from event_finance_frame.db.operation import get_pgsql


@pytest.fixture(scope="session")
def pg_available() -> None:
    """检查本地 PostgreSQL 测试库是否可用, 不可用时跳过集成测试"""
    try:
        with psycopg.connect(TEST_DB):
            pass
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL 测试库不可用: {exc}")


@pytest.fixture
def pg_schema(pg_available: None) -> Iterator[str]:
    """为单条测试创建隔离 schema, 测试结束后级联删除"""
    schema = f"test_{uuid4().hex[:12]}"
    with psycopg.connect(TEST_DB, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    try:
        yield schema
    finally:
        with psycopg.connect(TEST_DB, autocommit=True) as admin:
            admin.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                    sql.Identifier(schema)
                )
            )


@pytest.fixture
def pg_dsn(pg_schema: str) -> str:
    """返回默认 search_path 指向隔离 schema 的连接字符串"""
    return f"{TEST_DB}?options=-c%20search_path%3D{pg_schema}"


@pytest.fixture
def pg_conn(pg_dsn: str) -> Iterator[psycopg.Connection]:
    """提供指向隔离 schema 的可写 PostgreSQL 连接"""
    with get_pgsql(pg_dsn, read_only=False) as conn:
        yield conn
