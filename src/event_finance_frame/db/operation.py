"""打开 DuckDB 数据库, 默认只读

读取时直接使用 get_duckdb, 写入时传 read_only=False
连接用 with 管理, 或由调用方手动关闭
导入模块时不会连接数据库
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb
from loguru import logger

from event_finance_frame.config import DUCKDB_PATH


def get_duckdb(
    path: str | Path = DUCKDB_PATH, *, read_only: bool = True
) -> duckdb.DuckDBPyConnection:
    """打开 DuckDB 数据库连接

    Args:
        path: 数据库文件路径或 ":memory:", 默认 config.DUCKDB_PATH
        read_only: 是否只读, 默认 True, 避免读取和回测时意外改写数据

    Returns:
        duckdb.DuckDBPyConnection: 数据库连接对象, 可用 with 管理生命周期

    Raises:
        FileNotFoundError: 只读模式下目标数据库文件不存在
        duckdb.Error: 打开失败, 锁冲突或文件格式错误

    Example:
        >>> with get_duckdb(":memory:", read_only=False) as conn:
        ...     conn.execute("SELECT 1").fetchone()
        (1,)
    """
    target = str(path)
    if target != ":memory:":
        file_path = Path(path)
        if read_only and not file_path.exists():
            logger.error(f"数据库文件不存在: {file_path}")
            raise FileNotFoundError(f"数据库文件不存在: {file_path}")
        if not read_only:
            file_path.parent.mkdir(parents=True, exist_ok=True)
        target = str(file_path)

    logger.debug(f"正在连接 DuckDB: {target} (read_only={read_only})")
    return duckdb.connect(target, read_only=read_only)


@contextmanager
def write_transaction(
    conn: duckdb.DuckDBPyConnection, *, manage_transaction: bool = True
) -> Iterator[None]:
    """开启写事务并在异常时自动回滚, 或融入调用方的外层事务

    Args:
        conn: 可写的 DuckDB 连接
        manage_transaction: 是否由本上下文开启并提交事务, 默认 True
            传入 False 时直接复用外层已开启的事务

    Returns:
        Iterator[None]: 上下文管理器

    Raises:
        duckdb.Error: 事务开启, 提交或回滚失败

    Example:
        >>> with get_duckdb(":memory:", read_only=False) as conn:
        ...     with write_transaction(conn):
        ...         _ = conn.execute("CREATE TABLE t (x INT)")
    """
    if not manage_transaction:
        yield
        return

    conn.begin()
    try:
        yield
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def read_sql(sql: str | Path) -> str:
    """读取 sql 文件的文本

    Args:
        sql: *.sql 文件路径

    Returns:
        str: 文件内容

    Raises:
        FileNotFoundError: SQL 文件不存在

    Example:
        >>> from event_finance_frame.config import DDL
        >>> "CREATE TABLE" in read_sql(DDL / "sp500_index.sql")
        True
    """
    return Path(sql).read_text(encoding="utf-8")


def get_parquet(
    conn: duckdb.DuckDBPyConnection,
    path: str | Path,
    sql: str = "SELECT * FROM read_parquet($path)",
    **params,
) -> duckdb.DuckDBPyRelation:
    """使用 SQL 直接查询 Parquet 文件或目录

    使用方法:
        price = get_parquet(conn, DATA / "price.parquet")
        price.show()
    """

    path = Path(path)

    if path.is_dir():
        path = path / "**" / "*.parquet"

    return conn.sql(
        sql,
        params={"path": str(path), **params},
    )
