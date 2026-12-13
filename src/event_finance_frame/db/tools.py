from __future__ import annotations

from collections.abc import Sequence

import duckdb
from loguru import logger


def explain(
    conn: duckdb.DuckDBPyConnection,
    query: str,
    params: Sequence[object] | None = None,
    label: str = "EXPLAIN",
) -> list[str]:
    """DuckDB 查询执行计划分析工具

    EXPLAIN ANALYZE 会实际执行一次查询并返回各算子耗时与处理行数
    对写入或删除语句使用前请确保处于可回滚事务中

    Args:
        conn: DuckDB 数据库连接
        query: 待分析的 SQL, 必须是可信文本
        params: 可选 SQL 参数序列, 默认 None
        label: 日志标签, 用于区分不同查询分析, 默认 "EXPLAIN"

    Returns:
        list[str]: 执行计划文本, 每行一个元素

    Raises:
        duckdb.Error: SQL 语法错误或执行失败

    Example:
        >>> with duckdb.connect() as conn:
        ...     lines = explain(conn, "SELECT 1 AS x", label="PROBE")
        ...     bool(lines)
        True
    """
    statement = f"EXPLAIN ANALYZE {query}"
    rows = (
        conn.execute(statement, list(params)).fetchall()
        if params is not None
        else conn.execute(statement).fetchall()
    )
    plan: list[str] = []
    for _, value in rows:
        plan.extend(str(value).splitlines())

    logger.info("===== {} =====\n{}", label, "\n".join(plan))
    return plan
