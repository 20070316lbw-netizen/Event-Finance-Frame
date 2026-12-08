from __future__ import annotations

import psycopg
from loguru import logger
from psycopg import sql


def explain(
    conn: psycopg.Connection,
    query: str,
    params: tuple | None = None,
    label: str = "EXPLAIN",
) -> list[str]:
    """PostgreSQL 查询执行计划分析工具

    EXPLAIN: 不返回查询结果, 而是返回执行计划 (数据库打算怎么找数据)
    ANALYZE: 真的执行一遍查询, 记录实际耗时和实际读到的行数
    BUFFERS: 统计读了多少数据页 (8KB 一页), shared hit 是内存缓存, read 是磁盘

    注意 ANALYZE 会真的执行语句, 对 INSERT/UPDATE/DELETE 要放进事务并回滚

    Args:
        conn: PostgreSQL 数据库连接
        query: 待分析的 SQL, 必须是可信文本
        params: SQL 参数
        label: 实验标签, 用于区分不同测试

    Returns:
        执行计划文本, 每行一个元素
    """
    statement = sql.SQL("EXPLAIN (ANALYZE, BUFFERS) {}").format(sql.SQL(query))

    with conn.cursor() as cur:
        cur.execute(statement, params)
        plan = [row[0] for row in cur.fetchall()]

    logger.info("===== {} =====\n{}", label, "\n".join(plan))
    return plan
