from loguru import logger

from event_finance_frame.config import DDL, TEST_DB
from event_finance_frame.db.operation import get_pgsql, read_sql

# 造 60 万行: 2000 家公司 x 5 个指标 x 60 个季度
INSERT_SQL = """
INSERT INTO fundamental_instant
    (cik, taxonomy, tag, unit, end_date, val, accn, filed, form, fy, fp, frame)
SELECT
    lpad(c::text, 10, '0'),
    'us-gaap',
    t,
    'USD',
    e.end_date,
    random() * 1e9,
    lpad(c::text, 10, '0') || '-' || q,
    e.end_date + (30 + floor(random() * 30))::int,
    CASE WHEN q % 4 = 3 THEN '10-K' ELSE '10-Q' END,
    extract(year FROM e.end_date)::int,
    NULL,
    NULL
FROM generate_series(1, 2000) AS c
CROSS JOIN unnest(ARRAY['Assets', 'Liabilities', 'Cash', 'Revenues', 'NetIncomeLoss']) AS t
CROSS JOIN generate_series(0, 59) AS q
CROSS JOIN LATERAL (
    SELECT ((date '2010-04-01' + q * interval '3 months')::date - 1) AS end_date
) AS e
"""

# 时点查询: 站在 2020-06-30, 这家公司最新披露的 Assets
QUERY = """
SELECT end_date, val, filed
FROM fundamental_instant
WHERE cik = '0000001000'
  AND tag = 'Assets'
  AND filed <= '2020-06-30'
ORDER BY filed DESC
LIMIT 1
"""


def explain(conn, label: str) -> None:
    logger.info(f"===== {label} =====")
    for (line,) in conn.execute("EXPLAIN (ANALYZE, BUFFERS) " + QUERY).fetchall():
        logger.info(line)


with get_pgsql(TEST_DB, read_only=False) as conn:
    # 1. 建表 (sql 文件里有两条语句, 不传参数时 psycopg 3 可以一次执行多条)
    conn.execute("DROP TABLE IF EXISTS fundamental_instant")
    conn.execute(read_sql(DDL / "fundamental_instant.sql"))
    conn.execute("DROP INDEX idx_fundamental_instant_pit")  # 先删掉, 做对照
    logger.info("建表完成, 已删除 pit 索引")

    # 2. 插入数据, 然后更新统计信息 (否则优化器不知道表有多大)
    conn.execute(INSERT_SQL)
    conn.execute("ANALYZE fundamental_instant")
    n = conn.execute("SELECT count(*) FROM fundamental_instant").fetchone()[0]
    logger.info(f"插入完成: {n} 行")

    # 3. 对照 A0: 强行禁用索引, 看"什么索引都没有"是什么样
    conn.execute("SET enable_indexscan = off")
    conn.execute("SET enable_bitmapscan = off")
    explain(conn, "A0: 强制全表扫描")
    conn.execute("RESET enable_indexscan")
    conn.execute("RESET enable_bitmapscan")

    # 4. 对照 A: 只有主键索引
    explain(conn, "A: 只有主键索引")

    # 5. 对照 B: 加上 pit 索引
    conn.execute(
        "CREATE INDEX idx_fundamental_instant_pit "
        "ON fundamental_instant (cik, tag, filed DESC)"
    )
    conn.execute("ANALYZE fundamental_instant")
    explain(conn, "B: 加上 pit 索引")
