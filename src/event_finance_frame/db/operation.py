"""打开 PostgreSQL 数据库, 默认只读

读取时直接使用 get_pgsql, 写入时传 read_only=False
连接用 with 管理, 或由调用方手动关闭
导入模块时不会连接数据库
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import psycopg
from psycopg import sql

from event_finance_frame.config import DB_STORAGE

# 分批写入对应数据库的设计
_COPY_CHUNK_SIZE = 50_000


def get_pgsql(dsn: str = DB_STORAGE, *, read_only: bool = True) -> psycopg.Connection:
    """对目标 PostgreSQL 做连接和执行

    调用方法为:
        ```
        with get_pgsql(read_only=False) as conn:
            conn.execute("INSERT INTO events (name) VALUES (%s)", ("earnings",))
        ```
    """
    conn = psycopg.connect(dsn)
    conn.read_only = read_only
    return conn


def copy_df(
    conn: psycopg.Connection, df: pd.DataFrame, table: str, *, schema: str | None = None
) -> None:
    """使用 psycopg 3 原生 cursor.copy() 将 DataFrame 批量写入 PostgreSQL

    忽略 DataFrame 索引, 列名须与目标表字段一致, 空表直接返回
    事务生命周期由调用方管理, 写入后需自行提交或由连接上下文管理

    Args:
        conn: 可写的 PostgreSQL 连接
        df: 待写入的 DataFrame, 索引不写入数据库
        table: 目标表名
        schema: 可选 schema 名, 默认 None (使用当前 search_path)

    Returns:
        None

    Raises:
        psycopg.Error: 只读连接, 表或字段不存在, 类型或约束冲突

    Example:
        >>> df = pd.DataFrame([{"ticker": "AAPL", "close": 150.0}])
        >>> with get_pgsql(read_only=False) as conn:  # doctest: +SKIP
        ...     copy_df(conn, df, "prices")
    """
    if df.empty:
        return

    """首次使用 psycopg 所以这里的注释前面几次会睡着代码一起提交, 往后的提交里面将不包含这段注释

    psycopy.sql 模块 用来安全的动态拼接 SQL, %s 只能用于 '值' , 不能用于表名字和列名字
    表名字和列名字要用:
        sql.SQL("...")          SQL 固定文本部分
        sql.Identifier(...)     把表名字和列名字当作标识符处理自动加双引号并转义
                                传入 schema, table 会生成 "schema"."table"
        sql.SQL(", ").join(...) 用逗号把多个列名连起来
        .format(...)            把 {} 依次替换为前面构造的对象
    最终得到类似 COPY "prices" ("ticker", "close") FROM STDIN (FORMAT csv) 的语句

    conn.cursor():创建游标,用来执行语句
    cur.copy(stmt):psycopg 3 的新特性,开启一次 PostgreSQL 的 COPY 操作,返回 Copy 对象,批量导入速度远快于逐行 INSERT
    copy.write(chunk):向数据库发送一段数据,这里是 CSV 文本

    with 结束时 copy 会自动收尾,数据才真正送完
    """
    target = sql.Identifier(schema, table) if schema else sql.Identifier(table)
    columns = sql.SQL(", ").join(sql.Identifier(str(col)) for col in df.columns)
    stmt = sql.SQL("COPY {} ({}) FROM STDIN (FORMAT csv)").format(target, columns)

    with conn.cursor() as cur, cur.copy(stmt) as copy:
        for start in range(0, len(df), _COPY_CHUNK_SIZE):
            chunk = df.iloc[start : start + _COPY_CHUNK_SIZE].to_csv(
                index=False, header=False, na_rep=""
            )
            copy.write(chunk)


def read_sql(sql: Path) -> str:
    """读取 sql 文件的文本

    Args:
        sql: *.sql 文件路径

    Returns:
        str: 文件内容
    """
    return Path(sql).read_text(encoding="utf-8")
