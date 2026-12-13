"""多因子拼接, 缺失值保留, 重复主键检查, 重名检查, SQL 筛选和导出失败时保护原文件"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack  # ExitStack: 统一管理临时视图的释放
from pathlib import Path
from tempfile import (
    TemporaryDirectory,  # TemporaryDirectory: 先写临时文件, 成功后再替换原文件
)
from typing import Any
from uuid import uuid4  # uuid4: 生成唯一的临时表名, 避免不同任务发生命名冲突

import duckdb
import numpy as np
import pandas as pd

from event_finance_frame.config import PARQUET_DIR

__all__ = ["Factor"]


KEYS = ["date", "ticker"]  # 计算体系遵守联合主键约定


class Factor:
    """基于 DuckDB 和 Pandas 的因子生产工具"""

    def __init__(
        self,
        conn: duckdb.DuckDBPyConnection,
    ) -> None:

        self.conn = conn  # 外部传入的数据库连接
        self.data: pd.DataFrame | None = None  # 原始行情面板
        self.frames: list[pd.DataFrame] = []  # 各个 family 计算完成的结果

    def sql(self, query: str) -> Factor:
        """执行 SQL 并构造原始因子计算面板

        1. 执行 SQL
        2. 检查主键
        3. 构造并排序 MultiIndex
        4. 清空上一次计算结果
        """

        df = self.conn.execute(query).df()

        self.data = df.set_index(
            KEYS,
            verify_integrity=True,  # 检查建立的索引是否存在重复值, 奏效时会报错
        ).sort_index()

        self.frames.clear()

        return self  # 让我们可以实现链式调用,factor = Factor(conn) 之后可以直接 factor.sql(...).apply(...).save(...)

    def apply(
        self,
        family: Callable,
        **kwargs: Any,
    ) -> Factor:
        """执行因子函数, 并保存计算结果

        使用方法:
            .apply(Momentum.family(lookback=[3, 6], skip=[0, 1]), col="adj_close")
            支持未来接入多个其他参数, 全部通过 **kwargs 转交给对应函数
        """

        if self.data is None:
            raise RuntimeError("请先调用 sql()")

        result = family(self.data, **kwargs)

        if isinstance(result, pd.DataFrame):
            frame = result

        else:
            items = [result] if isinstance(result, pd.Series) else list(result)

            if not items or not all(
                isinstance(s, pd.Series) and s.name is not None for s in items
            ):
                raise ValueError("请返回有名称的 Series")

            frame = pd.concat(items, axis=1)

        if list(frame.index.names) != KEYS or not frame.index.is_unique:
            raise ValueError("因子索引必须是唯一的 date, ticker")

        if (
            not frame.index.equals(self.data.index)
            and not frame.index.isin(
                self.data.index
            ).all()  # 检查索引范围, 因为大家共享一套 self.data
        ):
            raise ValueError("因子包含原始面板之外的主键")

        used = {c.casefold() for c in KEYS}

        for old in self.frames:
            used.update(c.casefold() for c in old.columns)

        for col in frame.columns:
            if not isinstance(col, str) or not col.strip() or col.casefold() in used:
                raise ValueError(f"因子名无效或重复 {col!r}")

            used.add(col.casefold())

        if not len(frame.columns):
            raise ValueError("没有因子列")

        self.frames.append(
            frame.replace(
                [np.inf, -np.inf],
                np.nan,
            )
        )

        return self

    def save(
        self,
        category: str,
        *,
        query: str = "SELECT * FROM factors",
        parquet_dir: str | Path = PARQUET_DIR,
    ) -> Path:
        """自动拼接因子, 执行最终 SQL 并写入 Parquet"""

        if self.data is None or not self.frames:
            raise RuntimeError("请先调用 sql() 和 apply()")

        path = Path(parquet_dir) / f"{category}.parquet"

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        base = f"_base_{uuid4().hex}"

        with (
            TemporaryDirectory(dir=path.parent) as folder,
            ExitStack() as stack,
        ):
            self.conn.register(
                base,
                self.data.index.to_frame(
                    index=False
                ),  # 构造左表, 这里只取索引 date ticker, 用来做所有 JOIN 的左表, 同时最终因子文件默认不包含原始行情字段
            )

            # 自动释放临时视图, 登记退出时需要执行的操作, 离开 with 语句自动执行对应 self.conn.unregister(name)
            stack.callback(
                self.conn.unregister,
                base,
            )

            joins = []

            for i, frame in enumerate(self.frames):
                name = f"{base}_{i}"

                # 注册 DataFrame, 让 DuckDB 直接查询, 而不用创建永久表或者存一份 CSV
                self.conn.register(
                    name,
                    frame.reset_index(),
                )

                stack.callback(
                    self.conn.unregister,
                    name,
                )

                # 自动 LEFT JOIN, 让连续执行的 apply() 函数可以多次自动 LEFT JOIN
                joins.append(
                    f"LEFT JOIN {name} USING (date, ticker)"
                )  # 用 USING 保证取结果的时候只保留一份联合键

            tmp = Path(folder) / "data.parquet"

            dest = str(tmp).replace("'", "''")

            self.conn.execute(f"""
                COPY (
                    WITH factors AS (
                        SELECT *
                        FROM {base}

                        {" ".join(joins)}
                    )

                    SELECT *
                    FROM (
                        {query.strip().rstrip(";")}
                    ) AS output_panel

                    ORDER BY date, ticker

                ) TO '{dest}'
                (
                    FORMAT PARQUET,
                    COMPRESSION ZSTD
                )
            """)

            tmp.replace(
                path
            )  # 保护一下原来的 Parquet, 即使某次修改但 SQL 报错, 上一版也不会被破坏

        return path
