# Event-Finance-Frame

[![CI](https://github.com/20070316lbw-netizen/Event-Finance-Frame/actions/workflows/ci.yml/badge.svg)](https://github.com/20070316lbw-netizen/Event-Finance-Frame/actions/workflows/ci.yml)
![Last Commit](https://img.shields.io/github/last-commit/20070316lbw-netizen/Event-Finance-Frame)
---
分钟阶段读取 `HF_API_KEY` 或 `HF_DATA_API_KEY`, 根据文件版本跳过已覆盖的分钟行情。
---

## DuckDB 日频研究数据

指数表 `sp500_index` 保存 FRED SP500 的日收盘点位, 默认从 2022 年开始。
将 Dolt 行情流水线生成的 `prices` 放在同一个 DuckDB 文件后, 可以按 `date, ticker` 关联特征和标签。

```python
import duckdb

from event_finance_frame.config import DUCKDB_PATH
from event_finance_frame.factors import build_daily_features, forward_return_labels
from event_finance_frame.sources.sp500_index import load_sp500_index

with duckdb.connect(DUCKDB_PATH) as conn:
    load_sp500_index(conn)

    features = build_daily_features(conn).df()
    labels = forward_return_labels(conn, horizon=1).df()
```

个股使用 `adj_close`, 标普 500 使用价格指数收盘点位。
`excess_return` 是个股未来收益减去同区间的指数收益。
特征截至当天收盘, 用于划分训练集时可用 `label_end` 排除跨越训练截止日的标签。

---

运行检查与测试

```bash
uv run ruff check .
uv run pytest -v
```
---
