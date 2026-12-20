# Event-Finance-Frame

[![CI](https://github.com/20070316lbw-netizen/Event-Finance-Frame/actions/workflows/ci.yml/badge.svg)](https://github.com/20070316lbw-netizen/Event-Finance-Frame/actions/workflows/ci.yml)
![Last Commit](https://img.shields.io/github/last-commit/20070316lbw-netizen/Event-Finance-Frame)
[![License](https://img.shields.io/badge/License-PolyForm_Noncommercial_1.0.0-blue)](LICENSE)
---
分钟阶段读取 `HF_API_KEY` 或 `HF_DATA_API_KEY`, 根据文件版本跳过已覆盖的分钟行情
---

## DuckDB 日频研究数据

指数表 `sp500_index` 保存 FRED SP500 的日收盘点位, 默认从 2022 年开始
将行情流水线生成的 `prices` 与 `market_calendar` 放在同一个 DuckDB 文件后, 可通过 `Factor` 生产特征 Parquet 并用 `future_return` 生成未来收益率标签

```python
from event_finance_frame.config import DUCKDB_PATH
from event_finance_frame.db import get_duckdb
from event_finance_frame.factors import Factor
from event_finance_frame.factors.mom import Momentum
from event_finance_frame.label import future_return
from event_finance_frame.sources.sp500_index import load_sp500_index

with get_duckdb(DUCKDB_PATH, read_only=False) as conn:
    load_sp500_index(conn)
    calendar = conn.execute(
        "SELECT date, is_open FROM market_calendar ORDER BY date"
    ).df()
    prices = conn.execute(
        "SELECT date, ticker, adj_close FROM prices ORDER BY date, ticker"
    ).df()

    Factor(conn).sql(
        "SELECT date, ticker, adj_close FROM prices"
    ).apply(Momentum(12, 1)).save("mom")
    labels = future_return(prices, calendar, horizon=1)
```

个股使用 `adj_close`, 标普 500 使用价格指数收盘点位

---

运行检查与测试

```bash
uv run ruff check .
uv run pytest -v
```
---

## License

本项目代码与发行二进制采用 [PolyForm Noncommercial License 1.0.0](LICENSE) 许可协议, 禁止用于任何商业用途, 仅限非商业学术研究与个人学习使用
