## SEC 专门针对 SEC EDGAR 设计的财报处理组件

基本面数据主要面临以下几个问题:
1. 财报数据新增
2. 财报数据修订
3. 何时看到财报
4. 如何在一个确定的时间点回溯查看
...

为了解决以上问题, 在寒假将开始构建本模块

### feature
1. 三轴时间序列: 数据何时入库轴, 倒查时间轴, 回测时间轴
2. 勾稽校验 资产 = 负债 + 所有者权益
3. 口径变化调整
4. 公司身份和来源分析
5. 区分 未披露, 不适用, 没到公告期

### 查询用法

在仓库根目录运行 `.venv/bin/python examples/sec_panel.py`，示例只读交易日历，在内存中导入 Apple 和 Microsoft 的 Company Facts。

```python
import duckdb
from event_finance_frame.sec import FactStore

sec = FactStore(duckdb.connect())
sec.ingest("data/companyfacts/CIK0000320193.json")
days = ["2024-11-01", "2024-11-04"]
items = ["Assets", "Liabilities"]

versions = sec.history(320193, period_end="2024-09-28", concepts=items)
panel = sec.snapshot(320193, as_of=days, concepts=items)
report = sec.statement(320193, accn="0000320193-24-000123", concepts=items)
ratio = sec.factor(320193, as_of=days)
mixed = sec.factor(320193, as_of=days, policy="latest")
```

- `period_end` 指定会计报告期末。连续期间还按起始日区分，单季和年初至今不合并。
- `as_of` 指回测日开盘，只允许 `filed < as_of`。调用方传入交易日序列，接口不会自行过滤休市日。`history` 和 `statement` 省略该参数可查看库中全部历史，回测时应显式传入。
- `known_at` 是整个查询共用的带时区时间戳，只保留截至该时刻已经导入的记录。默认用当前库重建历史市场披露，不能据此推断本地当时已经收到数据。逐日复现实验需按每次实际截止时间分别查询。
- `snapshot` 保留每个报告期的可见版本。长区间优先筛选 `concepts` 或 `period_end`，减少重复输出。`aliases` 按原始 tag 映射，筛选使用映射后的科目名。
- `history` 的 `vintage=1` 表示最近披露日。`change_type` 按同科目上次披露的金额文本标记首次出现、重复、变化、当日冲突或前次冲突。金额变化也可能来自格式或口径差异，需结合申报编号和表单核实。指定 `accn` 后仅在筛选结果内比较。
- `statement` 按申报编号、报告期间、分类和单位展开宽表。每份申报独立，冲突格留空，`conflicts` 给出冲突科目数。仅覆盖 Company Facts 已导入的科目，不还原原始文件的版式及附注。
- `factor` 对每个 CIK 和交易日返回一行。默认用 us-gaap、USD 的 Liabilities / Assets，可替换两个时点科目。先选两者中最新可见的报告期，再按 `same_filing` 取本期最近的完整申报，或按 `latest` 分别取值。不会用上一期补缺。两侧的 `*_filed` 和 `*_accn` 用于追溯，同日并列编号用逗号分隔。
- 比率结果 `status` 为 `no_data`、`incomplete`、`conflict`、`zero_denominator` 时 `value` 为空。分析值使用 DOUBLE，精确核对可用长表的 `amount` 文本和 `balance()`。
