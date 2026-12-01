# Event-Finance-Frame 的 AI 插件设计

## 目标

让 AI 在本机发起并跟踪历史回测。用户给出研究问题，AI 查看可用数据和策略预设，提交几组有明确差异的实验，等运行完成后对比绩效，并用净值、成交和调仓记录解释结果。首版用本地 MCP 接入 AI 宿主，覆盖从提交到解释的一轮研究。每个交易日的取数、决策、撮合和记账由现有引擎完成。

首个用例是比较 `mom_12_1` 与 `mom_blend`。两次实验使用同一标普 500 数据集、日期区间、Top-K、调仓频率和交易成本，只改变因子组合。需要参照时，可以按同一口径再跑全池等权 `equal_weight_all`。

## 接入点

现有脚本已经通过 `run_backtest_from_config()` 跑通配置驱动的回测。插件用结构化入参构造 `BacktestRunConfig`，复用 runner 生成的 `BacktestResult` 和 `PerformanceMetrics`。调仓原因、目标权重、因子分数和排名可以从 `RebalanceEvent` 直接取出。这个接入点覆盖了整个实验，也能让现有脚本与插件对齐同一次回测的口径。 [运行脚本](scripts/run_backtest.py) · [回测入口](src/event_finance_frame/runner.py) · [调仓日志](src/event_finance_frame/journal.py) · [绩效指标](src/event_finance_frame/metrics.py)

```mermaid
flowchart LR
    Host[AI 宿主] --> MCP[本地 MCP 适配器]
    MCP --> Runs[运行模块]
    Runs --> Queue[(SQLite 任务状态)]
    Queue --> Worker[本地回测工作进程]
    Worker --> Runner[现有回测 runner]
    Runner --> DB[(只读 DuckDB 数据快照)]
    Worker --> Artifacts[运行产物]
    Artifacts --> Runs
```

- **运行模块**负责解析预设、校验输入、冻结参数和数据版本、登记运行，以及读取结果。它的 Python 接口可直接使用小型 DuckDB 测试数据库验收。
- **MCP 适配器**发布工具定义，将调用和结果转换成 JSON。工具入参和出参用 JSON Schema 描述，结构化结果放在 `structuredContent`，同时附 JSON 文本供旧宿主读取。采用 `stdio` 启动，`stdout` 专用于协议消息，诊断日志写入 `stderr` 或运行目录。 [MCP 工具规范](https://modelcontextprotocol.io/specification/2025-11-25/server/tools) · [MCP 传输规范](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)
- **本地回测工作进程**独立于 MCP 连接，从队列逐个领取运行，通过 `run_backtest_from_config(cfg, write_log=False)` 执行并发布结果。重开会话时，AI 可以凭 `run_id` 接着查询。

## 首版工具

| 工具 | 调用参数 | 返回内容 |
| --- | --- | --- |
| `eff_backtest_catalog` | 无 | 可用的 `dataset_id`、交易日覆盖范围、预设、默认值、允许覆盖的参数及运行上限 |
| `eff_submit_backtest` | `request_id`、`dataset_id`、`preset_id`、`start_date`、`end_date`、可选 `overrides` | `run_id`、当前 `status`。未完成时给出建议轮询间隔 `poll_after_seconds` |
| `eff_get_run` | `run_id` | 状态和时间戳。未完成时返回建议轮询间隔，成功时返回实际运行配置、成交口径、绩效、数据版本、提示和可读产物，失败时返回错误码和处理提示 |
| `eff_read_artifact` | `run_id`、`kind`，可选日期范围、`ticker`、`cursor`、`limit` | 一页结构化数据及 `next_cursor`。`kind` 支持 `equity_curve`、`fills`、`rebalances`，`ticker` 用于后两种 |

`preset_id` 取 `mom_12_1`、`mom_blend` 或 `equal_weight_all`。两个动量预设以现有 `config/mom_equal_weight.yaml` 为基础，分别绑定仓库内的因子组合 YAML。全池等权预设沿用相同的资金和成本默认值，使用 runner 的 `equal_weight_all` 策略。因子配置通过预设映射解析成固定文件，运行记录保存展开后的因子参数。 [回测配置](config/mom_equal_weight.yaml) · [动量预设](src/event_finance_frame/factors/configs/mom_12_1.yaml) · [复合动量预设](src/event_finance_frame/factors/configs/mom_blend.yaml)

首版 `overrides` 支持 `top_k`、`rebalance_freq`、`initial_cash`、`commission_rate` 和 `slippage_bps`。`top_k` 只适用于动量预设，调仓频率沿用 `daily`、`weekly`、`monthly`。日期使用 `YYYY-MM-DD`，起止均包含。请求区间须落在数据覆盖内，实际起止日取区间内第一个和最后一个交易日，两个区间都保存在运行记录里。入队前拒绝未知字段、非法数值和没有交易日的区间。

以下是一次提交的参数示例。`dataset_id` 以本机目录查询返回的值为准。

```json
{
  "request_id": "momentum-comparison-01",
  "dataset_id": "sp500-snapshot-001",
  "preset_id": "mom_blend",
  "start_date": "2023-01-01",
  "end_date": "2024-12-31",
  "overrides": {"top_k": 30, "rebalance_freq": "monthly"}
}
```

## 运行与结果

**每次运行有独立身份。** `request_id` 标识一次逻辑提交，SQLite 用唯一约束处理重复调用。同一个 `request_id` 重发相同入参时返回原 `run_id`，入参变化时返回 `REQUEST_ID_CONFLICT`。主动复跑或提交另一组参数时使用新的 `request_id`。入队时冻结展开后的配置、因子组合和数据版本，工作进程按这份记录执行。

**本地串行执行。** 任务状态按 `queued → running → succeeded` 或 `queued → running → failed` 转移。单个工作进程用短事务领取任务，每次启动一个独立执行子进程，便于超时后终止本次回测。区间、排队数、运行时长和每页结果都有上限，具体默认值用真实库的短区间回测校准。MCP 断线时工作进程可以继续运行。工作进程重启时确认旧执行子进程已退出，保留排队任务，并根据产物发布状态恢复之前的 `running` 记录。

**先写完整产物，再发布成功状态。** 执行子进程写入临时目录。正常退出后，工作进程核对产物，将临时目录原子改名为 `runs/<run_id>/`，再提交 `succeeded` 状态。工具凭成功状态开放读取。重启时已发布的完整产物可以补记为成功，其余中断的运行记为 `failed` 并带 `RUN_INTERRUPTED`。首版可用 `INVALID_REQUEST`、`DATA_UNAVAILABLE`、`NO_TRADING_DAYS`、`QUEUE_FULL`、`RUN_NOT_FOUND`、`RESULT_NOT_READY`、`RUN_TIMEOUT` 和 `RUN_FAILED` 描述常见情况。

| 产物 | 内容 |
| --- | --- |
| `manifest.json` | 请求与实际区间、完整生效参数、因子组合、数据快照 ID 与校验值、引擎构建版本、依赖锁文件标识、年化与无风险利率口径、结果格式版本 |
| `summary.json` | 复用 `PerformanceMetrics`，另记录调仓事件数、期末持仓数和提示。收益、换手、波动和回撤以小数表示，最大回撤为非正数，金额以 USD 计 |
| `equity_curve.csv`、`fills.csv` | 每日组合净值和逐笔成交，来自 `BacktestResult` |
| `rebalances.jsonl` | 将 `RebalanceEvent` 按日期和标的展开，记录调仓原因、入选情况、目标权重、调仓前后持仓以及可用的因子值、综合分和排名 |

摘要带生效配置和警告，AI 通常一轮查询即可拿到对照所需字段。明细按交易日和稳定的行序分页，游标绑定 `run_id`、产物类型和筛选条件。缺失或不可计算的字段用 `null`，净值存在且成交数为零时照常返回结果，并标注 `NO_FILLS`。AI 用成交与调仓明细解释具体交易，例如先按日期和标的找综合分和目标权重，再对照该日成交。

## 数据与研究口径

- **数据快照由本地配置登记。** `dataset_id` 绑定一份已建好的 DuckDB 文件和发布时计算的校验值，首个快照可以从现有 `data/lab.duckdb` 登记。文件以只读方式打开，多次运行复用同一快照。更新行情时由数据管道生成并登记新快照，旧快照保留时可以照原配置复跑。插件只接受已登记的标识和预设参数，数据库路径、产物目录和可执行代码由本地配置决定。 [数据库连接](src/event_finance_frame/db/operation.py) · [数据管道](src/event_finance_frame/pipeline.py)
- **回测中沿用现有 PIT 规则。** `Clock` 推进日期，`PITDataView` 提供截至该日可见的行情、成分和基本面。因子预热可以使用起始日前的可见历史。首版工具面向回测参数和运行结果，原始 SQL、未来收益标签和模型训练保留在现有研究入口。 [PIT 视图](src/event_finance_frame/pit.py) · [训练脚本](scripts/train_mlp.py)
- **报告明确撮合和价格口径。** 回测在当日收盘决策和撮合, 带公司行动表的快照按原始收盘价成交与估值, 账本在生效日记股数和现金变化。`adj_close` 用于因子和全收益计算, 按快照向过去复权。运行记录分别保存因子价格列与成交价格列。 [项目设计](Design.md) · [复权 SQL](src/event_finance_frame/db/insert/dolt_prices_pipeline.sql)
- **对照实验固定共同条件。** AI 汇报时给出 `run_id`、数据版本、实际交易日区间和改变的参数，按相同价格口径、资金、调仓频率和成本对比指标。多轮筛选同一期间得到的是探索结果。需要检验样本外表现时，先固定参数，再用独立区间提交回测。

## 实现顺序与验收

1. **先接通 Python 运行模块。** 插件代码计划放在 `src/event_finance_frame/ai/`。复用 runner 的配置与校验，在小型 DuckDB 上验证同一有效配置经现有脚本和新入口得到一致的净值、成交和绩效。检查日期对齐、因子预热和零成交结果。
2. **接上后台执行和 MCP。** 先在仓库内运行 worker 和 `stdio` 适配器，沿用 `uv` 环境，MCP 依赖放入可选安装项。验收重复提交只落一个任务、并发领取只执行一次、断线重连可查、超时和进程重启时状态正确、分页能读全已发布结果。
3. **用一个 AI 宿主完成真实闭环。** 让 AI 发现预设，运行两组动量实验，引用各自的 `run_id` 对比绩效，并读出一笔调仓的因子和成交证据。再为选定宿主添加 MCP 启动配置和使用说明。独立打包时，把当前依赖仓库位置的预设和 SQL 路径改为包资源，数据和运行目录继续由本地安装配置提供。 [当前路径配置](src/event_finance_frame/config.py)

后续若需要让 AI 按计划反复研究，由宿主提供触发条件、实验次数和停止条件，复用同一套回测工具。模型训练接入可在明确训练及验证区间、特征和标签的契约后单独设计。

## 通过 MCP 构造因子

让 AI 把研究想法写成结构化因子定义，先查看某个交易日的因子值和覆盖率，再提交同一份定义与现有预设对照。先开放现有算子的参数和组合权重，再支持用少量算子组成新公式。因子定义的校验和求值放在 `factors/`，`ai/` 负责工具入参、数据快照和实验运行。预览与回测共用 `compute_factors_from_pit()` 和 `combine_factor_scores()`。 [因子接口](src/event_finance_frame/factors/__init__.py) · [回测选股](src/event_finance_frame/runner.py)

### 第一步让 AI 配置已有算子

因子定义采用与 `FactorBundleConfig` 对应的 JSON。服务端只接受目录中开放的因子、参数和合成方式，按算子校验类型、取值范围和回看长度，并复用 `FactorBundleConfig` 的权重与别名校验。下面的定义用 `mom_base` 累计 60 期对数收益，跳过最近 5 期。 [动量算子](src/event_finance_frame/factors/mom/base.py)

```json
{
  "schema_version": 1,
  "name": "mom_60_5",
  "combine": "raw_weighted",
  "factors": [
    {"name": "mom_base", "alias": "mom_60_5", "weight": 1.0, "params": {"window": 60, "skip": 5}}
  ]
}
```

| MCP 工具 | 计划 |
| --- | --- |
| `eff_backtest_catalog` | 增加已开放的算子、参数类型和默认值、取值范围、数据源、合成方式和回看上限。 |
| `eff_preview_factor` | 接收 `dataset_id`、`as_of`、`factor_bundle`，可选 `tickers` 和 `limit`。返回快照哈希、规范化定义及其哈希、所需历史长度、子因子和综合分的有效样本数及覆盖率、缺失提示和样本明细。校验错误指出具体字段。 |
| `eff_submit_backtest` | 增加 `preset_id="custom_factor"`，该预设要求提供 `factor_bundle`。沿用 `factor_equal_weight` 的 Top-K、调仓频率、资金及成本默认值和现有覆盖参数。 |

预览要求 `as_of` 是已登记快照内的交易日，按回测的价格列和 PIT 成分股计算完整横截面。覆盖率以当日成分股为分母，综合分沿用回测的缺失值处理。样本筛选只作用于返回明细，历史不足时将相应值记为 `null`。 [PIT 数据视图](src/event_finance_frame/pit.py) · [预设默认值](src/event_finance_frame/ai/config.py)

提交时再次校验并冻结展开默认值后的完整定义。将 `factor_bundle_sha256` 纳入请求指纹，和完整定义一并写入 `manifest.json`。worker 从冻结配置重建 `BacktestRunConfig`。同一 `request_id` 重发相同定义与运行参数时返回原 `run_id`，变更定义时沿用 `REQUEST_ID_CONFLICT`。`eff_get_run` 可取回完整定义供复跑，`eff_compare_runs` 的配置差异应包含算子参数，以便看出名称和权重相同的两次实验改了哪些窗口或公式。 [提交与比较](src/event_finance_frame/ai/service.py) · [执行入口](src/event_finance_frame/ai/executor.py)

### 第二步支持新公式

增加一个通过 `@factor` 注册的表达式算子。`params` 接收由固定节点组成的 JSON 表达式树，第一批节点支持 `log_return`、`lag`、`rolling_sum`、`rolling_std` 和 `div`。例如用过去 60 期累计对数收益除以同期日对数收益的样本标准差，再滞后 5 期，得到跳过近期收益的波动调整动量。它可以和 `mom_12_1` 等因子一起加权。

表达式从 `PITDataView.log_returns()` 取数。逐标的按日期滚动，标准差采用 `ddof=1`，窗口内观测全部有效时才计算，除零和无效结果记为缺失。校验器递归推导回看长度，滚动窗口增加 `window - 1` 期，滞后增加 `periods` 期，二元运算取两侧所需历史的最大值。上例需 65 期对数收益。服务端校验滞后非负，并限制节点数、嵌套深度和总回看长度。当日横截面标准化由因子组合负责。

### 验收

1. 在一个 AI 宿主中发现 `mom_base`，预览 `mom_60_5`，按同一数据快照、区间、Top-K、调仓频率和成本分别跑它与 `mom_12_1`。用 `eff_compare_runs` 查看绩效和参数差异，抽查一笔入选记录，核对同日预览与调仓记录的因子值及综合分。
2. 在小型 DuckDB 快照上核对表达式结果与手算。分别验证预热不足、零波动和非法参数，并用两份仅在较晚日期的行情与成分记录上有差异的快照，验证较早日期的预览和调仓结果一致。
3. 验证规范化定义在预览、入队和产物中的哈希一致，重试能复用 `run_id`，改参会触发冲突。用现有预设的回归测试核对净值、成交和绩效，并检查历史运行仍能查询和比较。
