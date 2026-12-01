"""基于标准 stdio 传输的本地 MCP 适配器"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import anyio
from loguru import logger

from event_finance_frame.ai.artifacts import sanitize_json
from event_finance_frame.ai.errors import AIPluginError, AIPluginErrorCode
from event_finance_frame.ai.service import BacktestService

__all__ = [
    "create_mcp_server",
    "main",
]


def _configure_stdio_logging() -> None:
    """确保所有日志只写入 stderr, 绝不污染 stdout JSON-RPC 帧"""
    logger.remove()
    logger.add(sys.stderr, level="WARNING")


def _factor_bundle_json_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "description": (
            "结构化因子组合定义 (对应 FactorBundleConfig; 支持已有算子如 mom_base/vol_base "
            "以及通过 expr 算子传递固定 JSON 表达式树)"
        ),
        "properties": {
            "schema_version": {"type": "integer", "enum": [1], "default": 1},
            "name": {"type": "string", "minLength": 1},
            "description": {"type": "string"},
            "combine": {
                "type": "string",
                "enum": ["zscore_weighted", "rank_weighted", "raw_weighted"],
                "default": "zscore_weighted",
            },
            "winsorize": {"type": ["number", "null"], "exclusiveMinimum": 0},
            "neutralize": {
                "type": "string",
                "enum": ["none", "sub_industry"],
                "default": "none",
            },
            "factors": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "minLength": 1},
                        "alias": {"type": ["string", "null"], "minLength": 1},
                        "weight": {"type": "number", "default": 1.0},
                        "params": {
                            "type": "object",
                            "additionalProperties": True,
                        },
                    },
                    "required": ["name"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["name", "factors"],
        "additionalProperties": False,
    }


def _tool_definitions() -> list[Any]:
    from mcp import types

    return [
        types.Tool(
            name="eff_backtest_catalog",
            description=(
                "列出本机已登记的只读 DuckDB 数据快照、交易日覆盖范围、可用策略预设 "
                "(mom_12_1 / mom_blend / equal_weight_all / custom_factor)、开放的因子算子"
                "(含参数类型/范围/默认值、合成方式、中性化模式、表达式节点及回看上限)、"
                "默认参数、允许覆盖的参数及运行上限。"
            ),
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        types.Tool(
            name="eff_preview_factor",
            description=(
                "在指定交易日按回测口径预览结构化因子组合的完整横截面有效样本数、覆盖率、"
                "所需历史长度、规范化定义及其 factor_bundle_sha256, 并返回按综合分排序的样本明细。"
                "可用于先验证算子参数或 JSON 表达式树 (expr) 再提交回测。"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "dataset_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "从 eff_backtest_catalog 获取的数据快照 ID",
                    },
                    "as_of": {
                        "type": "string",
                        "pattern": r"^\d{4}-\d{2}-\d{2}$",
                        "description": "预览交易日 (YYYY-MM-DD, 须落在快照覆盖的开盘交易日内)",
                    },
                    "factor_bundle": _factor_bundle_json_schema(),
                    "tickers": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string", "minLength": 1},
                        "description": "可选股票代码筛选 (仅过滤返回明细, 覆盖率与标准化仍在完整 PIT 成分股上计算)",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 500,
                        "description": "返回样本明细上限 (默认 20, 最大 500)",
                    },
                },
                "required": ["dataset_id", "as_of", "factor_bundle"],
                "additionalProperties": False,
            },
        ),
        types.Tool(
            name="eff_submit_backtest",
            description=(
                "提交一次历史回测任务到本机队列并自动确保后台工作进程运行。"
                "使用 request_id 做幂等去重: 同参重发返回原 run_id, 改参复用 request_id 会报 REQUEST_ID_CONFLICT。"
                "选择 preset_id='custom_factor' 时需提供 factor_bundle。"
                "返回中附带 estimated_seconds 预估耗时。"
                "回测遵循当日收盘决策、当日收盘价撮合, 且按周期首个交易日调仓 (monthly 为每月首个交易日, weekly 为每周首个交易日, daily 为每日)。"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "request_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "本次逻辑提交的幂等标识 (不同实验或复跑请使用新 ID)",
                    },
                    "dataset_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "从 eff_backtest_catalog 获取的数据快照 ID",
                    },
                    "preset_id": {
                        "type": "string",
                        "enum": ["mom_12_1", "mom_blend", "equal_weight_all", "custom_factor"],
                        "description": "策略预设 ID (custom_factor 需同时传入 factor_bundle)",
                    },
                    "start_date": {
                        "type": "string",
                        "pattern": r"^\d{4}-\d{2}-\d{2}$",
                        "description": "起始日期 (YYYY-MM-DD, 包含)",
                    },
                    "end_date": {
                        "type": "string",
                        "pattern": r"^\d{4}-\d{2}-\d{2}$",
                        "description": "结束日期 (YYYY-MM-DD, 包含)",
                    },
                    "overrides": {
                        "type": "object",
                        "description": "可选覆盖参数: top_k (仅因子预设), rebalance_freq, initial_cash, commission_rate, slippage_bps",
                        "properties": {
                            "top_k": {"type": "integer", "minimum": 1},
                            "rebalance_freq": {
                                "type": "string",
                                "enum": ["daily", "weekly", "monthly"],
                            },
                            "initial_cash": {"type": "number", "exclusiveMinimum": 0},
                            "commission_rate": {"type": "number", "minimum": 0, "exclusiveMaximum": 1},
                            "slippage_bps": {"type": "number", "minimum": 0, "exclusiveMaximum": 10000},
                        },
                        "additionalProperties": False,
                    },
                    "factor_bundle": _factor_bundle_json_schema(),
                },
                "required": ["request_id", "dataset_id", "preset_id", "start_date", "end_date"],
                "additionalProperties": False,
            },
        ),
        types.Tool(
            name="eff_get_run",
            description=(
                "查询回测运行状态、时间戳与结果。支持可选 wait_seconds (0~45 秒) 短等待以减少轮询 "
                "(可参考 eff_submit_backtest 返回的 estimated_seconds 设置)。"
                "成功时返回实际交易区间、生效配置、因子配置、绩效摘要、警告与可读产物列表。"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "run_id": {"type": "string", "minLength": 1},
                    "wait_seconds": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 45,
                        "description": "可选短等待秒数 (0~45, 默认 0; 可参考 estimated_seconds 传值)",
                    },
                },
                "required": ["run_id"],
                "additionalProperties": False,
            },
        ),
        types.Tool(
            name="eff_read_artifact",
            description=(
                "分页读取已完成回测的明细产物, 返回 total_rows、count、has_more 与 next_cursor: "
                "equity_curve (date 为当日收盘盯市净值), fills (date 为实际成交日, 即收盘决策当日), "
                "rebalances (date 为调仓/成交日, 按日期和标的展开因子分数、排名、目标权重与持仓变化)。"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "run_id": {"type": "string", "minLength": 1},
                    "kind": {
                        "type": "string",
                        "enum": ["equity_curve", "fills", "rebalances"],
                    },
                    "start_date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
                    "end_date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
                    "ticker": {
                        "type": "string",
                        "minLength": 1,
                        "description": "可选股票代码筛选 (仅用于 fills 和 rebalances)",
                    },
                    "cursor": {"type": "string", "minLength": 1},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                },
                "required": ["run_id", "kind"],
                "additionalProperties": False,
            },
        ),
        types.Tool(
            name="eff_list_runs",
            description="列出最近提交的本地回测任务及状态, 便于重开会话后找回历史 run_id。",
            input_schema={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "status": {
                        "type": "string",
                        "enum": ["queued", "running", "succeeded", "failed"],
                    },
                    "preset_id": {"type": "string", "minLength": 1},
                    "dataset_id": {"type": "string", "minLength": 1},
                },
                "additionalProperties": False,
            },
        ),
        types.Tool(
            name="eff_list_factors",
            description=(
                "列出可用于因子组合的算子: 名称、数据源、默认回看长度、可配置参数及其默认值, "
                "以及支持的合成方式 (combine) 与中性化模式 (neutralize)。"
                "自定义因子组合前先用它确认算子名与参数名, 再提交回测。"
            ),
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        types.Tool(
            name="eff_compare_runs",
            description=(
                "并排对比 2~10 个已完成回测: 返回每个 run 的绩效摘要与生效配置、跨 run 的配置差异 (仅列出不同项)、"
                "相对 baseline (默认 run_ids[0]) 的指标差值, 以及各指标最优的 run。"
                "当各 run 的数据快照或实际交易区间不同时 comparable=false 并给出原因,"
                "此时收益/风险指标不可直接横向比较。"
                "传入 benchmark_run_id 时还会按共同交易日对齐, 给出每个 run 相对该基准的超额收益、"
                "跟踪误差、信息比率与逐年超额。"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "run_ids": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "minItems": 2,
                        "maxItems": 10,
                        "uniqueItems": True,
                        "description": "要对比的 run_id 列表 (2~10 个, 需均已 succeeded)",
                    },
                    "baseline_run_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "可选基准 run_id, 必须包含在 run_ids 中; 默认取 run_ids[0]",
                    },
                    "benchmark_run_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "可选绩效基准 run_id (不必在 run_ids 中, 如 equal_weight_all 的 run); 传入后"
                            "按共同交易日对齐给出超额收益、跟踪误差、信息比率与逐年超额"
                        ),
                    },
                },
                "required": ["run_ids"],
                "additionalProperties": False,
            },
        ),
    ]


def _check_allowed_args(args: dict[str, Any], allowed: set[str], *, tool_name: str) -> None:
    unknown = sorted(set(args.keys()) - allowed)
    if unknown:
        raise AIPluginError(
            AIPluginErrorCode.INVALID_REQUEST,
            f"工具 {tool_name} 收到未知参数: {unknown}",
            capability=tool_name,
        )


def _dispatch_tool(service: BacktestService, name: str, raw_args: dict[str, Any] | None) -> dict[str, Any]:
    args = dict(raw_args or {})
    if name == "eff_backtest_catalog":
        _check_allowed_args(args, set(), tool_name=name)
        return service.catalog()

    if name == "eff_preview_factor":
        allowed = {"dataset_id", "as_of", "factor_bundle", "tickers", "limit"}
        _check_allowed_args(args, allowed, tool_name=name)
        for req_key in ("dataset_id", "as_of", "factor_bundle"):
            if req_key not in args:
                raise AIPluginError(
                    AIPluginErrorCode.INVALID_REQUEST,
                    f"缺少必填参数: {req_key}",
                    capability=name,
                )
        return service.preview_factor(
            dataset_id=args["dataset_id"],
            as_of=args["as_of"],
            factor_bundle=args["factor_bundle"],
            tickers=args.get("tickers"),
            limit=args.get("limit"),
        )

    if name == "eff_submit_backtest":
        allowed = {
            "request_id",
            "dataset_id",
            "preset_id",
            "start_date",
            "end_date",
            "overrides",
            "factor_bundle",
        }
        _check_allowed_args(args, allowed, tool_name=name)
        for req_key in ("request_id", "dataset_id", "preset_id", "start_date", "end_date"):
            if req_key not in args:
                raise AIPluginError(
                    AIPluginErrorCode.INVALID_REQUEST,
                    f"缺少必填参数: {req_key}",
                    capability=name,
                )
        return service.submit_backtest(
            request_id=args["request_id"],
            dataset_id=args["dataset_id"],
            preset_id=args["preset_id"],
            start_date=args["start_date"],
            end_date=args["end_date"],
            overrides=args.get("overrides"),
            factor_bundle=args.get("factor_bundle"),
        )

    if name == "eff_get_run":
        _check_allowed_args(args, {"run_id", "wait_seconds"}, tool_name=name)
        if "run_id" not in args:
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                "缺少必填参数: run_id",
                capability=name,
            )
        return service.get_run(
            args["run_id"],
            wait_seconds=args.get("wait_seconds", 0.0),
        )

    if name == "eff_read_artifact":
        allowed = {"run_id", "kind", "start_date", "end_date", "ticker", "cursor", "limit"}
        _check_allowed_args(args, allowed, tool_name=name)
        for req_key in ("run_id", "kind"):
            if req_key not in args:
                raise AIPluginError(
                    AIPluginErrorCode.INVALID_REQUEST,
                    f"缺少必填参数: {req_key}",
                    capability=name,
                )
        return service.read_artifact(
            args["run_id"],
            args["kind"],
            start_date=args.get("start_date"),
            end_date=args.get("end_date"),
            ticker=args.get("ticker"),
            cursor=args.get("cursor"),
            limit=args.get("limit"),
        )

    if name == "eff_list_runs":
        _check_allowed_args(args, {"limit", "status", "preset_id", "dataset_id"}, tool_name=name)
        return service.list_runs(
            limit=args.get("limit", 20),
            status=args.get("status"),
            preset_id=args.get("preset_id"),
            dataset_id=args.get("dataset_id"),
        )

    if name == "eff_list_factors":
        _check_allowed_args(args, set(), tool_name=name)
        return service.list_factor_operators()

    if name == "eff_compare_runs":
        _check_allowed_args(
            args,
            {"run_ids", "baseline_run_id", "benchmark_run_id"},
            tool_name=name,
        )
        if "run_ids" not in args:
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                "缺少必填参数: run_ids",
                capability=name,
            )
        return service.compare_runs(
            args["run_ids"],
            baseline_run_id=args.get("baseline_run_id"),
            benchmark_run_id=args.get("benchmark_run_id"),
        )

    raise AIPluginError(
        AIPluginErrorCode.INVALID_REQUEST,
        f"未知工具名称: {name!r}",
        capability="mcp_server",
    )


def create_mcp_server(service: BacktestService):
    """创建注册了 8 个本地回测与因子构造工具的 MCP Server"""
    from mcp import types
    from mcp.server.lowlevel.server import Server

    tools = _tool_definitions()

    async def handle_list_tools(
        ctx: Any,
        params: types.PaginatedRequestParams | None,
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools)

    async def handle_call_tool(
        ctx: Any,
        params: types.CallToolRequestParams,
    ) -> types.CallToolResult:
        try:
            raw_result = await anyio.to_thread.run_sync(
                _dispatch_tool,
                service,
                params.name,
                params.arguments,
            )
            payload = sanitize_json(raw_result)
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=json.dumps(payload, ensure_ascii=False, allow_nan=False),
                    )
                ],
                structured_content=payload,
                is_error=False,
            )
        except AIPluginError as exc:
            err_payload = sanitize_json({"ok": False, "error": exc.to_dict()})
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=json.dumps(err_payload, ensure_ascii=False, allow_nan=False),
                    )
                ],
                structured_content=err_payload,
                is_error=True,
            )
        except Exception as exc:  # noqa: BLE001
            err_payload = sanitize_json(
                {
                    "ok": False,
                    "error": {
                        "code": str(AIPluginErrorCode.RUN_FAILED),
                        "message": f"{type(exc).__name__}: {exc}",
                        "hint": "请检查传入参数与本地插件状态。",
                    },
                }
            )
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=json.dumps(err_payload, ensure_ascii=False, allow_nan=False),
                    )
                ],
                structured_content=err_payload,
                is_error=True,
            )

    return Server(
        "event-finance-frame",
        version="0.1.0",
        instructions=(
            "Event-Finance-Frame 本地 PIT 历史回测插件。"
            "先调用 eff_backtest_catalog 查看可用 dataset_id、策略预设及开放的因子算子/表达式节点,"
            "自定义因子时先用 eff_preview_factor 在目标交易日检查覆盖率与样本得分,"
            "再用 eff_submit_backtest 提交对比实验 (可参考返回的 estimated_seconds 设置 eff_get_run 的 wait_seconds),"
            "用 eff_read_artifact 读取净值、成交与调仓因子证据 (rebalances 与 fills 的 date 均为实际成交日/收盘决策日, equity_curve 的 date 为当日收盘净值)。"
            "多个 run 都成功后用 eff_compare_runs 做横向对比, 它会同时给出配置差异(含算子参数)与可比性提示。"
        ),
        on_list_tools=handle_list_tools,
        on_call_tool=handle_call_tool,
    )


async def _serve_stdio(service: BacktestService) -> None:
    from mcp.server.stdio import stdio_server

    server = create_mcp_server(service)
    init_options = server.create_initialization_options()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, init_options)


def main(argv: list[str] | None = None) -> int:
    _configure_stdio_logging()
    parser = argparse.ArgumentParser(description="Event-Finance-Frame stdio MCP 服务器")
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="AI 插件状态目录 (默认 .eff_ai 或 EFF_AI_HOME)",
    )
    parser.add_argument(
        "--no-auto-worker",
        action="store_true",
        help="禁用按需自动拉起后台 worker (改为仅依赖外部手动启动的 eff-worker)",
    )
    args = parser.parse_args(argv)

    service = BacktestService(
        state_dir=args.state_dir,
        auto_start_worker=not args.no_auto_worker,
    )
    anyio.run(_serve_stdio, service)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
