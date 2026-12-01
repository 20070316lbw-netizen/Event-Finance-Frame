"""回测运行产物写出、完整性校验与游标分页读取"""

from __future__ import annotations

import base64
import csv
import json
import math
import re
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from event_finance_frame.ai.errors import AIPluginError, AIPluginErrorCode
from event_finance_frame.broker import OrderSide
from event_finance_frame.engine import BacktestResult
from event_finance_frame.metrics import PerformanceMetrics

__all__ = [
    "ARTIFACT_KINDS",
    "REQUIRED_ARTIFACTS",
    "RESULT_FORMAT_VERSION",
    "read_artifact_page",
    "sanitize_json",
    "validate_artifact_dir",
    "write_run_artifacts",
]

RESULT_FORMAT_VERSION = "1.0"
REQUIRED_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "summary.json",
    "equity_curve.csv",
    "fills.csv",
    "rebalances.jsonl",
)
ARTIFACT_KINDS: tuple[str, ...] = ("equity_curve", "fills", "rebalances")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_KNOWN_LIMITATIONS: tuple[str, ...] = (
    "Same-day close decision and simulated execution at the daily close price.",
    "adj_close uses backward adjustment for historical splits and dividends as stored in the snapshot.",
    "Reused tickers with >120 trading-day gaps are segmented as {symbol}~{YYYYMMDD}; same-company renames without gaps are not linked.",
    "Early historical universe constituents may lack complete cik/sub_industry metadata.",
)


def sanitize_json(obj: Any) -> Any:
    """将 NaN/Inf、numpy 标量与日期类型规范化为严格 JSON 安全值"""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, int):
        return obj
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if isinstance(obj, pd.Timestamp):
        return None if pd.isna(obj) else obj.date().isoformat()
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def _dump_json(obj: Any, *, indent: int | None = 2) -> str:
    return json.dumps(
        sanitize_json(obj),
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
    )


def _format_iso_date(val: Any) -> str:
    if isinstance(val, pd.Timestamp):
        return val.date().isoformat()
    if isinstance(val, datetime):
        return val.date().isoformat()
    if isinstance(val, date):
        return val.isoformat()
    return str(val)[:10]


def _build_warnings(
    *,
    metrics: PerformanceMetrics,
    effective_config: Mapping[str, Any],
) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []
    if metrics.n_trades == 0:
        min_tv = effective_config.get("min_trade_value", 0.0)
        warnings.append(
            {
                "code": "NO_FILLS",
                "message": (
                    "回测期间成交数为 0 (可能原因: 因子预热历史交易日不足, "
                    f"或单只目标交易金额低于 min_trade_value={min_tv})"
                ),
            }
        )
    return warnings


def _write_equity_csv(path: Path, curve: pd.DataFrame) -> None:
    cols = [
        "date",
        "cash",
        "market_value",
        "equity",
        "realized_pnl",
        "unrealized_pnl",
        "total_commission",
        "total_slippage",
        "n_positions",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        if curve.empty:
            return
        for dt_idx, row in curve.iterrows():
            writer.writerow(
                [
                    _format_iso_date(dt_idx),
                    f"{float(row['cash']):.6f}",
                    f"{float(row['market_value']):.6f}",
                    f"{float(row['equity']):.6f}",
                    f"{float(row['realized_pnl']):.6f}",
                    f"{float(row['unrealized_pnl']):.6f}",
                    f"{float(row['total_commission']):.6f}",
                    f"{float(row['total_slippage']):.6f}",
                    int(row["n_positions"]),
                ]
            )


def _write_fills_csv(path: Path, fills: pd.DataFrame) -> None:
    cols = [
        "row_index",
        "date",
        "ticker",
        "side",
        "quantity",
        "market_price",
        "fill_price",
        "gross_amount",
        "commission",
        "slippage_cost",
        "net_cash_flow",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        if fills.empty:
            return
        for row_idx, (_, row) in enumerate(fills.iterrows()):
            writer.writerow(
                [
                    row_idx,
                    _format_iso_date(row["date"]),
                    str(row["ticker"]),
                    str(row["side"]),
                    f"{float(row['quantity']):.8f}",
                    f"{float(row['market_price']):.6f}",
                    f"{float(row['fill_price']):.6f}",
                    f"{float(row['gross_amount']):.6f}",
                    f"{float(row['commission']):.6f}",
                    f"{float(row['slippage_cost']):.6f}",
                    f"{float(row['net_cash_flow']):.6f}",
                ]
            )


def _write_rebalances_jsonl(path: Path, result: BacktestResult) -> None:
    row_index = 0
    with path.open("w", encoding="utf-8") as f:
        for event_index, ev in enumerate(result.events):
            selected_set = set(ev.selected_tickers)
            fills_by_ticker: dict[str, list[Any]] = {}
            for fill in ev.fills:
                fills_by_ticker.setdefault(fill.ticker, []).append(fill)

            tickers = sorted(
                set(ev.ticker_contexts.keys())
                | set(ev.target_weights.keys())
                | set(ev.positions_before.keys())
                | set(ev.positions_after.keys())
                | set(fills_by_ticker.keys())
            )
            ev_date = ev.date.isoformat()
            for ticker in tickers:
                ctx = ev.ticker_contexts.get(ticker)
                t_fills = fills_by_ticker.get(ticker, [])
                net_qty_delta = sum(
                    fl.quantity if fl.side is OrderSide.BUY else -fl.quantity
                    for fl in t_fills
                )
                record = {
                    "row_index": row_index,
                    "event_index": event_index,
                    "date": ev_date,
                    "reason": ev.reason,
                    "ticker": ticker,
                    "selected": ticker in selected_set,
                    "target_weight": float(ev.target_weights.get(ticker, 0.0)),
                    "qty_before": float(ev.positions_before.get(ticker, 0.0)),
                    "qty_after": float(ev.positions_after.get(ticker, 0.0)),
                    "fill_count": len(t_fills),
                    "net_qty_delta": float(net_qty_delta),
                    "factor_values": dict(ctx.factor_values) if ctx is not None else {},
                    "composite_score": ctx.composite_score if ctx is not None else None,
                    "rank": ctx.rank if ctx is not None else None,
                    "name": ctx.name if ctx is not None else None,
                    "sub_industry": ctx.sub_industry if ctx is not None else None,
                    "close": ctx.close if ctx is not None else None,
                    "adj_close": ctx.adj_close if ctx is not None else None,
                }
                f.write(_dump_json(record, indent=None) + "\n")
                row_index += 1


def write_run_artifacts(
    out_dir: str | Path,
    *,
    run_id: str,
    request_id: str,
    preset_id: str,
    requested_start_date: str,
    requested_end_date: str,
    actual_start_date: str,
    actual_end_date: str,
    n_trading_days: int,
    effective_config: Mapping[str, Any],
    factor_bundle: Mapping[str, Any] | None,
    factor_bundle_sha256: str | None = None,
    dataset_snapshot: Mapping[str, Any],
    engine_info: Mapping[str, Any],
    result: BacktestResult,
    metrics: PerformanceMetrics,
) -> Path:
    """将完整回测产物写入指定目录 (先写完再由 worker 原子发布)"""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    warnings = _build_warnings(metrics=metrics, effective_config=effective_config)

    manifest = {
        "result_format_version": RESULT_FORMAT_VERSION,
        "run_id": run_id,
        "request_id": request_id,
        "preset_id": preset_id,
        "requested_range": {
            "start_date": requested_start_date,
            "end_date": requested_end_date,
        },
        "actual_range": {
            "start_date": actual_start_date,
            "end_date": actual_end_date,
            "n_trading_days": n_trading_days,
        },
        "effective_config": dict(effective_config),
        "factor_bundle": dict(factor_bundle) if factor_bundle is not None else None,
        "factor_bundle_sha256": factor_bundle_sha256,
        "dataset": {
            "dataset_id": dataset_snapshot["dataset_id"],
            "sha256": dataset_snapshot["sha256"],
            "coverage_start_date": dataset_snapshot["start_date"],
            "coverage_end_date": dataset_snapshot["end_date"],
            "trading_days": dataset_snapshot["trading_days"],
        },
        "engine": dict(engine_info),
        "methodology": {
            "execution_timing": "same_day_close",
            "price_col": effective_config["price_col"],
            "execution_price_col": result.execution_price_col,
            "currency": "USD",
            "trading_days_per_year": 252,
            "risk_free_rate": 0.0,
            "known_limitations": list(_KNOWN_LIMITATIONS),
        },
    }

    summary = {
        "result_format_version": RESULT_FORMAT_VERSION,
        "currency": "USD",
        "start_date": metrics.start_date.isoformat(),
        "end_date": metrics.end_date.isoformat(),
        "n_days": metrics.n_days,
        "initial_cash": float(metrics.initial_cash),
        "final_equity": float(metrics.final_equity),
        "total_return": float(metrics.total_return),
        "cagr": float(metrics.cagr),
        "annualized_volatility": float(metrics.annualized_volatility),
        "sharpe_ratio": float(metrics.sharpe_ratio),
        "max_drawdown": float(metrics.max_drawdown),
        "n_trades": int(metrics.n_trades),
        "annualized_turnover": float(metrics.annualized_turnover),
        "total_commission": float(metrics.total_commission),
        "total_slippage": float(metrics.total_slippage),
        "n_rebalance_events": len(result.events),
        "ending_positions_count": len(result.portfolio.positions),
        "warnings": warnings,
        "available_artifacts": list(ARTIFACT_KINDS),
    }

    (target / "manifest.json").write_text(_dump_json(manifest) + "\n", encoding="utf-8")
    (target / "summary.json").write_text(_dump_json(summary) + "\n", encoding="utf-8")
    _write_equity_csv(target / "equity_curve.csv", result.equity_curve)
    _write_fills_csv(target / "fills.csv", result.fills)
    _write_rebalances_jsonl(target / "rebalances.jsonl", result)
    return target


def validate_artifact_dir(run_dir: str | Path) -> bool:
    """核对产物目录中 5 个核心文件存在且 JSON 元数据可解析"""
    target = Path(run_dir)
    if not target.is_dir():
        return False
    for name in REQUIRED_ARTIFACTS:
        if not (target / name).is_file():
            return False
    try:
        manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(manifest, dict) and isinstance(summary, dict)


def _validate_iso_date_filter(val: str | None, *, name: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str) or not _DATE_RE.match(val):
        raise AIPluginError(
            AIPluginErrorCode.INVALID_REQUEST,
            f"{name} 必须是 YYYY-MM-DD 格式字符串, 实际为 {val!r}",
            capability="read_artifact_page",
        )
    try:
        date.fromisoformat(val)
    except ValueError as exc:
        raise AIPluginError(
            AIPluginErrorCode.INVALID_REQUEST,
            f"{name} 不是有效日历日期: {val!r}",
            capability="read_artifact_page",
        ) from exc
    return val


def _encode_cursor(
    *,
    run_id: str,
    kind: str,
    start_date: str | None,
    end_date: str | None,
    ticker: str | None,
    offset: int,
) -> str:
    payload = {
        "v": 1,
        "run_id": run_id,
        "kind": kind,
        "start_date": start_date,
        "end_date": end_date,
        "ticker": ticker,
        "offset": offset,
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _decode_cursor(
    cursor: str,
    *,
    run_id: str,
    kind: str,
    start_date: str | None,
    end_date: str | None,
    ticker: str | None,
) -> int:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise AIPluginError(
            AIPluginErrorCode.INVALID_REQUEST,
            f"无效的游标 cursor: {exc}",
            capability="read_artifact_page",
        ) from exc

    if not isinstance(data, dict) or data.get("v") != 1:
        raise AIPluginError(
            AIPluginErrorCode.INVALID_REQUEST,
            "游标版本或格式无效",
            capability="read_artifact_page",
        )
    expected = {
        "run_id": run_id,
        "kind": kind,
        "start_date": start_date,
        "end_date": end_date,
        "ticker": ticker,
    }
    for key, exp_val in expected.items():
        if data.get(key) != exp_val:
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                f"游标与当前查询条件不匹配 ({key})",
                hint="修改 run_id、kind 或筛选参数时请省略 cursor 从头分页。",
                capability="read_artifact_page",
            )
    offset = data.get("offset")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise AIPluginError(
            AIPluginErrorCode.INVALID_REQUEST,
            "游标 offset 无效",
            capability="read_artifact_page",
        )
    return offset


def _iter_filtered_items(
    run_dir: Path,
    *,
    kind: str,
    start_date: str | None,
    end_date: str | None,
    ticker: str | None,
):
    if kind == "equity_curve":
        with (run_dir / "equity_curve.csv").open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                dt = row["date"]
                if start_date is not None and dt < start_date:
                    continue
                if end_date is not None and dt > end_date:
                    continue
                yield {
                    "date": dt,
                    "cash": float(row["cash"]),
                    "market_value": float(row["market_value"]),
                    "equity": float(row["equity"]),
                    "realized_pnl": float(row["realized_pnl"]),
                    "unrealized_pnl": float(row["unrealized_pnl"]),
                    "total_commission": float(row["total_commission"]),
                    "total_slippage": float(row["total_slippage"]),
                    "n_positions": int(row["n_positions"]),
                }
        return

    if kind == "fills":
        with (run_dir / "fills.csv").open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                dt = row["date"]
                if start_date is not None and dt < start_date:
                    continue
                if end_date is not None and dt > end_date:
                    continue
                if ticker is not None and row["ticker"] != ticker:
                    continue
                yield {
                    "row_index": int(row["row_index"]),
                    "date": dt,
                    "ticker": row["ticker"],
                    "side": row["side"],
                    "quantity": float(row["quantity"]),
                    "market_price": float(row["market_price"]),
                    "fill_price": float(row["fill_price"]),
                    "gross_amount": float(row["gross_amount"]),
                    "commission": float(row["commission"]),
                    "slippage_cost": float(row["slippage_cost"]),
                    "net_cash_flow": float(row["net_cash_flow"]),
                }
        return

    with (run_dir / "rebalances.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            item = json.loads(text)
            dt = item["date"]
            if start_date is not None and dt < start_date:
                continue
            if end_date is not None and dt > end_date:
                continue
            if ticker is not None and item["ticker"] != ticker:
                continue
            yield item


def read_artifact_page(
    run_dir: str | Path,
    *,
    run_id: str,
    kind: str,
    start_date: str | None = None,
    end_date: str | None = None,
    ticker: str | None = None,
    cursor: str | None = None,
    limit: int = 100,
    max_limit: int = 500,
) -> dict[str, Any]:
    """按交易日与行序稳定游标分页读取回测产物"""
    if kind not in ARTIFACT_KINDS:
        raise AIPluginError(
            AIPluginErrorCode.INVALID_REQUEST,
            f"不支持的产物类型 kind={kind!r}, 仅支持 {list(ARTIFACT_KINDS)}",
            capability="read_artifact_page",
        )
    if ticker is not None:
        if not isinstance(ticker, str) or not ticker.strip():
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                "ticker 必须是非空字符串或 null",
                capability="read_artifact_page",
            )
        ticker = ticker.strip()
        if kind == "equity_curve":
            raise AIPluginError(
                AIPluginErrorCode.INVALID_REQUEST,
                "equity_curve 为组合层每日净值, 不支持按 ticker 筛选",
                hint="如需查看单只标的信息, 请改用 fills 或 rebalances。",
                capability="read_artifact_page",
            )

    norm_start = _validate_iso_date_filter(start_date, name="start_date")
    norm_end = _validate_iso_date_filter(end_date, name="end_date")
    if norm_start is not None and norm_end is not None and norm_start > norm_end:
        raise AIPluginError(
            AIPluginErrorCode.INVALID_REQUEST,
            f"start_date ({norm_start}) 不能晚于 end_date ({norm_end})",
            capability="read_artifact_page",
        )

    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > max_limit:
        raise AIPluginError(
            AIPluginErrorCode.INVALID_REQUEST,
            f"limit 必须是 1..{max_limit} 之间的整数, 实际为 {limit!r}",
            capability="read_artifact_page",
        )

    offset = (
        _decode_cursor(
            cursor,
            run_id=run_id,
            kind=kind,
            start_date=norm_start,
            end_date=norm_end,
            ticker=ticker,
        )
        if cursor is not None
        else 0
    )

    artifact_root = Path(run_dir)
    if not validate_artifact_dir(artifact_root):
        raise AIPluginError(
            AIPluginErrorCode.RUN_FAILED,
            f"运行产物缺失或损坏: {artifact_root}",
            capability="read_artifact_page",
        )

    items: list[dict[str, Any]] = []
    total_rows = 0
    for record in _iter_filtered_items(
        artifact_root,
        kind=kind,
        start_date=norm_start,
        end_date=norm_end,
        ticker=ticker,
    ):
        if offset <= total_rows < offset + limit:
            items.append(record)
        total_rows += 1

    has_more = total_rows > offset + len(items)
    next_cursor = (
        _encode_cursor(
            run_id=run_id,
            kind=kind,
            start_date=norm_start,
            end_date=norm_end,
            ticker=ticker,
            offset=offset + len(items),
        )
        if has_more
        else None
    )

    return {
        "run_id": run_id,
        "kind": kind,
        "items": items,
        "count": len(items),
        "total_rows": total_rows,
        "has_more": has_more,
        "next_cursor": next_cursor,
    }
