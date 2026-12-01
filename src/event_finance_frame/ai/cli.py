"""AI 插件初始化 CLI: 快照登记、查看与桌面端 MCP 配置生成"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from event_finance_frame.ai.config import SnapshotRegistry, resolve_state_dir
from event_finance_frame.config import DB_STORAGE, ROOT

__all__ = [
    "build_dsh_mcp_patch",
    "build_mcp_client_config",
    "main",
]


def build_mcp_client_config(state_dir: str | Path | None = None) -> dict[str, object]:
    """生成可直接粘贴到 Claude Desktop / Cursor 等桌面端的 MCP 配置"""
    entry: dict[str, object] = {
        "command": "uv",
        "args": [
            "--directory",
            str(ROOT),
            "run",
            "--extra",
            "mcp",
            "eff-mcp",
        ],
    }
    if state_dir is not None:
        entry["env"] = {"EFF_AI_HOME": str(resolve_state_dir(state_dir))}
    return {
        "mcpServers": {
            "event-finance-frame": entry,
        }
    }


def build_dsh_mcp_patch(state_dir: str | Path | None = None) -> str:
    """生成可直接粘贴到 DeepSeek Harness Cordis profile patch 的 YAML 片段"""
    cfg: dict[str, object] = {
        "serverName": "event-finance-frame",
        "transport": "stdio",
        "command": "uv",
        "args": [
            "--directory",
            str(ROOT),
            "run",
            "--extra",
            "mcp",
            "eff-mcp",
        ],
        "cwd": str(ROOT),
    }
    if state_dir is not None:
        cfg["env"] = {"EFF_AI_HOME": str(resolve_state_dir(state_dir))}
    patch = [
        {
            "insert": [
                {
                    "id": "mcp-event-finance-frame",
                    "name": "@deepseek-ai/dsh-mcp-client",
                    "config": cfg,
                }
            ]
        }
    ]
    return yaml.safe_dump(patch, allow_unicode=True, sort_keys=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eff-ai-init",
        description="初始化 Event-Finance-Frame 本地 AI 插件快照与 MCP 配置",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="AI 插件状态目录 (默认 .eff_ai)",
    )
    sub = parser.add_subparsers(dest="command")

    reg = sub.add_parser("register", help="登记只读 DuckDB 数据快照 (默认操作)")
    reg.add_argument("--dataset-id", default="sp500-lab", help="快照标识 (默认: sp500-lab)")
    reg.add_argument("--db-path", type=Path, default=DB_STORAGE, help="DuckDB 文件路径 (默认: data/lab.duckdb)")
    reg.add_argument("--description", default="S&P 500 PIT daily snapshot", help="快照说明")

    sub.add_parser("list", help="列出已登记的数据快照")
    mcp_cfg = sub.add_parser("mcp-config", help="打印桌面 AI 客户端可直接粘贴的 MCP 配置")
    mcp_cfg.add_argument(
        "--format",
        choices=["json", "dsh"],
        default="json",
        help="输出格式: json (Claude Desktop/Cursor 等通用客户端) 或 dsh (DeepSeek Harness Cordis YAML patch)",
    )

    # 兼容直接运行 eff-ai-init 无子命令时默认执行 register
    if argv is None:
        argv = sys.argv[1:]
    args = parser.parse_args(argv)

    cmd = args.command or "register"
    registry = SnapshotRegistry(args.state_dir)

    if cmd == "list":
        snaps = registry.list_snapshots()
        print(json.dumps([s.to_dict() for s in snaps], ensure_ascii=False, indent=2))
        return 0

    if cmd == "mcp-config":
        if getattr(args, "format", "json") == "dsh":
            print(build_dsh_mcp_patch(args.state_dir), end="")
        else:
            print(json.dumps(build_mcp_client_config(args.state_dir), ensure_ascii=False, indent=2))
        return 0

    dataset_id = getattr(args, "dataset_id", "sp500-lab")
    db_path = getattr(args, "db_path", DB_STORAGE)
    description = getattr(args, "description", "S&P 500 PIT daily snapshot")
    snap = registry.register_snapshot(dataset_id, db_path, description=description)
    print(json.dumps(snap.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
