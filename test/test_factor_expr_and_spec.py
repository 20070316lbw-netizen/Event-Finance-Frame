"""测试自定义因子结构化 Schema 校验/规范化/哈希与 JSON 表达式树算子 expr"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from event_finance_frame import discover_factors, get_factor
from event_finance_frame.factors.expr import (
    FactorSpecError,
    expr_factor,
    infer_expr_lookback,
    validate_and_normalize_expr,
)
from event_finance_frame.factors.spec import (
    build_factor_catalog,
    validate_and_normalize_factor_bundle,
)


def _make_lr_panel(rows: list[tuple[str, str, float | None]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["date", "ticker", "log_return"])
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df.set_index(["date", "ticker"]).sort_index()


def test_expr_operator_discovery_and_existing_metadata_preserved():
    names = set(discover_factors())
    assert "expr" in names
    assert get_factor("mom_12_1").metadata == {"source": "log_returns", "lookback": 252}


def test_expr_lookback_and_hand_calculated_values():
    vol_adj_mom_60_5 = {
        "op": "lag",
        "periods": 5,
        "input": {
            "op": "div",
            "left": {"op": "rolling_sum", "window": 60, "input": {"op": "log_return"}},
            "right": {"op": "rolling_std", "window": 60, "input": {"op": "log_return"}},
        },
    }
    assert infer_expr_lookback(vol_adj_mom_60_5) == 65

    # 手算验证小窗口公式: lag(2, div(rolling_sum(3, lr), rolling_std(3, lr)))
    short_expr = {
        "op": "lag",
        "periods": 2,
        "input": {
            "op": "div",
            "left": {"op": "rolling_sum", "window": 3, "input": {"op": "log_return"}},
            "right": {"op": "rolling_std", "window": 3, "input": {"op": "log_return"}},
        },
    }
    assert infer_expr_lookback(short_expr) == 5

    dates = pd.bdate_range("2024-01-02", periods=7)
    lrs_aaa = [np.nan, 0.01, 0.02, -0.01, 0.03, 0.02, 0.04]
    lrs_bbb = [np.nan, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]  # 零波动
    lrs_ccc = [np.nan, 0.01, np.nan, 0.02, 0.03, 0.01, 0.02]  # 含 NaN

    rows: list[tuple[str, str, float | None]] = []
    for d, va, vb, vc in zip(dates, lrs_aaa, lrs_bbb, lrs_ccc, strict=True):
        ds = d.strftime("%Y-%m-%d")
        rows.append((ds, "AAA", va))
        rows.append((ds, "BBB", vb))
        rows.append((ds, "CCC", vc))
    panel = _make_lr_panel(rows)
    snapshot = panel.copy(deep=True)

    res = expr_factor(panel, short_expr)
    pd.testing.assert_frame_equal(panel, snapshot)
    assert res.name == "expr"

    # 前 5 天 (idx 0..4) 预热不足 -> NaN; idx=5 对应 idx=1,2,3 的窗口再滞后 2 期
    for idx in range(5):
        assert np.isnan(res.loc[(dates[idx], "AAA")])

    win_1 = [0.01, 0.02, -0.01]
    expected_idx5 = sum(win_1) / float(np.std(win_1, ddof=1))
    assert res.loc[(dates[5], "AAA")] == pytest.approx(expected_idx5, rel=1e-12)
    # 确认使用的是样本标准差 ddof=1 而非 ddof=0
    assert res.loc[(dates[5], "AAA")] != pytest.approx(
        sum(win_1) / float(np.std(win_1, ddof=0)), rel=1e-6
    )

    win_2 = [0.02, -0.01, 0.03]
    expected_idx6 = sum(win_2) / float(np.std(win_2, ddof=1))
    assert res.loc[(dates[6], "AAA")] == pytest.approx(expected_idx6, rel=1e-12)

    # 零波动标的 BBB 除零必须记为 NaN (不能出现 inf)
    assert res.loc[(dates[5], "BBB")] != res.loc[(dates[5], "BBB")]
    assert np.isnan(res.loc[(dates[6], "BBB")])

    # CCC 在 idx=2 缺失 -> 覆盖 idx=2 的窗口 (1,2,3) 与 (2,3,4) 在滞后后 (idx=5, idx=6) 均必须为 NaN
    assert np.isnan(res.loc[(dates[5], "CCC")])
    assert np.isnan(res.loc[(dates[6], "CCC")])

    # lag(periods=0) 与无 lag 等价
    id_expr = {"op": "lag", "periods": 0, "input": {"op": "rolling_sum", "window": 3, "input": {"op": "log_return"}}}
    res_lag0 = expr_factor(panel, id_expr)
    assert res_lag0.loc[(dates[3], "AAA")] == pytest.approx(sum(win_1), rel=1e-12)

    # 完整 60/5 公式手算核对
    long_dates = pd.bdate_range("2024-01-02", periods=68)
    long_lrs = [np.nan] + [0.002 * ((i % 5) - 2) + 0.001 for i in range(67)]
    long_panel = _make_lr_panel(
        [(d.strftime("%Y-%m-%d"), "AAA", v) for d, v in zip(long_dates, long_lrs, strict=True)]
    )
    long_res = expr_factor(long_panel, vol_adj_mom_60_5)
    assert all(np.isnan(long_res.loc[(long_dates[i], "AAA")]) for i in range(65))
    w60 = long_lrs[1:61]
    exp_65 = sum(w60) / float(np.std(w60, ddof=1))
    assert long_res.loc[(long_dates[65], "AAA")] == pytest.approx(exp_65, rel=1e-12)


def test_expr_ast_validation_errors_and_limits():
    bad_cases = [
        ({"op": "lag", "periods": -1, "input": {"op": "log_return"}}, "expr.periods"),
        ({"op": "lag", "periods": True, "input": {"op": "log_return"}}, "expr.periods"),
        ({"op": "rolling_std", "window": 1, "input": {"op": "log_return"}}, "expr.window"),
        ({"op": "rolling_sum", "window": 0, "input": {"op": "log_return"}}, "expr.window"),
        ({"op": "unknown_op"}, "expr.op"),
        ({"op": "log_return", "extra": 1}, "expr.extra"),
    ]
    for expr, expected_field in bad_cases:
        with pytest.raises(FactorSpecError) as exc_info:
            validate_and_normalize_expr(expr)
        assert exc_info.value.field == expected_field

    # 节点数、嵌套深度、回看长度上限
    deep = {"op": "log_return"}
    for _ in range(6):
        deep = {"op": "lag", "periods": 1, "input": deep}
    with pytest.raises(FactorSpecError):
        validate_and_normalize_expr(deep, max_depth=5)

    wide = {
        "op": "div",
        "left": {"op": "rolling_sum", "window": 5, "input": {"op": "log_return"}},
        "right": {"op": "rolling_std", "window": 5, "input": {"op": "log_return"}},
    }
    with pytest.raises(FactorSpecError):
        validate_and_normalize_expr(wide, max_nodes=4)

    too_long = {
        "op": "lag",
        "periods": 10,
        "input": {"op": "rolling_sum", "window": 500, "input": {"op": "log_return"}},
    }
    with pytest.raises(FactorSpecError) as lb_err:
        validate_and_normalize_expr(too_long, max_lookback=504)
    assert lb_err.value.field == "expr"


def test_factor_bundle_validation_normalization_hash_and_catalog():
    cat = build_factor_catalog()
    assert cat["schema_version"] == 1
    assert cat["count"] >= 42
    assert cat["limits"]["max_lookback"] == 504
    assert {n["op"] for n in cat["expr_nodes"]} == {
        "log_return",
        "lag",
        "rolling_sum",
        "rolling_std",
        "div",
    }

    # 省略默认值的写法 vs 显式展开默认值的写法, 规范化后哈希完全一致
    compact = {
        "name": "mom_60_5",
        "combine": "raw_weighted",
        "factors": [
            {"name": "mom_base", "alias": "mom_60_5", "weight": 1, "params": {"window": 60, "skip": 5}}
        ],
    }
    explicit = {
        "schema_version": 1,
        "name": "mom_60_5",
        "description": "",
        "combine": "raw_weighted",
        "winsorize": None,
        "neutralize": "none",
        "factors": [
            {
                "params": {"skip": 5, "window": 60},
                "weight": 1.0,
                "alias": "mom_60_5",
                "name": "mom_base",
            }
        ],
    }
    v1 = validate_and_normalize_factor_bundle(compact)
    v2 = validate_and_normalize_factor_bundle(explicit)
    assert v1.normalized == v2.normalized
    assert v1.sha256 == v2.sha256
    assert v1.required_lookback == 65
    assert v1.factor_lookbacks == {"mom_60_5": 65}

    # 非法字段/参数校验给出精确字段路径
    with pytest.raises(FactorSpecError) as e_unknown:
        validate_and_normalize_factor_bundle({"name": "x", "extra": 1, "factors": [{"name": "mom_12_1"}]})
    assert e_unknown.value.field == "factor_bundle.extra"

    with pytest.raises(FactorSpecError) as e_dup:
        validate_and_normalize_factor_bundle(
            {
                "name": "dup",
                "factors": [
                    {"name": "mom_base", "params": {"window": 20}},
                    {"name": "mom_base", "params": {"window": 60}},
                ],
            }
        )
    assert e_dup.value.field == "factor_bundle.factors[1].alias"

    with pytest.raises(FactorSpecError) as e_cross:
        validate_and_normalize_factor_bundle(
            {
                "name": "bad_max_ret",
                "factors": [{"name": "max_ret_base", "params": {"window": 10, "top_n": 15}}],
            }
        )
    assert e_cross.value.field == "factor_bundle.factors[0].params.top_n"

    with pytest.raises(FactorSpecError) as e_sharpe:
        validate_and_normalize_factor_bundle(
            {
                "name": "bad_sharpe",
                "factors": [{"name": "sharpe_mom_base", "params": {"window": 1}}],
            }
        )
    assert e_sharpe.value.field == "factor_bundle.factors[0].params.window"

    with pytest.raises(FactorSpecError) as e_vol_lb:
        validate_and_normalize_factor_bundle(
            {
                "name": "too_long_vol",
                "factors": [{"name": "vol_base", "params": {"window": 500, "skip": 10}}],
            }
        )
    assert e_vol_lb.value.field == "factor_bundle.factors[0].params"
