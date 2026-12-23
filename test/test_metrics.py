from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from event_finance_frame import interval_metrics
from event_finance_frame.metrics import IntervalMetrics, evaluate_point
from event_finance_frame.metrics.interval import (
    evaluate_intervals,
    interval_score,
    path_interval_score,
)
from event_finance_frame.metrics.quantile import pinball_loss
from event_finance_frame.metrics.statistical import (
    conditional_coverage_table,
    dm_hac_test,
    dq_test,
    mcs_test,
)


def test_pinball_loss_values_and_validation() -> None:
    y = np.array([0.2, -0.2, 0.0])
    q = np.array([0.0, 0.0, 0.0])
    assert pinball_loss(y, q, 0.5).tolist() == pytest.approx([0.1, 0.1, 0.0])
    assert pinball_loss(pd.Series(y), pd.Series(q), 0.9).tolist() == pytest.approx(
        [0.18, 0.02, 0.0]
    )
    assert pinball_loss(y, q, 0.1).tolist() == pytest.approx([0.02, 0.18, 0.0])

    for bad_tau in (-0.1, 0.0, 1.0, 1.1):
        with pytest.raises(ValueError, match="tau"):
            pinball_loss(y, q, bad_tau)


def test_interval_score_identity_and_validation() -> None:
    alpha = 0.10
    y = np.array([-0.2, 0.0, 0.15])
    lo = np.array([-0.1, -0.1, -0.1])
    hi = np.array([0.1, 0.1, 0.1])

    scores = interval_score(y, lo, hi, alpha=alpha)
    expected_identity = (2.0 / alpha) * (
        pinball_loss(y, lo, alpha / 2.0) + pinball_loss(y, hi, 1.0 - alpha / 2.0)
    )
    assert scores.tolist() == pytest.approx([2.2, 0.2, 1.2])
    assert scores.tolist() == pytest.approx(expected_identity.tolist())

    for bad_alpha in (-0.1, 0.0, 1.0, 1.2):
        with pytest.raises(ValueError, match="alpha"):
            interval_score(y, lo, hi, alpha=bad_alpha)


def test_path_interval_score_values_and_validation() -> None:
    lo = np.array([-0.1, -0.1, -0.1, -0.1])
    hi = np.array([0.1, 0.1, 0.1, 0.1])
    p_min = np.array([-0.05, -0.15, 0.0, -0.12])
    p_max = np.array([0.05, 0.05, 0.15, 0.13])

    scores = path_interval_score(p_min, p_max, lo, hi, alpha=0.10)
    assert scores.tolist() == pytest.approx([0.2, 1.2, 1.2, 1.2])

    for bad_alpha in (0.0, 1.0):
        with pytest.raises(ValueError, match="alpha"):
            path_interval_score(p_min, p_max, lo, hi, alpha=bad_alpha)


def test_evaluate_intervals_with_and_without_raw_columns() -> None:
    df = pd.DataFrame(
        {
            "actual": [-0.2, 0.0, 0.2],
            "lower": [-0.1, -0.1, -0.1],
            "median": [0.0, 0.0, 0.0],
            "upper": [0.1, 0.1, 0.1],
        }
    )
    res = evaluate_intervals(df, alpha=0.10)
    assert res["n_obs"] == 3.0
    assert res["picp"] == pytest.approx(1.0 / 3.0)
    assert res["lower_breach"] == pytest.approx(1.0 / 3.0)
    assert res["upper_breach"] == pytest.approx(1.0 / 3.0)
    assert res["mpiw"] == pytest.approx(0.2)
    assert res["interval_score"] == pytest.approx((2.2 + 0.2 + 2.2) / 3.0)
    assert res["median_mae"] == pytest.approx(0.4 / 3.0)
    assert res["crossing_rate"] == 0.0
    assert res["post_crossing_rate"] == 0.0
    assert res["min_raw_lo_gap"] == pytest.approx(0.1)
    assert res["min_raw_hi_gap"] == pytest.approx(0.1)

    with_raw = df.assign(
        raw_lower=[0.05, -0.1, -0.1],
        raw_median=[0.0, 0.0, 0.0],
        raw_upper=[0.1, 0.1, -0.02],
    )
    raw_res = evaluate_intervals(with_raw, alpha=0.10)
    assert raw_res["crossing_rate"] == pytest.approx(2.0 / 3.0)
    assert raw_res["post_crossing_rate"] == 0.0
    assert raw_res["min_raw_lo_gap"] == pytest.approx(-0.05)
    assert raw_res["min_raw_hi_gap"] == pytest.approx(-0.02)

    with pytest.raises(KeyError):
        evaluate_intervals(df.drop(columns=["median"]))


def test_interval_metrics_outputs_and_consistency() -> None:
    idx = pd.Index([10, 20, 30])
    lower = pd.Series([-0.1, -0.2, 0.0], index=idx)
    upper = pd.Series([0.1, 0.2, 0.2], index=idx)
    actual = pd.Series([-0.1, 0.25, 0.1], index=idx)
    path_min = pd.Series([-0.1, -0.25, 0.0], index=idx)
    path_max = pd.Series([0.1, 0.15, 0.25], index=idx)

    m = IntervalMetrics(lower, upper, alpha=0.10)
    assert m.index is not None and m.index.equals(idx)
    assert m.width() == pytest.approx((0.2 + 0.4 + 0.2) / 3.0)
    assert m.width(reduction="none").tolist() == pytest.approx([0.2, 0.4, 0.2])

    assert m.coverage(actual) == pytest.approx(2.0 / 3.0)
    assert m.coverage(actual, reduction="none").tolist() == [True, False, True]
    assert m.coverage_error(actual) == pytest.approx(abs(2.0 / 3.0 - 0.9))

    expected_winkler = interval_score(actual, lower, upper, alpha=0.10)
    assert m.winkler(actual) == pytest.approx(float(expected_winkler.mean()))
    assert m.winkler(actual, reduction="none").tolist() == pytest.approx(
        expected_winkler.tolist()
    )

    assert m.path_coverage(path_min, path_max) == pytest.approx(1.0 / 3.0)
    assert m.path_coverage(path_min, path_max, reduction="none").tolist() == [
        True,
        False,
        False,
    ]
    expected_path = path_interval_score(path_min, path_max, lower, upper, alpha=0.10)
    assert m.path_score(path_min, path_max) == pytest.approx(float(expected_path.mean()))
    assert m.path_score(path_min, path_max, reduction="none").tolist() == pytest.approx(
        expected_path.tolist()
    )

    # 纯数组输入不记录索引
    m_arr = IntervalMetrics([-0.1, 0.0], [0.1, 0.2], alpha=0.20)
    assert m_arr.index is None
    assert m_arr.coverage([0.0, 0.2]) == pytest.approx(1.0)
    assert m_arr.coverage_error([0.0, 0.2]) == pytest.approx(0.2)


def test_interval_metrics_empty_and_validation() -> None:
    empty = IntervalMetrics([], [], alpha=0.10)
    assert np.isnan(empty.width())
    assert np.isnan(empty.coverage([]))
    assert np.isnan(empty.coverage_error([]))
    assert np.isnan(empty.winkler([]))
    assert np.isnan(empty.path_coverage([], []))
    assert np.isnan(empty.path_score([], []))
    assert empty.width(reduction="none").shape == (0,)
    assert empty.coverage([], reduction="none").shape == (0,)

    for bad_alpha in (0.0, 1.0, -0.5):
        with pytest.raises(ValueError, match="alpha"):
            IntervalMetrics([0.0], [1.0], alpha=bad_alpha)

    with pytest.raises(ValueError, match="下界不能大于上界"):
        IntervalMetrics([1.0], [0.0])

    with pytest.raises(ValueError, match="等长的一维数组"):
        IntervalMetrics([[0.0]], [[1.0]])

    with pytest.raises(ValueError, match="等长的一维数组"):
        IntervalMetrics([0.0, 1.0], [1.0])

    with pytest.raises(ValueError, match="缺失值和无穷值"):
        IntervalMetrics([np.nan], [1.0])

    with pytest.raises(ValueError, match="缺失值和无穷值"):
        IntervalMetrics([0.0], [np.inf])

    s_lo = pd.Series([0.0, 0.0], index=[1, 2])
    s_hi = pd.Series([1.0, 1.0], index=[1, 2])
    m = IntervalMetrics(s_lo, s_hi)

    with pytest.raises(ValueError, match="索引不一致"):
        IntervalMetrics(s_lo, pd.Series([1.0, 1.0], index=[2, 1]))
    with pytest.raises(ValueError, match="索引不一致"):
        m.coverage(pd.Series([0.5, 0.5], index=[2, 1]))
    with pytest.raises(ValueError, match="索引不一致"):
        m.path_coverage(pd.Series([0.1, 0.1], index=[2, 1]), s_hi)
    with pytest.raises(ValueError, match="索引不一致"):
        m.path_score(s_lo, pd.Series([0.9, 0.9], index=[2, 1]))
    with pytest.raises(ValueError, match="缺失值和无穷值"):
        m.winkler([0.5, np.nan])
    with pytest.raises(ValueError, match="reduction"):
        m.width(reduction="sum")


def test_evaluate_point_edge_cases() -> None:
    res = evaluate_point(
        dates=[1, 1, 2, 2, 3],
        actual=[1.0, 2.0, 1.0, 1.0, np.nan],
        pred=[1.0, 2.0, 1.0, 2.0, 5.0],
    )
    assert res["n"] == 4
    assert res["mae"] == pytest.approx(0.25)
    assert res["rank_ic"] == pytest.approx(1.0)
    assert res["ic_days"] == 1

    single = evaluate_point([1], [2.0], [2.5])
    assert single["n"] == 1
    assert single["mae"] == pytest.approx(0.5)
    assert np.isnan(single["r2"])
    assert single["ic_days"] == 0
    assert np.isnan(single["rank_ic"])

    with pytest.raises(ValueError):
        evaluate_point([1, 2], [1.0], [1.0, 2.0])


def test_conditional_coverage_table() -> None:
    df = pd.DataFrame(
        {
            "regime": ["Low", "Low", "High"],
            "actual": [0.0, 0.05, 0.2],
            "lower": [-0.1, -0.1, -0.1],
            "median": [0.0, 0.0, 0.0],
            "upper": [0.1, 0.1, 0.1],
        }
    )
    table = conditional_coverage_table(df, "regime", alpha=0.10)
    assert table.columns[0] == "regime"
    assert table["regime"].tolist() == ["Low", "High"]
    assert table["n_obs"].tolist() == [2.0, 1.0]
    assert table["picp"].tolist() == pytest.approx([1.0, 0.0])

    with pytest.raises(KeyError):
        conditional_coverage_table(df, "missing_col")


def test_dm_hac_test_multiindex_plain_and_short_series() -> None:
    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    noise = np.linspace(-0.01, 0.01, 30)
    a = pd.Series(np.full(30, 0.1), index=dates)
    b = pd.Series(0.2 + noise, index=dates)

    res_plain = dm_hac_test(a, b, max_lag=5)
    assert res_plain["n_days"] == 30.0
    assert res_plain["mean_diff"] == pytest.approx(-0.1)
    assert res_plain["dm_stat"] < -5.0
    assert 0.0 <= res_plain["p_value"] < 1e-6

    mi = pd.MultiIndex.from_product([dates, ["AAPL", "MSFT"]], names=["date", "ticker"])
    a_mi = pd.Series(np.repeat(a.to_numpy(), 2), index=mi)
    b_mi = pd.Series(np.repeat(b.to_numpy(), 2), index=mi)
    res_mi = dm_hac_test(a_mi, b_mi, max_lag=5)
    assert res_mi == pytest.approx(res_plain)

    with pytest.raises(ValueError, match="不足 10 天"):
        dm_hac_test(a.iloc[:9], b.iloc[:9])


def test_mcs_test_ordering_determinism_and_validation() -> None:
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "worse": 0.5 + rng.normal(0.0, 0.02, 40),
            "best": 0.1 + rng.normal(0.0, 0.02, 40),
            "mid": 0.25 + rng.normal(0.0, 0.02, 40),
        }
    )
    out1 = mcs_test(df, block_len=5, n_boot=200, seed=42)
    out2 = mcs_test(df, block_len=5, n_boot=200, seed=42)
    pd.testing.assert_frame_equal(out1, out2)
    assert list(out1.columns) == [
        "candidate",
        "daily_mean_loss",
        "p_mcs",
        "in_90",
        "in_95",
    ]
    assert out1["candidate"].tolist() == ["best", "mid", "worse"]
    assert out1["p_mcs"].iloc[0] == 1.0
    assert bool(out1["in_90"].iloc[0]) is True
    assert bool(out1["in_95"].iloc[0]) is True
    assert out1["p_mcs"].iloc[-1] < 0.05
    assert bool(out1["in_95"].iloc[-1]) is False

    with pytest.raises(ValueError, match="2 个候选模型"):
        mcs_test(df[["best"]])


def test_dq_test_and_compatibility_exports() -> None:
    rng = np.random.default_rng(0)
    hit = rng.normal(0.9, 0.02, 100)
    width = np.full(100, 0.1)
    res = dq_test(hit, width, n_lags=4, alpha=0.10)
    assert set(res.keys()) == {"dq_stat", "p_value", "df"}
    assert res["df"] == 6.0
    assert res["dq_stat"] >= 0.0
    assert 0.0 <= res["p_value"] <= 1.0

    with pytest.raises(ValueError, match="滞后项"):
        dq_test([0.9, 0.9, 0.9, 0.9], [0.1] * 4, n_lags=4)

    expected_exports = {
        "conditional_coverage_table": conditional_coverage_table,
        "dm_hac_test": dm_hac_test,
        "dq_test": dq_test,
        "evaluate_intervals": evaluate_intervals,
        "interval_score": interval_score,
        "mcs_test": mcs_test,
        "path_interval_score": path_interval_score,
        "pinball_loss": pinball_loss,
    }
    assert set(interval_metrics.__all__) == set(expected_exports.keys())
    for name, fn in expected_exports.items():
        assert getattr(interval_metrics, name) is fn
