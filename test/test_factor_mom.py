from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from event_finance_frame.factors import TD_PER_MONTH, Factor, FactorSpec
from event_finance_frame.factors.mom import Momentum, base_momfactor


class _ScaledCloseSpec(FactorSpec):
    def __init__(self, scale: float) -> None:
        object.__setattr__(self, "scale", scale)

    @property
    def name(self) -> str:
        return f"scaled_{self.scale:g}"

    def computer(
        self,
        df: pd.DataFrame | pd.Series,
        *,
        col: str = "adj_close",
    ) -> pd.Series:
        series = df[col] if isinstance(df, pd.DataFrame) else df
        return (series * self.scale).rename(self.name)


def test_base_momfactor_groups_by_ticker_and_handles_df_or_series() -> None:
    dates = pd.date_range("2024-01-01", periods=4, freq="B")
    idx = pd.MultiIndex.from_product([dates, ["AAPL", "MSFT"]], names=["date", "ticker"])
    prices = [
        100.0, 200.0,
        110.0, 220.0,
        121.0, 242.0,
        133.1, 266.2,
    ]
    df = pd.DataFrame({"adj_close": prices, "close": [x * 2 for x in prices]}, index=idx)

    s_default = base_momfactor(df, window=2, skip=0)
    assert s_default.name == "mom_2_0"
    aapl_vals = s_default.xs("AAPL", level="ticker").tolist()
    msft_vals = s_default.xs("MSFT", level="ticker").tolist()
    assert pd.isna(aapl_vals[0]) and pd.isna(aapl_vals[1])
    assert aapl_vals[2:] == pytest.approx([0.21, 0.21])
    assert msft_vals[2:] == pytest.approx([0.21, 0.21])

    s_skip = base_momfactor(df["close"], window=1, skip=1)
    assert s_skip.name == "mom_1_1"
    aapl_skip = s_skip.xs("AAPL", level="ticker").tolist()
    assert pd.isna(aapl_skip[0]) and pd.isna(aapl_skip[1])
    assert aapl_skip[2:] == pytest.approx([0.1, 0.1])

    s_col = base_momfactor(df, window=1, skip=0, col="close")
    assert s_col.xs("MSFT", level="ticker").iloc[1:].tolist() == pytest.approx([0.1, 0.1, 0.1])


def test_momentum_naming_validation_grid_and_presets() -> None:
    assert Momentum(1, 0).name == "mom_1m"
    assert Momentum(3, 1).name == "mom_3_1"
    assert Momentum(12, 1).name == "mom_12_1"

    assert Momentum.valid_params(lookback=3, skip=0)
    assert Momentum.valid_params(lookback=3, skip=1)
    assert not Momentum.valid_params(lookback=1, skip=1)
    assert not Momentum.valid_params(lookback=3, skip=-1)

    for bad_lookback, bad_skip in [(1, 1), (1, 2), (0, 0), (3, -1)]:
        with pytest.raises(ValueError, match="lookback > skip >= 0"):
            Momentum(bad_lookback, bad_skip)

    grid = Momentum.grid(lookback=[1, 3, 6], skip=[0, 1])
    assert [(spec.lookback, spec.skip) for spec in grid] == [
        (1, 0),
        (3, 0),
        (3, 1),
        (6, 0),
        (6, 1),
    ]

    # 验证 253 交易日双股票面板上的精确动量口径 (TD_PER_MONTH = 21)
    assert TD_PER_MONTH == 21
    dates = pd.date_range("2024-01-01", periods=253, freq="B")
    idx = pd.MultiIndex.from_product([dates, ["AAPL", "MSFT"]], names=["date", "ticker"])

    aapl = [100.0] * 253
    aapl[0] = 100.0      # t - 12*21 = t - 252
    aapl[126] = 100.0    # t - 6*21
    aapl[189] = 100.0    # t - 3*21
    aapl[231] = 120.0    # t - 1*21
    aapl[252] = 150.0    # t

    msft = [200.0] * 253
    df = pd.DataFrame(
        {"adj_close": [x for pair in zip(aapl, msft, strict=True) for x in pair]},
        index=idx,
    )

    last_date = dates[-1]
    assert Momentum(1, 0)(df).loc[(last_date, "AAPL")] == pytest.approx(0.25)
    assert Momentum(3, 1)(df).loc[(last_date, "AAPL")] == pytest.approx(0.2)
    assert Momentum(6, 1)(df).loc[(last_date, "AAPL")] == pytest.approx(0.2)
    assert Momentum(12, 1)(df).loc[(last_date, "AAPL")] == pytest.approx(0.2)
    assert Momentum(1, 0)(df).loc[(last_date, "MSFT")] == pytest.approx(0.0)


def test_factor_spec_base_and_momentum_family_end_to_end(tmp_path: Path) -> None:
    assert _ScaledCloseSpec.valid_params(scale=2)
    custom_grid = _ScaledCloseSpec.grid(scale=[2, 3])
    assert [spec.name for spec in custom_grid] == ["scaled_2", "scaled_3"]

    dates = pd.date_range("2024-01-01", periods=253, freq="B")
    rows = []
    for i, dt in enumerate(dates):
        aapl_px = 150.0 if i == 252 else (120.0 if i == 231 else 100.0)
        rows.append((dt.date(), "AAPL", aapl_px))
        rows.append((dt.date(), "MSFT", 200.0))

    with duckdb.connect() as conn:
        conn.execute("CREATE TABLE prices (date DATE, ticker VARCHAR, adj_close DOUBLE)")
        conn.executemany("INSERT INTO prices VALUES (?, ?, ?)", rows)

        pq_path = (
            Factor(conn)
            .sql("SELECT date, ticker, adj_close FROM prices")
            .apply(Momentum(12, 1))
            .apply(Momentum.family(lookback=[1, 3], skip=[0, 1]))
            .apply(_ScaledCloseSpec.family(scale=[2]))
            .save("mom", parquet_dir=tmp_path)
        )

        saved = conn.read_parquet(str(pq_path))
        assert saved.columns == [
            "date",
            "ticker",
            "mom_12_1",
            "mom_1m",
            "mom_3m",
            "mom_3_1",
            "scaled_2",
        ]
        result = saved.df().set_index(["date", "ticker"])
        assert len(result) == 253 * 2
        last_key = (pd.Timestamp(dates[-1].date()), "AAPL")
        assert result.loc[last_key, "mom_12_1"] == pytest.approx(0.2)
        assert result.loc[last_key, "mom_1m"] == pytest.approx(0.25)
        assert result.loc[last_key, "mom_3m"] == pytest.approx(0.5)
        assert result.loc[last_key, "mom_3_1"] == pytest.approx(0.2)
        assert result.loc[last_key, "scaled_2"] == pytest.approx(300.0)
