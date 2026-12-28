from __future__ import annotations

import pandas as pd
from sklearn.metrics import r2_score

from event_finance_frame.config import DUCKDB_PATH, MINUTE_BARS_DB
from event_finance_frame.db import get_duckdb
from event_finance_frame.factors import har, intraday
from event_finance_frame.labels import horizon
from event_finance_frame.metrics.panel import cross_sectional_ic
from event_finance_frame.models.linear import LinearRegression

with get_duckdb(DUCKDB_PATH) as con:
    df_daily = con.execute(
        "SELECT * FROM prices WHERE date >= '2023-01-01' AND date < '2024-01-01'"
    ).df()


with get_duckdb(MINUTE_BARS_DB) as con:
    df_minutes = con.execute(
        "SELECT * FROM bars_1m WHERE datetime >= '2023-01-01' AND datetime < '2024-01-01'"
    ).df()

panel = intraday.IntradayFactor(df_daily, df_minutes).init_panel()
hf = har.HarFactor(panel)

panel["har_rv_d"] = hf.realized_vol(1)
panel["har_rv_w"] = hf.realized_vol(5)
panel["har_rv_m"] = hf.realized_vol(22)

hl = horizon.HorizonLabel(panel)
panel["y_vol_1d"] = hl.future_realized_vol("rv_ex_5m", horizon=1)
panel["y_vol_5d"] = hl.future_realized_vol("rv_ex_5m", horizon=5)
panel["y_tot_5d"] = hl.future_realized_vol("tot_var_ex", horizon=5)

with get_duckdb() as con:
    final = con.execute(
        """
        SELECT *
        FROM (
            SELECT har_rv_d, har_rv_m, har_rv_w,
                   y_vol_1d, y_vol_5d, y_tot_5d,
                   date, ticker,
            FROM panel
        )
        WHERE COLUMNS(*) IS NOT NULL
        """
    ).df()


features = ["har_rv_d", "har_rv_w", "har_rv_m"]
label = "y_vol_5d"
cut = final["date"].quantile(0.6)
embargo = final["date"].quantile(0.8)
train = final[final["date"] < cut]
test = final[final["date"] >= embargo]

model = LinearRegression()
model.fit(train[features], train[label])

print("测试集 R²:", model.score(test[features], test[label]))

test = test.copy()
test["pred"] = model.predict(test[features]).ravel()

score = test.groupby("ticker").apply(
    lambda g: r2_score(g["y_vol_5d"], g["pred"]), include_groups=False
)

print(score.describe())
print("正 R² 占比: ", (score > 0).mean())

ic_summary, daily_ic = cross_sectional_ic(
    test, pred_col="pred", target_col=label, lags=6
)
print(
    f"Rank IC: {ic_summary['rank_ic']:.4f} | "
    f"ICIR: {ic_summary['rank_icir']:.4f} | "
    f"t-stat: {ic_summary['rank_ic_t']:.2f} | "
    f"p-val: {ic_summary['rank_ic_p']:.2e} | "
    f"胜率: {ic_summary['rank_ic_pos_rate']:.4f}"
)
print(daily_ic.head())
