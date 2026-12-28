import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from event_finance_frame.config import ROOT
from event_finance_frame.db import get_duckdb
from event_finance_frame.factors.har import HarFactor
from event_finance_frame.factors.intraday import IntradayFactor
from event_finance_frame.factors.price import PriceFactor
from event_finance_frame.labels.horizon import HorizonLabel
from event_finance_frame.labels.path import PathLabel
from event_finance_frame.metrics.interval import evaluate_intervals
from event_finance_frame.metrics.quantile import pinball_loss

LAB_DB = ROOT / "data" / "lab.duckdb"
MINUTE_DB = ROOT / "data" / "minute_bars.duckdb"

START_DATE = "2022-03-07"
END_DATE = "2023-08-08"

CALIBRATION_DATE = "2023-04-01"
TEST_DATE = "2023-07-01"

HORIZON = 5
ALPHA = 0.10
WINDOW = 63
features = [
    "har_rv_d",
    "har_rv_w",
    "har_rv_m",
    "ov_share_w",
    "mom_21d",
]

with get_duckdb(LAB_DB, read_only=True) as con:
    calendar_df = con.execute(
        f"SELECT date, is_open FROM market_calendar WHERE date BETWEEN DATE '{START_DATE}' AND DATE '{END_DATE}'"
    ).df()
    daily_df = con.execute(
        f"""
        SELECT date, ticker, open, high, low, close, adj_close
        FROM prices
        WHERE date BETWEEN DATE '{START_DATE}' AND DATE '{END_DATE}'
        """
    ).df()

with get_duckdb(MINUTE_DB, read_only=True) as con:
    minutes_df = con.sql(
        f"""
        SELECT datetime, ticker, spell_id, open, high, low, close
        FROM bars_1m
        WHERE datetime >= TIMESTAMP '{START_DATE} 09:30:00'
          AND datetime < TIMESTAMP '{END_DATE} 23:59:59'
        """
    ).to_arrow_table()

panel, bars = IntradayFactor(
    daily_df, minutes_df, calendar_df
).init_all(path_start_date=CALIBRATION_DATE)
panel = panel.sort_values(["ticker", "day_idx"]).reset_index(drop=True)

har = HarFactor(panel)
price = PriceFactor(panel)

panel["har_rv_d"] = har.realized_vol(1)
panel["har_rv_w"] = har.realized_vol(5, min_periods=5)
panel["har_rv_m"] = har.realized_vol(22, min_periods=15)

panel["ov_share_w"] = har.overnight_share(5, min_periods=5)

panel["mom_21d"] = price.rolling_return(21, min_periods=15)

horizon = HorizonLabel(panel)

panel["y_5d"] = horizon.future_log_return(
    "rx_daily",
    horizon=HORIZON,
)

panel["label_end"] = horizon.label_end(HORIZON).where(panel["y_5d"].notna())

mask = panel["date"].between(
    CALIBRATION_DATE,
    "2023-07-31",
)

path_df = PathLabel(panel.loc[mask], bars).intraday_path(
    horizon=HORIZON,
)

panel = panel.join(path_df)

# print(
#     panel[
#         [
#             "date",
#             "ticker",
#             *features,
#             "y_5d",
#             "terminal_cum_rx",
#             "path_min_rx",
#             "path_max_rx",
#         ]
#     ]
#     .dropna()
#     .head(10)
# )

check = panel[["y_5d", "terminal_cum_rx"]].dropna()
error = (check["y_5d"] - check["terminal_cum_rx"]).abs()
# print(error.describe())
check = panel[["terminal_cum_rx", "path_min_rx", "path_max_rx"]].dropna()

valid = check["terminal_cum_rx"].between(
    check["path_min_rx"],
    check["path_max_rx"],
)

print(valid.value_counts())

panel = panel[panel["in_index"]].copy()

panel = panel.dropna(subset=features + ["y_5d", "label_end"])

train = panel[panel["label_end"] < CALIBRATION_DATE].copy()

calibration = panel[
    (panel["date"] >= CALIBRATION_DATE) & (panel["date"] < TEST_DATE)
].copy()

test = panel[panel["date"].between(TEST_DATE, "2023-07-31")].copy()
path_cols = ["path_min_rx", "path_max_rx"]

calibration = calibration.dropna(subset=path_cols)
test = test.dropna(subset=path_cols)
X_train = train[features]
y_train = train["y_5d"]

X_cal = calibration[features]
X_test = test[features]

# ==========================================
# 模型部分

models = {}

for name, alpha in [
    ("lower", ALPHA / 2),
    ("median", 0.50),
    ("upper", 1 - ALPHA / 2),
]:
    model = LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=40,
        num_leaves=15,
        learning_rate=0.1,
        random_state=42,
        n_jobs=4,
        verbosity=-1,
    )

    model.fit(X_train, y_train)

    models[name] = model

    calibration[f"raw_{name}"] = model.predict(X_cal)
    test[f"raw_{name}"] = model.predict(X_test)

print(
    test[
        [
            "date",
            "ticker",
            "y_5d",
            "raw_lower",
            "raw_median",
            "raw_upper",
        ]
    ].head(10)
)

# 合并预测记录, 六月底跨月的标签也要等结算后才能使用
history = pd.concat([calibration, test])
raw = ["raw_lower", "raw_median", "raw_upper"]

# 就算手动排序, 预测结果也不会有太大变化, 所以这里我们直接排序就好
history[["lower", "median", "upper"]] = np.sort(history[raw], axis=1)

# 终点只看第五日, 路径要求整个持有期都在区间内
# ====================================================================================
history["terminal"] = np.maximum(
    history.lower - history.y_5d, history.y_5d - history.upper
)
history["path"] = np.maximum(
    history.lower - history.path_min_rx, history.path_max_rx - history.upper
)
# ====================================================================================

# 按结算日选出最近 63 天, 每只股票的每条记录等权
adjustments = {}
for day in sorted(test.date.unique()):
    settled = history[history.label_end < day]
    dates = np.sort(settled.label_end.unique())[-WINDOW:]
    window = settled[settled.label_end.isin(dates)]
    k = int(np.ceil((len(window) + 1) * (1 - ALPHA)))
    adjustments[day] = {
        "days": len(dates),
        "terminal": np.sort(window.terminal)[k - 1],
        "path": np.sort(window.path)[k - 1],
    }

daily = pd.DataFrame.from_dict(adjustments, orient="index")
print(daily.iloc[[0, -1]])

# 同一批七月样本, 比较重排后的原区间与两种校准区间
sample = history.loc[test.index].rename(columns={"y_5d": "actual"})
results = {}
for method in ["base", "terminal", "path"]:
    adjustment = 0 if method == "base" else sample.date.map(daily[method])
    scored = sample.assign(
        lower=sample.lower - adjustment, upper=sample.upper + adjustment
    )
    metrics = evaluate_intervals(scored, alpha=ALPHA)
    path_coverage = (
        (scored.path_min_rx >= scored.lower) & (scored.path_max_rx <= scored.upper)
    ).mean()
    coverage = path_coverage if method == "path" else metrics["picp"]
    results[method] = {
        "n": len(scored),
        "terminal": metrics["picp"],
        "path": path_coverage,
        "abs_error": abs(coverage - (1 - ALPHA)),
        "width": metrics["mpiw"],
        "terminal_IS": metrics["interval_score"],
        "loss05": pinball_loss(scored.actual, scored.lower, ALPHA / 2).mean(),
        "loss95": pinball_loss(scored.actual, scored.upper, 1 - ALPHA / 2).mean(),
    }

print(pd.DataFrame(results).T.to_string())
