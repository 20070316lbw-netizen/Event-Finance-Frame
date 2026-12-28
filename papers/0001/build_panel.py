import duckdb
import pandas as pd

from event_finance_frame.config import ROOT
from event_finance_frame.db import get_duckdb
from event_finance_frame.factors.filing import FILING_FEATURES, FilingFactor
from event_finance_frame.factors.har import HarFactor
from event_finance_frame.factors.intraday import IntradayFactor
from event_finance_frame.factors.price import PriceFactor
from event_finance_frame.labels.horizon import HorizonLabel
from event_finance_frame.labels.path import PathLabel

LAB_DB = ROOT / "data" / "lab.duckdb"
MINUTE_DB = ROOT / "data" / "minute_bars.duckdb"

START_DATE = "2022-03-07"
END_DATE = "2026-12-01"
HORIZON = 5
PAPER_0001 = ROOT / "papers" / "0001" / "0001.duckdb"


DAILY_FEATURES = [
    "mom_5d",
    "mom_21d",
    "mom_63d",
    "downside_vol_22d",
    "excess_vol_5d",
    "excess_vol_22d",
    "excess_vol_63d",
    "gk_vol_5d",
    "gk_vol_22d",
    "price_mom_20d",
    "excess_vol_ewma",
]
INTRADAY_FEATURES = [
    "intraday_vol_1d",
    "intraday_vol_5d",
    "intraday_vol_22d",
    "total_vol_1d",
    "total_vol_5d",
    "total_vol_22d",
    "jump_vol_5d",
    "jump_vol_22d",
    "jump_ratio_5d",
    "jump_ratio_22d",
    "negative_vol_5d",
    "positive_vol_5d",
    "semivariance_asym_5d",
    "overnight_vol_5d",
    "overnight_share_5d",
    "overnight_share_22d",
    "rskew_5d",
    "total_vol_ratio_1d_22d",
    "intraday_range_5d",
    "vol_of_vol_22d",
    "total_vol_ewma",
]
MARKET_FEATURES = [
    "market_vol_5d",
    "market_vol_22d",
    "market_mom_21d",
    "market_intraday_vol_1d",
    "market_intraday_vol_5d",
    "market_intraday_vol_22d",
    "cs_disp_5d",
]
FEATURES = DAILY_FEATURES + INTRADAY_FEATURES + MARKET_FEATURES + FILING_FEATURES


LABEL_COLUMNS = [
    "label_5d",
    "label_end_date",
    "terminal_cum_rx",
    "path_min_rx",
    "path_max_rx",
]
# 0002、0003 用这些原始列计算各自的特征和标签。
SHARED_COLUMNS = [
    "r_daily",
    "mkt_r_daily",
    "rx_daily",
    "tot_var_ex",
    "rs_neg_ex",
    "rs_pos_ex",
    "jump_ex_5m",
    "rv_ex_5m",
    "rskew_ex",
    "intraday_range",
]
PANEL_COLUMNS = [
    "ticker",
    "date",
    "day_idx",
    "in_index",
    "filing_regime",
    *FEATURES,
    *LABEL_COLUMNS,
    *SHARED_COLUMNS,
]


def build_data(*, before_labels=False, tracked_benchmark=True) -> pd.DataFrame:
    """按收盘时点构造日频特征和未来 5 个交易日的超额收益标签

    Args:
        无参数, 从行情库读取日线、交易日历、历史成分和披露记录, 从分钟库读取 bars_1m

    Returns:
        pd.DataFrame: 按 ticker, date 排序的 RangeIndex 面板, 含 FEATURES、
        filing_regime、label_5d、label_end_date、terminal_cum_rx、path_min_rx 和 path_max_rx
        收益和波动率用小数表示, 保留窗口不足的缺失值, 剔除 label_5d 缺失行

    Raises:
        FileNotFoundError: 缺少行情库或分钟库
        duckdb.Error: 缺少数据表或字段

    Example:
        >>> panel = build_data()
        >>> panel[FEATURES].shape[1]
        50
    """
    with get_duckdb(LAB_DB, read_only=True) as con:
        universe = con.sql("SELECT snapshot_date, ticker, cik FROM universe").df()
        filings = con.sql(
            "SELECT cik, filed, form, report_date FROM filing_calendar"
        ).df()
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

    # 原始数据与 79 步路径初始化 (已内置异常日屏蔽)
    # 缓存面板的市场基准覆盖全部可用行情，独立 PIT 对照使用 spell_id。
    if tracked_benchmark:
        minutes_df = minutes_df.drop(["spell_id"])
    factor = IntradayFactor(daily_df, minutes_df, calendar_df)
    if before_labels:
        main = factor.init_panel()
    else:
        main, path_bars = factor.init_all()
    del factor
    main = main.sort_values(["ticker", "date"]).reset_index(drop=True)

    # 日频率因子
    del minutes_df

    with get_duckdb() as con:
        main = con.execute(
            """
            SELECT
                ma.*,
                p.adj_close
            FROM main AS ma
            LEFT JOIN daily_df AS p USING (ticker, date)
            ORDER BY ticker, date
            """
        ).df()

    price = PriceFactor(main)

    main["price_mom_20d"] = price.price_momentum(20)
    main["excess_vol_ewma"] = price.ewma_volatility()
    main["cs_disp_5d"] = price.cross_sectional_dispersion(5)

    main["mom_21d"] = price.rolling_return(21)
    main["mom_5d"] = price.rolling_return(5)
    main["mom_63d"] = price.rolling_return(63)

    # downside_volatility —— 下行波动率
    main["downside_vol_22d"] = price.downside_volatility(22)

    # rolling_volatility —— 滚动超额波动率
    main["excess_vol_5d"] = price.rolling_volatility(5)
    main["excess_vol_22d"] = price.rolling_volatility(22)
    main["excess_vol_63d"] = price.rolling_volatility(63)
    main["gk_vol_5d"] = price.gk_volatility(5)
    main["gk_vol_22d"] = price.gk_volatility(22)

    # 高频个股因子
    har = HarFactor(main)
    for window in (1, 5, 22):
        main[f"intraday_vol_{window}d"] = har.realized_vol(window)
        main[f"total_vol_{window}d"] = har.total_vol(window)

    for window in (5, 22):
        main[f"jump_vol_{window}d"] = har.jump_vol(window)
        main[f"jump_ratio_{window}d"] = har.jump_ratio(window)
        main[f"overnight_share_{window}d"] = har.overnight_share(window)

    main["negative_vol_5d"] = har.realized_vol(5, col="rs_neg_ex")
    main["positive_vol_5d"] = har.realized_vol(5, col="rs_pos_ex")
    main["semivariance_asym_5d"] = har.semivariance_asym(5)
    main["overnight_vol_5d"] = har.realized_vol(5, col="ov_var_ex")
    main["vol_of_vol_22d"] = har.vol_of_vol(22)

    # EWMA 指数加权移动平均波动率
    main["total_vol_ewma"] = har.ewma_total_vol()
    main["total_vol_ratio_1d_22d"] = main["total_vol_1d"] / main["total_vol_22d"].clip(
        lower=1e-6
    )
    weekly = (
        main.groupby("ticker", sort=False)[["rskew_ex", "intraday_range"]]
        .rolling(5)
        .mean()
    )
    main[["rskew_5d", "intraday_range_5d"]] = weekly.droplevel(0)

    # 严格使用当日之前的 10-K 和 10-Q, 保留样本起点之前的披露历史
    filing = FilingFactor(main[["ticker", "date"]], universe, filings, strict=True)
    history = filing.init_filing()
    main = pd.concat(
        [
            main,
            history[["last_filed", "days_since_filing", "est_days_to_anniv"]],
            filing.cycle_features(vol_w=main["total_vol_5d"]),
        ],
        axis=1,
    )

    # 市场因子与筛选合并
    with duckdb.connect() as con:
        con.register("main", main)
        market = con.execute(
            """
            SELECT DISTINCT date, mkt_r_daily, mkt_rv_5m FROM main ORDER BY date
            """
        ).df()

        market["market_vol_5d"] = market["mkt_r_daily"].rolling(5).std()
        market["market_vol_22d"] = market["mkt_r_daily"].rolling(22).std()
        market["market_mom_21d"] = market["mkt_r_daily"].rolling(21).sum()

        for window in (1, 5, 22):
            market[f"market_intraday_vol_{window}d"] = (
                market["mkt_rv_5m"].rolling(window).mean().clip(lower=0).pow(0.5)
            )

        con.register("market", market)
        main = con.execute(
            """
            SELECT
                m.*,
                mk.* EXCLUDE (date, mkt_r_daily, mkt_rv_5m)
            FROM main AS m
            LEFT JOIN market AS mk USING (date)
            ORDER BY ticker, date
            """
        ).df()

        if before_labels:
            return main.copy()
        # 标签
        horizon = HorizonLabel(main)
        main["label_5d"] = horizon.future_log_return(ret="rx_daily", horizon=HORIZON)
        main["label_end_date"] = horizon.label_end(horizon=HORIZON)

        # 对标签做筛选
        con.register("main", main)
        main = con.execute(
            """
            SELECT *
            FROM main
            WHERE label_5d IS NOT NULL
            ORDER BY ticker, date
            """
        ).df()

        # 路径标签
        path_labels = PathLabel(main, path_bars).intraday_path(horizon=HORIZON)
        path_labels["ticker"] = main["ticker"].to_numpy()
        path_labels["date"] = main["date"].to_numpy()

        con.register("main", main)
        con.register("path_labels", path_labels)
        main = con.execute(
            """
            SELECT
                md.*,
                pl.terminal_cum_rx,
                pl.path_min_rx,
                pl.path_max_rx
            FROM main AS md
            LEFT JOIN path_labels AS pl
                ON md.ticker = pl.ticker
                AND md.date = pl.date
            ORDER BY md.ticker, md.date
            """
        ).df()

    return main


if __name__ == "__main__":
    main = build_data()

    with get_duckdb(PAPER_0001, read_only=False) as con:
        con.execute("CREATE SCHEMA IF NOT EXISTS panel")
        con.execute(
            f"""
            CREATE OR REPLACE TABLE panel.daily_panel AS
            SELECT {", ".join(PANEL_COLUMNS)} FROM main
            """
        )

        con.sql("SELECT * FROM panel.daily_panel").show()
