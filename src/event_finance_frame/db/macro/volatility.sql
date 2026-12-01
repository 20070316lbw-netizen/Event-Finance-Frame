-- 波动率表宏: 按每只证券自己的交易记录计数 (不补交易日), 窗口内存在缺失或非正价格时结果为 NULL
--
-- 提供 3 个表宏:
--   - pit_realized_volatility(as_of_date, n_periods := 20, price_col := 'adj_close', annualize := true)
--       对数收益率样本标准差 (n_periods >= 2), 只用 date <= as_of_date 的行情
--   - pit_downside_volatility(as_of_date, n_periods := 20, price_col := 'adj_close', annualize := true)
--       目标收益为 0 的下行半方差开方 (n_periods >= 2), 只用 date <= as_of_date 的行情
--   - pit_parkinson_volatility(as_of_date, n_periods := 20, annualize := true)
--       基于日内高低价的 Parkinson 极差波动率 (n_periods >= 1), 对高开低收做防御性包络清洗
--
-- PIT 规则: pit_* 宏先过滤 date <= as_of_date 再开窗, 任何输出行都只依赖 as_of_date 收盘时可见的价格
-- price_col 只接受 'adj_close' (全收益复权, 默认) 或 'close'; 参数不合法时直接报错

CREATE OR REPLACE MACRO pit_realized_volatility(as_of_date, n_periods := 20, price_col := 'adj_close', annualize := true) AS TABLE
WITH args AS (
    SELECT CASE
        WHEN n_periods IS NULL OR n_periods < 2 OR n_periods <> trunc(n_periods)
            THEN error('n_periods 必须是 >= 2 的整数, 实际为 ' || coalesce(CAST(n_periods AS VARCHAR), 'NULL'))
        WHEN price_col IS NULL OR price_col NOT IN ('adj_close', 'close')
            THEN error('price_col 只能是 adj_close 或 close, 实际为 ' || coalesce(CAST(price_col AS VARCHAR), 'NULL'))
        WHEN annualize IS NULL
            THEN error('annualize 不能为 NULL')
    END AS invalid
),
raw AS (
    SELECT p.date, p.ticker, CASE WHEN price_col = 'close' THEN p.close ELSE p.adj_close END AS price
    FROM prices AS p, args
    WHERE p.date <= CAST(as_of_date AS DATE)
      AND args.invalid IS NULL
),
px AS (
    SELECT date, ticker, CASE WHEN price > 0 THEN price END AS price
    FROM raw
),
ret AS (
    SELECT
        date,
        ticker,
        ln(price) - ln(lag(price) OVER (PARTITION BY ticker ORDER BY date)) AS lr
    FROM px
)
SELECT
    date,
    ticker,
    CASE
        WHEN count(lr) OVER w = CAST(n_periods AS BIGINT) THEN
            stddev_samp(lr) OVER w * CASE WHEN annualize THEN sqrt(252.0) ELSE 1.0 END
    END AS realized_vol
FROM ret
WINDOW w AS (
    PARTITION BY ticker
    ORDER BY date
    ROWS BETWEEN CAST(n_periods AS BIGINT) - 1 PRECEDING AND CURRENT ROW
)
ORDER BY ticker, date;

CREATE OR REPLACE MACRO pit_downside_volatility(as_of_date, n_periods := 20, price_col := 'adj_close', annualize := true) AS TABLE
WITH args AS (
    SELECT CASE
        WHEN n_periods IS NULL OR n_periods < 2 OR n_periods <> trunc(n_periods)
            THEN error('n_periods 必须是 >= 2 的整数, 实际为 ' || coalesce(CAST(n_periods AS VARCHAR), 'NULL'))
        WHEN price_col IS NULL OR price_col NOT IN ('adj_close', 'close')
            THEN error('price_col 只能是 adj_close 或 close, 实际为 ' || coalesce(CAST(price_col AS VARCHAR), 'NULL'))
        WHEN annualize IS NULL
            THEN error('annualize 不能为 NULL')
    END AS invalid
),
raw AS (
    SELECT p.date, p.ticker, CASE WHEN price_col = 'close' THEN p.close ELSE p.adj_close END AS price
    FROM prices AS p, args
    WHERE p.date <= CAST(as_of_date AS DATE)
      AND args.invalid IS NULL
),
px AS (
    SELECT date, ticker, CASE WHEN price > 0 THEN price END AS price
    FROM raw
),
ret AS (
    SELECT
        date,
        ticker,
        ln(price) - ln(lag(price) OVER (PARTITION BY ticker ORDER BY date)) AS lr
    FROM px
)
SELECT
    date,
    ticker,
    CASE
        WHEN count(lr) OVER w = CAST(n_periods AS BIGINT) THEN
            sqrt(sum(CASE WHEN lr < 0 THEN lr * lr ELSE 0.0 END) OVER w / CAST(n_periods AS DOUBLE))
            * CASE WHEN annualize THEN sqrt(252.0) ELSE 1.0 END
    END AS downside_vol
FROM ret
WINDOW w AS (
    PARTITION BY ticker
    ORDER BY date
    ROWS BETWEEN CAST(n_periods AS BIGINT) - 1 PRECEDING AND CURRENT ROW
)
ORDER BY ticker, date;

CREATE OR REPLACE MACRO pit_parkinson_volatility(as_of_date, n_periods := 20, annualize := true) AS TABLE
WITH args AS (
    SELECT CASE
        WHEN n_periods IS NULL OR n_periods < 1 OR n_periods <> trunc(n_periods)
            THEN error('n_periods 必须是 >= 1 的整数, 实际为 ' || coalesce(CAST(n_periods AS VARCHAR), 'NULL'))
        WHEN annualize IS NULL
            THEN error('annualize 不能为 NULL')
    END AS invalid
),
hl AS (
    SELECT
        p.date,
        p.ticker,
        CASE
            WHEN p.high > 0 AND p.low > 0 AND p.close > 0 THEN
                power(
                    ln(
                        greatest(
                            p.high,
                            p.low,
                            p.close,
                            coalesce(CASE WHEN p.open > 0 THEN p.open END, p.close)
                        )
                        / least(
                            p.high,
                            p.low,
                            p.close,
                            coalesce(CASE WHEN p.open > 0 THEN p.open END, p.close)
                        )
                    ),
                    2
                )
        END AS hl_sq
    FROM prices AS p, args
    WHERE p.date <= CAST(as_of_date AS DATE)
      AND args.invalid IS NULL
)
SELECT
    date,
    ticker,
    CASE
        WHEN count(hl_sq) OVER w = CAST(n_periods AS BIGINT) THEN
            sqrt(avg(hl_sq) OVER w / (4.0 * ln(2.0)))
            * CASE WHEN annualize THEN sqrt(252.0) ELSE 1.0 END
    END AS parkinson_vol
FROM hl
WINDOW w AS (
    PARTITION BY ticker
    ORDER BY date
    ROWS BETWEEN CAST(n_periods AS BIGINT) - 1 PRECEDING AND CURRENT ROW
)
ORDER BY ticker, date;
