-- Point-in-Time (PIT) 基本面查询表宏 (基于 market_calendar)
--
-- 遵守 Design.md 时点规则, 并拆成两层:
--
--   pit_visible_facts(as_of_date, ...)       -- 日历层: 事实对齐到交易日历 + 向前填充
--     1. universe: 取 snapshot_date <= as_of_date 的最新一期快照, 将 ticker 映射到 cik
--     2. 财报类型: 仅常规季报/年报及其修订版 (10-K, 10-Q, 10-K/A, 10-Q/A)
--     3. 日历对齐: visible_date = market_calendar 中严格晚于 filed 的首个开盘日
--        (即 filed 之后下一个交易日才可见), 只保留 visible_date <= as_of_date 的事实
--     4. 向前填充: 每个 (fact_kind, cik, taxonomy, tag, unit, start_date, end_date) 取
--        visible_date <= as_of_date 的最新一条 (filed 降序, 同日 accn 降序), 即修订版覆盖旧值
--
--   pit_last_n_reports(as_of_date, n_reports := 5, ...)   -- 取期层: 只负责向前抓多少期
--     每个指标按 end_date 倒序编号 report_rank (1 为最新), 保留前 n_reports 条
--
-- 可选过滤参数 (NULL 表示不过滤): ticker_filter VARCHAR[], tag_filter VARCHAR[],
-- kind_filter ('instant' | 'period'). 注意参数名刻意避开列名, 否则宏参数会遮蔽同名列.
--
-- 兼容入口:
--   - pit_fundamentals(as_of_date, n_reports := 5)
--   - pit_fundamentals_by_ticker(target_ticker, as_of_date, n_reports := 5)

CREATE OR REPLACE MACRO pit_visible_facts(
    as_of_date,
    ticker_filter := NULL::VARCHAR[],
    tag_filter := NULL::VARCHAR[],
    kind_filter := NULL::VARCHAR
) AS TABLE
WITH pit_univ AS (
    SELECT ticker, cik
    FROM universe
    WHERE snapshot_date = (
        SELECT max(snapshot_date)
        FROM universe
        WHERE snapshot_date <= CAST(as_of_date AS DATE)
    )
    AND cik <> '0000000000'
    AND (ticker_filter IS NULL OR list_contains(ticker_filter, ticker))
),
target_ciks AS (
    SELECT DISTINCT cik FROM pit_univ
),
open_days AS (
    SELECT date FROM market_calendar WHERE is_open
),
raw_facts AS (
    SELECT
        'instant' AS fact_kind,
        f.cik, f.taxonomy, f.tag, f.unit,
        CAST(NULL AS DATE) AS start_date,
        f.end_date, f.val, f.accn, f.filed, f.form, f.fy, f.fp, f.frame
    FROM fundamental_instant AS f
    SEMI JOIN target_ciks AS c USING (cik)
    WHERE f.filed < CAST(as_of_date AS DATE)
      AND f.form IN ('10-K', '10-Q', '10-K/A', '10-Q/A')
      AND (tag_filter IS NULL OR list_contains(tag_filter, f.tag))
      AND (kind_filter IS NULL OR kind_filter = 'instant')

    UNION ALL

    SELECT
        'period' AS fact_kind,
        f.cik, f.taxonomy, f.tag, f.unit,
        f.start_date,
        f.end_date, f.val, f.accn, f.filed, f.form, f.fy, f.fp, f.frame
    FROM fundamental_period AS f
    SEMI JOIN target_ciks AS c USING (cik)
    WHERE f.filed < CAST(as_of_date AS DATE)
      AND f.form IN ('10-K', '10-Q', '10-K/A', '10-Q/A')
      AND (tag_filter IS NULL OR list_contains(tag_filter, f.tag))
      AND (kind_filter IS NULL OR kind_filter = 'period')
),
-- 日历对齐: filed 之后的首个开盘日; 超出日历范围时退化为 filed + 1 天
dated AS (
    SELECT
        r.*,
        coalesce(c.date, CAST(r.filed AS DATE) + 1) AS visible_date
    FROM raw_facts AS r
    ASOF LEFT JOIN open_days AS c ON r.filed < c.date
),
-- 向前填充: 每个报告期取截至 as_of_date 可见的最新披露版本
latest AS (
    SELECT *
    FROM dated
    WHERE visible_date <= CAST(as_of_date AS DATE)
    QUALIFY row_number() OVER (
        PARTITION BY fact_kind, cik, taxonomy, tag, unit, start_date, end_date
        ORDER BY filed DESC, accn DESC
    ) = 1
)
SELECT
    u.ticker,
    l.cik, l.fact_kind, l.taxonomy, l.tag, l.unit,
    l.start_date, l.end_date, l.val, l.accn, l.filed, l.form, l.fy, l.fp, l.frame,
    l.visible_date
FROM latest AS l
JOIN pit_univ AS u USING (cik);

CREATE OR REPLACE MACRO pit_last_n_reports(
    as_of_date,
    n_reports := 5,
    ticker_filter := NULL::VARCHAR[],
    tag_filter := NULL::VARCHAR[],
    kind_filter := NULL::VARCHAR
) AS TABLE
WITH ranked AS (
    SELECT
        *,
        row_number() OVER (
            PARTITION BY ticker, fact_kind, cik, taxonomy, tag, unit
            ORDER BY end_date DESC, start_date DESC NULLS LAST, filed DESC, accn DESC
        ) AS report_rank
    FROM pit_visible_facts(
        as_of_date,
        ticker_filter := ticker_filter,
        tag_filter := tag_filter,
        kind_filter := kind_filter
    )
)
SELECT *
FROM ranked
WHERE report_rank <= n_reports;

CREATE OR REPLACE MACRO pit_fundamentals(as_of_date, n_reports := 5) AS TABLE
SELECT * FROM pit_last_n_reports(as_of_date, n_reports);

CREATE OR REPLACE MACRO pit_fundamentals_by_ticker(target_ticker, as_of_date, n_reports := 5) AS TABLE
SELECT * FROM pit_last_n_reports(as_of_date, n_reports, ticker_filter := [target_ticker]);
