-- 只在同一分类、币种、报告期末比较时点数。先选报告期，再取版本。
, inputs AS (
    SELECT cik, period_end, filed, accn, concept, amount,
           count(DISTINCT concept) OVER (
               PARTITION BY cik, period_end, filed, accn
           ) = 2 AS complete
    FROM facts
    WHERE taxonomy = $taxonomy AND unit = $unit AND period_start IS NULL
), periods AS (
    -- 迟到的旧期更正不能把最新报告期倒退。
    SELECT cik, filed, max(max(period_end)) OVER (
        PARTITION BY cik ORDER BY filed
    ) AS period_end
    FROM inputs
    GROUP BY cik, filed
), targets AS (
    SELECT grid.*, p.period_end
    FROM (SELECT * FROM companies CROSS JOIN days) grid
    ASOF LEFT JOIN periods p ON grid.cik = p.cik AND grid.as_of > p.filed
), versions AS (
    SELECT cik, period_end, filed, concept,
           string_agg(DISTINCT accn, ',' ORDER BY accn) AS accns,
           count(DISTINCT amount) > 1 AS conflict,
           CASE WHEN count(DISTINCT amount) = 1 THEN min(amount)::DOUBLE END AS val
    FROM inputs
    WHERE NOT $strict OR complete
    GROUP BY cik, period_end, filed, concept
), pairs AS (
    SELECT t.*, n.filed AS numerator_filed, n.accns AS numerator_accn,
           n.val AS numerator, d.filed AS denominator_filed,
           d.accns AS denominator_accn, d.val AS denominator,
           CASE
               WHEN t.period_end IS NULL THEN 'no_data'
               WHEN n.conflict OR d.conflict THEN 'conflict'
               WHEN n.val IS NULL OR d.val IS NULL THEN 'incomplete'
               WHEN d.val = 0 THEN 'zero_denominator'
               ELSE 'ok'
           END AS status
    FROM targets t
    ASOF LEFT JOIN (SELECT * FROM versions WHERE concept = $num) n
      ON t.cik = n.cik AND t.period_end = n.period_end AND t.as_of > n.filed
    ASOF LEFT JOIN (SELECT * FROM versions WHERE concept = $den) d
      ON t.cik = d.cik AND t.period_end = d.period_end AND t.as_of > d.filed
)
SELECT *, CASE WHEN status = 'ok' THEN numerator / denominator END AS value
FROM pairs
ORDER BY as_of, cik
