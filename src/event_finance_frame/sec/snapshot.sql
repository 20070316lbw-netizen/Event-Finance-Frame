-- 同日并列值没有先后顺序。先按披露日分组，再看上一个和下一个披露日。
, versions AS (
    SELECT *,
           min(filed) OVER (series GROUPS BETWEEN 1 FOLLOWING AND 1 FOLLOWING) AS next_filed,
           min(amount) OVER previous_day AS previous_min,
           max(amount) OVER previous_day AS previous_max,
           count(DISTINCT amount) OVER (
               PARTITION BY cik, taxonomy, concept, unit, period_start, period_end, filed
           ) > 1 AS conflict
    FROM facts
    WINDOW series AS (
        PARTITION BY cik, taxonomy, concept, unit, period_start, period_end
        ORDER BY filed
    ), previous_day AS (series GROUPS BETWEEN 1 PRECEDING AND 1 PRECEDING)
)
SELECT d.as_of, v.* EXCLUDE (next_filed, previous_min, previous_max),
       dense_rank() OVER (
           PARTITION BY as_of, cik, taxonomy, concept, unit, period_start, period_end
           ORDER BY filed DESC
       ) AS vintage,
       CASE
           WHEN conflict THEN 'conflict'
           WHEN previous_min IS NULL THEN 'first'
           WHEN previous_min <> previous_max THEN 'prior_conflict'
           WHEN amount = previous_min THEN 'repeated'
           ELSE 'changed'
       END AS change_type,
       amount::DOUBLE AS value
FROM days d JOIN versions v
  ON (d.as_of IS NULL OR v.filed < d.as_of)
 -- 下一次披露当天开盘仍使用旧值，不把未来披露日暴露给调用方。
 AND ($history OR v.next_filed IS NULL OR d.as_of <= v.next_filed)
ORDER BY as_of, cik, period_end, period_start, taxonomy, concept, unit, filed, accn, tag, amount
