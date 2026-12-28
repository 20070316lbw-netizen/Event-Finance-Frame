-- 三类查询共用同一个入库截止时间。交易日的披露限制在后续查询中应用。
WITH companies AS (
    SELECT DISTINCT unnest($ids::VARCHAR[]) AS cik
), days AS (
    SELECT DISTINCT unnest($days::DATE[]) AS as_of
), names AS (
    SELECT unnest($tags::VARCHAR[]) AS original,
           unnest($labels::VARCHAR[]) AS canonical
), facts AS (
    SELECT f.*, coalesce(n.canonical, f.tag) AS concept
    FROM sec_facts f
    JOIN companies USING (cik)
    LEFT JOIN names n ON f.tag = n.original
    WHERE loaded_at <= $cut
      AND ($ending IS NULL OR period_end = $ending)
      AND (coalesce(n.canonical, f.tag) IN (SELECT unnest($concepts::VARCHAR[]))
           OR len($concepts) = 0)
      AND ($accn IS NULL OR accn = $accn)
      AND (filed < (SELECT max(as_of) FROM days)
           OR (SELECT max(as_of) FROM days) IS NULL)
)
