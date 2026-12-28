INSERT INTO sec_facts
WITH observations AS (
    SELECT
        taxonomy.key AS taxonomy,
        concept.key AS tag,
        units.key AS unit,
        unnest(units.value::JSON[]) AS item
    FROM json_each($facts::JSON) AS taxonomy,
         LATERAL json_each(taxonomy.value) AS concept,
         LATERAL json_each(concept.value -> 'units') AS units
), fresh AS (
    SELECT
        $cik AS cik, taxonomy, tag, unit,
        (item ->> 'start')::DATE AS period_start,
        (item ->> 'end')::DATE AS period_end,
        (item ->> 'filed')::DATE AS filed,
        item ->> 'accn' AS accn,
        item ->> 'form' AS form,
        item ->> 'val' AS amount
    FROM observations
    WHERE (item ->> 'form') IN (SELECT unnest($forms))
    EXCEPT
    SELECT cik, taxonomy, tag, unit, period_start, period_end, filed, accn, form, amount
    FROM sec_facts WHERE cik = $cik
)
SELECT fresh.*, $loaded, $source, $company FROM fresh;
