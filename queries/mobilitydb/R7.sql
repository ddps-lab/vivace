WITH previous AS (
      SELECT partkey, suppkey, supplycost_cents, lower(period) AS app_start, upper(period) AS app_end,
         lag(lower(period)) OVER w AS prev_start, lag(upper(period)) OVER w AS prev_end,
         lag(supplycost_cents) OVER w AS prev_cost
      FROM r7_sample
      WINDOW w AS (PARTITION BY partkey,suppkey ORDER BY upper(period))
    )
    SELECT partkey, suppkey, supplycost_cents,
           (extract(epoch FROM app_start)*1000000)::bigint,
           (extract(epoch FROM app_end)*1000000)::bigint,
           (extract(epoch FROM prev_start)*1000000)::bigint,
           (extract(epoch FROM prev_end)*1000000)::bigint,prev_cost
    FROM previous WHERE supplycost_cents*40>prev_cost*43
    ORDER BY app_end,prev_end DESC;
