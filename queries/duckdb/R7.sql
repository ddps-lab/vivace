SELECT n.partkey, n.suppkey, n.supplycost_cents, n.app_start, n.app_end,
       p.app_start AS previous_app_start, p.app_end AS previous_app_end,
       p.supplycost_cents AS previous_supplycost_cents
FROM partsupp_supplycost_app_state n, partsupp_supplycost_app_state p
WHERE n.suppkey = p.suppkey AND n.partkey = p.partkey
  AND n.app_end > p.app_end
  AND p.app_end = (SELECT max(q.app_end) FROM partsupp_supplycost_app_state q
                  WHERE q.suppkey = n.suppkey AND q.partkey = n.partkey
                    AND n.app_end > q.app_end)
  AND n.supplycost_cents * 40 > p.supplycost_cents * 43
ORDER BY n.app_end, p.app_end DESC