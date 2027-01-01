select partkey || '|' || suppkey as k, max(availqty) - min(availqty) as delta
                  from ps_sample where period && tstzspan('[2000-01-01 00:00:00+00, 2010-01-01 00:00:00+00)')
                  group by partkey, suppkey having max(availqty) > min(availqty)
                  order by delta, (partkey::text || '|' || suppkey::text) collate "C" limit 10;
