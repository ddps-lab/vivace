with f as (select distinct orderkey from o_sample where status = 'F' and period && tstzspan('[2000-01-01 00:00:00+00, 2010-01-01 00:00:00+00)'))
                  select sum((extract(epoch from duration(o.period * tstzspan('[2000-01-01 00:00:00+00, 2010-01-01 00:00:00+00)'))) * 1000000)::numeric(30,0))::numeric(30,0) as duration_us,
                         count(distinct o.orderkey) as order_count
                  from o_sample o join f on f.orderkey = o.orderkey
                  where o.status = 'O' and o.period && tstzspan('[2000-01-01 00:00:00+00, 2010-01-01 00:00:00+00)');
