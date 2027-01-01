with r as (select lower(period * tstzspan('[2000-01-01 00:00:00+00, 2010-01-01 00:00:00+00)')) as s, upper(period * tstzspan('[2000-01-01 00:00:00+00, 2010-01-01 00:00:00+00)')) as e from o_sample where period && tstzspan('[2000-01-01 00:00:00+00, 2010-01-01 00:00:00+00)')),
                        ev as (select s as t, 1::bigint as d from r union all select e, -1::bigint from r),
                        a as (select t, sum(d) as d from ev group by t),
                        n as (select t, sum(d) over (order by t) as n from a)
                   select max(n)::numeric(30,0) from n where t < timestamptz '2010-01-01 00:00:00+00';
