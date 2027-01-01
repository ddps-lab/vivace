with r as (select lower((o.period * c.period) * tstzspan('[2000-01-01 00:00:00+00, 2010-01-01 00:00:00+00)')) as s, upper((o.period * c.period) * tstzspan('[2000-01-01 00:00:00+00, 2010-01-01 00:00:00+00)')) as e, o.p
                             from o_sample o join c_sample c on c.custkey = o.custkey and o.period && c.period
                             where o.status = 'O' and c.b < 10000 and o.period && tstzspan('[2000-01-01 00:00:00+00, 2010-01-01 00:00:00+00)') and c.period && tstzspan('[2000-01-01 00:00:00+00, 2010-01-01 00:00:00+00)') and (o.period * c.period) && tstzspan('[2000-01-01 00:00:00+00, 2010-01-01 00:00:00+00)')),
                       ev as (select s as t, p as d from r union all select e, -p from r),
                       a as (select t, sum(d) as d from ev group by t),
                       n as (select t, sum(d) over (order by t) as n from a)
                  select max(n)::numeric(30,0) from n where t < timestamptz '2010-01-01 00:00:00+00';
