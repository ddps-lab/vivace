select count(distinct o.orderkey) from o_sample o join c_sample c on c.custkey = o.custkey and o.period && c.period
                      where o.status = 'O' and o.p > 1000 and c.b < 500000 and (o.period * c.period) && tstzspan('[2000-01-01 00:00:00+00, 2010-01-01 00:00:00+00)');
