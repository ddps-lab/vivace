#!/usr/bin/env python3
"""TPC-BiH bitemporal history generator, re-implemented from the published rules.

* W03  Kaufmann, Fischer, May, Tonder, Kossmann, "Benchmarking Databases with
       History Support", ETH Zurich technical report 2013
       (doi:10.3929/ethz-a-009994978), Appendix A: version-1 initialization
       and the nine update scenarios.
* W06  Kaufmann, Fischer, May, Kossmann, EDBT 2014 industrial track: Table 1
       scenario probabilities, Table 2 operations per table at m=1, Section 4.1
       (m = 1.0 means one million update scenarios; the generator keeps all
       application-time versions of a key).

Data model: every table except NATION/REGION is system-versioned. A version row
carries [sys_time_start, sys_time_end) in microseconds and its application
time columns at day granularity. CUSTOMER (visible time) and PARTSUPP
(validity time) may hold several application-time versions per key at one
system time: an address move or a price change updates the portion
[begin, infinity) the way SQL:2011 UPDATE ... FOR PORTION OF does, and an
update without a portion (balance, stock) rewrites every current version of the
key. Rows created and closed inside one scenario (one transaction) have an
empty system period and are dropped on export.
"""
import argparse
import array
import collections
import hashlib
import heapq
import json
import os
import pathlib
import random
import sys
import time
from datetime import date
from itertools import repeat

from compact_storage import AppendColumn, DenseISet, Ranges, static_columns, vector

import duckdb
import numpy as np
import pyarrow as pa

DAY_US = 86_400 * 1_000_000
EPOCH = date(1970, 1, 1)


def day_of(d):
    return (d - EPOCH).days


T0_DAY = day_of(date(2000, 1, 1))
TEND_DAY = day_of(date(2009, 12, 31))
T0 = T0_DAY * DAY_US
SPAN = (TEND_DAY - T0_DAY) * DAY_US
INF_DAY = day_of(date(9999, 12, 31))
INF_US = INF_DAY * DAY_US

O, P, F, GONE = 0, 1, 2, -1
STATUS_CHAR = "OPF"

SCENARIOS = ["new_order", "cancel_order", "deliver_order", "receive_payment", "update_stock",
             "delay_availability", "change_price", "update_supplier", "manipulate_order"]
PROBABILITIES = {
    # EDBT 2014 Table 1. Sums to 1.009; normalized.
    "edbt2014": [0.30, 0.05, 0.25, 0.20, 0.05, 0.05, 0.05, 0.049, 0.01],
    # Technical report Appendix A. Sums to 0.91; the remaining 0.09 is an idle step.
    "techreport2013": [0.30, 0.01, 0.20, 0.20, 0.05, 0.05, 0.05, 0.049, 0.001],
}

SEGMENTS = ["AUTOMOBILE", "BUILDING", "FURNITURE", "HOUSEHOLD", "MACHINERY"]
PRIORITIES = ["1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW"]
INSTRUCTS = ["DELIVER IN PERSON", "COLLECT COD", "NONE", "TAKE BACK RETURN"]
MODES = ["REG AIR", "AIR", "RAIL", "SHIP", "TRUCK", "MAIL", "FOB"]


class ISet:
    """Set with O(1) add, discard and uniform sampling."""
    __slots__ = ("items", "pos")

    def __init__(self, items=()):
        self.items = list(items)
        self.pos = {x: i for i, x in enumerate(self.items)}

    def add(self, x):
        if x not in self.pos:
            self.pos[x] = len(self.items)
            self.items.append(x)

    def discard(self, x):
        i = self.pos.pop(x, None)
        if i is not None:
            last = self.items.pop()
            if i < len(self.items):
                self.items[i] = last
                self.pos[last] = i

    def __len__(self):
        return len(self.items)

    def __contains__(self, x):
        return x in self.pos


class Log:
    """Append-only columnar version log."""

    def __init__(self, spec, disk_directory=None, page_cache=None):
        self.spec = spec
        self.page_cache = page_cache
        immutable = spec[0][0] in ('oid', 'lid', 'pid', 'sid')
        for name, code in spec:
            if page_cache is not None:
                from paged_storage import PagedColumn
                column = PagedColumn(disk_directory, code, page_cache)
            else:
                column = AppendColumn(disk_directory, code) if disk_directory and (name in ('ss', spec[0][0]) or (immutable and name != 'se')) else array.array(code)
            setattr(self, name, column)

    def __len__(self):
        return len(getattr(self, self.spec[0][0]))

    def arrow(self):
        if self.page_cache is not None:
            self.page_cache.flush(release=True)
            schema = pa.schema([(name, pa.from_numpy_dtype({"q":np.int64,"i":np.int32,"b":np.int8}[code]))
                                for name,code in self.spec])
            def batches():
                for start in range(0,len(self),131072):
                    count=min(131072,len(self)-start)
                    yield pa.record_batch([getattr(self,name).read_numpy(start,count)
                                           for name,_ in self.spec],schema=schema)
            return pa.RecordBatchReader.from_batches(schema,batches())
        cols = {}
        for name, code in self.spec:
            column = getattr(self, name)
            cols[name] = column.numpy() if isinstance(column, AppendColumn) else np.frombuffer(column, dtype={"q": np.int64, "i": np.int32, "b": np.int8}[code])
        return pa.table(cols)


class Generator:
    def __init__(self, h, m, seed, opt, threads, memory_limit):
        self.h, self.m, self.seed, self.opt = h, m, seed, opt
        self.rng = random.Random(seed)
        self.counts = collections.Counter()
        self.scenario_runs = collections.Counter()
        self.scenario_noops = collections.Counter()
        self.now = T0
        self.today = T0_DAY
        self.compact = getattr(opt, 'compact', False)
        self.disk_directory = opt.out / '.compact' if self.compact else None
        if self.compact:
            self.disk_directory.mkdir(parents=True, exist_ok=True)
        self.vector = vector if self.compact else lambda values, code='q': values.tolist() if isinstance(values, np.ndarray) else list(values)
        self.make_set = DenseISet if self.compact else ISet
        self.page_cache = None
        if getattr(opt, 'bounded_logs', False):
            if not self.compact: raise ValueError('--bounded-logs requires --compact')
            from paged_storage import PageCache
            self.page_cache = PageCache()
        self.make_log = lambda spec: Log(spec, self.disk_directory, self.page_cache)
        self.con = duckdb.connect(str(self.disk_directory / 'base.duckdb') if self.compact else ':memory:')
        self.con.execute(f"SET threads={threads}; SET memory_limit='{memory_limit}'; "
                         "SET preserve_insertion_order=false")
        self.timings = {}

    # ------------------------------------------------------------------ version 1
    def load_version1(self):
        t = time.time()
        con = self.con
        try:
            con.execute("LOAD tpch")
        except duckdb.Error as error:
            raise RuntimeError("Install DuckDB's tpch extension as described in queries/README.md.") from error
        con.execute(f"CALL dbgen(sf={self.h})")
        self.timings["dbgen_s"] = time.time() - t
        t = time.time()
        D = lambda c: f"date_diff('day', DATE '1970-01-01', {c})"
        C = lambda c: f"CAST(round({c} * 100) AS BIGINT)"
        # Appendix A.1 application times, computed on the dbgen output.
        con.execute(f"""CREATE TABLE li0 AS
            SELECT row_number() OVER (ORDER BY l_orderkey, l_linenumber) - 1 AS lid, *,
                   {D('least(l_shipdate, l_commitdate, l_receiptdate)')} AS a_begin,
                   {D('greatest(l_shipdate, l_commitdate, l_receiptdate)')} AS a_end
            FROM lineitem""")
        con.execute(f"""CREATE TABLE ord0 AS
            SELECT row_number() OVER (ORDER BY o.o_orderkey) - 1 AS oid, o.*,
                   least({D('o.o_orderdate')}, l.b) AS a_begin, l.e AS a_end
            FROM orders o JOIN (SELECT l_orderkey, min(a_begin) b, max(a_end) e FROM li0 GROUP BY 1) l
              ON l.l_orderkey = o.o_orderkey""")
        con.execute(f"""CREATE TABLE cust0 AS
            SELECT c.*, coalesce(v.b, {INF_DAY}) AS v_begin
            FROM customer c LEFT JOIN (SELECT o_custkey, min(a_begin) b FROM ord0 GROUP BY 1) v
              ON v.o_custkey = c.c_custkey ORDER BY c.c_custkey""")
        con.execute(f"""CREATE TABLE part0 AS
            SELECT p.*, coalesce(a.b, {INF_DAY}) AS a_begin
            FROM part p LEFT JOIN (SELECT l_partkey, min(a_begin) b FROM li0 GROUP BY 1) a
              ON a.l_partkey = p.p_partkey ORDER BY p.p_partkey""")
        con.execute("""CREATE TABLE ps0 AS
            SELECT row_number() OVER (ORDER BY ps_partkey, ps_suppkey) - 1 AS psid, ps.*
            FROM partsupp ps""")

        cust = con.execute(f"SELECT c_custkey, {C('c_acctbal')}, c_nationkey, v_begin FROM cust0 "
                           "ORDER BY c_custkey").fetchnumpy()
        assert (cust["c_custkey"] == np.arange(1, len(cust["c_custkey"]) + 1)).all()
        self.C0 = len(cust["c_custkey"])
        self.cust_bal = self.vector(cust[list(cust)[1]])
        cust_nation = self.vector(cust["c_nationkey"], "b")
        cust_vbegin = self.vector(cust["v_begin"], "i")

        part = con.execute(f"SELECT p_partkey, {C('p_retailprice')}, a_begin FROM part0 "
                           "ORDER BY p_partkey").fetchnumpy()
        assert (part["p_partkey"] == np.arange(1, len(part["p_partkey"]) + 1)).all()
        self.P0 = len(part["p_partkey"])
        self.retail = self.vector(part[list(part)[1]])
        self.part_ab = self.vector(part["a_begin"], "i")
        self.orderable_parts = self.vector((p for p in range(self.P0) if self.part_ab[p] < INF_DAY), "i")

        ps = con.execute(f"SELECT psid, ps_partkey, ps_suppkey, ps_availqty, {C('ps_supplycost')} FROM ps0 "
                         "ORDER BY psid").fetchnumpy()
        self.PS0 = len(ps["psid"])
        ps_part = self.vector(ps["ps_partkey"] - 1, "i")
        self.ps_supp = self.vector(ps["ps_suppkey"] - 1, "i")
        self.ps_qty = self.vector(ps["ps_availqty"], "i")
        ps_cost = self.vector(ps[list(ps)[4]])
        self.ps_of_part = [[] for _ in range(self.P0)]
        for i, p in enumerate(ps_part):
            self.ps_of_part[p].append(i)
        self.ps_part = ps_part
        ps_index = {(p, s): i for i, (p, s) in enumerate(zip(ps_part, self.ps_supp))}

        supp = con.execute(f"SELECT s_suppkey, {C('s_acctbal')} FROM supplier ORDER BY s_suppkey").fetchnumpy()
        self.S0 = len(supp["s_suppkey"])
        self.supp_bal = self.vector(supp[list(supp)[1]])

        orders = con.execute(f"""SELECT oid, o_orderkey, o_custkey, o_orderstatus, {C('o_totalprice')} AS price,
                a_begin, a_end FROM ord0 ORDER BY oid""").fetchnumpy()
        self.O0 = len(orders["oid"])
        self.okey = self.vector(orders["o_orderkey"])
        self.ocust = self.vector(orders["o_custkey"] - 1, "i")
        self.ostatus = self.vector((STATUS_CHAR.index(s) for s in orders["o_orderstatus"]), "b")
        self.oprice = self.vector(orders["price"])
        a_begin = orders["a_begin"].astype(np.int64)
        a_end = orders["a_end"].astype(np.int64)
        # receivable_begin := uniform(active_begin, active_end);
        # receivable_end := uniform(receivable_begin, active_end).
        nrng = np.random.default_rng(self.seed)
        r_begin = a_begin + (nrng.random(self.O0) * (a_end - a_begin + 1)).astype(np.int64)
        r_end = r_begin + (nrng.random(self.O0) * (a_end - r_begin + 1)).astype(np.int64)
        self.oab = self.vector(a_begin, "i")
        self.oae = self.vector(a_end, "i")
        self.orb = self.vector(r_begin, "i")
        self.ore = self.vector(r_end, "i")
        con.register("recv_arrow", pa.table({"oid": np.arange(self.O0, dtype=np.int64),
                                             "r_begin": r_begin, "r_end": r_end}))
        con.execute("CREATE TABLE recv0 AS SELECT * FROM recv_arrow")
        con.unregister("recv_arrow")

        li = con.execute(f"""SELECT lid, l_orderkey, l_partkey, l_suppkey, CAST(l_quantity AS INTEGER) q,
                {C('l_extendedprice')} AS ext, l_linestatus, a_begin, a_end FROM li0 ORDER BY lid""").fetchnumpy()
        self.L0 = len(li["lid"])
        self.lpart = self.vector(li["l_partkey"] - 1, "i")
        self.lps = self.vector((ps_index[(p, s)] for p, s in zip(self.lpart, li["l_suppkey"] - 1)), "i")
        self.lqty = self.vector(li["q"], "i")
        self.lext = self.vector(li["ext"])
        self.lstatus = self.vector((STATUS_CHAR.index(s) for s in li["l_linestatus"]), "b")
        self.lae = self.vector(li["a_end"], "i")
        # lineitems of each order: version-1 lids are contiguous per order
        okeys = li["l_orderkey"]
        starts = np.flatnonzero(np.r_[True, okeys[1:] != okeys[:-1]])
        ends = np.r_[starts[1:], len(okeys)]
        assert len(starts) == self.O0 and (okeys[starts] == orders["o_orderkey"]).all()
        self.olines = Ranges(starts, ends) if self.compact else [list(range(a, b)) for a, b in zip(starts.tolist(), ends.tolist())]
        self.timings["version1_load_s"] = time.time() - t

        t = time.time()
        if self.page_cache is not None:
            # These arrays have already been copied into live state. The log
            # initializer does not use its legacy la_end argument.
            del li, orders, cust, part, ps, supp, ps_index, okeys, starts, ends, r_begin, r_end
            import gc, ctypes
            gc.collect(); ctypes.CDLL(None).malloc_trim(0)
            self.init_logs(cust_nation, cust_vbegin, ps_cost, a_begin, a_end, None)
        else:
            self.init_logs(cust_nation, cust_vbegin, ps_cost, a_begin, a_end, li["a_end"])
        self.init_sets()
        self.timings["version1_state_s"] = time.time() - t

    def init_logs(self, cust_nation, cust_vbegin, ps_cost, oa_begin, oa_end, la_end):
        now = T0
        self.cust_log = self.make_log([("cid", "q"), ("ss", "q"), ("se", "q"), ("vb", "i"), ("ve", "i"),
                             ("nation", "b"), ("addr", "i"), ("bal", "q")])
        L = self.cust_log
        n = self.C0
        L.cid.extend(range(n)); L.ss.extend(repeat(now, n)); L.se.extend(repeat(INF_US, n))
        L.vb.extend(cust_vbegin); L.ve.extend(repeat(INF_DAY, n))
        L.nation.extend(cust_nation); L.addr.extend(repeat(0, n)); L.bal.extend(self.cust_bal)
        from compact_live import CurrentRows
        self.cust_rows = CurrentRows(n) if self.page_cache is not None else [[i] for i in range(n)]
        self.cust_addr = self.vector(repeat(0, n), "i")
        self.cust_new_static = self.vector((), "b")  # (segment idx) for customers created by the generator

        self.ord_log = self.make_log([("oid", "q"), ("ss", "q"), ("se", "q"), ("status", "b"), ("price", "q"),
                            ("aend", "i"), ("rend", "i")])
        L = self.ord_log
        n = self.O0
        L.oid.extend(range(n)); L.ss.extend(repeat(now, n)); L.se.extend(repeat(INF_US, n))
        L.status.extend(self.ostatus); L.price.extend(self.oprice)
        L.aend.extend(self.oae); L.rend.extend(self.ore)
        self.ord_row = self.vector(range(n), "i")
        self.ord_new_static = static_columns(self.disk_directory) if self.compact else collections.defaultdict(list)

        self.li_log = self.make_log([("lid", "q"), ("ss", "q"), ("se", "q"), ("status", "b"), ("ext", "q"), ("aend", "i")])
        L = self.li_log
        n = self.L0
        L.lid.extend(range(n)); L.ss.extend(repeat(now, n)); L.se.extend(repeat(INF_US, n))
        L.status.extend(self.lstatus); L.ext.extend(self.lext); L.aend.extend(self.lae)
        self.li_row = self.vector(range(n), "i")
        self.li_new_static = static_columns(self.disk_directory) if self.compact else collections.defaultdict(list)

        self.part_log = self.make_log([("pid", "q"), ("ss", "q"), ("se", "q"), ("ab", "i")])
        L = self.part_log
        n = self.P0
        L.pid.extend(range(n)); L.ss.extend(repeat(now, n)); L.se.extend(repeat(INF_US, n)); L.ab.extend(self.part_ab)
        self.part_row = self.vector(range(n), "i")

        self.ps_log = self.make_log([("psid", "q"), ("ss", "q"), ("se", "q"), ("qty", "i"), ("cost", "q"),
                           ("vb", "i"), ("ve", "i")])
        L = self.ps_log
        n = self.PS0
        L.psid.extend(range(n)); L.ss.extend(repeat(now, n)); L.se.extend(repeat(INF_US, n))
        L.qty.extend(self.ps_qty); L.cost.extend(ps_cost)
        L.vb.extend(self.part_ab[p] for p in self.ps_part); L.ve.extend(repeat(INF_DAY, n))
        self.ps_rows = CurrentRows(n) if self.page_cache is not None else [[i] for i in range(n)]

        self.supp_log = self.make_log([("sid", "q"), ("ss", "q"), ("se", "q"), ("bal", "q")])
        L = self.supp_log
        n = self.S0
        L.sid.extend(range(n)); L.ss.extend(repeat(now, n)); L.se.extend(repeat(INF_US, n)); L.bal.extend(self.supp_bal)
        self.supp_row = self.vector(range(n), "i")

    def init_sets(self):
        self.open_orders = self.make_set()     # status O or P (Cancel Order)
        self.p_orders = self.make_set()        # status P (Deliver Order)
        self.deliverable_o = self.make_set()   # status O and ACCTBAL - TOTALPRICE >= 0 (Deliver Order)
        self.payable = self.make_set()         # status O, receivable condition, ACCTBAL - TOTALPRICE < 0
        self.f_orders = self.make_set()        # status F (Manipulate Order Data)
        from compact_live import DenseSets
        self.cust_open_o = DenseSets() if self.page_cache is not None else collections.defaultdict(set)
        self.activation = []          # (receivable_begin day, oid)
        self.expiry = []              # (receivable_end day + 1, oid), literal payment rule
        for o, s in enumerate(self.ostatus):
            if s == O:
                self.open_orders.add(o)
                self.cust_open_o[self.ocust[o]].add(o)
                self.reevaluate(o)
            elif s == P:
                self.open_orders.add(o)
                self.p_orders.add(o)
            else:
                self.f_orders.add(o)
        self.ps_open_lines = DenseSets() if self.page_cache is not None else collections.defaultdict(set)
        self.starved = self.make_set()         # open lineitems with AVAILQTY < QUANTITY (Update Stock)
        for l, s in enumerate(self.lstatus):
            if s == O:
                ps = self.lps[l]
                self.ps_open_lines[ps].add(l)
                if self.ps_qty[ps] < self.lqty[l]:
                    self.starved.add(l)

    # ------------------------------------------------------------------ rules
    def receivable_ok(self, o, mode):
        t = self.today
        if self.orb[o] > t:
            return False
        return mode == "started" or t <= self.ore[o]

    def reevaluate(self, o):
        """Membership of an O order in the Deliver and Payment candidate sets."""
        if self.cust_bal[self.ocust[o]] - self.oprice[o] >= 0:
            self.deliverable_o.add(o)
            self.payable.discard(o)
        else:
            self.deliverable_o.discard(o)
            if self.receivable_ok(o, self.opt.payment_receivable):
                self.payable.add(o)
            else:
                self.payable.discard(o)

    def reevaluate_customer(self, c):
        for o in self.cust_open_o.get(c, ()):
            self.reevaluate(o)

    def reevaluate_ps(self, ps):
        q = self.ps_qty[ps]
        for l in self.ps_open_lines.get(ps, ()):
            if q < self.lqty[l]:
                self.starved.add(l)
            else:
                self.starved.discard(l)

    def advance_day(self, day):
        self.today = day
        act = self.activation
        while act and act[0][0] <= day:
            _, o = heapq.heappop(act)
            if self.ostatus[o] == O:
                self.reevaluate(o)
        exp = self.expiry
        while exp and exp[0][0] <= day:
            _, o = heapq.heappop(exp)
            if self.ostatus[o] == O:
                self.reevaluate(o)

    def part_available(self, p):
        return self.part_ab[p] <= self.today

    def customer_visible(self, c):
        t = self.today
        L = self.cust_log
        for r in self.cust_rows[c]:
            if L.vb[r] <= t < L.ve[r]:
                return True
        return False

    def sample(self, s):
        return s.items[int(self.rng.random() * len(s.items))]

    def sample_where(self, s, ok, tries=64):
        """Uniform over {x in s : ok(x)}: rejection, then an exact scan."""
        items = s.items
        if not items:
            return None
        rnd = self.rng.random
        for _ in range(tries):
            x = items[int(rnd() * len(items))]
            if ok(x):
                return x
        good = [x for x in items if ok(x)]
        return good[int(rnd() * len(good))] if good else None

    # ------------------------------------------------------------------ version writes
    def cust_write(self, c, bal=None, portion=None):
        """bal: non-temporal update of every current version.
        portion=(begin, nation, addr): UPDATE ... FOR PORTION OF visible_time FROM begin TO inf."""
        L, now = self.cust_log, self.now
        rows = self.cust_rows[c]
        new = []
        for r in rows:
            vb, ve = L.vb[r], L.ve[r]
            if portion is not None and ve <= portion[0]:
                new.append(r)
                continue
            L.se[r] = now
            nb = bal if bal is not None else L.bal[r]
            if portion is None:
                new.append(self._cust_append(c, vb, ve, L.nation[r], L.addr[r], nb))
                continue
            b, nation, addr = portion
            if vb < b:
                new.append(self._cust_append(c, vb, b, L.nation[r], L.addr[r], nb))
                vb = b
            new.append(self._cust_append(c, vb, ve, nation, addr, nb))
        self.cust_rows[c] = new

    def _cust_append(self, c, vb, ve, nation, addr, bal):
        L = self.cust_log
        L.cid.append(c); L.ss.append(self.now); L.se.append(INF_US)
        L.vb.append(vb); L.ve.append(ve); L.nation.append(nation); L.addr.append(addr); L.bal.append(bal)
        return len(L.cid) - 1

    def ord_write(self, o):
        L = self.ord_log
        L.se[self.ord_row[o]] = self.now
        L.oid.append(o); L.ss.append(self.now); L.se.append(INF_US)
        L.status.append(self.ostatus[o]); L.price.append(self.oprice[o])
        L.aend.append(self.oae[o]); L.rend.append(self.ore[o])
        self.ord_row[o] = len(L.oid) - 1

    def li_write(self, l):
        L = self.li_log
        L.se[self.li_row[l]] = self.now
        L.lid.append(l); L.ss.append(self.now); L.se.append(INF_US)
        L.status.append(self.lstatus[l]); L.ext.append(self.lext[l]); L.aend.append(self.lae[l])
        self.li_row[l] = len(L.lid) - 1

    def ps_write(self, ps, qty=None, portion=None):
        """qty: non-temporal update of every current version.
        portion=(begin, delta): FOR PORTION OF validity_time FROM begin TO inf,
        SET supplycost = abs(supplycost + delta)."""
        L, now = self.ps_log, self.now
        new = []
        for r in self.ps_rows[ps]:
            vb, ve = L.vb[r], L.ve[r]
            if portion is not None and ve <= portion[0]:
                new.append(r)
                continue
            L.se[r] = now
            q = qty if qty is not None else L.qty[r]
            cost = L.cost[r]
            if portion is None:
                new.append(self._ps_append(ps, vb, ve, q, cost))
                continue
            b, delta = portion
            if vb < b:
                new.append(self._ps_append(ps, vb, b, q, cost))
                vb = b
            new.append(self._ps_append(ps, vb, ve, q, abs(cost + delta)))
        self.ps_rows[ps] = new

    def _ps_append(self, ps, vb, ve, qty, cost):
        L = self.ps_log
        L.psid.append(ps); L.ss.append(self.now); L.se.append(INF_US)
        L.qty.append(qty); L.cost.append(cost); L.vb.append(vb); L.ve.append(ve)
        return len(L.psid) - 1

    def close_row(self, log, r):
        log.se[r] = self.now

    # ------------------------------------------------------------------ scenarios
    def new_order(self):
        rng, today, cnt = self.rng, self.today, self.counts
        if rng.random() < 0.5:
            # 1. existing customer visible from CUSTOMER
            ncust = len(self.cust_bal)
            c = None
            for _ in range(1000):
                x = int(rng.random() * ncust)
                if self.customer_visible(x):
                    c = x
                    break
            if c is None:
                vis = [x for x in range(ncust) if self.customer_visible(x)]
                c = vis[int(rng.random() * len(vis))]
            if rng.random() < 0.5:
                # a) customer moved: new visibility from today + uniform(1, 30) days
                vb = today + rng.randint(1, 30)
                self.cust_addr[c] += 1
                self.cust_write(c, portion=(vb, rng.randint(0, 24), self.cust_addr[c]))
                cnt["CUSTOMER", "update_address"] += 1
        else:
            # 2. new customer, ACCTBAL := 0, visible [today, inf)
            c = len(self.cust_bal)
            self.cust_bal.append(0)
            self.cust_addr.append(0)
            self.cust_rows.append([self._cust_append(c, today, INF_DAY, rng.randint(0, 24), 0, 0)])
            self.cust_new_static.append(rng.randint(0, 4))
            cnt["CUSTOMER", "insert"] += 1
        # order: ORDERSTATUS 'O', ACTIVE [today, inf), RECEIVABLE [today + uniform(1, 14), inf)
        o = len(self.ostatus)
        okey = self.next_orderkey
        self.next_orderkey += 1
        self.okey.append(okey)
        self.ocust.append(c)
        self.ostatus.append(O)
        self.oab.append(today); self.oae.append(INF_DAY)
        rb = today + rng.randint(1, 14)
        self.orb.append(rb); self.ore.append(INF_DAY)
        lines = []
        total = 0
        st = self.li_new_static
        for ln in range(1, rng.randint(1, 7) + 1):
            p = self.orderable_parts[int(rng.random() * len(self.orderable_parts))]
            ps = self.ps_of_part[p][int(rng.random() * len(self.ps_of_part[p]))]
            q = rng.randint(1, 50)
            ext = q * self.retail[p]
            disc = rng.randint(0, 10)
            tax = rng.randint(0, 8)
            total += (ext * (100 + tax) * (100 - disc) + 5000) // 10000
            ship = today + rng.randint(1, 121)
            l = len(self.lstatus)
            self.lpart.append(p); self.lps.append(ps); self.lqty.append(q); self.lext.append(ext)
            self.lstatus.append(O); self.lae.append(INF_DAY)
            L = self.li_log
            L.lid.append(l); L.ss.append(self.now); L.se.append(INF_US)
            L.status.append(O); L.ext.append(ext); L.aend.append(INF_DAY)
            self.li_row.append(len(L.lid) - 1)
            for k, v in (("lid", l), ("orderkey", okey), ("partkey", p + 1), ("suppkey", self.ps_supp[ps] + 1),
                         ("linenumber", ln), ("quantity", q), ("discount", disc), ("tax", tax),
                         ("shipdate", ship), ("commitdate", today + rng.randint(30, 90)),
                         ("receiptdate", ship + rng.randint(1, 30)), ("instruct", rng.randint(0, 3)),
                         ("mode", rng.randint(0, 6)), ("a_begin", today)):
                st[k].append(v)
            self.ps_open_lines[ps].add(l)
            if self.ps_qty[ps] < q:
                self.starved.add(l)
            lines.append(l)
            cnt["LINEITEM", "insert"] += 1
        self.oprice.append(total)
        self.olines.append(lines)
        L = self.ord_log
        L.oid.append(o); L.ss.append(self.now); L.se.append(INF_US)
        L.status.append(O); L.price.append(total); L.aend.append(INF_DAY); L.rend.append(INF_DAY)
        self.ord_row.append(len(L.oid) - 1)
        so = self.ord_new_static
        for k, v in (("oid", o), ("orderkey", okey), ("custkey", c + 1), ("orderdate", today),
                     ("priority", rng.randint(0, 4)), ("clerk", rng.randint(1, max(1, int(1000 * self.h)))),
                     ("a_begin", today), ("r_begin", rb)):
            so[k].append(v)
        cnt["ORDERS", "insert"] += 1
        self.open_orders.add(o)
        self.cust_open_o[c].add(o)
        heapq.heappush(self.activation, (rb, o))
        self.reevaluate(o)
        return True

    def set_customer_balance(self, c, bal):
        self.cust_bal[c] = bal
        self.cust_write(c, bal=bal)
        self.counts["CUSTOMER", "update_balance"] += 1
        self.reevaluate_customer(c)

    def set_ps_qty(self, ps, qty):
        self.ps_qty[ps] = qty
        self.ps_write(ps, qty=qty)
        self.counts["PARTSUPP", "update_availqty"] += 1
        self.reevaluate_ps(ps)

    def leave_open_o(self, o):
        self.cust_open_o[self.ocust[o]].discard(o)
        self.deliverable_o.discard(o)
        self.payable.discard(o)

    def cancel_order(self):
        if not self.open_orders:
            return False
        o = self.sample(self.open_orders)
        c = self.ocust[o]
        if self.ostatus[o] == P:
            self.set_customer_balance(c, self.cust_bal[c] + self.oprice[o])
        for l in self.olines[o]:
            if self.lstatus[l] == GONE:
                continue
            delivered = self.lstatus[l] == F
            if delivered:
                ps = self.lps[l]
                self.set_ps_qty(ps, self.ps_qty[ps] + self.lqty[l])
            if delivered or self.opt.cancel_lineitems == "all":
                if self.lstatus[l] == O:
                    ps = self.lps[l]
                    self.ps_open_lines[ps].discard(l)
                    self.starved.discard(l)
                self.lstatus[l] = GONE
                self.close_row(self.li_log, self.li_row[l])
                self.counts["LINEITEM", "delete"] += 1
        if self.ostatus[o] == O:
            self.leave_open_o(o)
        self.open_orders.discard(o)
        self.p_orders.discard(o)
        self.ostatus[o] = GONE
        self.close_row(self.ord_log, self.ord_row[o])
        self.counts["ORDERS", "delete"] += 1
        return True

    def deliver_order(self):
        nd, np_ = len(self.deliverable_o), len(self.p_orders)
        if nd + np_ == 0:
            return False
        i = int(self.rng.random() * (nd + np_))
        o = self.deliverable_o.items[i] if i < nd else self.p_orders.items[i - nd]
        today, cnt = self.today, self.counts
        if self.ostatus[o] == O:
            c = self.ocust[o]
            self.leave_open_o(o)
            self.ostatus[o] = P
            self.open_orders.add(o)
            self.p_orders.add(o)
            self.set_customer_balance(c, self.cust_bal[c] - self.oprice[o])
            self.ord_write(o)
            cnt["ORDERS", "update_status_p"] += 1
        all_f = True
        for l in self.olines[o]:
            s = self.lstatus[l]
            if s == GONE:
                continue
            if s == O:
                ps = self.lps[l]
                if self.ps_qty[ps] - self.lqty[l] > 0 and self.part_available(self.lpart[l]):
                    self.ps_open_lines[ps].discard(l)
                    self.starved.discard(l)
                    self.set_ps_qty(ps, self.ps_qty[ps] - self.lqty[l])
                    self.lstatus[l] = F
                    self.lae[l] = today
                    self.li_write(l)
                    cnt["LINEITEM", "update_deliver"] += 1
                else:
                    all_f = False
        if all_f and self.receivable_ok(o, self.opt.closing_receivable):
            self.oae[o] = today
            if self.ore[o] >= INF_DAY:
                self.ore[o] = today
            self.close_to_f(o)
            self.ord_write(o)
            cnt["ORDERS", "update_close"] += 1
        elif self.opt.f_assignment == "unconditional":
            self.close_to_f(o)
            self.ord_write(o)
            cnt["ORDERS", "update_status_f"] += 1
        return True

    def close_to_f(self, o):
        self.ostatus[o] = F
        self.open_orders.discard(o)
        self.p_orders.discard(o)
        self.f_orders.add(o)

    def receive_payment(self):
        if not self.payable:
            return False
        o = self.sample(self.payable)
        c = self.ocust[o]
        self.ore[o] = self.today
        self.ord_write(o)
        self.counts["ORDERS", "update_payment"] += 1
        if self.opt.payment_receivable == "literal":
            heapq.heappush(self.expiry, (self.today + 1, o))
        self.set_customer_balance(c, self.cust_bal[c] + self.oprice[o])
        return True

    def update_stock(self):
        l = self.sample_where(self.starved, lambda x: self.part_available(self.lpart[x]))
        if l is None:
            return False
        ps = self.lps[l]
        self.set_ps_qty(ps, self.ps_qty[ps] + 2 * self.lqty[l])
        return True

    def delay_availability(self):
        p = int(self.rng.random() * self.P0)
        self.part_ab[p] = self.today + self.rng.randint(1, 14)
        L = self.part_log
        L.se[self.part_row[p]] = self.now
        L.pid.append(p); L.ss.append(self.now); L.se.append(INF_US); L.ab.append(self.part_ab[p])
        self.part_row[p] = len(L.pid) - 1
        self.counts["PART", "update_availability"] += 1
        return True

    def change_price(self):
        ps = int(self.rng.random() * self.PS0)
        vb = self.today + round(self.rng.gauss(-15, 30))
        self.ps_write(ps, portion=(vb, self.rng.randint(-10000, 10000)))
        self.counts["PARTSUPP", "update_price"] += 1
        return True

    def update_supplier(self):
        s = int(self.rng.random() * self.S0)
        self.supp_bal[s] = abs(self.supp_bal[s] + self.rng.randint(-10000, 10000))
        L = self.supp_log
        L.se[self.supp_row[s]] = self.now
        L.sid.append(s); L.ss.append(self.now); L.se.append(INF_US); L.bal.append(self.supp_bal[s])
        self.supp_row[s] = len(L.sid) - 1
        self.counts["SUPPLIER", "update_balance"] += 1
        return True

    def manipulate_order(self):
        today = self.today
        o = self.sample_where(self.f_orders, lambda x: self.ore[x] < INF_DAY and today > self.ore[x] + 30)
        if o is None:
            return False
        total = 0
        for l in self.olines[o]:
            if self.lstatus[l] == GONE:
                continue
            self.lext[l] -= self.rng.randint(100, 1000)
            self.li_write(l)
            self.counts["LINEITEM", "update_manipulate"] += 1
            total += self.lext[l]
        self.oprice[o] = total
        self.ord_write(o)
        self.counts["ORDERS", "update_manipulate"] += 1
        return True

    # ------------------------------------------------------------------ run
    def run(self, progress_every):
        steps = int(round(1_000_000 * self.m))
        self.steps = steps
        probs = PROBABILITIES[self.opt.probabilities]
        total = sum(probs)
        if total > 1:
            weights = [p / total for p in probs] + [0.0]
        else:
            weights = probs + [1.0 - total]
        nrng = np.random.default_rng([self.seed, 1])
        seq = nrng.choice(len(weights), size=steps, p=weights).astype(np.int8)
        handlers = [getattr(self, s) for s in SCENARIOS] + [None]
        names = SCENARIOS + ["idle"]
        self.next_orderkey = max(self.okey) + 1
        t = time.time()
        last_day = self.today
        for k in range(steps):
            self.now = now = T0 + ((k + 1) * SPAN) // steps
            day = now // DAY_US
            if day != last_day:
                self.advance_day(day)
                last_day = day
            s = seq[k]
            h = handlers[s]
            if h is None:
                self.scenario_runs["idle"] += 1
            elif h():
                self.scenario_runs[names[s]] += 1
            else:
                self.scenario_noops[names[s]] += 1
            if progress_every and (k + 1) % progress_every == 0:
                el = time.time() - t
                print(f"  step {k + 1:,}/{steps:,}  {el:.0f}s  open={len(self.open_orders):,} "
                      f"P={len(self.p_orders):,} deliverableO={len(self.deliverable_o):,} "
                      f"payable={len(self.payable):,} starved={len(self.starved):,}", flush=True)
        self.timings["history_s"] = time.time() - t

    # ------------------------------------------------------------------ export
    def export(self, out):
        t = time.time()
        con = self.con
        out.mkdir(parents=True, exist_ok=True)
        for name, log in (("cust_v", self.cust_log), ("ord_v", self.ord_log), ("li_v", self.li_log),
                          ("part_v", self.part_log), ("ps_v", self.ps_log), ("supp_v", self.supp_log)):
            con.register(name, log.arrow())

        def static(name, columns, dtypes):
            data = {k: v.numpy() if isinstance(v, AppendColumn) else np.asarray(v, dtype=dtypes.get(k, np.int64)) for k, v in columns.items()}
            if not data or not len(next(iter(data.values()))):
                data = {k: np.zeros(0, dtype=dtypes.get(k, np.int64)) for k in columns} or {"x": np.zeros(0)}
            con.register(name, pa.table(data))

        lcols = ["lid", "orderkey", "partkey", "suppkey", "linenumber", "quantity", "discount", "tax", "shipdate",
                 "commitdate", "receiptdate", "instruct", "mode", "a_begin"]
        static("li_s1", {k: self.li_new_static.get(k, []) for k in lcols}, {})
        ocols = ["oid", "orderkey", "custkey", "orderdate", "priority", "clerk", "a_begin", "r_begin"]
        static("ord_s1", {k: self.ord_new_static.get(k, []) for k in ocols}, {})
        static("cust_s1", {"cid": np.arange(self.C0, self.C0 + len(self.cust_new_static)),
                           "segment": self.cust_new_static}, {})

        def lit_list(xs):
            return "[" + ", ".join("'" + x + "'" for x in xs) + "]"

        ts = "make_timestamp(v.ss)"
        te = "make_timestamp(v.se)"
        dd = lambda c: f"(DATE '1970-01-01' + CAST({c} AS INTEGER))"
        money = lambda c: f"CAST({c} / 100 AS DECIMAL(15,2))"
        text = lambda seed, n: f"substr(md5({seed}), 1, {n})"
        keep = "v.ss < v.se"
        files = {}

        def copy(table, sql):
            path = out / f"{table}.parquet"
            con.execute(f"COPY ({sql}) TO '{path}' (FORMAT parquet, COMPRESSION zstd)")
            files[table] = path.name

        copy("customer", f"""
            WITH s AS (
              SELECT c_custkey - 1 AS cid, c_name, c_address, c_phone, c_mktsegment, c_comment FROM cust0
              UNION ALL
              SELECT cid, printf('Customer#%09d', cid + 1), NULL, NULL,
                     {lit_list(SEGMENTS)}[segment + 1], {text("'c' || cid", 40)} FROM cust_s1)
            SELECT v.cid + 1 AS c_custkey, s.c_name,
                   CASE WHEN v.addr = 0 AND v.cid < {self.C0} THEN s.c_address
                        ELSE {text("'a' || v.cid || '-' || v.addr", 25)} END AS c_address,
                   CAST(v.nation AS INTEGER) AS c_nationkey,
                   CASE WHEN v.addr = 0 AND v.cid < {self.C0} THEN s.c_phone
                        ELSE printf('%02d-%03d-%03d-%04d', v.nation + 10,
                             100 + hash(v.cid, v.addr) % 900, 100 + hash(v.addr, v.cid) % 900,
                             1000 + hash(v.cid * 7, v.addr) % 9000) END AS c_phone,
                   {money('v.bal')} AS c_acctbal, s.c_mktsegment, s.c_comment,
                   {dd('v.vb')} AS visible_time_begin, {dd('v.ve')} AS visible_time_end,
                   {ts} AS sys_time_start, {te} AS sys_time_end
            FROM cust_v v JOIN s ON s.cid = v.cid WHERE {keep}""")
        copy("orders", f"""
            WITH s AS (
              SELECT o.oid, o.o_orderkey, o.o_custkey, o.o_orderdate, o.o_orderpriority, o.o_clerk,
                     o.o_shippriority, o.o_comment, o.a_begin, r.r_begin
              FROM ord0 o JOIN recv0 r USING (oid)
              UNION ALL
              SELECT oid, orderkey, custkey, {dd('orderdate')}, {lit_list(PRIORITIES)}[priority + 1],
                     printf('Clerk#%09d', clerk), 0, {text("'o' || orderkey", 30)}, a_begin, r_begin
              FROM ord_s1)
            SELECT s.o_orderkey, s.o_custkey,
                   CASE v.status WHEN 0 THEN 'O' WHEN 1 THEN 'P' ELSE 'F' END AS o_orderstatus,
                   {money('v.price')} AS o_totalprice, s.o_orderdate, s.o_orderpriority, s.o_clerk,
                   s.o_shippriority, s.o_comment,
                   {dd('s.a_begin')} AS active_time_begin, {dd('v.aend')} AS active_time_end,
                   {dd('s.r_begin')} AS receivable_time_begin, {dd('v.rend')} AS receivable_time_end,
                   {ts} AS sys_time_start, {te} AS sys_time_end
            FROM ord_v v JOIN s ON s.oid = v.oid WHERE {keep}""")
        copy("lineitem", f"""
            WITH s AS (
              SELECT lid, l_orderkey, l_partkey, l_suppkey, l_linenumber, l_quantity, l_discount, l_tax,
                     l_returnflag, l_shipdate, l_commitdate, l_receiptdate, l_shipinstruct, l_shipmode,
                     l_comment, a_begin
              FROM li0
              UNION ALL
              SELECT lid, orderkey, partkey, suppkey, linenumber, CAST(quantity AS DECIMAL(15,2)),
                     CAST(discount / 100 AS DECIMAL(15,2)), CAST(tax / 100 AS DECIMAL(15,2)), 'N',
                     {dd('shipdate')}, {dd('commitdate')}, {dd('receiptdate')},
                     {lit_list(INSTRUCTS)}[instruct + 1], {lit_list(MODES)}[mode + 1],
                     {text("'l' || lid", 25)}, a_begin
              FROM li_s1)
            SELECT s.l_orderkey, s.l_partkey, s.l_suppkey, s.l_linenumber, s.l_quantity,
                   {money('v.ext')} AS l_extendedprice, s.l_discount, s.l_tax, s.l_returnflag,
                   CASE v.status WHEN 0 THEN 'O' ELSE 'F' END AS l_linestatus,
                   s.l_shipdate, s.l_commitdate, s.l_receiptdate, s.l_shipinstruct, s.l_shipmode, s.l_comment,
                   {dd('s.a_begin')} AS active_time_begin, {dd('v.aend')} AS active_time_end,
                   {ts} AS sys_time_start, {te} AS sys_time_end
            FROM li_v v JOIN s ON s.lid = v.lid WHERE {keep}""")
        copy("part", f"""
            SELECT p.p_partkey, p.p_name, p.p_mfgr, p.p_brand, p.p_type, p.p_size, p.p_container,
                   p.p_retailprice, p.p_comment,
                   {dd('v.ab')} AS availability_time_begin, DATE '9999-12-31' AS availability_time_end,
                   {ts} AS sys_time_start, {te} AS sys_time_end
            FROM part_v v JOIN part0 p ON p.p_partkey = v.pid + 1 WHERE {keep}""")
        copy("partsupp", f"""
            SELECT s.ps_partkey, s.ps_suppkey, CAST(v.qty AS INTEGER) AS ps_availqty,
                   {money('v.cost')} AS ps_supplycost, s.ps_comment,
                   {dd('v.vb')} AS validity_time_begin, {dd('v.ve')} AS validity_time_end,
                   {ts} AS sys_time_start, {te} AS sys_time_end
            FROM ps_v v JOIN ps0 s ON s.psid = v.psid WHERE {keep}""")
        copy("supplier", f"""
            SELECT s.s_suppkey, s.s_name, s.s_address, s.s_nationkey, s.s_phone,
                   {money('v.bal')} AS s_acctbal, s.s_comment,
                   {ts} AS sys_time_start, {te} AS sys_time_end
            FROM supp_v v JOIN supplier s ON s.s_suppkey = v.sid + 1 WHERE {keep}""")
        copy("nation", "SELECT * FROM nation")
        copy("region", "SELECT * FROM region")
        self.timings["export_s"] = time.time() - t
        return files

    def summary(self):
        logs = {"customer": self.cust_log, "orders": self.ord_log, "lineitem": self.li_log,
                "part": self.part_log, "partsupp": self.ps_log, "supplier": self.supp_log}
        version_rows = {}
        for name, log in logs.items():
            if log.page_cache is not None:
                log.page_cache.flush(release=True)
                exported = 0
                for start in range(0,len(log),131072):
                    count=min(131072,len(log)-start)
                    exported += int((log.ss.read_numpy(start,count) < log.se.read_numpy(start,count)).sum())
                version_rows[name] = dict(log_rows=len(log),exported_rows=exported,
                    empty_period_rows_dropped=len(log)-exported)
                continue
            ss = log.ss.numpy() if isinstance(log.ss, AppendColumn) else np.frombuffer(log.ss, dtype=np.int64)
            se = np.frombuffer(log.se, dtype=np.int64)
            version_rows[name] = {"log_rows": len(ss), "exported_rows": int((ss < se).sum()),
                                  "empty_period_rows_dropped": int((ss >= se).sum())}
        return {
            "initial_rows": {"customer": self.C0, "orders": self.O0, "lineitem": self.L0, "part": self.P0,
                             "partsupp": self.PS0, "supplier": self.S0},
            "version_rows": version_rows,
            "statements": {f"{t}.{k}": v for (t, k), v in sorted(self.counts.items())},
            "scenario_runs": dict(self.scenario_runs),
            "scenario_noops": dict(self.scenario_noops),
            "final_state": {"open_orders": len(self.open_orders), "p_orders": len(self.p_orders),
                            "f_orders": len(self.f_orders), "deliverable_o": len(self.deliverable_o),
                            "payable": len(self.payable), "starved_lineitems": len(self.starved),
                            "customers": len(self.cust_bal), "orders": sum(1 for s in self.ostatus if s != GONE),
                            "status_counts": {STATUS_CHAR[s] if s >= 0 else "deleted": n
                                              for s, n in collections.Counter(self.ostatus).items()}},
            "timings": self.timings,
        }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h", type=float, default=0.1, help="TPC-H scale of version 1 (1.0 = 1 GB)")
    ap.add_argument("--m", type=float, default=0.1, help="history scale (1.0 = one million scenarios)")
    ap.add_argument("--seed", type=int, default=20131010)
    ap.add_argument("--probabilities", choices=sorted(PROBABILITIES), default="edbt2014")
    ap.add_argument("--payment-receivable", choices=["literal", "started"], default="literal",
                    help="Receive Payment: 'CURRENT DATE between RECEIVABLE TIME' as begin<=today<=end "
                         "(literal) or begin<=today (started)")
    ap.add_argument("--closing-receivable", choices=["literal", "started"], default="literal",
                    help="Deliver Order closing check, same two readings")
    ap.add_argument("--f-assignment", choices=["conditional", "unconditional"], default="conditional",
                    help="Deliver Order: 'Set ORDERSTATUS := F' inside the closing If (conditional) or after it")
    ap.add_argument("--cancel-lineitems", choices=["all", "delivered"], default="all",
                    help="Cancel Order deletes all lineitems (Section 4.2 text) or only delivered ones")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--memory-limit", default="8GB")
    ap.add_argument("--progress-every", type=int, default=0)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--compact", action="store_true", help="compact live arrays and disk-backed immutable columns; same scenario order")
    ap.add_argument("--bounded-logs", action="store_true", help="bounded disk-backed mutable version logs; unchanged scenario order")
    opt = ap.parse_args(argv)
    if opt.h < 0.01:
        sys.exit("h < 0.01: TPC-H dbgen then emits duplicate (partkey, suppkey) pairs in PARTSUPP")
    if (opt.out / "manifest.json").exists():
        sys.exit(f"{opt.out}/manifest.json exists; choose a new output directory")
    started = time.time()
    g = Generator(opt.h, opt.m, opt.seed, opt, opt.threads, opt.memory_limit)
    g.load_version1()
    g.run(opt.progress_every)
    summary = g.summary()
    if opt.compact:
        keep = {'con', 'timings', 'C0', 'O0', 'L0', 'P0', 'PS0', 'S0', 'cust_new_static', 'ord_new_static', 'li_new_static', 'steps'}
        for key in list(vars(g)):
            if key not in keep and not key.endswith('_log'):
                delattr(g, key)
        import gc
        gc.collect()
    files = {} if opt.no_export else g.export(opt.out)
    opt.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generator": "tpcbih_generate.py (re-implementation of TPC-BiH Appendix A)",
        "runtime_mode": "local_reference",
        "parameters": {"h": opt.h, "m": opt.m, "seed": opt.seed, "steps": g.steps,
                       "probabilities": opt.probabilities,
                       "probability_values": dict(zip(SCENARIOS, PROBABILITIES[opt.probabilities])),
                       "payment_receivable": opt.payment_receivable, "closing_receivable": opt.closing_receivable,
                       "f_assignment": opt.f_assignment, "cancel_lineitems": opt.cancel_lineitems},
        "time": {"version1_load": "2000-01-01T00:00:00", "history_end": "2009-12-31T00:00:00",
                 "application_time_granularity": "day", "infinity": "9999-12-31"},
        "duckdb": duckdb.__version__,
        "files": files,
        **summary,
        "timings": g.timings,
        "storage_backend": "bounded_paged" if opt.bounded_logs else "compact_disk" if opt.compact else "python_lists",
        "wall_seconds": time.time() - started,
    }
    with open(opt.out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(json.dumps({k: manifest[k] for k in ("statements", "scenario_runs", "scenario_noops",
                                                "final_state", "timings")}, indent=1, default=str))


if __name__ == "__main__":
    main()
