"""Receive the parts of a union result while the last stage still runs.

A task publishes its result part and then commits; both are final.  The client therefore does not have to wait until
the last task has closed the job and written the list of parts: it reads each part as soon as the task's commit is in
the job table, checks and arranges it (`result_parts`), and matches it with its neighbours.  When the last commit
arrives only that part is left to read.  The table is complete once every task of the last stage has committed, which
is the condition under which the job itself completes.

The receiver keeps nothing beyond its job.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from threading import Lock
from time import perf_counter

import numpy as np

from .result_parts import Columns, NotArranged, Part, finish, link, neighbours, ranges_of, shorten


class ResultFailed(Exception):
    """A task of the last stage reported an error."""


class Receiver:
    def __init__(self, store, graph, *, readers=16, quiet=.25):
        from vivace.observation_exec.algebra import infer
        from vivace.observation_exec.analysis import analyze
        from vivace.observation_exec.kernels import query_id
        from vivace.observation_exec.planner import Compilation
        from vivace.observation_exec.serde import decode
        from vivace.observation_exec.terminal_delivery import producers
        # the query, the layout and the root as the graph carries them: the task that closes the job checks against these
        query, layout, root = (decode(graph[name]) for name in ('query', 'layout', 'terminal_union'))
        compilation = Compilation(query, layout, [], [], analyze(
            query, enabled=graph['observation_aware'], observer_mode=graph.get('observer_mode', 'finite')))
        self.store, self.compilation, self.root = store, compilation, root
        self.job, self.stage = graph['job_id'], max(graph['stages'])
        self.ledger = graph.get('counter_stripes', {}).get(self.stage) == 1
        self.query, self.layout = compilation.query, compilation.layout
        self.identity = query_id(self.query), self.layout.snapshot
        self.schema = infer(self.query)[0][len(self.query.ops)]
        self.tasks = [child.node for child in producers(root)]          # the order of the parts
        self.nodes = {child.node: child for child in producers(root)}
        self.waiting, self.references, self.read = set(self.tasks), {}, {}
        self.columns = None                         # the columns of the parts, from the first one that has rows
        self.reason = None if self.schema.kind == 'timeline' else 'a result without instants'
        self.cells = [child.cells for child in producers(root)]
        self.ranges = None
        self.parts, self.links, self.matches, self.lock = {}, [], {}, Lock()
        self.after, self.before = {}, {}            # the neighbours of each part in time
        self.early = []                             # empty parts that came before the columns were known
        self.seen_last = None
        self.began, self.quiet = perf_counter(), quiet
        self.asked_all = self.began
        width = min(readers, max(1, len(self.tasks)))
        self.pool = ThreadPoolExecutor(width, thread_name_prefix='result-part')
        self.payloads = ThreadPoolExecutor(width, thread_name_prefix='result-payload')

    # ------------------------------------------------------------------ commits

    def poll(self, jobs, answered=None):
        """Read the job row and the commits to ask for in one request, and start the reads of the new parts."""
        job, entries = commits(jobs, self.job, self.stage, self.asked(answered), self.ledger)
        self.note(entries)
        while job.get('status') == 'complete' and self.waiting:
            # the job has closed since the commits were chosen: all of them are there
            _, entries = commits(jobs, self.job, self.stage, sorted(self.waiting), self.ledger)
            if not entries:
                break
            self.note(entries)
        return job

    FEW = 3                 # tasks left that are asked for without an answer to their call
    SELDOM = .4             # seconds between two polls that ask for every task

    def closing(self, now):
        """Whether the last commits can come at any moment: few are missing, and one has come or some time has passed."""
        return len(self.waiting) <= self.FEW and (bool(self.references) or now - self.began >= self.quiet)

    def asked(self, answered):
        """The tasks whose commits the next poll asks for: a commit that is not there costs a read as one that is.

        `answered` holds the tasks whose calls have returned (first_wave.Calls), and a task commits before its call
        returns.  The task that closes the job returns some time after its commit, so the last few are asked for without
        an answer, and now and then every task is (a call that failed is sent again without an answer).  Without
        `answered` every task is asked for once the first of them can have ended (`quiet`).
        """
        now = perf_counter()
        if answered is None:
            return [] if now - self.began < self.quiet else sorted(self.waiting)
        if self.closing(now) or now - self.asked_all >= self.SELDOM:
            self.asked_all = now
            return sorted(self.waiting)
        return sorted(self.waiting.intersection(answered))

    def note(self, entries):
        from vivace.observation_exec.async_backend import object_reference
        for task, entry in entries.items():
            if task not in self.waiting:
                continue
            if entry['status'] != 'ok':
                raise ResultFailed(task)
            reference = object_reference(self.store, entry['outputs']['message'])
            self.waiting.discard(task)
            if not self.waiting:
                self.seen_last = perf_counter()
            self.references[task] = reference
            self.read[task] = self.pool.submit(self._receive, task, reference)

    @property
    def committed(self):
        return not self.waiting

    # -------------------------------------------------------------------- parts

    def _receive(self, task, reference):
        began = perf_counter()
        header, table = self._read(reference)
        got = perf_counter()
        self._check(task, header, table)
        if self.reason is None:
            try:
                self._arrange(task, header, table)
            except NotArranged as error:
                self.reason = str(error)
        return header, table, got - began, perf_counter() - got

    def _read(self, reference):
        """The header and the rows of a part, both requested at once.

        A part is written as <name>.parquet and <name>.json (codec.write_result_part), so its payload is asked for
        together with the header that holds its size and digest.  A part stored in another form is read as the header says.
        """
        key, s3 = reference['key'], getattr(self.store, 'client', None)
        if s3 is None or not key.endswith('.json') or reference.get('segment') is not None or reference.get('inline') is not None:
            header = self.store.read_header(reference)
            return header, self.store.payload_table(header)
        name = key[:-len('.json')] + '.parquet'
        payload = self.payloads.submit(object_bytes, self.store, name)
        header = self.store.read_header(reference)
        stored = header.get('payload')
        body = payload.result()
        if body is None or not isinstance(stored, dict) or stored.get('key') != name:
            return header, self.store.payload_table(header)
        if len(body) != stored['bytes'] or sha256(body).hexdigest() != stored['sha256']:
            from vivace.observation_exec.algebra import NotAdmitted
            raise NotAdmitted('OBJECT_DIGEST', name)
        import polars as pl
        from vivace.observation_exec.codec import restore_stored
        self.store.gets += 1
        self.store.read_bytes += len(body)
        return header, restore_stored(pl.read_parquet(BytesIO(body)), header)

    def _check(self, task, header, table):
        """What ready_merge.try_merge and terminal_delivery.read_union verify of a part against the plan."""
        from vivace.observation_exec.algebra import NotAdmitted
        from vivace.observation_exec.serde import decode
        node, records = self.nodes[task], header['records']
        if (header['owner'], header['query_id'], header['snapshot']) != (task, *self.identity):
            raise NotAdmitted('VERSION', 'A result part of another query, snapshot or task')
        if decode(header['interface']) != node.interface or decode(header['cells']) != node.cells:
            raise NotAdmitted('COVERAGE', 'A result part does not match its plan')
        if table.height != records['rows']:
            raise NotAdmitted('COMPLETION_SET', 'A result part differs from its header')
        if records.get('has_state') or records.get('state_width') or records.get('encoding') == 'state_changes':
            raise NotAdmitted('INTERFACE', 'A result part holds partial state')
        if table.height and bool(records['temporal']) != (self.schema.kind == 'timeline'):
            raise NotAdmitted('OUTPUT_SCHEMA', 'A result part has the wrong temporal shape')

    def _arrange(self, task, header, table):
        """Arrange one part, match it with the neighbours that are there, and shorten the parts that are matched."""
        fields, position, empty = header['records'].get('fields'), self.tasks.index(task), []
        with self.lock:
            if self.columns is None:
                if not table.height:
                    self.early.append(position)
                    return
                kinds = {'number': 'scaled', 'string': 'string', 'bool': 'bool'}
                if any(fields.get(name, {}).get('kind') != kinds.get(self.schema.types[name])
                       for name in self.compilation.analysis.live[-1]):
                    raise NotArranged('a field that is not one column of its declared type')
                self.columns, self.fields = Columns(fields, self.schema.identity), fields
                self.ranges = [ranges_of(cells, self.layout.cuts, self.columns.scale) for cells in self.cells]
                for i, j in neighbours(self.ranges):
                    self.after.setdefault(i, []).append(j)
                    self.before.setdefault(j, []).append(i)
                empty = self.early
            elif table.height and fields != self.fields:
                raise NotArranged('parts with different columns')
        for other in empty:
            self._place(other, None)
        self._place(position, table if table.height else None)

    def _place(self, position, table):
        _, lo, hi = self.ranges[position]
        part = Part(table, self.columns, lo, hi) if table is not None else None
        with self.lock:
            self.parts[position] = part
            pairs = [(i, position) for i in self.before.get(position, ()) if i in self.parts]
            pairs += [(position, j) for j in self.after.get(position, ()) if j in self.parts]
        for i, j in pairs:
            a, b = self.parts[i], self.parts[j]
            found = link(a, b) if a is not None and b is not None else None
            self._matched(j, i, found)
        if part is not None and not self.before.get(position):
            shorten(part, ())

    def _matched(self, j, i, found):
        """The rows of part j that continue part i are known; with all parts before j known, j can be shortened."""
        with self.lock:
            done = self.matches.setdefault(j, {})
            done[i] = found
            if len(done) < len(self.before[j]):
                return
        part = self.parts[j]
        if part is None:
            return
        rows = [positions for pair in done.values() if pair is not None for positions in (pair[1],) if len(positions)]
        shorten(part, np.concatenate(rows) if rows else ())
        with self.lock:
            self.links += [(self.parts[i], part, pair) for i, pair in done.items() if pair is not None]

    # ------------------------------------------------------------------- result

    def result(self):
        """(table, description, trace) once every task has committed."""
        from vivace.observation_exec import ready_merge, terminal_delivery
        waited = perf_counter()
        received = [self.read[task].result() for task in self.tasks]
        self.pool.shutdown(wait=False)
        self.payloads.shutdown(wait=False)
        united = perf_counter()
        pairs = [(table, header) for header, table, _, _ in received]
        rows = sum(table.height for table, _ in pairs)
        if self.reason is None and self.columns is not None:
            parts = [self.parts[i] for i in range(len(self.tasks)) if self.parts[i] is not None]
            table = finish(parts, self.links)
            description = {**next(h for t, h in pairs if t.height)['records'], 'rows': table.height, 'state_width': 0,
                           'has_state': False, 'encoding': 'intervals'}
        else:
            merged = ready_merge.try_merge(self.compilation, terminal_delivery._merge_proof(self.root), self.store,
                                           [self.references[t] for t in self.tasks], pairs=pairs)
            if not isinstance(merged, ready_merge.ColumnarReady):
                from vivace.observation_exec.codec import encode_records
                table, description = encode_records(merged.records)
            else:
                table, description = merged.table, merged.description
        end = perf_counter()
        parts = [terminal_delivery._part(self.references[t], h) for t, (_, h) in zip(self.tasks, pairs)]
        trace = dict(terminal_delivery='ready_union', reception='parts_on_commit', united_without_sort=self.reason is None,
                     fallback_reason=self.reason, fragment_count=len(parts), part_count=sum(p['part_count'] for p in parts),
                     part_bytes=sum(p['bytes'] for p in parts), part_rows=rows, parts=parts, result_rows=table.height,
                     client_read_seconds=sum(r[2] for r in received), client_arrange_seconds=sum(r[3] for r in received),
                     client_wait_seconds=united - waited, client_merge_seconds=end - united,
                     last_commit_to_table_seconds=None if self.seen_last is None else end - self.seen_last)
        return table, description, trace


def object_bytes(store, name):
    """The bytes of one object of the store, or None when there is no object of that name."""
    from botocore.exceptions import ClientError
    from vivace.observation_exec.exchange_io import timed_request
    from vivace.observation_exec.s3_store import _attempts

    def call():
        response = store.client.get_object(Bucket=store.bucket, Key=store.key(name))
        with response['Body'] as stream:
            return stream.read(), _attempts(response)
    try:
        return timed_request(store.requests, 'get', None, call)
    except ClientError as error:
        if error.response.get('Error', {}).get('Code') in ('NoSuchKey', '404', 'AccessDenied', '403'):
            return None
        raise


def commits(jobs, job_id, stage, waiting, ledger):
    """(the job row, {task: status and outputs} of the commits of `waiting` that are there), strongly consistent."""
    if getattr(jobs, 'client', None) is None or not hasattr(jobs, 'table_name'):        # a local job store
        found = {c['task_id']: c for c in jobs.list_task_commits(job_id=job_id, stage_id=stage)}
        return jobs.get_job(job_id=job_id), {t: found[t] for t in waiting if t in found}
    from vivace.lambda_exec import dag_async as D
    job_key = {'pk': jobs._pk(job_id), 'sk': 'JOB'}
    keys = [job_key]
    if ledger and waiting:
        keys.append({'pk': jobs._counter_pk(job_id, 0), 'sk': f'COUNT#{stage}'})
    elif waiting:
        keys += [{'pk': jobs._task_pk(job_id, task), 'sk': f'TASK#{stage}#{task}'} for task in waiting[:99]]
    response = jobs.client.batch_get_item(RequestItems={jobs.table_name: {
        'Keys': [D._ddb_item(key) for key in keys], 'ConsistentRead': True}})
    job, entries = None, {}
    for item in map(D._ddb_decode_item, response.get('Responses', {}).get(jobs.table_name, [])):
        if item['sk'] == 'JOB':
            job = item
        elif ledger:
            entries.update({task: entry for task, entry in jobs._ledger_entries(item).items() if task in waiting})
        else:
            entries[str(item['task_id'])] = dict(status=item['status'], outputs=D._record_field(item, 'outputs', {}))
    if job is None:             # not returned this time (a throttled key): ask again at the next poll
        job = {'status': 'unknown', 'job_id': job_id}
    return job, entries
