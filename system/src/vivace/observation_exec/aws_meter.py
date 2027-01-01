"""Record AWS responses without logging request payloads or credentials."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import json
from threading import Lock

_request_owner = ContextVar('vivace_aws_request_owner', default=None)
_MAP_COUNTERS = ('api_attempts', 'logical_api_calls', 'hedge_duplicate_calls')
_UNIT_COUNTERS = ('sdk_retries', 'api_errors', 'returned_ddb_read_units', 'returned_ddb_write_units')


@contextmanager
def request_scope(meter, *, duplicate=False):
    """Carry the submitter's meter into a request thread, including a hedge loser."""
    token = _request_owner.set((meter, duplicate))
    try:
        yield
    finally:
        _request_owner.reset(token)


def merge_meter_report(previous, report):
    """Combine request counters for one invocation. Sequence numbers distinguish incremental reports,
    including late arrivals, from cumulative snapshots."""
    if report.get('meter_report') != 'delta':
        return dict(report)
    out = dict(previous or {})
    seen = set(out.get('_meter_report_sequences', ()))
    sequence = report['report_sequence']
    if sequence in seen:
        return out
    seen.add(sequence)
    for key in _MAP_COUNTERS:
        values = Counter(out.get(key, {}))
        values.update(report.get(key, {}))
        out[key] = dict(values)
    for key in _UNIT_COUNTERS:
        out[key] = out.get(key, 0) + report.get(key, 0)
    out.update(_meter_report_sequences=sorted(seen), accounting=report.get('accounting', ''))
    return out


class AwsMeter:
    # A process may reuse a client across requests. Charge each operation to the invocation that issued
    # it.
    current = None

    def __init__(self):
        self.calls = Counter()
        self.logical = Counter()
        self.duplicates = Counter()
        self.retries = 0
        self.read_units = 0.0
        self.write_units = 0.0
        self.errors = 0
        self._lock = Lock()
        self.invocation_id = None
        self.job_id = None
        self._published = None
        self._sequence = 0

    def bind(self, *, invocation_id=None):
        """Make this meter receive the shared clients' responses (one per invocation)."""
        self.invocation_id = invocation_id
        AwsMeter.current = self
        return self

    @staticmethod
    def _capacity(params, model, **kwargs):
        if "ReturnConsumedCapacity" in model.input_shape.members:
            params.setdefault("ReturnConsumedCapacity", "TOTAL")

    def record(self, service, parsed, model, *, duplicate=False):
        metadata = parsed.get("ResponseMetadata", {})
        retry = int(metadata.get("RetryAttempts", 0))
        capacities = parsed.get("ConsumedCapacity", [])
        if isinstance(capacities, dict):
            capacities = [capacities]
        reads = writes = 0.0
        for item in capacities:
            if "ReadCapacityUnits" in item or "WriteCapacityUnits" in item:
                reads += float(item.get("ReadCapacityUnits", 0))
                writes += float(item.get("WriteCapacityUnits", 0))
            elif model.name in (
                "GetItem",
                "BatchGetItem",
                "Query",
                "Scan",
                "TransactGetItems",
            ):
                reads += float(item.get("CapacityUnits", 0))
            else:
                writes += float(item.get("CapacityUnits", 0))
        with self._lock:
            self.calls[service + "." + model.name] += 1 + retry
            (self.duplicates if duplicate else self.logical)[service + "." + model.name] += 1
            self.retries += retry
            self.errors += int("Error" in parsed)
            self.read_units += reads
            self.write_units += writes
            late = self._late_record()
        if late is not None:
            print(json.dumps(late, separators=(',', ':')), flush=True)

    def count(self, name):
        """Count one successful call made outside botocore's pipeline (dispatch.SignedInvoke)."""
        with self._lock:
            self.calls[name] += 1
            self.logical[name] += 1

    def attach(self, client):
        """Report this client's responses to this meter."""
        service = client.meta.service_model.service_name
        if service == "dynamodb":
            client.meta.events.register("before-parameter-build.dynamodb.*", self._capacity)

        def response(parsed, model, **kwargs):
            self.record(service, parsed, model)

        client.meta.events.register("after-call." + service + ".*", response)
        return client

    @classmethod
    def forward(cls, client, *, owner=None):
        """Bind responses to the meter active when their request started.

        Workers use the invocation meter. A submitting client may have
        several independent connection pools in the same process.
        """
        events = getattr(getattr(client, "meta", None), "events", None)
        if events is None:
            return client
        service = client.meta.service_model.service_name
        if service == "dynamodb":
            events.register("before-parameter-build.dynamodb.*", cls._capacity)

        def started(context, **kwargs):
            scoped = _request_owner.get()
            if owner is None:
                context['vivace_meter_owner'] = scoped or (cls.current, False)
            else:
                context['vivace_meter_owner'] = (owner(), bool(scoped and scoped[1]))

        def response(parsed, model, context, **kwargs):
            meter, duplicate = context.get('vivace_meter_owner', (None, False))
            if meter is not None:
                meter.record(service, parsed, model, duplicate=duplicate)

        events.register("before-parameter-build." + service + ".*", started)
        events.register("after-call." + service + ".*", response)
        return client

    def report(self):
        """A cumulative snapshot for in-process callers; does not publish/seal it."""
        with self._lock:
            return self._snapshot()

    def _snapshot(self):
        return {
            "api_attempts": dict(self.calls),
            "logical_api_calls": dict(self.logical),
            "hedge_duplicate_calls": dict(self.duplicates),
            "sdk_retries": self.retries,
            "api_errors": self.errors,
            "returned_ddb_read_units": self.read_units,
            "returned_ddb_write_units": self.write_units,
            "accounting": "AWS returned consumed capacity; unreturned capacity on failures and service-side SQS polling require separate floors",
        }

    def _take_report(self):
        snapshot, previous = self._snapshot(), self._published or {}
        result = dict(snapshot)
        for key in _MAP_COUNTERS:
            result[key] = dict(Counter(snapshot[key]) - Counter(previous.get(key, {})))
        for key in _UNIT_COUNTERS:
            result[key] = snapshot[key] - previous.get(key, 0)
        self._sequence += 1
        result.update(meter_report='delta', report_sequence=self._sequence)
        self._published = snapshot
        return result

    def final_report(self, *, job_id=None):
        """Publish unreported counters once; later responses emit their own deltas."""
        with self._lock:
            if job_id is not None:
                self.job_id = job_id
            return self._take_report()

    def _late_record(self):
        if self._published is None or self.invocation_id is None:
            return None
        return {'observation_aws': self._take_report(), 'lambda_request_id': self.invocation_id,
                'job_id': self.job_id, 'late_responses': True}
