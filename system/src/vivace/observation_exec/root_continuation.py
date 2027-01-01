"""Opt-in final-root placement: the worker that closes the stage before the root runs the root itself.

A stage that commits to a ledger item learns its closer from the ledger's own update (commit_root_predecessor). A stage
with striped counters learns it from the schedule lease (async_backend.advance), so its small outputs travel in
the commits and a stage of any width can close with the root. The lease then names the invocation that runs the root,
which is how a failure of that invocation is attributed (async_backend.handle_failure_record).
"""
import json

from .algebra import NotAdmitted


LEDGER_BUDGET_BYTES=250_000


def predecessor(graph,stage):
    stages=sorted(graph['stages'])
    return bool(graph.get('root_continuation') and len(stages)>1 and stage==stages[-2])


def configure(graph,enabled):
    if type(enabled) is not bool:
        raise NotAdmitted('ROOT_CONTINUATION','root_continuation must be Boolean')
    if not enabled:return graph
    stages=sorted(graph['stages'])
    if (len(stages)<2 or graph.get('terminal_union') is not None
            or [n['node'] for n in graph['stages'][stages[-1]]]!=[graph['root']]):
        raise NotAdmitted('ROOT_CONTINUATION','An isolated final root and a predecessor stage are required')
    graph['root_continuation']=True
    return graph


def check_ledger_entry(graph,commit):
    # Each contributor receives an equal budget. Summing all budgets leaves
    # >100 KiB below the DDB item limit for attribute names and item metadata.
    count=len(graph['stages'][commit.stage_id])
    entry=dict(task_id=commit.task_id,attempt=commit.attempt,status=commit.status,
               outputs={n:r.to_dict() for n,r in commit.outputs.items()},committed_at=commit.committed_at)
    if (len(json.dumps(entry,separators=(',',':')).encode())+256)*count>LEDGER_BUDGET_BYTES:
        raise NotAdmitted('ROOT_CONTINUATION_LEDGER','Root predecessor commit exceeds its atomic ledger budget')


def physical_memory(graph,message,continuation):
    requested=graph.get('node_memory_mb',{}).get(message.task_id,graph['memory_mb'])
    if continuation is None:return requested
    if (not graph.get('root_continuation') or message.task_id!=graph['root']
            or continuation['memory_mb']<requested
            or not predecessor(graph,graph['node_stage'][continuation['task_id']])):
        raise NotAdmitted('ROOT_CONTINUATION','Invalid in-place root invocation')
    return continuation['memory_mb']


def annotate(metrics,continuation,requested):
    if continuation is None:return
    metrics.update(kernel_execution_path_grade=metrics.get('execution_path_grade'),
        execution_path_grade='root_in_place',requested_memory_mb=requested,
        root_continuation_from=continuation['task_id'],report_execution_path='root_in_place')
