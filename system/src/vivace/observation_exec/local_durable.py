"""Execute the submitted graph through the same durable barrier on local stores."""
from copy import deepcopy
from time import perf_counter


def execute_local(graph, store_root):
    from vivace.lambda_exec.dag_async import LocalAsyncJobStore, LocalAsyncTaskQueue
    from .async_backend import submit, handle_task, object_reference
    from .codec import ObjectStore
    from .terminal_delivery import read_result, audit_receipt
    from .algebra import NotAdmitted
    graph = deepcopy(graph)
    graph['runtime_mode'] = 'local_dag'
    jobs, queue = LocalAsyncJobStore(), LocalAsyncTaskQueue()
    store = ObjectStore(store_root)
    began = perf_counter()
    submit(graph, store, jobs, queue)
    while len(queue):
        for message in queue.drain():
            handle_task(message, ObjectStore(store_root), jobs, queue)
    job_seconds = perf_counter() - began
    job = jobs.get_job(job_id=graph['job_id'])
    if job['status'] != 'complete':
        raise NotAdmitted('LOCAL_DAG', 'Job did not complete: ' + str(job))
    tasks = [c['metrics'] for c in jobs.commits.values()]
    reference = object_reference(store, job['final_results']['message'])
    if graph.get('terminal_delivery') == 'ready_union':
        message, receipt = read_result(store, reference)
        receipt['audit'] = audit_receipt(receipt, tasks)
    else:
        message, receipt = store.read_message(reference), {}
    return message, dict(runtime_mode='local_dag', job_id=graph['job_id'], status=job['status'],
                         terminal_delivery=graph.get('terminal_delivery', 'materialized'),
                         job_complete_seconds=job_seconds, client_result_seconds=perf_counter() - began,
                         task_count=len(tasks), tasks=tasks, output=reference, result_delivery=receipt)
