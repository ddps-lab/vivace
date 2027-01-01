"""Choose heap consumption only when every producer authenticates its order."""
from contextlib import contextmanager,ExitStack
from itertools import chain

from .key_exchange_sort import SortedStream,heap_merge


@contextmanager
def left_input(graph,prior,store,contract,unit,rows,metrics,*,publications,part_references,
               route,scale,live,predicate,runs):
    from .key_exchange_chunked import _left_batches,_left_runs
    from .key_exchange_objects import checked_publications
    producers=graph['certificate']['coverage']['producers']
    publications=(checked_publications(publications,producers) if publications is not None else None)
    metrics.update(key_join_left_order='external_sort',key_join_left_external_sort_rows=0,
                   key_join_heap_max_rows=0,key_join_heap_pops=0)
    # Partition objects: a producer whose entry for this partition has no rows contributes an empty run,
    # so only producers with rows are read (one producer still supplies the zero-row schema when every
    # entry is empty).
    skipped=set()
    if publications is None:
        filled=[p for p in producers if prior[p]['outputs']['key/'+unit]['rows']]
        skipped=set(producers)-set(filled or list(producers)[:1])
        metrics['key_exchange_empty_entries_skipped']=metrics.get('key_exchange_empty_entries_skipped',0)+len(skipped)
    with ExitStack() as stack:
        batches=[];ordered=True
        for i,producer in enumerate(producers):
            if producer in skipped:
                continue
            stream=_left_batches(graph,prior,store,contract,unit,rows,metrics,
                publications=[publications[i]] if publications is not None else None,
                part_references=part_references,producers=[producer],scratch_budget=runs)
            stack.callback(stream.close)
            first=next(stream)
            ordered=ordered and first[1].get('sorted_by')==[route,'$from']
            batches.append(chain([first],stream))
        if ordered:
            metrics['key_join_left_order']='producer_sorted_heap_merge'
            streams=[_left_runs(s,route,scale,live,predicate,metrics,time_order=True) for s in batches]
            merged=heap_merge(streams,rows,metrics)
            stack.callback(merged.close)
            yield SortedStream(merged)
            # A RHS that ends early may leave unmatched LHS keys. Complete
            # ordering/coverage checks on these tails before publishing output.
            for _ in merged:pass
        else:
            frames=_left_runs(chain.from_iterable(batches),route,scale,live,predicate,metrics)
            def counted():
                for frame in frames:
                    metrics['key_join_left_external_sort_rows']+=frame.height
                    yield frame
            yield runs.sort(counted())
