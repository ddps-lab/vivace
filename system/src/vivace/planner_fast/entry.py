"""One entry point: query, objective, catalog, settings -> selected plan and recipe.

    result = entry.plan(query, store, settings)             # query['arm'] names the objective
    result.candidate    the selected plan as an engine candidate (None when no candidate is admitted)
    result.recipe()     its execution recipe (bytes)

`query` is a query document (layouts.condition): name, objective, query object, the
registered source set it reads, its time window and, for a set of monthly files, its
column binding.  The same call plans D1 and D2 queries; what differs between the two is
the process environment (`environment.py`).
"""
from dataclasses import dataclass

from . import layouts, pipeline
from .engine import engine


@dataclass
class Result:
    candidate: object
    planner: object
    condition: object

    @property
    def row(self):
        return self.planner.selected

    def recipe(self):
        return engine().recipe.create(self.candidate) if self.candidate is not None else b''


def plan(query, store, settings, *, arm=None, locations=None, prune=True, rules=None, bound=None):
    """Plan one query against a file catalog with the given settings.

    `bound` (default: as `prune`): the planner does not evaluate the plans the selection's latency bound leaves out
    (pipeline.Planner.plan).  The selection is the same either way; `bound=False` makes every row of every plan,
    for a caller that reads the rows, the census or the report of the planning.
    """
    if arm is not None and arm != query.get('arm'):
        query = dict(query, arm=arm)             # the objective given with the call replaces the query document's
    selection = settings.selection(query['arm'])
    from . import facts
    facts.statistics_directory(selection.get('stats_directory'))      # sidecars of the objects: the settings' directory first
    condition = layouts.condition(store, query, selection, **({} if rules is None else {'rules': rules}))
    condition.extra.update({k: v for k, v in settings.policies.items() if k not in condition.extra})
    if type(condition.extra.get("client_submit", False)) is not bool:
        raise ValueError("The client_submit policy must be a Boolean")
    if condition.extra.get("stage_floors", "off") not in ("off", "multi_source", "all"):
        raise ValueError("Unknown stage_floors policy")
    if type(condition.extra.get("overlap_footer", False)) is not bool:
        raise ValueError("The overlap_footer policy must be a Boolean")
    if type(condition.extra.get("price_existence_probes", False)) is not bool:
        raise ValueError("The price_existence_probes policy must be a Boolean")
    client = (settings.profile or {}).get('client')
    if client:
        condition.extra['client'] = dict(client)     # client-side values of the profile (preparation.py)
    data_path = (locations.data if locations is not None else (lambda source: source.get('local_path')))
    store.data_path = data_path
    planner = pipeline.Planner(condition, data_path=data_path).use(store)
    candidate = planner.plan(prune=prune, bound=bound)
    return Result(candidate, planner, condition)
