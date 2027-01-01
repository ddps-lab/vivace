"""Thin adapter to the engine modules the stage-level planner reads and calls.

The planner never imports `vivace.observation_exec` or `vivace.planner_v5`
directly. Every access goes through `engine()`, so the source of the engine (the
pinned checkout used by the measurement driver, or the current `src/vivace`)
is decided by `sys.path` at the time of the first call and can be changed in one place.
"""
import importlib

_MODULES = dict(
    planner='observation_exec.planner', cost='observation_exec.cost',
    native_planning='observation_exec.native_planning', structural_memory='observation_exec.structural_memory',
    latency='observation_exec.latency', wave_pricing='observation_exec.wave_pricing',
    carrier_bounds='observation_exec.carrier_bounds', source_memory='observation_exec.source_memory',
    storage_pricing='observation_exec.storage_pricing', metadata_bounds='observation_exec.metadata_bounds',
    leaf_batching='observation_exec.leaf_batching', algebra='observation_exec.algebra',
    exchange_cost='observation_exec.exchange_cost', observer_memory='observation_exec.observer_memory',
    partial_completion_memory='observation_exec.partial_completion_memory',
    side_witness='observation_exec.side_witness', terminal_delivery='observation_exec.terminal_delivery',
    model_physical='observation_exec.model_physical', key_ranges='observation_exec.key_ranges',
    native_range='observation_exec.native_range', width_contracts='observation_exec.width_contracts',
    stream_windows='observation_exec.stream_windows', kernel_cardinality='observation_exec.kernel_cardinality',
    streaming_io='observation_exec.streaming_io', selection='observation_exec.selection',
    v5='planner_v5.model', memory_admission='planner_v5.memory_admission', row_bounds='planner_v5.row_bounds',
    cpu_terms='planner_v5.cpu_terms', union_memory='planner_v5.union_memory',
    v5_terminal_delivery='planner_v5.terminal_delivery', value_histogram='planner_v5.value_histogram',
    endpoint_instants='planner_v5.endpoint_instants', source_stats='planner_v5.source_stats',
    recipe='planner_v5.recipe', key_exchange_planning='observation_exec.key_exchange_planning',
    broadcast_planning='observation_exec.broadcast_planning', broadcast_join='observation_exec.broadcast_join',
    key_exchange='observation_exec.key_exchange', serde='observation_exec.serde',
    state_bounds='planner_v5.state_bounds', join_geometry='planner_v5.candidates',
)


class _Engine:
    def __getattr__(self, name):
        if name not in _MODULES:
            raise AttributeError(name)
        value = importlib.import_module('vivace.' + _MODULES[name])
        setattr(self, name, value)
        return value


_ENGINE = _Engine()

# engine modules the planner imports inside functions (not through `engine()`)
_OTHERS = ('observation_exec.axis_cost', 'observation_exec.axis_planning', 'observation_exec.axis_statistics',
           'observation_exec.exchange_io', 'observation_exec.native', 'observation_exec.native_objects',
           'observation_exec.runtime_common', 'observation_exec.time_exchange', 'observation_exec.time_tiling',
           'planner_v5.key_owner_rules')


def engine():
    return _ENGINE


def preload():
    """Import every engine module the planner uses.

    A process that serves queries has its code loaded before a query arrives; the
    measurement scripts call this at process start, next to the other imports, so that
    the planning time of the first query does not contain module loading.
    """
    for name in _MODULES:
        getattr(_ENGINE, name)
    for name in _OTHERS:
        importlib.import_module('vivace.' + name)
