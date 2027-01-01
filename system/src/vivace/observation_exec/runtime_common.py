"""Runtime value helpers shared by core execution and entrypoint adapters."""
import json
import os
import resource
from pathlib import Path


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def store_uri(store, key):
    return store.uri(key) if hasattr(store, "uri") else str(store.path(key))


def process_peak_rss():
    # Linux getrusage can retain a pre-exec parent's high-water mark. VmHWM
    # belongs to this executable's address space and avoids that inheritance.
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def leaf_nodes(node):
    if not node.children:
        yield node
    for child in node.children:
        yield from leaf_nodes(child)


# Record the processor reported by the environment for each task.
CPUINFO = Path('/proc/cpuinfo')
ARM_CPU_FIELDS = (('cpu_implementer', 'CPU implementer'), ('cpu_part', 'CPU part'), ('cpu_variant', 'CPU variant'))
_CPU_IDENTITY = None


def cpuinfo_fields(names, text=None, limit=400):
    """The first value of each named /proc/cpuinfo field (the first core's), at most `limit` characters.

    `text` is a cpuinfo text (default: this host's /proc/cpuinfo); an unreadable
    file gives {}. The keys keep the order of their first lines. Workers use this
    information for the CPU fields of the execution record.
    """
    info = {}
    try:
        lines = (CPUINFO.read_text() if text is None else text).splitlines()
    except (OSError, ValueError):
        return info
    for line in lines:
        name, _, value = line.partition(':')
        name = name.strip()
        if name in names and name not in info:
            info[name] = value.strip()[:limit]
    return info


def cpu_identity_of(text=None):
    """The first core's `CPU implementer`, `CPU part` and `CPU variant` as cpuinfo writes them
    (e.g. '0x41', '0xd0c', '0x3'; null where absent, as on x86) and, when present, its `model name`
    as `cpu_model` (the x86 identity)."""
    info = cpuinfo_fields({name for _, name in ARM_CPU_FIELDS} | {'model name'}, text)
    identity = {key: info.get(name) or None for key, name in ARM_CPU_FIELDS}
    if info.get('model name'):
        identity['cpu_model'] = info['model name']
    return identity


def cpu_identity():
    """This process's CPU identity (cpu_identity_of /proc/cpuinfo, read on the first call)."""
    global _CPU_IDENTITY
    if _CPU_IDENTITY is None:
        _CPU_IDENTITY = cpu_identity_of()
    return dict(_CPU_IDENTITY)


# Track non-warmup invocations separately from process initialization.
from contextvars import ContextVar

PHASES = ('read', 'decode', 'compute', 'write')
_TASK_MEMORY = ContextVar('vivace_task_memory', default=None)
# Count prior task calls in this process, excluding preparation requests.
_WORK = [0]


def note_work():
    """Count one handled invocation that is not a pre-warm."""
    _WORK[0] += 1


def work_done():
    """The invocations other than pre-warms this process has handled (the running one included)."""
    return _WORK[0]


# Track library and memory preparation in this process.
_PREPARED = {}


def note_prepared(**values):
    """Record what a pre-warm did to this process (libraries_loaded, backed_memory_mib)."""
    _PREPARED.update(values)


def prepared(key):
    """What a pre-warm recorded under `key` (None: nothing)."""
    return _PREPARED.get(key)


def vm_status_kib(field):
    """One /proc/self/status memory field in KiB, or None where unavailable."""
    status = Path('/proc/self/status')
    try:
        for line in status.read_text().splitlines():
            if line.startswith(field + ':'):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def clear_peak_rss():
    """(supported, reason): reset VmHWM to the current RSS through clear_refs."""
    try:
        with open('/proc/self/clear_refs', 'w') as handle:
            handle.write('5')
        return True, None
    except OSError as error:
        return False, f'{type(error).__name__}: errno={error.errno}'


def page_faults():
    """This process's page faults so far, (major, minor); None where the platform does not count them."""
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return usage.ru_majflt, usage.ru_minflt
    except (ImportError, OSError, ValueError):
        return None


def task_memory_begin():
    """Start one task's memory record; nested workers of the same task share it (no second reset)."""
    state = _TASK_MEMORY.get()
    if state is not None:
        state['depth'] += 1
        return None
    before = vm_status_kib('VmHWM')
    supported, reason = clear_peak_rss()
    state = dict(depth=0, marks={}, before_hwm=before, supported=supported, reason=reason,
                 base_after_reset=vm_status_kib('VmRSS') if supported else None,
                 # None where no handler counted the invocation (a local run)
                 invocations_before=_WORK[0] - 1 if _WORK[0] else None, faults=page_faults())
    state['token'] = _TASK_MEMORY.set(state)
    return state


def task_memory_identify(job_id, stage_id, task_id):
    """Associate the current task with its memory observations."""
    state = _TASK_MEMORY.get()
    if state is not None and state.get('identity') is None and job_id is not None and task_id is not None:
        state['identity'] = dict(job_id=job_id, stage_id=stage_id, task_id=task_id)


def mark_rss(phase):
    """Record process RSS at the end of a phase. A later observation replaces an earlier one for that
    phase."""
    state = _TASK_MEMORY.get()
    if state is not None and phase in PHASES:
        state['marks'][phase] = vm_status_kib('VmRSS')
        identity = state.get('identity')
        if identity is not None and os.environ.get('AWS_LAMBDA_FUNCTION_NAME'):
            print(json.dumps({'observation_task_phase': dict(identity, phase=phase, rss_kib=state['marks'][phase],
                                                             hwm_kib=vm_status_kib('VmHWM'),
                                                             cpu_part=cpu_identity()['cpu_part'])},
                             separators=(',', ':')), flush=True)


def task_memory_end(state):
    """Metrics of the outermost task (None for a nested worker)."""
    if state is None:
        current = _TASK_MEMORY.get()
        if current is not None:
            current['depth'] -= 1
        return None
    _TASK_MEMORY.reset(state['token'])
    end = vm_status_kib('VmHWM')
    marks = dict(state['marks'])
    basis = {phase: 'marked' for phase in marks}
    for phase in ('read', 'decode'):
        if phase not in marks and 'compute' in marks:
            # Streaming readers interleave reading, decoding and the kernel.
            marks[phase], basis[phase] = marks['compute'], 'fused_with_compute'
    cumulative = max(v for v in (state['before_hwm'], end) if v is not None) if (state['before_hwm'] or end) else None
    faults, began_faults = page_faults(), state.get('faults')
    major, minor = ((faults[0] - began_faults[0], faults[1] - began_faults[1]) if faults and began_faults else (None, None))
    return dict(own_peak_supported=state['supported'],
                own_peak_rss_kib=end if state['supported'] else None,
                base_rss_after_reset_kib=state['base_after_reset'],
                **({'own_peak_reset_error': state['reason']} if not state['supported'] else {}),
                process_peak_rss_before_task_kib=state['before_hwm'],
                # The invocations (pre-warms apart) this process handled before the task's own
                process_invocations_before=state['invocations_before'],
                # The mapped files a pre-warm of this process read and the mebibytes it wrote once
                # (None: not asked)
                process_libraries_loaded=_PREPARED.get('libraries_loaded'),
                process_backed_memory_mib=_PREPARED.get('backed_memory_mib'),
                # The process's page faults during the task. A major fault waits for a page of a mapped
                # file (the first run of library code in an execution environment); a minor one maps
                # memory.
                task_major_page_faults=major, task_minor_page_faults=minor,
                cumulative_peak_rss_kib=cumulative,
                phase_rss_kib={phase: marks.get(phase) for phase in PHASES},
                phase_rss_basis={phase: basis.get(phase, 'missing') for phase in PHASES},
                # The execution environment's CPU (cpu_implementer, cpu_part, cpu_variant; cpu_model).
                **cpu_identity())


def processors():
    """Processors this process may use (a Lambda function sees two to six, by its memory size)."""
    import os
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)
