"""Four fixed microbenchmark scalars, independent of workload fitting.

The reference worker has 5,120 MiB of memory.
The v3 fit never changes these values. Reader parallelism changes exposed
request waves and critical-path bytes, not the single-flow transfer rate.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class PhysicalConstants:
    t_inv: float = 0.14259470526274445  # m5.invoke.5120.startup_s
    t_task: float = 0.09161080099875107  # m1.5120.task_s
    t_req: float = 0.03040532709444936  # m3.5120.get_range.latency_s
    beta: float = 8.383668435763458e-09  # m3.5120.get_range.seconds_per_byte


PHYSICAL = PhysicalConstants()


def critical_path_bytes(sizes, workers):
    """Maximum object/span volume in each concurrent request wave."""
    if type(workers) is not int or workers < 1:
        raise ValueError('Positive request concurrency required')
    sizes=list(sizes)
    return sum(max(sizes[i:i+workers]) for i in range(0,len(sizes),workers))
