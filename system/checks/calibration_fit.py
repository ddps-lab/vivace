"""Fit worker and stage timings to the training workload."""

from dataclasses import dataclass
from itertools import combinations
from statistics import median

import numpy as np

from reproduction.common import group, number, require, unique

TASK_TERMS = ("t0", "per_byte", "w0", "k_byte", "k_row", "k_event", "k_x")


@dataclass
class Stage:
    workers: np.ndarray
    eligible: np.ndarray
    fused: bool
    rounds: np.ndarray
    volume: np.ndarray
    read: np.ndarray
    merged: np.ndarray
    fetched: np.ndarray
    cores: np.ndarray

    @classmethod
    def from_rows(cls, rows, *, worker_filter=None):
        def values(field):
            return np.array([number(row[field]) for row in rows])

        require({int(r["worker"]) for r in rows} == set(range(len(rows))), "Worker indices")
        require(len({r["fused"] for r in rows}) == 1, "Inconsistent stage fusion")
        require(all(r["fused"] in ("0", "1") for r in rows), "Stage fusion flag")
        fused = rows[0]["fused"] == "1"
        require(not fused or len(rows) == 1, "Only a singleton stage can be fused")
        units = values("row_units")
        zeros = np.zeros_like(units)
        memory = values("memory_mib")
        require(np.all(memory > 0), "Worker memory")
        eligible = np.ones(len(rows), dtype=bool)
        if worker_filter is not None:
            eligible = np.array([worker_filter(r) for r in rows], dtype=bool)
        return cls(
            values("worker_s"),
            eligible,
            fused,
            values("read_rounds"),
            values("bytes"),
            units if rows[0]["stage"] == "0" else zeros,
            zeros if rows[0]["stage"] == "0" else units,
            values("fetched_inputs"),
            np.minimum(3.73, memory / 1769),
        )

    def features(self, sigma):
        g = np.where(self.cores >= 1, sigma + (1 - sigma) / self.cores, 1 / self.cores)
        return np.column_stack(
            (
                self.rounds,
                self.volume,
                g * (not self.fused),
                g * self.volume,
                g * self.read,
                g * self.merged,
                g * self.fetched,
            )
        )


def observations(rows, train, *, excluded=(), worker_filter=None):
    """Use all workers by default and always keep the complete stage for its maximum."""
    unique(rows, "case", "goal", "stage", "worker")
    runs = group(rows, "case", "goal")
    expected = {(c, g) for c in train for g in ("L", "C")} - set(excluded)
    require(set(runs) == expected, "Unexpected or missing first-round calibration run")
    stages, overhead, residual = [], [], []
    for key, run in sorted(runs.items()):
        require(len({r["job_s"] for r in run}) == 1, (key, "job duration"))
        by_stage = group(run, "stage")
        require(set(by_stage) == {str(i) for i in range(len(by_stage))}, (key, "stage indices"))
        levels = [Stage.from_rows(by_stage[str(i)], worker_filter=worker_filter) for i in range(len(by_stage))]
        stages.extend(levels)
        widths = [len(s.workers) for s in levels if not s.fused]
        overhead.append((1, len(widths), sum(w - 16 for w in widths if w > 32)))
        residual.append(number(run[0]["job_s"]) - sum(s.workers.max() for s in levels))
    return stages, np.array(overhead, dtype=float), np.array(residual)


def nonnegative_fit(matrix, target):
    """Enumerate active columns in the nonnegative least-squares fit."""
    gram, rhs = matrix.T @ matrix, matrix.T @ target
    answer = np.zeros(len(rhs))
    best = float("inf")
    for width in range(1, len(rhs) + 1):
        for active in combinations(range(len(rhs)), width):
            cols = list(active)
            sub = gram[np.ix_(cols, cols)]
            if np.linalg.matrix_rank(sub) < width:
                continue
            weights = np.linalg.solve(sub, rhs[cols])
            if np.any(weights < 0):
                continue
            error = target @ target - rhs[cols] @ weights
            if error < best:
                best = error
                answer.fill(0)
                answer[cols] = weights
    return answer


def fit(stages, overhead, residual):
    """The archived merged-row fit. No validation times or candidate scores enter here."""
    used = [s for s in stages if s.eligible.any()]
    y = np.concatenate([s.workers[s.eligible] for s in used])
    # Each stage in a calibration run has equal total squared weight.
    weight = np.concatenate([np.full(n, 1 / np.sqrt(n)) for n in (s.eligible.sum() for s in used)])
    floor = 0.04
    best = float("inf")
    for fraction in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3):
        x = np.vstack([s.features(fraction)[s.eligible] for s in used])
        w = weight / (y + floor)
        for _ in range(4):
            beta = nonnegative_fit(x * w[:, None], y * w)
            predicted = x @ beta
            w = weight / np.sqrt((y + floor) * (predicted + floor))
        loss = np.sum(weight**2 * np.log((predicted + floor) / (y + floor)) ** 2)
        if loss < best:
            best, sigma, coeff = loss, fraction, beta

    values = dict(zip(TASK_TERMS, coeff, strict=True))
    # The historical fit tested a transfer term independent of CPU. The engine
    # retains its measured burst and sustained rate, with no extra linear term.
    require(values.pop("per_byte") == 0, "Unexpected linear transfer term")
    values["sigma"] = sigma
    values["a0"], values["d0"], values["s1"] = nonnegative_fit(overhead, residual)
    ratios = []
    for stage in stages:
        mask = stage.eligible
        if len(mask) >= 4 and mask.sum() >= 0.6 * len(mask):
            times = stage.features(sigma) @ coeff
            if times.max() > floor:
                ratios.append(stage.workers[mask].max() / times[mask].max())
    values["slowest"] = median(ratios)
    return {k: float(f"{v:.4g}") for k, v in values.items()}
