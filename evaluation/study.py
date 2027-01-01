"""From input observations to one machine-readable table per plotted panel."""

from reproduction import example

from . import comparison, histories, layouts, selection, techniques, usage
from .billing import check_requests
from .scope import workload


def calculate():
    t = {}
    cases = workload()
    choices, sample, t["q-error"] = selection.collect(cases)
    check_requests(cases, choices)
    warm = comparison.warm(cases, choices)
    t["headlines"] = comparison.headlines(warm)
    t["orders"], t["spotlake"] = (
        [r for r in warm if r["workload"] == name] for name in ("TPC-BiH", "SpotLake")
    )
    t["example-changes"], t["example-totals"], _ = example.check()
    t["example-bounds"] = example.february_bounds()
    t["fig2-cost"], t["fig2-latency"] = histories.motivation(warm)
    t["table3"] = histories.inputs()
    t["table4"] = list(cases.values())
    t["registration"] = histories.registration()
    t["fig6"] = comparison.distribution_summary(t["orders"])
    t["fig7"] = [r for r in t["orders"] if r["source"] == "h16"]
    t["fig8"] = comparison.scaling(warm)
    t["coalescing"] = comparison.coalescing(cases)
    t["fig10a"], t["removal-pairs"] = techniques.removals(cases)
    t["fig10b"] = techniques.fixed()
    t["pruning"], t["pruning-choices"] = techniques.placements(cases)
    t["memory-summary"], t["memory"] = usage.memory(cases, choices)
    t["fig11a"] = [r for r in t["memory"] if r["by_time"]]
    t["fig11b"], t["budgets"] = selection.tolerance(choices, cases)
    t["selection"] = selection.compare(cases, choices, sample)
    t["table5"] = selection.table5(t["selection"])
    t["sensitivity"], t["expanded-choices"] = selection.sensitivity(cases, choices, sample)
    t["transfer"], t["refit-choices"] = selection.transfer(cases, sample, t["selection"])
    t["table6"], t["layout-cases"], t["windows"] = layouts.paired()
    t["layout-inputs"] = layouts.amplification()
    t["axis"] = techniques.axis(cases, choices)
    t["fig12ab"], t["idle"] = usage.inactivity(cases, choices, warm)
    t["fig12c"] = usage.frequency(warm)
    t["fig12d"], t["batches"] = usage.bursts()
    return t
