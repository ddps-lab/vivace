"""Adversarial checks of the numerical reconstruction with only the standard library."""

import csv
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from evaluation import comparison, selection, study, validate
from evaluation.inventory import check_inputs
from evaluation.scope import GOALS, main_records, paper, workload
from reproduce import PRIMARY, exports, output_directory, rebuild
from reproduction.common import EvidenceError, end_to_end, p90, unique


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = study.calculate()
        cls.data["checks"] = validate.validate(cls.data)

    def test_paper(self):
        self.assertGreater(check_inputs(), 250)
        self.assertTrue(self.data["checks"])
        self.assertEqual(len(PRIMARY), 18)
        self.assertEqual(len(self.data["selection"]), 116)
        self.assertEqual(sum(r["candidates"] for r in self.data["selection"] if r["goal"] == "L"), 596)
        self.assertEqual(len({(r["case"], r["selected"]) for r in self.data["selection"]}), 112)
        self.assertEqual([r["cases"] for r in self.data["fig10a"]], [15, 20, 30])

    def test_latency_ratios_use_separate_minima(self):
        case = dict(case="example", source="h4", query="R3b")
        predictions = {"a": (2, 1), "b": (4, 1)}
        observations = {"a": (9, 1), "b": (3, 1)}
        a, b = selection.prediction_errors(case, predictions, observations)
        self.assertEqual((a["predicted_ratio"], a["measured_ratio"]), (1, 3))
        self.assertEqual((a["ratio_q_error"], b["ratio_q_error"]), (3, 2))
        self.assertEqual((a["latency_q_error"], b["latency_q_error"]), (4.5, 4 / 3))
        self.assertEqual(len(unique(self.data["q-error"], "case", "config")), 596)

    def test_intermittent_comparison(self):
        rates = {(r["workload"], r["engine"]): r for r in self.data["fig12c"]}
        self.assertEqual(len(rates), 6)
        for workload in ("TPC-BiH", "SpotLake"):
            values = [rates[workload, k] for k in ("Athena Best", "Vivace L", "Vivace C")]
            for row in values:
                self.assertAlmostEqual(row["queries_per_hour"] * row["mean_cents"], 38.4)
            self.assertLess(values[0]["queries_per_hour"], values[1]["queries_per_hour"])
            self.assertLess(values[1]["queries_per_hour"], values[2]["queries_per_hour"])
        batches = self.data["batches"]
        self.assertEqual(len(batches), 48)
        for row in self.data["fig12d"]:
            for arm in ("L", "C"):
                runs = [x for x in batches if x["queries"] == row["queries"] and x["engine"] == "Vivace " + arm]
                self.assertEqual({x["batch"] for x in runs}, {1, 2, 3})
                self.assertEqual(row[f"Vivace_{arm}_s"], sorted(x["execution_s"] for x in runs)[1])
                self.assertEqual(row[f"Vivace_{arm}_total_s"], sorted(x["total_s"] for x in runs)[1])

    def test_component_clocks(self):
        self.assertEqual(end_to_end(0.3334, 0.5554), 0.888)
        self.assertAlmostEqual(p90([0, 10, 20]), 18)
        # The median of two sums cannot in general be split into two medians.
        trials = [
            dict(
                case="x",
                config="y",
                repeat=i,
                graph_s=a,
                execution_s=b,
                answer="direct",
                min_prior_calls=1,
                usd=3,
                lambda_usd=1,
                storage_usd=1,
                dynamodb_usd=1,
            )
            for i, (a, b) in enumerate([(1, 4), (2, 2), (3, 1)], 1)
        ]
        values = selection.observations(trials)["x", "y"]
        self.assertEqual((values["candidate_s"], values["execution_s"]), (4, 2))
        self.assertEqual(comparison.athena_cost(0), comparison.athena_cost(10 * 2**20))
        self.assertEqual(comparison.athena_cost(10 * 2**20 + 1), 55 / 2**20)

    def test_fail_closed(self):
        records = main_records("selection-trials", workload())
        for bad in (
            dict(usd="0"),
            dict(min_prior_calls="0"),
            dict(answer="unknown"),
            dict(repeat="3"),
            dict(execution_s="nan"),
            dict(storage_usd="-1"),
        ):
            with self.subTest(bad=bad), self.assertRaises(EvidenceError):
                selection.observations([dict(records[0], **bad), *records[1:]])
        with self.assertRaises(EvidenceError):
            selection.observations(records[1:])
        with self.assertRaises(EvidenceError):
            unique(self.data["table4"] * 2, "case")

    def test_thresholds(self):
        # Both time and charge must clear the dominance threshold.
        points = {"a": (1, 1), "b": (1.25, 1.25), "c": (1.25, 1.24), "d": (1.24, 1.25)}
        self.assertEqual(selection.nondominated(points, 1.25), {"a", "c", "d"})
        self.assertEqual(selection.minimize({"a": (1, 4), "b": (1.1, 2), "c": (1.101, 1)}, 10)[0], "b")
        self.assertEqual(self.data["sensitivity"][-1]["graphs"], 681)

    def test_idle_evidence(self):
        trials = self.data["idle"]
        self.assertEqual(len(trials), 116)
        self.assertEqual(sum(r["initial_starts"] for r in trials), 3037)
        self.assertEqual(sum(r["tasks"] - r["unused"] for r in trials), 504)
        self.assertEqual(sum(r["tasks"] > r["unused"] for r in trials), 31)
        self.assertEqual(sum(r["warm_under"] for r in self.data["memory-summary"]), 23)

    def test_all_one_year_pairs(self):
        from statistics import median

        short = [r for r in self.data["windows"] if r["window"] == "year"]
        self.assertEqual(len(short), 12)
        self.assertEqual(
            [(r["scale"], r["query"]) for r in short if r["yearly_s"] > r["key_s"]], [("h4", "R6")]
        )
        saving = [100 * (1 - r["yearly_s"] / r["key_s"]) for r in short]
        self.assertAlmostEqual(min(saving), -8.82079851439)
        self.assertEqual(round(median(saving), 1), 27.6)

    def test_reported_selections(self):
        self.assertEqual(GOALS, {"L": 15, "C": 100})
        rows = main_records("candidates", workload())
        for goal, percentage in GOALS.items():
            current = unique([r for r in rows if str(percentage) in r["percentages"].split()], "case")
            self.assertEqual(current.keys(), workload().keys())
            for result in self.data["selection"]:
                if result["goal"] == goal:
                    self.assertEqual(result["selected"], current[result["case"]]["config"])

    def test_fixed_memory_repeats(self):
        self.assertEqual(
            sorted((r["arm"], int(r["trial"])) for r in paper("fixed-stages")),
            [(arm, i) for arm in "ABCD" for i in range(1, 4)],
        )

    def test_shared_selections(self):
        sampled = self.data["selection"]
        pairs = {(r["case"], r["goal"]): r for r in sampled}
        self.assertEqual(
            {k for k, g in pairs if pairs[k, "L"]["selected"] == pairs[k, "C"]["selected"]},
            {"q14", "q25", "q34", "q38"},
        )

    def test_check_only(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as log:
            path = Path(tmp) / "output"
            rebuild(path, check_only=True)
            self.assertFalse(path.exists())
            self.assertIn("Published results verified.", log.getvalue())

    def test_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with redirect_stdout(StringIO()) as log:
                rebuild(path)
            self.assertIn("Athena Best", log.getvalue())
            self.assertEqual({p.relative_to(path).as_posix() for p in path.rglob("*.csv")}, set(PRIMARY.values()))
            self.assertFalse((path / "details").exists())
            with redirect_stdout(StringIO()):
                rebuild(path, details=True)
            self.assertEqual(
                list(self.data["checks"][0]), ["location", "metric", "computed", "expected", "digits"]
            )
            paths = dict(exports(self.data, details=True))
            self.assertEqual(set(paths), set(self.data))
            self.assertEqual(len(list(path.rglob("*.csv"))), len(paths))
            for name, expected in self.data.items():
                with (path / paths[name]).open(encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                if name in {"fig10a", "fig10b", "removal-pairs"}:
                    expected = [{k: v for k, v in row.items() if k != "arm"} for row in expected]
                self.assertEqual(list(rows[0]), list(expected[0]))
                self.assertEqual(len(rows), len(expected))
                for raw, row in zip(rows, expected, strict=True):
                    for key, value in row.items():
                        if isinstance(value, float):
                            self.assertAlmostEqual(
                                float(raw[key]), value, delta=max(1, abs(value)) * 1e-11
                            )
                        else:
                            self.assertEqual(raw[key], "" if value is None else str(value))

    def test_protect_unrelated_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            keep = folder / "notes"
            keep.write_text("preserve")
            with self.assertRaises(EvidenceError):
                output_directory(folder)
            dest = output_directory(folder / "new")
            self.assertEqual(output_directory(dest), dest)
            (dest / "headlines.csv").symlink_to(keep)
            with self.assertRaises(EvidenceError):
                output_directory(dest)
            self.assertEqual(keep.read_text(), "preserve")


if __name__ == "__main__":
    unittest.main()
