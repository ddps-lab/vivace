from __future__ import annotations

import unittest

from vivace_olap.core.repeat_utils import all_trials, run_repeated, summarize_named_metrics, summarize_values


class RepeatUtilsTests(unittest.TestCase):
    def test_summarize_values_returns_basic_stats(self) -> None:
        summary = summarize_values([1.0, 2.0, 3.0])

        self.assertEqual(summary['n'], 3)
        self.assertEqual(summary['median'], 2.0)
        self.assertEqual(summary['mean'], 2.0)
        self.assertEqual(summary['min'], 1.0)
        self.assertEqual(summary['max'], 3.0)
        self.assertGreater(summary['stdev'], 0.0)

    def test_run_repeated_respects_warmup_and_repeats(self) -> None:
        calls: list[int] = []

        def factory() -> dict:
            calls.append(len(calls))
            return {'value': len(calls)}

        result = run_repeated(factory, repeats=3, warmup=2)

        self.assertEqual(result['repeats'], 3)
        self.assertEqual(result['warmup'], 2)
        self.assertEqual(len(result['trials']), 3)
        self.assertEqual(len(calls), 5)
        self.assertEqual([trial['value'] for trial in result['trials']], [3, 4, 5])

    def test_summarize_named_metrics_and_all_trials(self) -> None:
        trials = [
            {'a': 1.0, 'ok': True},
            {'a': 2.0, 'ok': True},
            {'a': 5.0, 'ok': True},
        ]

        metrics = summarize_named_metrics(trials, {'metric_a': lambda trial: trial['a']})

        self.assertEqual(metrics['metric_a']['median'], 2.0)
        self.assertTrue(all_trials(trials, lambda trial: trial['ok']))


if __name__ == '__main__':
    unittest.main()
