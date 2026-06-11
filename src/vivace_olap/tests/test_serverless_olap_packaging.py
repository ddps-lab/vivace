from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from vivace_olap.packaging.build_lambda_package import build_all_packages


class ServerlessOlapPackagingTests(unittest.TestCase):
    def test_role_packages_import_handlers_and_exclude_non_runtime_sources(self) -> None:
        with tempfile.TemporaryDirectory(prefix="serverless_olap_pkg_") as tmpdir:
            roots = build_all_packages(Path(tmpdir))

            self.assertEqual(set(roots), {"coordinator", "worker", "merge"})
            self.assertTrue((roots["coordinator"] / "vivace_olap" / "lambda_exec" / "worker_handler.py").exists())
            self.assertTrue((roots["coordinator"] / "vivace_olap" / "lambda_exec" / "engine.py").exists())
            self.assertTrue((roots["coordinator"] / "vivace_olap" / "lambda_exec" / "replay.py").exists())
            self.assertTrue((roots["coordinator"] / "vivace_olap" / "baselines").exists())
            self.assertFalse((roots["coordinator"] / "vivace_olap" / "serverless_lab").exists())
            self.assertFalse((roots["worker"] / "vivace_olap" / "tests").exists())
            self.assertFalse((roots["worker"] / "query_engine_container").exists())
            self.assertTrue((roots["worker"] / "vivace_olap" / "carriers" / "count_delta.py").exists())
            self.assertTrue((roots["worker"] / "vivace_olap" / "lambda_exec" / "replay_plan.py").exists())
            self.assertTrue((roots["worker"] / "vivace_olap" / "lambda_exec" / "basis_replay.py").exists())
            self.assertTrue((roots["worker"] / "vivace_olap" / "lambda_exec" / "custom_logical_plan.py").exists())
            self.assertTrue((roots["worker"] / "vivace_olap" / "lambda_exec" / "observers.py").exists())
            self.assertTrue((roots["worker"] / "vivace_olap" / "lambda_exec" / "logical_plan.py").exists())
            self.assertTrue((roots["worker"] / "vivace_olap" / "ir" / "macros.py").exists())
            self.assertTrue((roots["worker"] / "vivace_olap" / "planner" / "physical.py").exists())

            import_checks = {
                "coordinator": "from vivace_olap.lambda_exec.coordinator_handler import lambda_handler",
                "coordinator_single": "from vivace_olap.lambda_exec.worker_handler import run_execution_request",
                "worker": "from vivace_olap.lambda_exec.worker_handler import lambda_handler",
                "merge": "from vivace_olap.lambda_exec.merge_handler import lambda_handler",
            }
            for role, snippet in import_checks.items():
                package_role = "coordinator" if role == "coordinator_single" else role
                env = {
                    **os.environ,
                    "PYTHONPATH": str(roots[package_role]),
                }
                completed = subprocess.run(
                    [sys.executable, "-c", snippet],
                    cwd=tmpdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    completed.returncode,
                    0,
                    f"{role} import failed\nstdout={completed.stdout}\nstderr={completed.stderr}",
                )


if __name__ == "__main__":
    unittest.main()
