"""Ownership and merge checks using the separately built package."""

import os
import subprocess
import sys
from pathlib import Path

from variants.period.build_exchange import build
import json


def test_checkout_and_exchange(tmp_path):
    root = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
    target = tmp_path / "src/vivace"
    signature = build(root / "src/vivace", target)
    variant = root / "variants/period"
    recorded = json.loads((variant / "measurement.json").read_bytes())
    assert signature["worker"] != signature["base"]
    assert signature == recorded
    assert len(signature["changed"]) == 8
    assert "observation_exec/compact_join.py" not in signature["changed"]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(str, [target.parent, target])),
        "PYTHONDONTWRITEBYTECODE": "1",
        "AWS_CONFIG_FILE": os.devnull,
        "AWS_SHARED_CREDENTIALS_FILE": os.devnull,
        "AWS_EC2_METADATA_DISABLED": "true",
        "POLARS_MAX_THREADS": "2",
    }
    env.pop("AWS_PROFILE", None)
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-c",
            os.devnull,
            "--import-mode=importlib",
            "-p",
            "no:cacheprovider",
            "--rootdir",
            str(tmp_path),
            "-q",
            str(variant / "period_cases.py"),
        ],
        check=True,
        cwd=tmp_path,
        env=env,
    )
