"""Exercise the installed package outside the repository and without Python path overrides."""

import importlib
import pkgutil
import subprocess
import sys
from importlib.metadata import distribution
from importlib.resources import files
from pathlib import Path


def test_installed_package(tmp_path):
    subprocess.run(
        [sys.executable, "-I", "-B", str(Path(__file__).resolve())],
        cwd=tmp_path,
        check=True,
    )


if __name__ == "__main__":
    import vivace
    from vivace import History, SQLSession, interval_sql

    assert distribution("vivace").metadata["Name"] == vivace.__name__
    profiles = files(vivace) / "planner_fast" / "profiles"
    assert (profiles / "base-memory.json").is_file()
    for profile in ("planner_profile", "memory_constants", "time_form"):
        assert (profiles / "default" / f"{profile}.json").is_file()
    assert History is interval_sql.History
    assert SQLSession is interval_sql.SQLSession
    for entry in pkgutil.walk_packages(vivace.__path__, vivace.__name__ + "."):
        module = importlib.import_module(entry.name)
        for name in getattr(module, "__all__", ()):
            getattr(module, name)
