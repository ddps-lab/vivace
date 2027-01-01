"""Identify the released planner, its compiler and the runtime independently."""

import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PIN = BASE / "planner-identity.json"


def identity():
    from planner_fast import settings

    from vivace.observation_exec.runtime_options import planner_identity
    from vivace.planner_v5.compile_cache import compiler_identity

    package = BASE / "src/vivace/planner_fast"
    profile = package / "profiles/default/planner_profile.json"
    compiler = compiler_identity()
    return {
        "planner_identity": planner_identity(),
        "compiler_identity": compiler,
        "planning_identity": settings.planning_identity(package, profile, compiler),
    }


def verified():
    pin = json.loads(PIN.read_bytes())
    current = identity()
    if current != pin:
        changed = [k for k in current if current[k] != pin.get(k)]
        raise ValueError("Released planner identity mismatch: " + ", ".join(changed))
    return pin


if __name__ == "__main__":
    import argparse
    import sys

    sys.path.insert(0, str(BASE))

    from support.offline import install

    install()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--show", action="store_true", help="Print the current identities without checking the pin"
    )
    args = cli.parse_args()
    print(json.dumps(identity() if args.show else verified(), indent=2))
