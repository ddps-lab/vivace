"""`settings.with_profile`: a stored settings document plans with the time form, request accounting, slots, client rates and policies of another profile."""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from vivace.planner_fast import settings
from vivace.planner_v5 import time_form
from vivace.planner_v5.model import Accounting as RequestAccounting

PROFILE = Path(settings.__file__).parent / "profiles" / "default" / "planner_profile.json"


@dataclass(frozen=True)
class Document:
    arms: dict
    policies: dict = field(default_factory=dict)
    profile: dict = field(default_factory=dict)
    memory_constants_origin: dict = field(default_factory=dict)


def document(**change):
    profile = json.loads(PROFILE.read_text())
    arms = {
        name: dict(
            constants="old",
            slots={},
            accounting=RequestAccounting(),
            select_options={**(profile.get("select_options") or {}), **options, **change},
        )
        for name, options in profile["objectives"].items()
    }
    return Document(
        arms, dict(kept=1), memory_constants_origin=dict(sha256=profile.get("memory_constants_sha256"))
    )


def test_the_document_takes_what_the_profile_fixes_and_keeps_the_rest():
    raw = json.loads(PROFILE.read_text())
    before = document()
    after = settings.with_profile(before, PROFILE)
    constants, accounting, _ = time_form.load(settings.load_profile(PROFILE)["time_form"]["path"])
    for name, arm in after.arms.items():
        assert arm["constants"] == constants and arm["slots"] == {
            int(k): v for k, v in raw["slots"].items()
        }
        assert all(
            getattr(arm["accounting"], k) == v
            for k, v in {**(accounting or {}), **(raw.get("accounting") or {})}.items()
        )
        assert arm["select_options"] == before.arms[name]["select_options"]
    assert after.policies == {"kept": 1, **raw["policies"]} and after.profile["client"] == raw["client"]
    assert before.arms["planner"]["constants"] == "old"


def test_a_document_with_other_objective_options_is_refused():
    with pytest.raises(ValueError, match="does not fit"):
        settings.with_profile(document(latency_bound_factor=1.5), PROFILE)


def test_the_time_form_is_the_one_the_profile_names():
    assert (
        json.loads(PROFILE.read_text())["time_form"]["sha256"]
        == hashlib.sha256((PROFILE.parent / "time_form.json").read_bytes()).hexdigest()
    )
