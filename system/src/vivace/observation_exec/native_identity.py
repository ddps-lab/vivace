"""Canonical native primary-key representation, shared by predicates and clients."""
import json
from .algebra import NotAdmitted


def native_key(key, pk_columns):
    if set(key) != set(pk_columns):
        raise NotAdmitted("COHORT_KEY", "Cohort key must declare the full primary key")
    return json.dumps(
        {c: str(key[c]) for c in pk_columns}, ensure_ascii=False, separators=(",", ":")
    )
