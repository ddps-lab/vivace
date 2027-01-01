"""Vivace executes temporal SQL over interval histories."""

__all__ = ["History", "SQLSession"]


def __getattr__(name):
    # Workers execute compiled plans and do not need the SQL parser.
    if name in __all__:
        from . import interval_sql

        return getattr(interval_sql, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
