"""Graph preparation time of a candidate: what the client spends between the selection and the submission.

The latency of a query runs from its arrival to the result table.  After the selection the client builds
the submission graph of the selected plan, and that time differs between candidates: it follows the number
of links the graph holds between the tasks that send an exchange and the tasks that receive it.

    time link   a sender and a receiver of a time exchange: the source tasks and the time tasks of a
                time-exchange plan, or the key tasks and the time tasks of a join.  The receiver's plan
                names every sender's output as a child of its own, so the builder derives and writes one
                plan node per link.
    key link    a producer and a key task of a join's key exchange.  The receiver finds its parts by rule;
                the graph holds the pairing and no plan node per link.

A plan without an exchange has no link and its graph takes a few hundredths of a second at any task count
of the candidates, so nothing is added for it.

What the estimate stands for is the client time that depends on the selected candidate: turning the selected
plan into engine objects (`Planner.materialize`) and building its graph (builder, template encoding and
decoding, certification).  The rest of the selection time is the same for every candidate of a query and is
not part of it.  The two per-link times are measured on the client (build/preparation_values.py from the
output of build/submit_path.py) and stand in the planner profile under `client`:

    "client": {"graph_seconds_per_time_link": ..., "graph_seconds_per_key_link": ...}

They are client-side values like a0: read from a measurement, not fitted with the task constants.  The
selection adds the estimate to the forecast latency of a candidate before it compares candidates
(`Planner.select`); the forecast cost does not hold it (client time), and the memory admission does not use
it.  A profile without the item, or with zeros, selects exactly as without this module.
"""

from .settings import CLIENT_VALUES as VALUES, client_values as validated      # the names and their check stand with the profile


def links(plan):
    """(time links, key links) of a plan: per exchange, the tasks that send times the tasks that receive."""
    count = {}
    for level in plan.levels:
        count[level.role] = count.get(level.role, 0) + level.count
    extra = plan.extra
    if extra.get('exchange') is not None:                 # time exchange: source tasks, time tasks, root
        return float(count.get('leaf', 0) * count.get('reducer', 0)), 0.
    if extra.get('kind') == 'range':                      # join by key ranges: producers, key tasks, [time tasks], root
        return float(count.get('key', 0) * count.get('time', 0)), float(count.get('producer', 0) * count.get('key', 0))
    return 0., 0.


def seconds(client, plan):
    """Estimated graph preparation time of `plan` with the client values of the profile (0 without them)."""
    if not client:
        return 0.
    time_links, key_links = links(plan)
    return (float(client.get(VALUES[0]) or 0.) * time_links + float(client.get(VALUES[1]) or 0.) * key_links)
