"""The store of the exchange has prices of its own; without them a plan costs what it cost with one store."""

from types import SimpleNamespace

import numpy as np
import pytest

from vivace.planner_fast import candidates as cd
from vivace.planner_fast import terms

RATES = dict(s3_get=4e-7, s3_put=5e-6, dynamodb_rru=1.25e-7, dynamodb_wru=6.25e-7)
ZONE = dict(get=3e-8, put=1.13e-6)
ACCOUNTING = SimpleNamespace(
    wru_task=9.0, wru_per_ref=0.5, rru_task=6.0, inline_output_bytes=8192, control_puts=3, control_gets=2
)


def record(n=2, **fields):
    zero = np.zeros(n)
    return dict(
        dict(
            rows=zero + 100.0,
            source_bytes=zero + 1e6,
            source_gets=zero + 7.0,
            exchange_gets=zero + 5.0,
            request_waves=zero,
            output_bytes=zero + 1024 + 24 * 100_000.0,
            output_objects=1.0,
        ),
        **fields,
    )


def test_one_store_prices_all_requests_alike():
    units = (10.0, 20.0, 3.0, 40.0, 50.0)
    assert cd.request_usd(units, RATES) == pytest.approx(30 * 4e-7 + 3 * 5e-6 + 40 * 6.25e-7 + 50 * 1.25e-7)


def test_the_store_of_the_exchange_is_priced_by_request_type():
    units = (10.0, 20.0, 3.0, 40.0, 50.0)
    prices = terms.exchange_store_prices(RATES, ZONE)
    assert cd.request_usd(units, prices) == pytest.approx(
        10 * 4e-7 + 20 * 3e-8 + 3 * 1.13e-6 + 40 * 6.25e-7 + 50 * 1.25e-7
    )


def test_inline_only_stages_do_not_fetch_exchanged_objects():
    levels = dict(output_bytes=np.array([[128, 8192], [128, 8193]]))
    assert terms.fetched_inputs([[2, 3]], levels, 8192).tolist() == [[0, 0], [2, 3]]
    assert terms.fetched_inputs([[2, 3]], levels, 0).tolist() == [[2, 3], [2, 3]]


@pytest.mark.parametrize(
    "fields",
    [
        {},
        dict(source_gets=np.array([17.0, 23.0])),
        dict(output_bytes=np.array([2000.0, 1024 + 24 * 5e5])),
        dict(put_objects=np.array([2.0, 2.0]), output_refs=4.0),
    ],
)
def test_the_floor_reads_the_same_units_as_the_price(fields):
    constants = SimpleNamespace(
        form="refit_v4",
        t0=0.1,
        w0=0.1,
        k_byte=1e-8,
        k_row=1e-7,
        k_event=1e-7,
        k_x=0.003,
        sigma=0.25,
        cores_limit=3.73,
        core_mb=1769,
        burst_bytes=1e18,
        sustained_bytes_per_second=1e8,
        d0=0.2,
        d1=0.0,
        s1=0.0,
        slowest=1.2,
        a0=0.1,
        u0=None,
        control_job_s=0.0,
    )
    rule = cd.Floor(
        constants,
        [1769, 5120],
        accounting=ACCOUNTING,
        request_wave_seconds=0.03,
        prices=terms.exchange_store_prices(RATES, ZONE),
    )
    made = record(**fields)
    quick, general = rule.stage_parts(2, made)["units"], rule.units_of(2, made)
    assert quick == pytest.approx(general)
    whole = cd.request_units([made], [2], ACCOUNTING, True)
    assert [float(np.sum(v)) for v in whole] == pytest.approx(
        [a + b for a, b in zip(quick, (0.0, 2.0, 3.0, 0.0, 0.0, 0.0))]
    )
