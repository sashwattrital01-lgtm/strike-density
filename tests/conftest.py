"""Shared deterministic synthetic inputs for the test suite."""

from __future__ import annotations

import numpy as np
import pytest

from engine import core


def _make_quotes(
    *,
    spot=100.0,
    forward=100.5,
    discount_factor=0.995,
    years=30.0 / 365.0,
    sigma=0.2,
    strikes=None,
    spread=0.01,
):
    """Build bid/ask rows whose mids follow exact Black-76 parity."""
    if strikes is None:
        strikes = np.linspace(80.0, 120.0, 21)
    strikes = np.asarray(strikes, dtype=float)
    calls = core.black76_call(forward, strikes, years, discount_factor, sigma)
    puts = calls - discount_factor * (forward - strikes)
    rows = []
    for strike, call, put in zip(strikes, calls, puts):
        call = max(float(call), 1e-12)
        put = max(float(put), 1e-12)
        call_half = spread * call
        put_half = spread * put
        rows.append(
            (
                float(strike),
                call - call_half,
                call + call_half,
                put - put_half,
                put + put_half,
            )
        )
    return np.asarray(rows, dtype=float)


@pytest.fixture
def synthetic_quotes():
    """Return a factory for deterministic Black-76 quote rows."""
    return _make_quotes


@pytest.fixture
def synthetic_surfaces(synthetic_quotes):
    """Return one synthetic surface per target horizon for the same quote date."""
    surfaces = []
    for target in core.TARGET_HORIZONS:
        dte = int(target)
        rows = synthetic_quotes(years=dte / 365.0, strikes=np.linspace(80.0, 120.0, 25))
        surfaces.append(
            {
                "date": "2022-06-30",
                "target": int(target),
                "expiry": f"2022-08-{(target % 20) + 1:02d}",
                "dte": dte,
                "spot": 100.0,
                "rows": rows,
            }
        )
    return surfaces
