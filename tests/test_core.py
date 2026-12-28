"""Tests for the deterministic numerical core."""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine import core


def _synthetic_prices(forward=100.5, discount_factor=0.995, years=30.0 / 365.0, sigma=0.2):
    strikes = np.linspace(80.0, 120.0, 21)
    calls = core.black76_call(forward, strikes, years, discount_factor, sigma)
    puts = calls - discount_factor * (forward - strikes)
    rows = []
    for strike, call, put in zip(strikes, calls, puts):
        call = max(float(call), 1e-12)
        put = max(float(put), 1e-12)
        rows.append((float(strike), call * 0.99, call * 1.01, put * 0.99, put * 1.01))
    return np.asarray(rows, dtype=float)


def test_black76_parity_and_discounting():
    forward, strike, years, discount_factor, sigma = 100.5, 95.0, 0.25, 0.98, 0.22
    call = float(core.black76_call(forward, strike, years, discount_factor, sigma))
    put = call - discount_factor * (forward - strike)
    assert put > 0.0
    # Put-call parity holds by construction of the put price.
    assert call - put == pytest.approx(discount_factor * (forward - strike), abs=1e-12)
    # Expired or zero-volatility calls collapse to discounted intrinsic value.
    assert float(core.black76_call(forward, strike, 0.0, discount_factor, sigma)) == pytest.approx(
        discount_factor * (forward - strike)
    )
    assert float(core.black76_call(forward, strike, years, discount_factor, 0.0)) == pytest.approx(
        discount_factor * (forward - strike)
    )


def test_lognormal_density_cdf_and_quantile_are_consistent():
    forward, years, sigma, discount_factor = 100.0, 0.5, 0.25, 0.97
    strikes = np.linspace(40.0, 180.0, 141)
    eps = 1e-3

    cdf = core.lognormal_cdf(forward, strikes, years, sigma)
    pdf = core.lognormal_pdf(forward, strikes, years, sigma)

    # Breeden-Litzenberger: dC/dK = -DF * (1 - CDF(K)) and d2C/dK2 = DF * pdf(K).
    call_plus = core.black76_call(forward, strikes + eps, years, discount_factor, sigma)
    call_minus = core.black76_call(forward, strikes - eps, years, discount_factor, sigma)
    call_mid = core.black76_call(forward, strikes, years, discount_factor, sigma)
    numeric_call_derivative = (call_plus - call_minus) / (2.0 * eps)
    assert np.allclose(
        numeric_call_derivative,
        -discount_factor * (1.0 - cdf),
        rtol=1e-5,
        atol=1e-7,
    )
    numeric_second_derivative = (call_plus - 2.0 * call_mid + call_minus) / (eps * eps)
    assert np.allclose(
        numeric_second_derivative,
        discount_factor * pdf,
        rtol=1e-3,
        atol=1e-6,
    )
    # The density is the derivative of the CDF.
    cdf_plus = core.lognormal_cdf(forward, strikes + eps, years, sigma)
    cdf_minus = core.lognormal_cdf(forward, strikes - eps, years, sigma)
    numeric_cdf_derivative = (cdf_plus - cdf_minus) / (2.0 * eps)
    assert np.allclose(numeric_cdf_derivative, pdf, rtol=1e-5, atol=1e-7)

    # The density integrates to one over the positive half-line.
    log_grid = np.geomspace(1e-2, 1e5, 40001)
    integrand = core.lognormal_pdf(forward, log_grid, years, sigma) * log_grid
    mass = float(np.trapezoid(integrand, np.log(log_grid)))
    assert mass == pytest.approx(1.0, abs=1e-4)
    assert float(core.lognormal_cdf(forward, 1e-2, years, sigma)) == pytest.approx(0.0, abs=1e-9)
    assert float(core.lognormal_cdf(forward, 1e5, years, sigma)) == pytest.approx(1.0, abs=1e-9)

    for probability in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99):
        quantile = core.lognormal_quantile(forward, years, sigma, probability)
        recovered = float(core.lognormal_cdf(forward, quantile, years, sigma))
        assert recovered == pytest.approx(probability, abs=1e-9)


def test_parity_forward_recovers_synthetic_forward_and_discount_factor():
    rows = _synthetic_prices()
    result = core.parity_forward(rows, 100.0)
    assert result["forward"] == pytest.approx(100.5, abs=1e-9)
    assert result["discount_factor"] == pytest.approx(0.995, abs=1e-12)
    assert result["raw_parity_df"] == pytest.approx(0.995, abs=1e-12)
    assert result["parity_pairs"] >= 5


def test_parity_forward_caps_discount_factor_and_reestimates_forward():
    forward, years, sigma = 100.0, 30.0 / 365.0, 0.2
    strikes = np.linspace(92.0, 108.0, 9)
    calls = core.black76_call(forward, strikes, years, 1.0, sigma)
    puts = calls - 1.01 * (forward - strikes)
    rows = []
    for strike, call, put in zip(strikes, calls, puts):
        call = float(call)
        put = float(put)
        rows.append((float(strike), call * 0.99, call * 1.01, put * 0.99, put * 1.01))
    result = core.parity_forward(np.asarray(rows), 100.0)
    assert result["raw_parity_df"] == pytest.approx(1.01, abs=1e-6)
    assert result["discount_factor"] == 1.0
    assert result["forward"] == pytest.approx(forward, abs=1e-6)


def test_parity_forward_falls_back_to_wider_band():
    forward, discount_factor, years, sigma = 100.5, 0.995, 30.0 / 365.0, 0.2
    strikes = np.array([82.5, 85.0, 115.0, 117.5, 120.0])
    calls = core.black76_call(forward, strikes, years, discount_factor, sigma)
    puts = calls - discount_factor * (forward - strikes)
    rows = []
    for strike, call, put in zip(strikes, calls, puts):
        call = float(call)
        put = float(put)
        rows.append((float(strike), call * 0.99, call * 1.01, put * 0.99, put * 1.01))
    result = core.parity_forward(np.asarray(rows), 100.0)
    assert result["parity_pairs"] == 5
    assert result["discount_factor"] == pytest.approx(discount_factor, abs=1e-12)
    assert result["forward"] == pytest.approx(forward, abs=1e-9)


def test_parity_forward_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="five numeric columns"):
        core.parity_forward(np.zeros((3, 4)), 100.0)
    with pytest.raises(ValueError, match="Spot must be positive"):
        core.parity_forward(_synthetic_prices(), 0.0)
    two_strikes = _synthetic_prices()[:2]
    with pytest.raises(ValueError, match="Not enough valid put-call parity pairs"):
        core.parity_forward(two_strikes, 100.0)


def test_prepare_quotes_builds_sorted_otm_call_equivalents():
    forward, discount_factor, years, sigma = 100.5, 0.995, 30.0 / 365.0, 0.2
    base = _synthetic_prices(forward, discount_factor, years, sigma)
    extra = np.array(
        [
            # Zero bid and crossed market on the used OTM side are invalid.
            [91.0, 0.0, 1.0, 0.0, 1.0],
            [93.0, 0.5, 0.6, 2.0, 1.5],
            [109.0, 2.0, 1.5, 0.5, 0.6],
            # Valid but outside the 0.35F..1.90F support filter.
            [20.0, 5.0, 5.2, 0.1, 0.2],
            [250.0, 0.5, 0.6, 0.01, 0.02],
            # Non-finite rows are dropped before filtering.
            [np.nan, 1.0, 1.2, 0.5, 0.6],
        ]
    )
    rows = np.vstack([base, extra])
    obs = core.prepare_quotes(rows, 100.0, forward, discount_factor)
    strikes = obs[:, 0]
    assert np.all(np.diff(strikes) > 0)
    assert np.all(strikes >= core.SUPPORT_LOW_RATIO * forward)
    assert np.all(strikes <= core.SUPPORT_HIGH_RATIO * forward)
    assert np.all(obs[:, 2] > 0)
    assert np.all(obs[:, 3] > obs[:, 2])
    assert np.allclose(obs[:, 1], (obs[:, 2] + obs[:, 3]) / 2.0)

    below = obs[obs[:, 0] < forward]
    above = obs[obs[:, 0] >= forward]
    assert np.all(below[:, 4] == 1.0)
    assert np.all(above[:, 4] == 0.0)
    # Put-parity calls shift the put bid/ask by DF * (F - K).
    for strike, mid, low, high, kind in below:
        shift = discount_factor * (forward - strike)
        original_put_low = low - shift
        assert mid == pytest.approx(original_put_low + shift + (high - low) / 2.0)
    # Direct calls keep their original bid/ask and mid.
    for strike, mid, low, high, kind in above:
        assert mid == pytest.approx((low + high) / 2.0)


def test_prepare_quotes_rejects_unusable_chains():
    rows = _synthetic_prices()
    with pytest.raises(ValueError, match="No valid out-of-the-money quotes"):
        core.prepare_quotes(rows[:, :5] * np.array([1, 0, 0, 0, 0]), 100.0, 100.5, 0.995)
    with pytest.raises(ValueError, match="Too few OTM quotes"):
        core.prepare_quotes(rows[:3], 100.0, 100.5, 0.995)
    with pytest.raises(ValueError, match="five numeric columns"):
        core.prepare_quotes(np.zeros((3, 4)), 100.0, 100.5, 0.995)


def test_fit_constrained_produces_convex_decreasing_curve_and_density():
    forward, discount_factor, years, sigma = 100.5, 0.995, 30.0 / 365.0, 0.2
    rows = _synthetic_prices(forward, discount_factor, years, sigma)
    parity = core.parity_forward(rows, 100.0)
    obs = core.prepare_quotes(rows, 100.0, parity["forward"], parity["discount_factor"])
    fit = core.fit_constrained(
        parity["forward"], parity["discount_factor"], obs[:, 0], obs[:, 1], years
    )

    assert fit["grid"].shape == (core.GRID_POINTS,)
    assert fit["grid"][0] == pytest.approx(obs[:, 0].min())
    assert fit["grid"][-1] == pytest.approx(obs[:, 0].max())
    assert fit["density_strikes"].shape == (core.GRID_POINTS - 2,)
    np.testing.assert_allclose(fit["density_strikes"], fit["grid"][1:-1])

    calls = fit["calls"]
    assert np.all(np.diff(calls) <= 1e-9), "call curve must be non-increasing"
    assert np.all(np.diff(calls, n=2) >= -1e-9), "call curve must be convex"
    assert np.all(calls >= 0.0)
    assert np.all(fit["density"] >= 0.0)
    assert np.all(fit["masses"] >= 0.0)
    assert np.all(np.diff(fit["cdf"]) >= -1e-12)
    assert fit["cdf"][0] == pytest.approx(fit["left_tail"])
    assert fit["cdf"][-1] == pytest.approx(1.0 - fit["right_tail"])
    assert 0.0 <= fit["cdf"][0] <= fit["cdf"][-1] <= 1.0
    assert fit["left_tail"] >= 0.0
    assert fit["right_tail"] >= 0.0
    assert fit["interior_mass"] == pytest.approx(fit["masses"].sum())
    assert fit["total_mass"] == pytest.approx(1.0)
    assert fit["left_tail"] + fit["interior_mass"] + fit["right_tail"] == pytest.approx(1.0)
    step = float(fit["grid"][1] - fit["grid"][0])
    assert fit["density"].sum() * step + fit["left_tail"] + fit["right_tail"] == pytest.approx(1.0)
    assert fit["forward_gap"] == pytest.approx(0.0, abs=0.05)
    assert fit["rmse"] < 0.05
    assert np.allclose(fit["call_at_obs"], np.interp(obs[:, 0], fit["grid"], calls))


def test_fit_constrained_is_deterministic():
    rows = _synthetic_prices()
    parity = core.parity_forward(rows, 100.0)
    obs = core.prepare_quotes(rows, 100.0, parity["forward"], parity["discount_factor"])
    first = core.fit_constrained(
        parity["forward"], parity["discount_factor"], obs[:, 0], obs[:, 1], 30.0 / 365.0
    )
    second = core.fit_constrained(
        parity["forward"], parity["discount_factor"], obs[:, 0], obs[:, 1], 30.0 / 365.0
    )
    for key in first:
        if isinstance(first[key], np.ndarray):
            np.testing.assert_array_equal(first[key], second[key])
        else:
            assert first[key] == second[key]


def test_fit_constrained_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="at least five"):
        core.fit_constrained(100.0, 0.995, [90, 95, 100, 105], [10, 6, 3, 1], 0.1)
    with pytest.raises(ValueError, match="finite"):
        core.fit_constrained(100.0, 0.995, [90, 95, 100, 105, 110], [10, 6, np.nan, 1, 0.5], 0.1)
    with pytest.raises(ValueError, match="Strikes must be positive"):
        core.fit_constrained(100.0, 0.995, [0, 95, 100, 105, 110], [10, 6, 3, 1, 0.5], 0.1)
    with pytest.raises(ValueError, match="mids nonnegative"):
        core.fit_constrained(100.0, 0.995, [90, 95, 100, 105, 110], [10, 6, -1, 1, 0.5], 0.1)
    with pytest.raises(ValueError, match="positive strike range"):
        core.fit_constrained(100.0, 0.995, [100, 100, 100, 100, 100], [1, 1, 1, 1, 1], 0.1)
    with pytest.raises(ValueError, match="grid_points"):
        core.fit_constrained(
            100.0, 0.995, [90, 95, 100, 105, 110], [10, 6, 3, 1, 0.5], 0.1, grid_points=10
        )


def test_fit_lognormal_recovers_synthetic_volatility():
    forward, discount_factor, years, sigma = 100.5, 0.995, 30.0 / 365.0, 0.2
    rows = _synthetic_prices(forward, discount_factor, years, sigma)
    parity = core.parity_forward(rows, 100.0)
    obs = core.prepare_quotes(rows, 100.0, parity["forward"], parity["discount_factor"])
    fit = core.fit_lognormal(
        parity["forward"], parity["discount_factor"], obs[:, 0], obs[:, 1], years
    )
    assert fit["sigma"] == pytest.approx(sigma, abs=1e-4)
    assert fit["rmse"] < 1e-4
    assert fit["call_at_obs"].shape == obs[:, 0].shape

    with pytest.raises(ValueError, match="at least three"):
        core.fit_lognormal(100.0, 0.995, [90, 100], [10, 3], 0.1)
    with pytest.raises(ValueError, match="at least three"):
        core.fit_lognormal(100.0, 0.995, [90, 95, 100], [10, 5], 0.1)
    with pytest.raises(ValueError, match="finite"):
        core.fit_lognormal(100.0, 0.995, [90, 95, np.inf], [10, 5, 1], 0.1)


def test_holdout_split_is_deterministic_and_keeps_endpoints_in_calibration():
    calibration, holdout = core._holdout_split(25)
    assert np.array_equal(np.flatnonzero(holdout), np.array([2, 6, 10, 14, 18, 22]))
    assert calibration[0] and calibration[-1]
    assert not holdout[0] and not holdout[-1]
    assert np.all(calibration != holdout)
    assert int(calibration.sum() + holdout.sum()) == 25
    again_calibration, again_holdout = core._holdout_split(25)
    assert np.array_equal(calibration, again_calibration)
    assert np.array_equal(holdout, again_holdout)
    with pytest.raises(ValueError, match="at least 20"):
        core._holdout_split(19)


def test_holdout_evaluation_does_not_use_held_out_quotes_for_fitting():
    forward, discount_factor, years, sigma = 100.5, 0.995, 30.0 / 365.0, 0.2
    rows = _synthetic_prices(forward, discount_factor, years, sigma)
    parity = core.parity_forward(rows, 100.0)
    obs = core.prepare_quotes(rows, 100.0, parity["forward"], parity["discount_factor"])
    calibration, holdout = core._holdout_split(len(obs))
    baseline = core.evaluate_holdout(parity["forward"], parity["discount_factor"], obs, years)

    assert baseline["holdout_n"] == int(holdout.sum())
    assert baseline["calibration_n"] == int(calibration.sum())
    assert baseline["holdout_n"] + baseline["calibration_n"] == len(obs)
    assert baseline["holdout_indices"] == np.flatnonzero(holdout).tolist()
    assert set(baseline["holdout_indices"]).isdisjoint(np.flatnonzero(calibration).tolist())

    # Manual calibration-only fits reproduce the held-out predictions exactly.
    cal_fit = core.fit_constrained(
        parity["forward"],
        parity["discount_factor"],
        obs[calibration, 0],
        obs[calibration, 1],
        years,
    )
    ln_fit = core.fit_lognormal(
        parity["forward"],
        parity["discount_factor"],
        obs[calibration, 0],
        obs[calibration, 1],
        years,
    )
    pred_c = np.interp(obs[holdout, 0], cal_fit["grid"], cal_fit["calls"])
    pred_l = core.black76_call(
        parity["forward"], obs[holdout, 0], years, parity["discount_factor"], ln_fit["sigma"]
    )
    assert baseline["holdout_rmse_constrained"] == pytest.approx(
        float(np.sqrt(np.mean((pred_c - obs[holdout, 1]) ** 2)))
    )
    assert baseline["holdout_rmse_lognormal"] == pytest.approx(
        float(np.sqrt(np.mean((pred_l - obs[holdout, 1]) ** 2)))
    )

    # Perturbing held-out quotes only changes the held-out error, never the fit.
    perturbed = obs.copy()
    perturbed[holdout, 1] += 0.5
    after = core.evaluate_holdout(parity["forward"], parity["discount_factor"], perturbed, years)
    assert after["calibration_rmse_constrained"] == pytest.approx(
        baseline["calibration_rmse_constrained"]
    )
    assert after["calibration_rmse_lognormal"] == pytest.approx(
        baseline["calibration_rmse_lognormal"]
    )
    assert after["holdout_rmse_constrained"] == pytest.approx(
        float(np.sqrt(np.mean((pred_c - perturbed[holdout, 1]) ** 2)))
    )
    assert after["holdout_rmse_lognormal"] == pytest.approx(
        float(np.sqrt(np.mean((pred_l - perturbed[holdout, 1]) ** 2)))
    )
    assert after["holdout_rmse_constrained"] > baseline["holdout_rmse_constrained"]
    assert after["holdout_rmse_lognormal"] > baseline["holdout_rmse_lognormal"]


def test_build_surface_is_deterministic_and_internally_consistent(synthetic_quotes):
    rows = synthetic_quotes(strikes=np.linspace(80.0, 120.0, 25))
    first = core.build_surface("2022-06-30", 30, "2022-07-29", 29, 100.0, rows)
    second = core.build_surface("2022-06-30", 30, "2022-07-29", 29, 100.0, rows)

    assert first["meta"] == second["meta"]
    for name, values in first["arrays"].items():
        np.testing.assert_array_equal(values, second["arrays"][name])

    meta = first["meta"]
    assert meta["key"] == "2022-06-30|30"
    assert meta["date"] == "2022-06-30"
    assert meta["target"] == 30
    assert meta["expiry"] == "2022-07-29"
    assert meta["dte"] == 29
    assert meta["n_quotes"] == meta["n_calls"] + meta["n_put_parity"]
    assert meta["holdout_n"] + meta["calibration_n"] == meta["n_quotes"]
    assert meta["total_mass"] == pytest.approx(1.0)
    assert meta["left_tail"] + meta["interior_mass"] + meta["right_tail"] == pytest.approx(1.0)
    assert meta["implied_rate"] == pytest.approx(
        -math.log(meta["discount_factor"]) / (29.0 / 365.0)
    )
    assert meta["forward"] == pytest.approx(100.5, abs=1e-6)
    assert meta["discount_factor"] == pytest.approx(0.995, abs=1e-9)
    assert meta["rmse_constrained"] < 0.05
    assert meta["rmse_lognormal"] < 1e-4
    assert meta["holdout_rmse_constrained"] < 0.1
    assert meta["holdout_rmse_lognormal"] < 1e-3
    assert meta["forward_gap_constrained"] == pytest.approx(
        meta["forward_implied_constrained"] - meta["forward"]
    )

    arrays = first["arrays"]
    assert arrays["grid"].shape == (core.GRID_POINTS,)
    assert arrays["density_strikes"].shape == (core.GRID_POINTS - 2,)
    assert arrays["density_c"].shape == (core.GRID_POINTS - 2,)
    assert arrays["density_l"].shape == (core.GRID_POINTS - 2,)
    assert arrays["cdf_c"].shape == (core.GRID_POINTS,)
    assert arrays["cdf_l"].shape == (core.GRID_POINTS,)
    assert arrays["calls_c"].shape == (core.GRID_POINTS,)
    assert arrays["calls_l"].shape == (core.GRID_POINTS,)
    assert arrays["obs_k"].shape == (meta["n_quotes"],)
    assert np.all(arrays["density_c"] >= 0.0)
    assert np.all(arrays["density_l"] > 0.0)
    assert np.all(np.diff(arrays["cdf_c"]) >= -1e-12)
    assert np.all(np.diff(arrays["cdf_l"]) >= -1e-12)
    assert np.all(np.diff(arrays["calls_c"]) <= 1e-9)
    assert np.all(np.diff(arrays["calls_c"], n=2) >= -1e-9)
    assert np.all(np.diff(arrays["calls_l"]) < 0.0)
    assert np.all(np.diff(arrays["calls_l"], n=2) > 0.0)
    np.testing.assert_allclose(
        arrays["obs_call_c"], np.interp(arrays["obs_k"], arrays["grid"], arrays["calls_c"])
    )
    np.testing.assert_allclose(
        arrays["obs_call_l"],
        core.black76_call(
            meta["forward"],
            arrays["obs_k"],
            29.0 / 365.0,
            meta["discount_factor"],
            meta["sigma_lognormal"],
        ),
        atol=1e-12,
    )

    with pytest.raises(ValueError, match="DTE must be positive"):
        core.build_surface("2022-06-30", 30, "2022-06-30", 0, 100.0, rows)
