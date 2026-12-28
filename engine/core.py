"""Numerical core for the Strike Density analytical base.

All functions here are deterministic and work on in-memory NumPy arrays.
Raw-data scanning and artifact writing live in engine.source and engine.build.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar, nnls
from scipy.special import ndtr, ndtri

GRID_POINTS = 81
SMOOTHING_LAMBDA = 1.0
FORWARD_WEIGHT = 1.0
TARGET_HORIZONS = (7, 14, 30, 60, 90)
DEFAULT_DATE = "2022-06-30"
DEFAULT_HORIZON = "30"
MIN_DISCOUNT_FACTOR = 0.95
PARITY_BAND = 0.10
PARITY_FALLBACK_BAND = 0.25
SUPPORT_LOW_RATIO = 0.35
SUPPORT_HIGH_RATIO = 1.90
HOLDOUT_MODULUS = 4
HOLDOUT_REMAINDER = 2


def black76_call(F, K, T, DF, sigma):
    """Discounted Black-76 call price for forward F and volatility sigma."""
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    if T <= 0 or sigma <= 0:
        return DF * np.maximum(F - K, 0.0)
    v = float(sigma) * math.sqrt(float(T))
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    d2 = d1 - v
    return DF * (F * ndtr(d1) - K * ndtr(d2))


def lognormal_pdf(F, K, T, sigma):
    """Risk-neutral lognormal terminal density with E[S_T] = F."""
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    v = float(sigma) * math.sqrt(float(T))
    d2 = (np.log(F / K) - 0.5 * v * v) / v
    return np.exp(-0.5 * d2 * d2) / (math.sqrt(2.0 * math.pi) * K * v)


def lognormal_cdf(F, K, T, sigma):
    """Risk-neutral lognormal CDF P(S_T <= K) with E[S_T] = F."""
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    v = float(sigma) * math.sqrt(float(T))
    d2 = (np.log(F / K) - 0.5 * v * v) / v
    return ndtr(-d2)


def lognormal_quantile(F, T, sigma, probability):
    """Risk-neutral lognormal quantile for E[S_T] = F."""
    v = float(sigma) * math.sqrt(float(T))
    z = float(ndtri(probability))
    return float(F) * math.exp(-0.5 * v * v + v * z)


def parity_forward(rows, spot):
    """Infer forward and discount factor from near-ATM put-call parity pairs.

    rows columns: strike, call_bid, call_ask, put_bid, put_ask.
    The raw regression slope gives DF_raw = -slope. Because USD rates were
    nonnegative over 2020-2022 and American quote noise often produces a
    slope slightly steeper than -1, DF is capped to [MIN_DISCOUNT_FACTOR, 1].
    The forward is then re-estimated at the capped DF.
    """
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] < 5:
        raise ValueError("Expected quote rows with five numeric columns")
    rows = rows[np.isfinite(rows[:, :5]).all(axis=1)]
    if not (0.0 < float(spot) < 1e5):
        raise ValueError("Spot must be positive and finite")
    rows = rows[(rows[:, 0] > 0) & (rows[:, 0] < 5.0 * float(spot))]
    K = rows[:, 0]
    cb, ca, pb, pa = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4]
    okc = (cb > 0) & (ca > cb)
    okp = (pb > 0) & (pa > pb)
    pair = okc & okp & (np.abs(K / float(spot) - 1.0) <= PARITY_BAND)
    if int(pair.sum()) < 5:
        pair = okc & okp & (np.abs(K / float(spot) - 1.0) <= PARITY_FALLBACK_BAND)
    n_pairs = int(pair.sum())
    if n_pairs < 3:
        raise ValueError(f"Not enough valid put-call parity pairs: {n_pairs}")
    cm = (cb + ca) / 2.0
    pm = (pb + pa) / 2.0
    y = cm[pair] - pm[pair]
    x = K[pair]
    design = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    raw_df = float(-coef[1])
    if not math.isfinite(raw_df) or raw_df <= 0:
        raise ValueError(f"Invalid parity discount factor: {raw_df}")
    df = min(max(raw_df, MIN_DISCOUNT_FACTOR), 1.0)
    forward = float(np.mean(x + (cm[pair] - pm[pair]) / df))
    if not (0.5 * float(spot) < forward < 1.5 * float(spot)):
        raise ValueError(f"Invalid parity forward {forward} for spot {spot}")
    return {
        "forward": forward,
        "discount_factor": df,
        "raw_parity_df": raw_df,
        "parity_pairs": n_pairs,
    }


def prepare_quotes(rows, spot, forward, discount_factor):
    """Build OTM call-equivalent quotes.

    For K >= F use valid call mids. For K < F convert valid put mids through
    put-call parity: C = P + DF * (F - K). Zero-bid, crossed, non-finite and
    extreme-strike rows are excluded. Returns an array with columns
    [strike, mid, bid, ask, kind] where kind is 0 for calls and 1 for puts.
    """
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] < 5:
        raise ValueError("Expected quote rows with five numeric columns")
    rows = rows[np.isfinite(rows[:, :5]).all(axis=1)]
    rows = rows[(rows[:, 0] > 0) & (rows[:, 0] < 5.0 * float(spot))]
    out = []
    for k, cb, ca, pb, pa in rows[:, :5]:
        if k >= float(forward):
            if cb > 0 and ca > cb:
                out.append((float(k), float((cb + ca) / 2.0), float(cb), float(ca), 0.0))
        else:
            if pb > 0 and pa > pb:
                shift = float(discount_factor) * (float(forward) - float(k))
                lo = float(pb + shift)
                hi = float(pa + shift)
                out.append((float(k), float((lo + hi) / 2.0), lo, hi, 1.0))
    if not out:
        raise ValueError("No valid out-of-the-money quotes after filtering")
    arr = np.asarray(sorted(out, key=lambda row: row[0]), dtype=float)
    keep = (arr[:, 0] >= SUPPORT_LOW_RATIO * float(forward)) & (
        arr[:, 0] <= SUPPORT_HIGH_RATIO * float(forward)
    )
    arr = arr[keep]
    if len(arr) < 8:
        raise ValueError(f"Too few OTM quotes after filtering: {len(arr)}")
    return arr


def _basis_matrix(grid):
    """Map nonnegative parameters to a convex, decreasing piecewise-linear call curve.

    Parameters are [C0, b, u_1, ..., u_{m-1}] where m = len(grid)-1:
      C_j = C0 - h*j*b - h * sum_l min(j, l) * u_l.
    Slopes satisfy s_j = -b - sum_{l>j} u_l, so s_0 <= ... <= s_{m-1} <= 0.
    """
    ng = len(grid)
    m = ng - 1
    h = float(grid[1] - grid[0])
    j = np.arange(ng)
    B = np.zeros((ng, ng), dtype=float)
    B[:, 0] = 1.0
    B[:, 1] = -h * j
    for ell in range(1, m):
        B[:, ell + 1] = -h * np.minimum(j, ell)
    return B, h


def fit_constrained(
    F,
    DF,
    strikes,
    mids,
    T,
    *,
    lam=SMOOTHING_LAMBDA,
    forward_weight=FORWARD_WEIGHT,
    grid_points=GRID_POINTS,
):
    """Fit a convex, monotone decreasing call curve with NNLS.

    The curve is parameterised by nonnegative slope increments, which makes
    monotonicity and convexity automatic. A soft boundary row enforces
    C(0) = DF * F (forward consistency) and an L2 penalty on slope increments
    smooths the implied density. The returned density is the discrete
    Breeden-Litzenberger second derivative on interior grid knots.
    """
    strikes = np.asarray(strikes, dtype=float)
    mids = np.asarray(mids, dtype=float)
    if strikes.ndim != 1 or mids.ndim != 1 or len(strikes) != len(mids) or len(strikes) < 5:
        raise ValueError("Need at least five strike/mid observations")
    if np.any(~np.isfinite(strikes)) or np.any(~np.isfinite(mids)):
        raise ValueError("Strike and mid arrays must be finite")
    if np.any(strikes <= 0) or np.any(mids < 0):
        raise ValueError("Strikes must be positive and mids nonnegative")
    order = np.argsort(strikes)
    strikes, mids = strikes[order], mids[order]
    kmin, kmax = float(strikes[0]), float(strikes[-1])
    if not kmax > kmin:
        raise ValueError("Need a positive strike range")
    if grid_points < 21:
        raise ValueError("grid_points must be at least 21")
    grid = np.linspace(kmin, kmax, int(grid_points))
    B, h = _basis_matrix(grid)
    ng = len(grid)
    m = ng - 1
    idx = np.clip(np.searchsorted(grid, strikes) - 1, 0, ng - 2)
    t = (strikes - grid[idx]) / h
    W = np.zeros((len(strikes), ng), dtype=float)
    W[np.arange(len(strikes)), idx] = 1.0 - t
    W[np.arange(len(strikes)), idx + 1] = t
    A = W @ B
    yy = mids.copy()
    extra_a = []
    extra_y = []
    if forward_weight > 0:
        row = np.zeros(ng, dtype=float)
        row[0] = 1.0
        row[1] = kmin
        row[2:] = kmin
        extra_a.append(float(forward_weight) * row)
        extra_y.append(float(forward_weight) * float(DF) * float(F))
    if lam > 0 and m > 1:
        R = np.zeros((m - 1, ng), dtype=float)
        R[np.arange(m - 1), np.arange(2, ng)] = float(lam)
        extra_a.extend(R)
        extra_y.extend(np.zeros(m - 1))
    if extra_a:
        A = np.vstack([A, np.asarray(extra_a, dtype=float)])
        yy = np.concatenate([yy, np.asarray(extra_y, dtype=float)])
    params, _ = nnls(A, yy, maxiter=10000)
    calls = B @ params
    intrinsic = float(DF) * np.maximum(float(F) - grid, 0.0)
    calls = np.maximum(calls, intrinsic)
    calls = np.maximum(calls, 0.0)
    slopes = np.diff(calls) / h
    increments = np.diff(slopes)
    # Numerical convexity guard; NNLS plus max with a convex function is convex.
    increments = np.maximum(increments, 0.0)
    masses = increments / float(DF)
    left_tail = max(0.0, 1.0 + float(slopes[0]) / float(DF))
    right_tail = max(0.0, -float(slopes[-1]) / float(DF))
    total = left_tail + float(masses.sum()) + right_tail
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Invalid fitted probability mass")
    masses = masses / total
    left_tail = left_tail / total
    right_tail = right_tail / total
    cdf = np.empty(ng, dtype=float)
    cdf[0] = left_tail
    cdf[1:-1] = left_tail + np.cumsum(masses)
    cdf[-1] = 1.0 - right_tail
    cdf = np.clip(np.maximum.accumulate(cdf), 0.0, 1.0)
    density = masses / h
    c0 = float(calls[0]) - float(slopes[0]) * kmin
    implied_forward = c0 / float(DF)
    call_at_obs = np.interp(strikes, grid, calls)
    rmse = float(np.sqrt(np.mean((call_at_obs - mids) ** 2)))
    return {
        "grid": grid,
        "calls": calls,
        "call_at_obs": call_at_obs,
        "rmse": rmse,
        "density_strikes": grid[1:-1],
        "density": density,
        "masses": masses,
        "cdf": cdf,
        "left_tail": left_tail,
        "right_tail": right_tail,
        "interior_mass": float(masses.sum()),
        "total_mass": float(left_tail + masses.sum() + right_tail),
        "forward_implied": float(implied_forward),
        "forward_gap": float(implied_forward - float(F)),
        "slopes": slopes,
    }


def fit_lognormal(F, DF, strikes, mids, T):
    """Fit a single lognormal volatility to call-equivalent mids."""
    strikes = np.asarray(strikes, dtype=float)
    mids = np.asarray(mids, dtype=float)
    if len(strikes) < 3 or len(strikes) != len(mids):
        raise ValueError("Need at least three strike/mid observations")
    if np.any(~np.isfinite(strikes)) or np.any(~np.isfinite(mids)):
        raise ValueError("Strike and mid arrays must be finite")

    def loss(sigma):
        model = black76_call(F, strikes, T, DF, sigma)
        return float(np.sum((model - mids) ** 2))

    result = minimize_scalar(loss, bounds=(0.01, 3.0), method="bounded", options={"xatol": 1e-7})
    sigma = float(result.x)
    call_at_obs = black76_call(F, strikes, T, DF, sigma)
    rmse = float(np.sqrt(np.mean((call_at_obs - mids) ** 2)))
    return {"sigma": sigma, "call_at_obs": call_at_obs, "rmse": rmse}


def _holdout_split(n):
    """Deterministic interior holdout split; endpoints stay in calibration."""
    if n < 20:
        raise ValueError("Need at least 20 observations for holdout evaluation")
    indices = np.arange(n)
    interior = (indices > 0) & (indices < n - 1)
    holdout = interior & (indices % HOLDOUT_MODULUS == HOLDOUT_REMAINDER)
    if int(holdout.sum()) < 3:
        holdout = interior & (indices % 2 == 0)
    calibration = ~holdout
    return calibration, holdout


def evaluate_holdout(F, DF, obs, T, *, lam=SMOOTHING_LAMBDA, forward_weight=FORWARD_WEIGHT):
    """Fit on calibration strikes only and score on held-out strikes."""
    calibration, holdout = _holdout_split(len(obs))
    k = obs[:, 0]
    mid = obs[:, 1]
    cal = fit_constrained(
        F, DF, k[calibration], mid[calibration], T, lam=lam, forward_weight=forward_weight
    )
    ln = fit_lognormal(F, DF, k[calibration], mid[calibration], T)
    held_k = k[holdout]
    held_mid = mid[holdout]
    pred_c = np.interp(held_k, cal["grid"], cal["calls"])
    pred_l = black76_call(F, held_k, T, DF, ln["sigma"])
    return {
        "holdout_n": int(holdout.sum()),
        "calibration_n": int(calibration.sum()),
        "holdout_rmse_constrained": float(np.sqrt(np.mean((pred_c - held_mid) ** 2))),
        "holdout_rmse_lognormal": float(np.sqrt(np.mean((pred_l - held_mid) ** 2))),
        "calibration_rmse_constrained": float(cal["rmse"]),
        "calibration_rmse_lognormal": float(ln["rmse"]),
        "holdout_indices": [int(v) for v in np.where(holdout)[0]],
    }


def build_surface(date, target, expiry, dte, spot, rows):
    """Run the complete deterministic calibration for one date/expiry surface."""
    rows = np.asarray(rows, dtype=float)
    parity = parity_forward(rows, spot)
    F = parity["forward"]
    DF = parity["discount_factor"]
    T = float(dte) / 365.0
    if T <= 0:
        raise ValueError("DTE must be positive")
    obs = prepare_quotes(rows, spot, F, DF)
    k = obs[:, 0]
    mid = obs[:, 1]
    constrained = fit_constrained(F, DF, k, mid, T)
    ln = fit_lognormal(F, DF, k, mid, T)
    grid = constrained["grid"]
    density_strikes = constrained["density_strikes"]
    sigma = ln["sigma"]
    calls_l = black76_call(F, grid, T, DF, sigma)
    density_l = lognormal_pdf(F, density_strikes, T, sigma)
    cdf_l = lognormal_cdf(F, grid, T, sigma)
    obs_call_l = black76_call(F, k, T, DF, sigma)
    holdout = evaluate_holdout(F, DF, obs, T)
    meta = {
        "key": f"{date}|{int(target)}",
        "date": str(date),
        "target": int(target),
        "expiry": str(expiry),
        "dte": int(dte),
        "spot": float(spot),
        "forward": float(F),
        "discount_factor": float(DF),
        "raw_parity_df": float(parity["raw_parity_df"]),
        "implied_rate": float(-math.log(DF) / T),
        "parity_pairs": int(parity["parity_pairs"]),
        "sigma_lognormal": float(sigma),
        "rmse_constrained": float(constrained["rmse"]),
        "rmse_lognormal": float(ln["rmse"]),
        "n_quotes": int(len(obs)),
        "n_calls": int(np.sum(obs[:, 4] == 0)),
        "n_put_parity": int(np.sum(obs[:, 4] == 1)),
        "left_tail": float(constrained["left_tail"]),
        "right_tail": float(constrained["right_tail"]),
        "interior_mass": float(constrained["interior_mass"]),
        "total_mass": float(constrained["total_mass"]),
        "forward_implied_constrained": float(constrained["forward_implied"]),
        "forward_gap_constrained": float(constrained["forward_gap"]),
        "holdout_n": int(holdout["holdout_n"]),
        "calibration_n": int(holdout["calibration_n"]),
        "holdout_rmse_constrained": float(holdout["holdout_rmse_constrained"]),
        "holdout_rmse_lognormal": float(holdout["holdout_rmse_lognormal"]),
        "calibration_rmse_constrained": float(holdout["calibration_rmse_constrained"]),
        "calibration_rmse_lognormal": float(holdout["calibration_rmse_lognormal"]),
    }
    return {
        "meta": meta,
        "arrays": {
            "grid": grid.astype(float),
            "density_strikes": density_strikes.astype(float),
            "density_c": constrained["density"].astype(float),
            "density_l": density_l.astype(float),
            "cdf_c": constrained["cdf"].astype(float),
            "cdf_l": cdf_l.astype(float),
            "calls_c": constrained["calls"].astype(float),
            "calls_l": calls_l.astype(float),
            "obs_k": obs[:, 0].astype(float),
            "obs_mid": obs[:, 1].astype(float),
            "obs_lo": obs[:, 2].astype(float),
            "obs_hi": obs[:, 3].astype(float),
            "obs_kind": obs[:, 4].astype(float),
            "obs_call_c": constrained["call_at_obs"].astype(float),
            "obs_call_l": obs_call_l.astype(float),
        },
    }
