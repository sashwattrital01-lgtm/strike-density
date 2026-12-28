"""Read-only research interface for Strike Density.

`catalog()` and `analyze(params)` serve compact committed artifacts offline.
No network calls or model fitting happen at request time.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import core

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODELS = {
    "constrained": "Constrained convex curve",
    "lognormal": "Lognormal baseline",
}
VIEWS = {
    "density": "Risk-neutral density",
    "calls": "Call prices vs quotes",
    "cdf": "Cumulative probability",
}


@lru_cache(maxsize=1)
def _load():
    metadata = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    with np.load(DATA_DIR / "surfaces.npz", allow_pickle=False) as handle:
        arrays = {name: handle[name].copy() for name in handle.files}
    surfaces = {}
    for index, item in enumerate(metadata["surfaces"]):
        surfaces[item["key"]] = (index, item)
    dates = sorted({item["date"] for item in metadata["surfaces"]}, reverse=True)
    targets = sorted({item["target"] for item in metadata["surfaces"]})
    return metadata, arrays, surfaces, dates, targets


def _controls():
    _, _, _, dates, targets = _load()
    return [
        {
            "key": "date",
            "label": "Quote date (month-end)",
            "type": "select",
            "default": core.DEFAULT_DATE if core.DEFAULT_DATE in dates else dates[0],
            "options": [{"value": item, "label": item} for item in dates],
        },
        {
            "key": "horizon",
            "label": "Target maturity",
            "type": "select",
            "default": core.DEFAULT_HORIZON
            if int(core.DEFAULT_HORIZON) in targets
            else str(targets[0]),
            "options": [
                {
                    "value": str(item),
                    "label": f"≈{item} days (nearest listed expiry)",
                }
                for item in targets
            ],
        },
        {
            "key": "model",
            "label": "Calibrated curve",
            "type": "select",
            "default": "constrained",
            "options": [{"value": key, "label": label} for key, label in MODELS.items()],
        },
        {
            "key": "view",
            "label": "Chart view",
            "type": "select",
            "default": "density",
            "options": [{"value": key, "label": label} for key, label in VIEWS.items()],
        },
        {
            "key": "level",
            "label": "Probability interval level",
            "type": "range",
            "min": 80,
            "max": 99,
            "step": 1,
            "default": 95,
            "unit": "%",
        },
    ]


def catalog():
    metadata, _, _, dates, targets = _load()
    controls = _controls()
    provenance = metadata["provenance"]
    return {
        "title": "Strike Density",
        "description": (
            "Recover the risk-neutral terminal price distribution implied by real SPY "
            "option quotes with a convex, monotone call curve, a fitted lognormal "
            "baseline, probability intervals and quote repricing diagnostics."
        ),
        "source": provenance["source"],
        "source_url": provenance["source_url"],
        "snapshot": (
            f"{min(dates)} to {max(dates)} · {len(dates)} month-end SPY chains · "
            f"{len(dates) * len(targets)} calibrated surfaces · real end-of-day option quotes"
        ),
        "methods": [
            (
                "Infer the forward and discount factor from near-ATM put-call parity pairs, "
                "capping the discount factor at one to respect nonnegative USD rates."
            ),
            (
                "Convert out-of-the-money puts to synthetic calls through parity and fit a "
                "convex, monotone decreasing call curve by nonnegative least squares."
            ),
            (
                "Differentiate the calibrated call curve twice (Breeden-Litzenberger) to obtain "
                "the risk-neutral terminal density; compare with a fitted lognormal baseline."
            ),
            (
                "Report forward consistency, tail mass, probability intervals and "
                "strike-by-strike quote repricing diagnostics."
            ),
            (
                "All probabilities are risk-neutral and conditional on observed quote support; "
                "they are not real-world odds or trading advice."
            ),
        ],
        "controls": controls,
    }


def _round(value, digits=6):
    number = float(value)
    if not math.isfinite(number):
        return None
    if abs(number) < 1e-12:
        return 0.0
    return round(number, digits)


def _strike_label(value):
    return f"{float(value):.2f}"


def _level_label(level):
    if abs(level - round(level)) < 1e-9:
        return str(int(round(level)))
    return f"{level:g}"


def _constrained_quantile(probability, cdf, grid):
    if probability < float(cdf[0]) - 1e-12:
        return float(grid[0]), -1
    if probability > float(cdf[-1]) + 1e-12:
        return float(grid[-1]), 1
    return float(np.interp(probability, cdf, grid)), 0


def _validate(params):
    if not isinstance(params, dict):
        raise ValueError("params must be a dictionary")
    _, _, surfaces, dates, targets = _load()
    controls = _controls()
    allowed = {control["key"] for control in controls}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown parameter(s): {', '.join(sorted(unknown))}")
    settings = {control["key"]: control["default"] for control in controls}
    settings.update(params)
    date = settings["date"]
    if not isinstance(date, str) or date not in dates:
        raise ValueError("Invalid date. Choose a listed month-end quote date.")
    horizon = settings["horizon"]
    if not isinstance(horizon, str) or horizon not in {str(item) for item in targets}:
        raise ValueError("Invalid horizon. Choose a listed target maturity.")
    model = settings["model"]
    if not isinstance(model, str) or model not in MODELS:
        raise ValueError("Invalid model. Choose constrained or lognormal.")
    view = settings["view"]
    if not isinstance(view, str) or view not in VIEWS:
        raise ValueError("Invalid view. Choose density, calls or cdf.")
    level = settings["level"]
    if isinstance(level, bool) or not isinstance(level, (int, float)):
        raise ValueError("Invalid level. Choose a numeric probability level between 80 and 99.")
    level = float(level)
    if not math.isfinite(level) or not (80.0 <= level <= 99.0):
        raise ValueError("Invalid level. Choose a probability level between 80 and 99.")
    key = f"{date}|{int(horizon)}"
    if key not in surfaces:
        raise ValueError(f"No calibrated surface for {date} at {horizon} days.")
    return settings, key


def analyze(params):
    """Analyze one quote date and target maturity from the compact artifact."""
    settings, key = _validate(params)
    _, arrays, surfaces, _, _ = _load()
    index, meta = surfaces[key]
    date = settings["date"]
    horizon = int(settings["horizon"])
    model = settings["model"]
    view = settings["view"]
    level = float(settings["level"])
    level_text = _level_label(level)

    grid = arrays["grid"][index]
    density_strikes = arrays["density_strikes"][index]
    density_c = arrays["density_c"][index]
    density_l = arrays["density_l"][index]
    cdf_c = arrays["cdf_c"][index]
    cdf_l = arrays["cdf_l"][index]
    offsets = arrays["obs_offsets"]
    start, stop = int(offsets[index]), int(offsets[index + 1])
    obs_k = arrays["obs_k"][start:stop]
    obs_mid = arrays["obs_mid"][start:stop]
    obs_lo = arrays["obs_lo"][start:stop]
    obs_hi = arrays["obs_hi"][start:stop]
    obs_kind = arrays["obs_kind"][start:stop]
    obs_call_c = arrays["obs_call_c"][start:stop]
    obs_call_l = arrays["obs_call_l"][start:stop]

    F = float(meta["forward"])
    DF = float(meta["discount_factor"])
    T = float(meta["dte"]) / 365.0
    sigma = float(meta["sigma_lognormal"])
    alpha = (1.0 - level / 100.0) / 2.0

    lo_c, side_lo_c = _constrained_quantile(alpha, cdf_c, grid)
    hi_c, side_hi_c = _constrained_quantile(1.0 - alpha, cdf_c, grid)
    lo_l = core.lognormal_quantile(F, T, sigma, alpha)
    hi_l = core.lognormal_quantile(F, T, sigma, 1.0 - alpha)
    if model == "constrained":
        low, high = lo_c, hi_c
        low_limited, high_limited = side_lo_c != 0, side_hi_c != 0
        rmse = float(meta["rmse_constrained"])
        implied_forward = float(meta["forward_implied_constrained"])
        gap = float(meta["forward_gap_constrained"])
        left_tail = float(meta["left_tail"])
        right_tail = float(meta["right_tail"])
        interior_mass = float(meta["interior_mass"])
        cdf_at_forward = float(np.interp(F, grid, cdf_c))
    else:
        low, high = lo_l, hi_l
        low_limited, high_limited = False, False
        rmse = float(meta["rmse_lognormal"])
        implied_forward = F
        gap = 0.0
        left_tail = 0.0
        right_tail = 0.0
        interior_mass = 1.0
        cdf_at_forward = float(core.lognormal_cdf(F, F, T, sigma))
    prob_above_forward = (1.0 - cdf_at_forward) * 100.0
    mass_pct = (left_tail + interior_mass + right_tail) * 100.0

    metrics = [
        {
            "label": "Forward",
            "value": _round(F, 4),
            "unit": "$/share",
            "detail": (
                f"Spot ${float(meta['spot']):.2f} · discount factor {DF:.4f} · "
                f"{int(meta['parity_pairs'])} parity pairs"
            ),
        },
        {
            "label": "Quote repricing RMSE",
            "value": _round(rmse, 4),
            "unit": "$/share",
            "detail": (
                f"Constrained ${float(meta['rmse_constrained']):.4f} · "
                f"Lognormal ${float(meta['rmse_lognormal']):.4f} · "
                f"{int(meta['n_quotes'])} OTM quotes"
            ),
        },
        {
            "label": "Forward consistency gap",
            "value": _round(gap, 5),
            "unit": "$/share",
            "detail": (
                f"Implied E[S_T] ${implied_forward:.2f} vs parity forward ${F:.2f} · "
                f"mass {mass_pct:.1f}% · tails L/R {left_tail * 100:.2f}%/{right_tail * 100:.2f}%"
            ),
        },
        {
            "label": f"{level_text}% probability interval width",
            "value": _round(high - low, 4),
            "unit": "$/share",
            "detail": (
                f"${low:.2f}–${high:.2f} · lognormal ${lo_l:.2f}–${hi_l:.2f}"
                + (" · support-limited" if (low_limited or high_limited) else "")
            ),
        },
    ]

    if view == "density":
        points = [
            {
                "x": _strike_label(k),
                "a": _round(density_c[j], 8),
                "b": _round(density_l[j], 8),
            }
            for j, k in enumerate(density_strikes)
        ]
        chart = {
            "title": (
                f"Risk-neutral terminal density · {date} · {int(meta['dte'])}d to {meta['expiry']}"
            ),
            "unit": "Density per $1 of strike",
            "a": "Constrained",
            "b": "Lognormal",
            "points": points,
        }
    elif view == "cdf":
        points = [
            {
                "x": _strike_label(k),
                "a": _round(cdf_c[j], 6),
                "b": _round(cdf_l[j], 6),
            }
            for j, k in enumerate(grid)
        ]
        chart = {
            "title": f"Terminal price CDF · {date} · {int(meta['dte'])}d to {meta['expiry']}",
            "unit": "Probability",
            "a": "Constrained CDF",
            "b": "Lognormal CDF",
            "points": points,
        }
    else:
        fitted = obs_call_c if model == "constrained" else obs_call_l
        fitted_label = "Constrained call" if model == "constrained" else "Lognormal call"
        points = [
            {
                "x": _strike_label(obs_k[j]),
                "a": _round(fitted[j], 4),
                "b": _round(obs_mid[j], 4),
                "lo": _round(obs_lo[j], 4),
                "hi": _round(obs_hi[j], 4),
            }
            for j in range(len(obs_k))
        ]
        chart = {
            "title": (
                f"Call prices vs observed quotes · {date} · {int(meta['dte'])}d to {meta['expiry']}"
            ),
            "unit": "$ per share",
            "a": fitted_label,
            "b": "Observed mid",
            "points": points,
        }

    rows = []
    for j in range(len(obs_k)):
        rows.append(
            {
                "Strike": _round(obs_k[j], 2),
                "Quote": "Call" if obs_kind[j] == 0 else "Put parity call",
                "Observed mid": _round(obs_mid[j], 4),
                "Bid": _round(obs_lo[j], 4),
                "Ask": _round(obs_hi[j], 4),
                "Constrained call": _round(obs_call_c[j], 4),
                "Lognormal call": _round(obs_call_l[j], 4),
                "Constrained error": _round(obs_call_c[j] - obs_mid[j], 4),
                "Lognormal error": _round(obs_call_l[j] - obs_mid[j], 4),
                "Constrained inside spread": bool(
                    obs_lo[j] - 1e-9 <= obs_call_c[j] <= obs_hi[j] + 1e-9
                ),
                "Lognormal inside spread": bool(
                    obs_lo[j] - 1e-9 <= obs_call_l[j] <= obs_hi[j] + 1e-9
                ),
            }
        )

    support_note = ""
    if low_limited or high_limited:
        support_note = (
            " Requested interval reaches the observed strike support and is clipped there."
        )
    note = (
        "Risk-neutral distribution only, not real-world odds or trading advice. "
        "Units: USD per share for prices and strikes, density per $1 of strike. "
        f"Calibrated on {int(meta['n_quotes'])} valid out-of-the-money call-equivalent quotes "
        f"from strikes ${grid[0]:.1f}–${grid[-1]:.1f}; "
        "zero-bid, crossed and extreme-strike quotes excluded. "
        f"Target {horizon}d uses nearest listed expiry {meta['expiry']} ({int(meta['dte'])} days). "
        f"{MODELS[model]} selected at {level_text}% interval level." + support_note
    )

    extra = {
        "date": date,
        "expiry": meta["expiry"],
        "target_days": horizon,
        "dte": int(meta["dte"]),
        "spot": _round(meta["spot"], 4),
        "forward": _round(F, 4),
        "discount_factor": _round(DF, 6),
        "raw_parity_df": _round(meta["raw_parity_df"], 6),
        "implied_rate_pct": _round(float(meta["implied_rate"]) * 100.0, 4),
        "sigma_lognormal": _round(sigma, 6),
        "model": model,
        "view": view,
        "level": _round(level, 2),
        "probability_above_forward_pct": _round(prob_above_forward, 4),
        "support": {
            "low": _round(grid[0], 4),
            "high": _round(grid[-1], 4),
            "grid_points": int(len(grid)),
            "density_points": int(len(density_strikes)),
        },
        "density_grid": {
            "strikes": [_round(k, 4) for k in density_strikes],
            "constrained_density": [_round(v, 8) for v in density_c],
            "lognormal_density": [_round(v, 8) for v in density_l],
            "unit": "1/USD",
            "strike_unit": "USD per share",
        },
        "cdf_grid": {
            "strikes": [_round(k, 4) for k in grid],
            "constrained_cdf": [_round(v, 6) for v in cdf_c],
            "lognormal_cdf": [_round(v, 6) for v in cdf_l],
        },
        "intervals": {
            "level": _round(level, 2),
            "model": model,
            "low": _round(low, 4),
            "high": _round(high, 4),
            "width": _round(high - low, 4),
            "low_support_limited": bool(low_limited),
            "high_support_limited": bool(high_limited),
            "constrained": {
                "low": _round(lo_c, 4),
                "high": _round(hi_c, 4),
                "low_support_limited": bool(side_lo_c != 0),
                "high_support_limited": bool(side_hi_c != 0),
            },
            "lognormal": {
                "low": _round(lo_l, 4),
                "high": _round(hi_l, 4),
            },
        },
        "fit": {
            "n_quotes": int(meta["n_quotes"]),
            "n_calls": int(meta["n_calls"]),
            "n_put_parity": int(meta["n_put_parity"]),
            "constrained_rmse": _round(meta["rmse_constrained"], 6),
            "lognormal_rmse": _round(meta["rmse_lognormal"], 6),
            "holdout_n": int(meta["holdout_n"]),
            "holdout_rmse_constrained": _round(meta["holdout_rmse_constrained"], 6),
            "holdout_rmse_lognormal": _round(meta["holdout_rmse_lognormal"], 6),
        },
        "tail_mass": {
            "constrained_left_pct": _round(float(meta["left_tail"]) * 100.0, 4),
            "constrained_right_pct": _round(float(meta["right_tail"]) * 100.0, 4),
            "constrained_interior_pct": _round(float(meta["interior_mass"]) * 100.0, 4),
            "constrained_total_pct": 100.0,
        },
        "forward_consistency": {
            "parity_forward": _round(F, 4),
            "constrained_implied": _round(meta["forward_implied_constrained"], 4),
            "constrained_gap": _round(meta["forward_gap_constrained"], 6),
            "lognormal_implied": _round(F, 4),
        },
    }

    return {
        "metrics": metrics,
        "chart": chart,
        "rows": rows,
        "note": note,
        "extra": extra,
    }
