"""Tests for the public catalog/analyze interface."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import engine


def _assert_json_safe(payload):
    json.dumps(payload, allow_nan=False)


def _validate_result(result, *, expected_date=None, expected_horizon=None):
    _assert_json_safe(result)
    assert set(result) == {"metrics", "chart", "rows", "note", "extra"}

    metrics = result["metrics"]
    assert isinstance(metrics, list) and len(metrics) == 4
    for metric in metrics:
        assert set(metric) == {"label", "value", "unit", "detail"}
        assert isinstance(metric["label"], str) and metric["label"]
        assert isinstance(metric["unit"], str) and metric["unit"]
        assert isinstance(metric["detail"], str) and metric["detail"]
        assert metric["value"] is None or (
            isinstance(metric["value"], (int, float))
            and not isinstance(metric["value"], bool)
            and math.isfinite(metric["value"])
        )

    chart = result["chart"]
    assert set(chart) == {"title", "unit", "a", "b", "points"}
    assert all(isinstance(chart[key], str) and chart[key] for key in ("title", "unit", "a", "b"))
    points = chart["points"]
    assert isinstance(points, list) and 12 <= len(points) <= 500
    for point in points:
        assert isinstance(point["x"], str)
        for key in ("a", "b"):
            value = point[key]
            assert value is None or (isinstance(value, (int, float)) and math.isfinite(value))
        for key in ("lo", "hi"):
            if key in point:
                assert point[key] is None or (
                    isinstance(point[key], (int, float)) and math.isfinite(point[key])
                )

    rows = result["rows"]
    assert isinstance(rows, list) and rows
    keys = set(rows[0])
    for row in rows:
        assert set(row) == keys
        for value in row.values():
            assert value is None or type(value) in (str, bool, float, int)
            if isinstance(value, float):
                assert math.isfinite(value)

    note = result["note"]
    assert isinstance(note, str) and note
    extra = result["extra"]
    assert isinstance(extra, dict)
    if expected_date is not None:
        assert extra["date"] == expected_date
    if expected_horizon is not None:
        assert extra["target_days"] == int(expected_horizon)

    density = extra["density_grid"]
    assert set(density) == {
        "strikes",
        "constrained_density",
        "lognormal_density",
        "unit",
        "strike_unit",
    }
    assert density["unit"] == "1/USD"
    assert density["strike_unit"] == "USD per share"
    n_density = len(density["strikes"])
    assert n_density == 79
    assert len(density["constrained_density"]) == n_density
    assert len(density["lognormal_density"]) == n_density
    assert np.all(np.diff(density["strikes"]) > 0)
    assert all(value >= 0.0 for value in density["constrained_density"])
    assert all(value >= 0.0 for value in density["lognormal_density"])

    cdf = extra["cdf_grid"]
    assert set(cdf) == {"strikes", "constrained_cdf", "lognormal_cdf"}
    n_cdf = len(cdf["strikes"])
    assert n_cdf == 81
    assert len(cdf["constrained_cdf"]) == n_cdf
    assert len(cdf["lognormal_cdf"]) == n_cdf
    assert np.all(np.diff(cdf["strikes"]) > 0)
    assert np.all(np.diff(cdf["constrained_cdf"]) >= -1e-9)
    assert np.all(np.diff(cdf["lognormal_cdf"]) >= -1e-9)
    assert cdf["constrained_cdf"][0] >= 0.0
    assert cdf["constrained_cdf"][-1] <= 1.0
    np.testing.assert_allclose(cdf["strikes"][1:-1], density["strikes"], atol=1e-9)

    support = extra["support"]
    assert support["grid_points"] == 81
    assert support["density_points"] == 79
    assert support["low"] == cdf["strikes"][0]
    assert support["high"] == cdf["strikes"][-1]

    intervals = extra["intervals"]
    assert intervals["model"] == extra["model"]
    assert intervals["level"] == extra["level"]
    assert intervals["low"] < intervals["high"]
    assert intervals["width"] == pytest.approx(intervals["high"] - intervals["low"], abs=2e-4)

    tail = extra["tail_mass"]
    total = (
        tail["constrained_left_pct"]
        + tail["constrained_right_pct"]
        + tail["constrained_interior_pct"]
    )
    assert total == pytest.approx(100.0, abs=1e-3)
    assert tail["constrained_total_pct"] == 100.0

    fit = extra["fit"]
    assert fit["n_quotes"] == len(rows)
    assert fit["n_calls"] + fit["n_put_parity"] == fit["n_quotes"]
    assert 0 < fit["holdout_n"] < fit["n_quotes"]
    assert fit["constrained_rmse"] >= 0.0
    assert fit["lognormal_rmse"] >= 0.0
    assert fit["holdout_rmse_constrained"] >= 0.0
    assert fit["holdout_rmse_lognormal"] >= 0.0

    forward = extra["forward_consistency"]
    assert forward["constrained_gap"] == pytest.approx(
        forward["constrained_implied"] - forward["parity_forward"], abs=2e-4
    )
    assert forward["lognormal_implied"] == forward["parity_forward"]

    assert 0.0 <= extra["probability_above_forward_pct"] <= 100.0
    assert extra["dte"] > 0
    assert extra["spot"] > 0.0
    assert extra["forward"] > 0.0
    assert 0.95 <= extra["discount_factor"] <= 1.0
    assert "Risk-neutral" in note
    assert "not real-world" in note
    assert "USD per share" in note


def test_catalog_contract():
    catalog = engine.catalog()
    _assert_json_safe(catalog)
    assert set(catalog) == {
        "title",
        "description",
        "source",
        "source_url",
        "snapshot",
        "methods",
        "controls",
    }
    for key in ("title", "description", "source", "source_url", "snapshot"):
        assert isinstance(catalog[key], str) and catalog[key]
    assert catalog["source_url"].startswith("https://www.kaggle.com/datasets/")
    assert "2020-01-31" in catalog["snapshot"]
    assert "2022-12-30" in catalog["snapshot"]
    assert "month-end" in catalog["snapshot"]
    assert isinstance(catalog["methods"], list) and catalog["methods"]
    assert all(isinstance(item, str) and item for item in catalog["methods"])
    assert any("Risk-neutral" in item or "risk-neutral" in item for item in catalog["methods"])

    controls = catalog["controls"]
    assert 3 <= len(controls) <= 6
    keys = [control["key"] for control in controls]
    assert len(keys) == len(set(keys))
    assert set(keys) == {"date", "horizon", "model", "view", "level"}
    for control in controls:
        assert isinstance(control["key"], str) and control["key"]
        assert isinstance(control["label"], str) and control["label"]
        assert control["type"] in {"select", "range", "date"}
        if control["type"] == "select":
            values = [option["value"] for option in control["options"]]
            assert values and all(isinstance(value, str) for value in values)
            assert len(values) == len(set(values))
            assert control["default"] in values
            assert all(isinstance(option["label"], str) for option in control["options"])
        elif control["type"] == "range":
            assert control["min"] <= control["default"] <= control["max"]
            assert control["step"] > 0
        else:
            assert control["min"] <= control["default"] <= control["max"]

    by_key = {control["key"]: control for control in controls}
    assert len(by_key["date"]["options"]) == 36
    assert by_key["date"]["default"] == "2022-06-30"
    assert [option["value"] for option in by_key["horizon"]["options"]] == [
        "7",
        "14",
        "30",
        "60",
        "90",
    ]
    assert by_key["horizon"]["default"] == "30"
    assert [option["value"] for option in by_key["model"]["options"]] == [
        "constrained",
        "lognormal",
    ]
    assert by_key["model"]["default"] == "constrained"
    assert [option["value"] for option in by_key["view"]["options"]] == [
        "density",
        "calls",
        "cdf",
    ]
    assert by_key["view"]["default"] == "density"
    assert by_key["level"]["min"] == 80
    assert by_key["level"]["max"] == 99
    assert by_key["level"]["step"] == 1
    assert by_key["level"]["default"] == 95
    assert catalog == engine.catalog()


def test_default_analysis_matches_catalog_defaults_and_is_deterministic():
    catalog = engine.catalog()
    defaults = {control["key"]: control["default"] for control in catalog["controls"]}
    first = engine.analyze({})
    explicit = engine.analyze(defaults)
    again = engine.analyze({})
    assert json.dumps(first, sort_keys=True, allow_nan=False) == json.dumps(
        explicit, sort_keys=True, allow_nan=False
    )
    assert json.dumps(first, sort_keys=True, allow_nan=False) == json.dumps(
        again, sort_keys=True, allow_nan=False
    )
    _validate_result(first, expected_date="2022-06-30", expected_horizon="30")

    extra = first["extra"]
    assert extra["model"] == "constrained"
    assert extra["view"] == "density"
    assert extra["level"] == 95.0
    assert extra["expiry"] == "2022-07-29"
    assert extra["dte"] == 29
    assert 45 <= extra["fit"]["n_quotes"] <= 500

    # Metrics mirror the structured extra payload.
    assert first["metrics"][0]["value"] == extra["forward"]
    assert first["metrics"][1]["value"] == pytest.approx(extra["fit"]["constrained_rmse"], abs=1e-4)
    assert first["metrics"][2]["value"] == pytest.approx(
        extra["forward_consistency"]["constrained_gap"], abs=2e-5
    )
    assert first["metrics"][3]["label"] == "95% probability interval width"
    assert first["metrics"][3]["value"] == round(extra["intervals"]["width"], 4)
    assert extra["forward_consistency"]["constrained_gap"] == pytest.approx(
        extra["forward_consistency"]["constrained_implied"]
        - extra["forward_consistency"]["parity_forward"],
        abs=1e-3,
    )

    # Density chart points are exactly the documented density grid.
    chart = first["chart"]
    assert chart["a"] == "Constrained"
    assert chart["b"] == "Lognormal"
    assert chart["points"] == [
        {
            "x": f"{strike:.2f}",
            "a": constrained,
            "b": lognormal,
        }
        for strike, constrained, lognormal in zip(
            extra["density_grid"]["strikes"],
            extra["density_grid"]["constrained_density"],
            extra["density_grid"]["lognormal_density"],
        )
    ]

    rows = first["rows"]
    expected_row_keys = {
        "Strike",
        "Quote",
        "Observed mid",
        "Bid",
        "Ask",
        "Constrained call",
        "Lognormal call",
        "Constrained error",
        "Lognormal error",
        "Constrained inside spread",
        "Lognormal inside spread",
    }
    assert set(rows[0]) == expected_row_keys
    assert [row["Strike"] for row in rows] == sorted(row["Strike"] for row in rows)
    assert {row["Quote"] for row in rows} == {"Call", "Put parity call"}
    for row in rows:
        assert row["Bid"] <= row["Observed mid"] <= row["Ask"]
        assert row["Bid"] > 0.0
        assert row["Constrained error"] == pytest.approx(
            row["Constrained call"] - row["Observed mid"], abs=2e-4
        )
        assert row["Lognormal error"] == pytest.approx(
            row["Lognormal call"] - row["Observed mid"], abs=2e-4
        )
        assert isinstance(row["Constrained inside spread"], bool)
        assert isinstance(row["Lognormal inside spread"], bool)


def test_every_select_option_and_range_bound_is_valid():
    catalog = engine.catalog()
    controls = catalog["controls"]
    defaults = {control["key"]: control["default"] for control in controls}
    baseline = engine.analyze({})
    changed = set()

    for control in controls:
        key = control["key"]
        if control["type"] == "select":
            candidates = [option["value"] for option in control["options"]]
        else:
            candidates = [control["min"], control["max"], control["default"]]
        for value in candidates:
            result = engine.analyze({**defaults, key: value})
            _validate_result(result)
            if result != baseline:
                changed.add(key)
            if control["type"] == "range":
                assert result["extra"]["level"] == float(value)
                assert result["metrics"][3]["label"] == f"{int(value)}% probability interval width"

    assert changed == {"date", "horizon", "model", "view", "level"}


def test_all_180_surfaces_serve_valid_results():
    catalog = engine.catalog()
    by_key = {control["key"]: control for control in catalog["controls"]}
    dates = [option["value"] for option in by_key["date"]["options"]]
    horizons = [option["value"] for option in by_key["horizon"]["options"]]
    seen = set()
    for date in dates:
        for horizon in horizons:
            result = engine.analyze({"date": date, "horizon": horizon})
            extra = result["extra"]
            assert extra["date"] == date
            assert extra["target_days"] == int(horizon)
            seen.add((date, int(horizon)))
            # Lightweight contract checks keep the full coverage loop fast.
            assert len(result["metrics"]) == 4
            assert 12 <= len(result["chart"]["points"]) <= 500
            assert result["rows"]
            assert len(extra["density_grid"]["strikes"]) == 79
            assert len(extra["cdf_grid"]["strikes"]) == 81
            assert extra["fit"]["n_quotes"] == len(result["rows"])
            assert extra["forward"] > 0.0
            _assert_json_safe(result)
    assert len(seen) == 180


def test_interval_width_grows_with_level_and_flags_support_limits():
    widths = []
    for level in (80, 90, 95, 99):
        result = engine.analyze({"level": level})
        intervals = result["extra"]["intervals"]
        widths.append(intervals["width"])
        assert result["extra"]["level"] == float(level)
        assert intervals["level"] == float(level)
        assert intervals["constrained"]["low"] <= intervals["constrained"]["high"]
        assert intervals["lognormal"]["low"] < intervals["lognormal"]["high"]
        assert intervals["low"] == intervals["constrained"]["low"]
        assert intervals["high"] == intervals["constrained"]["high"]
        assert intervals["low_support_limited"] == intervals["constrained"]["low_support_limited"]
        assert intervals["high_support_limited"] == intervals["constrained"]["high_support_limited"]
        if intervals["low_support_limited"]:
            assert intervals["low"] == result["extra"]["support"]["low"]
        if intervals["high_support_limited"]:
            assert intervals["high"] == result["extra"]["support"]["high"]
    assert widths == sorted(widths)
    assert widths[-1] > widths[0]

    # The lognormal baseline has unbounded support, so its quantiles widen strictly.
    lognormal_bounds = []
    for level in (80, 95, 99):
        intervals = engine.analyze({"model": "lognormal", "level": level})["extra"]["intervals"]
        assert intervals["low_support_limited"] is False
        assert intervals["high_support_limited"] is False
        assert intervals["low"] == intervals["lognormal"]["low"]
        assert intervals["high"] == intervals["lognormal"]["high"]
        lognormal_bounds.append((intervals["low"], intervals["high"]))
    assert lognormal_bounds[0][0] > lognormal_bounds[1][0] > lognormal_bounds[2][0]
    assert lognormal_bounds[0][1] < lognormal_bounds[1][1] < lognormal_bounds[2][1]


def test_model_and_view_controls_change_the_reported_evidence():
    constrained = engine.analyze({})
    lognormal = engine.analyze({"model": "lognormal"})
    _validate_result(lognormal)

    c_extra = constrained["extra"]
    l_extra = lognormal["extra"]
    assert l_extra["model"] == "lognormal"
    # Structured diagnostics keep the constrained comparison while metrics/intervals switch.
    assert l_extra["tail_mass"] == c_extra["tail_mass"]
    assert l_extra["forward_consistency"] == c_extra["forward_consistency"]
    assert l_extra["intervals"]["low"] == l_extra["intervals"]["lognormal"]["low"]
    assert l_extra["intervals"]["high"] == l_extra["intervals"]["lognormal"]["high"]
    assert lognormal["metrics"][1]["value"] == pytest.approx(
        l_extra["fit"]["lognormal_rmse"], abs=1e-4
    )
    assert lognormal["metrics"][1]["value"] != constrained["metrics"][1]["value"]
    assert lognormal["metrics"][2]["value"] == 0.0
    assert lognormal["metrics"][3]["value"] != constrained["metrics"][3]["value"]
    # The density and CDF grids compare both models regardless of the selected curve.
    assert l_extra["density_grid"] == c_extra["density_grid"]
    assert l_extra["cdf_grid"] == c_extra["cdf_grid"]

    cdf = engine.analyze({"view": "cdf"})
    _validate_result(cdf)
    cdf_chart = cdf["chart"]
    assert cdf_chart["a"] == "Constrained CDF"
    assert cdf_chart["b"] == "Lognormal CDF"
    assert len(cdf_chart["points"]) == 81
    assert cdf_chart["points"][0]["a"] == pytest.approx(
        c_extra["tail_mass"]["constrained_left_pct"] / 100.0, abs=2e-6
    )
    assert cdf_chart["points"][-1]["a"] == pytest.approx(
        1.0 - c_extra["tail_mass"]["constrained_right_pct"] / 100.0, abs=2e-6
    )
    assert cdf_chart["points"][-1]["b"] == c_extra["cdf_grid"]["lognormal_cdf"][-1]
    assert 0.99 < cdf_chart["points"][-1]["b"] < 1.0
    assert cdf["extra"]["view"] == "cdf"

    calls_c = engine.analyze({"view": "calls"})
    _validate_result(calls_c)
    chart_c = calls_c["chart"]
    assert chart_c["a"] == "Constrained call"
    assert chart_c["b"] == "Observed mid"
    assert len(chart_c["points"]) == len(calls_c["rows"])
    for point, row in zip(chart_c["points"], calls_c["rows"]):
        assert point["x"] == f"{row['Strike']:.2f}"
        assert point["a"] == row["Constrained call"]
        assert point["b"] == row["Observed mid"]
        assert point["lo"] == row["Bid"]
        assert point["hi"] == row["Ask"]
    assert calls_c["extra"]["view"] == "calls"

    calls_l = engine.analyze({"view": "calls", "model": "lognormal"})
    _validate_result(calls_l)
    chart_l = calls_l["chart"]
    assert chart_l["a"] == "Lognormal call"
    assert chart_l["b"] == "Observed mid"
    for point, row in zip(chart_l["points"], calls_l["rows"]):
        assert point["a"] == row["Lognormal call"]
        assert point["b"] == row["Observed mid"]
    assert calls_l["chart"]["points"] != calls_c["chart"]["points"]


def test_float_and_int_levels_are_equivalent():
    integer = engine.analyze({"level": 95})
    floating = engine.analyze({"level": 95.0})
    assert json.dumps(integer, sort_keys=True, allow_nan=False) == json.dumps(
        floating, sort_keys=True, allow_nan=False
    )


@pytest.mark.parametrize(
    "params",
    [
        None,
        [],
        "default",
        {"unknown": 1},
        {"date": "2020-01-01"},
        {"date": "2022-06-30 "},
        {"date": 20220630},
        {"date": None},
        {"horizon": "45"},
        {"horizon": 30},
        {"horizon": None},
        {"model": "spline"},
        {"model": 1},
        {"view": "pdf"},
        {"view": None},
        {"level": 79},
        {"level": 100},
        {"level": -1},
        {"level": "95"},
        {"level": True},
        {"level": float("nan")},
        {"level": float("inf")},
        {"date": "2022-06-30", "horizon": "45"},
        {"date": "2022-06-30", "horizon": "30", "extra_key": "x"},
    ],
)
def test_invalid_parameters_raise_value_error(params):
    with pytest.raises(ValueError) as error:
        engine.analyze(params)
    assert str(error.value)
    # Failed validation never corrupts subsequent valid requests.
    assert len(engine.analyze({})["metrics"]) == 4
