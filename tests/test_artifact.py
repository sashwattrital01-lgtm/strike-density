"""Integrity, provenance and reproducibility checks on committed artifacts."""

from __future__ import annotations

import json
import math
import statistics
from datetime import date
from pathlib import Path

import numpy as np
import pytest

import engine
from engine import build, core, source

DATA = Path(engine.__file__).resolve().parents[1] / "data"


def _stats(values):
    vals = [float(value) for value in values]
    return {
        "count": len(vals),
        "median": round(statistics.median(vals), 6),
        "mean": round(statistics.mean(vals), 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
    }


def _load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def test_committed_artifacts_are_compact_and_clean():
    files = sorted(path.name for path in DATA.iterdir() if path.is_file())
    assert files == ["eda.json", "evaluation.json", "metadata.json", "surfaces.npz"]
    assert not list(DATA.rglob("*.tmp"))
    assert not list(DATA.rglob("*.part"))
    assert not list(DATA.glob("*.csv"))
    assert not list(DATA.glob("*.zip"))

    sizes = {name: (DATA / name).stat().st_size for name in files}
    assert sizes["surfaces.npz"] < 3_000_000
    assert sizes["metadata.json"] < 500_000
    assert sizes["evaluation.json"] < 50_000
    assert sizes["eda.json"] < 50_000
    assert sum(sizes.values()) < 5_000_000


def test_verify_artifacts_reports_expected_summary():
    summary = build.verify_artifacts(DATA)
    assert summary == {
        "surfaces": 180,
        "dates": 36,
        "targets": [7, 14, 30, 60, 90],
        "quotes": 25110,
        "full_median_rmse_constrained": 0.016146,
        "full_median_rmse_lognormal": 0.884951,
        "holdout_median_rmse_constrained": 0.018685,
        "holdout_median_rmse_lognormal": 0.892117,
    }


def test_metadata_provenance_and_surface_coverage():
    metadata = _load_json("metadata.json")
    evaluation = _load_json("evaluation.json")
    eda = _load_json("eda.json")

    assert metadata["schema_version"] == 1
    assert evaluation["schema_version"] == 1
    assert eda["schema_version"] == 1

    provenance = metadata["provenance"]
    assert provenance["title"] == "Strike Density"
    assert provenance["source_url"] == source.SOURCE_URL
    assert provenance["source_url"].startswith("https://www.kaggle.com/datasets/")
    assert "CC0" in provenance["source"]
    assert provenance["dataset_slug"] == source.SLUG
    assert provenance["archive_member"] == source.MEMBER == "spy_2020_2022.csv"
    assert provenance["archive_sha256"] == source.DIGEST
    assert provenance["raw_rows"] == source.ROW_COUNT == 3_589_079
    assert provenance["distinct_dates"] == source.DATE_COUNT == 758
    assert provenance["target_horizons"] == [7, 14, 30, 60, 90]
    assert provenance["grid_points"] == core.GRID_POINTS == 81
    assert provenance["smoothing_lambda"] == core.SMOOTHING_LAMBDA == 1.0
    assert provenance["forward_weight"] == core.FORWARD_WEIGHT == 1.0
    assert provenance["default_date"] == core.DEFAULT_DATE == "2022-06-30"
    assert provenance["default_horizon"] == core.DEFAULT_HORIZON == "30"
    assert provenance["build_command"] == "python -m engine.build"

    surfaces = metadata["surfaces"]
    assert len(surfaces) == 180
    keys = [item["key"] for item in surfaces]
    assert len(set(keys)) == 180
    assert keys == [
        item["key"] for item in sorted(surfaces, key=lambda s: (s["date"], s["target"]))
    ]

    dates = sorted({item["date"] for item in surfaces})
    assert len(dates) == 36
    assert dates[0] == "2020-01-31"
    assert dates[-1] == "2022-12-30"
    assert eda["dates"] == dates
    assert eda["targets"] == [7, 14, 30, 60, 90]
    assert len(eda["dates"]) == 36
    for item in dates:
        date.fromisoformat(item)
        assert [surface["target"] for surface in surfaces if surface["date"] == item] == [
            7,
            14,
            30,
            60,
            90,
        ]

    for item in surfaces:
        assert item["key"] == f"{item['date']}|{item['target']}"
        assert item["expiry"] > item["date"]
        dte = (date.fromisoformat(item["expiry"]) - date.fromisoformat(item["date"])).days
        assert item["dte"] == dte > 0
        assert item["spot"] > 0.0
        assert item["forward"] > 0.0
        assert 0.95 <= item["discount_factor"] <= 1.0
        assert item["raw_parity_df"] > 0.0
        assert item["parity_pairs"] >= 3
        assert 0.01 <= item["sigma_lognormal"] <= 3.0
        assert item["rmse_constrained"] >= 0.0
        assert item["rmse_lognormal"] >= 0.0
        assert item["holdout_rmse_constrained"] >= 0.0
        assert item["holdout_rmse_lognormal"] >= 0.0
        assert item["calibration_rmse_constrained"] >= 0.0
        assert item["calibration_rmse_lognormal"] >= 0.0
        assert item["n_quotes"] >= 8
        assert item["n_calls"] + item["n_put_parity"] == item["n_quotes"]
        assert item["holdout_n"] >= 3
        assert item["holdout_n"] + item["calibration_n"] == item["n_quotes"]
        assert 0.0 <= item["left_tail"] <= 1.0
        assert 0.0 <= item["right_tail"] <= 1.0
        assert item["left_tail"] + item["interior_mass"] + item["right_tail"] == pytest.approx(1.0)
        assert item["total_mass"] == pytest.approx(1.0)
        assert item["forward_gap_constrained"] == pytest.approx(
            item["forward_implied_constrained"] - item["forward"], abs=1e-12
        )
        assert item["implied_rate"] == pytest.approx(
            -math.log(item["discount_factor"]) / (item["dte"] / 365.0)
        )
        for value in item.values():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                assert math.isfinite(float(value))

    # Evaluation aggregates must be reproducible from the surface metadata.
    full_c = [item["rmse_constrained"] for item in surfaces]
    full_l = [item["rmse_lognormal"] for item in surfaces]
    held_c = [item["holdout_rmse_constrained"] for item in surfaces]
    held_l = [item["holdout_rmse_lognormal"] for item in surfaces]
    assert evaluation["full_sample"]["surfaces"] == 180
    assert evaluation["full_sample"]["constrained_rmse"] == _stats(full_c)
    assert evaluation["full_sample"]["lognormal_rmse"] == _stats(full_l)
    assert evaluation["full_sample"]["constrained_better_fraction"] == 1.0
    assert evaluation["full_sample"]["median_rmse_improvement_pct"] == 97.78
    assert evaluation["holdout"]["surfaces"] == 180
    assert evaluation["holdout"]["constrained_rmse"] == _stats(held_c)
    assert evaluation["holdout"]["lognormal_rmse"] == _stats(held_l)
    assert evaluation["holdout"]["constrained_better_fraction"] == 1.0
    assert evaluation["holdout"]["median_rmse_improvement_pct"] == 97.075
    assert "index % 4 == 2" in evaluation["holdout"]["split"]

    by_horizon = evaluation["holdout"]["by_horizon"]
    assert [row["horizon"] for row in by_horizon] == [7, 14, 30, 60, 90]
    for row in by_horizon:
        rows = [item for item in surfaces if item["target"] == row["horizon"]]
        assert row["surfaces"] == len(rows) == 36
        assert row["full_constrained_median_rmse"] == round(
            statistics.median(item["rmse_constrained"] for item in rows), 6
        )
        assert row["full_lognormal_median_rmse"] == round(
            statistics.median(item["rmse_lognormal"] for item in rows), 6
        )
        assert row["holdout_constrained_median_rmse"] == round(
            statistics.median(item["holdout_rmse_constrained"] for item in rows), 6
        )
        assert row["holdout_lognormal_median_rmse"] == round(
            statistics.median(item["holdout_rmse_lognormal"] for item in rows), 6
        )
        assert row["holdout_constrained_better_fraction"] == 1.0

    gaps = [abs(item["forward_gap_constrained"]) for item in surfaces]
    assert evaluation["forward_consistency"] == {
        "max_abs_forward_gap": round(max(gaps), 6),
        "median_abs_forward_gap": round(statistics.median(gaps), 6),
    }
    assert evaluation["mass"] == {
        "min_total_mass": round(min(item["total_mass"] for item in surfaces), 8),
        "max_total_mass": round(max(item["total_mass"] for item in surfaces), 8),
        "max_left_tail": round(max(item["left_tail"] for item in surfaces), 6),
        "max_right_tail": round(max(item["right_tail"] for item in surfaces), 6),
    }

    # EDA counts and diagnostics must line up with metadata and the raw scan.
    scan = eda["scan"]
    assert scan["rows_scanned"] == 3_589_079
    assert scan["distinct_dates"] == 758
    assert scan["month_end_dates"] == dates
    assert scan["matched_rows"] == 170_858
    assert scan["surfaces_extracted"] == 180
    quotes = eda["quote_counts"]
    assert quotes["valid_otm_quotes"] == sum(item["n_quotes"] for item in surfaces) == 25_110
    assert quotes["calls"] == sum(item["n_calls"] for item in surfaces) == 9_728
    assert quotes["put_parity_calls"] == sum(item["n_put_parity"] for item in surfaces) == 15_382
    assert quotes["rows_not_used"] == quotes["raw_rows_in_selected_expiries"] - 25_110 == 3_570
    assert quotes["quotes_per_surface"] == _stats(item["n_quotes"] for item in surfaces)
    assert eda["dte"]["min"] == min(item["dte"] for item in surfaces) == 6
    assert eda["dte"]["max"] == max(item["dte"] for item in surfaces) == 92
    assert eda["parity"]["pairs_per_surface"] == _stats(item["parity_pairs"] for item in surfaces)
    assert eda["parity"]["raw_df"] == _stats(item["raw_parity_df"] for item in surfaces)
    assert eda["parity"]["capped_df_fraction"] == 0.7667
    assert eda["parity"]["implied_rate_pct"] == _stats(
        item["implied_rate"] * 100.0 for item in surfaces
    )
    assert eda["sigma_lognormal"] == _stats(item["sigma_lognormal"] for item in surfaces)
    assert eda["tail_mass"]["left_tail"] == _stats(item["left_tail"] for item in surfaces)
    assert eda["tail_mass"]["right_tail"] == _stats(item["right_tail"] for item in surfaces)
    assert eda["surfaces"] == 180
    for horizon_row in eda["dte"]["by_target"]:
        rows = [item for item in surfaces if item["target"] == horizon_row["target"]]
        assert horizon_row["min_dte"] == min(item["dte"] for item in rows)
        assert horizon_row["max_dte"] == max(item["dte"] for item in rows)


def test_npz_arrays_match_metadata_and_model_math():
    metadata = _load_json("metadata.json")
    surfaces = metadata["surfaces"]
    with np.load(DATA / "surfaces.npz", allow_pickle=False) as data:
        arrays = {name: data[name].copy() for name in data.files}

    assert arrays["keys"].tolist() == [item["key"] for item in surfaces]
    assert arrays["grid"].shape == (180, 81)
    assert arrays["density_strikes"].shape == (180, 79)
    assert arrays["density_c"].shape == (180, 79)
    assert arrays["density_l"].shape == (180, 79)
    assert arrays["cdf_c"].shape == (180, 81)
    assert arrays["cdf_l"].shape == (180, 81)
    assert arrays["calls_c"].shape == (180, 81)
    assert arrays["calls_l"].shape == (180, 81)
    for name in (
        "grid",
        "density_strikes",
        "density_c",
        "density_l",
        "cdf_c",
        "cdf_l",
        "calls_c",
        "calls_l",
        "obs_k",
        "obs_mid",
        "obs_lo",
        "obs_hi",
        "obs_kind",
        "obs_call_c",
        "obs_call_l",
    ):
        assert np.isfinite(arrays[name]).all(), name

    offsets = arrays["obs_offsets"]
    assert offsets.shape == (181,)
    assert offsets[0] == 0
    assert np.all(np.diff(offsets) > 0)
    assert offsets[-1] == len(arrays["obs_k"]) == 25_110

    assert np.all(np.diff(arrays["grid"], axis=1) > 0)
    np.testing.assert_allclose(arrays["density_strikes"], arrays["grid"][:, 1:-1])
    assert np.all(arrays["density_c"] >= 0.0)
    assert np.all(arrays["density_l"] > 0.0)
    assert np.all(np.diff(arrays["cdf_c"], axis=1) >= -1e-12)
    assert np.all(np.diff(arrays["cdf_l"], axis=1) >= -1e-12)
    assert np.all(arrays["cdf_c"] >= 0.0)
    assert np.all(arrays["cdf_c"] <= 1.0)
    assert np.all(arrays["cdf_l"] >= 0.0)
    assert np.all(arrays["cdf_l"] <= 1.0)
    assert np.all(np.diff(arrays["calls_c"], axis=1) <= 1e-9)
    assert np.all(np.diff(arrays["calls_c"], n=2, axis=1) >= -1e-9)
    assert np.all(np.diff(arrays["calls_l"], axis=1) < 0.0)
    assert np.all(np.diff(arrays["calls_l"], n=2, axis=1) >= -1e-12)
    assert np.all(arrays["calls_c"] >= -1e-12)
    assert np.all(arrays["calls_l"] >= 0.0)

    for index, item in enumerate(surfaces):
        grid = arrays["grid"][index]
        start, stop = int(offsets[index]), int(offsets[index + 1])
        assert stop - start == item["n_quotes"]
        obs_k = arrays["obs_k"][start:stop]
        obs_mid = arrays["obs_mid"][start:stop]
        obs_lo = arrays["obs_lo"][start:stop]
        obs_hi = arrays["obs_hi"][start:stop]
        obs_kind = arrays["obs_kind"][start:stop]
        assert np.all(np.diff(obs_k) > 0)
        assert grid[0] == obs_k[0]
        assert grid[-1] == obs_k[-1]
        assert np.all(obs_lo > 0.0)
        assert np.all(obs_hi > obs_lo)
        np.testing.assert_allclose(obs_mid, (obs_lo + obs_hi) / 2.0, atol=1e-12)
        assert set(np.unique(obs_kind)).issubset({0.0, 1.0})
        assert np.all(obs_k[obs_kind == 0.0] >= item["forward"])
        assert np.all(obs_k[obs_kind == 1.0] < item["forward"])
        assert int(np.sum(obs_kind == 0.0)) == item["n_calls"]
        assert int(np.sum(obs_kind == 1.0)) == item["n_put_parity"]
        np.testing.assert_allclose(
            arrays["obs_call_c"][start:stop],
            np.interp(obs_k, grid, arrays["calls_c"][index]),
        )
        years = item["dte"] / 365.0
        np.testing.assert_allclose(
            arrays["obs_call_l"][start:stop],
            core.black76_call(
                item["forward"],
                obs_k,
                years,
                item["discount_factor"],
                item["sigma_lognormal"],
            ),
            atol=1e-10,
        )
        np.testing.assert_allclose(
            arrays["calls_l"][index],
            core.black76_call(
                item["forward"],
                grid,
                years,
                item["discount_factor"],
                item["sigma_lognormal"],
            ),
            atol=1e-10,
        )
        np.testing.assert_allclose(
            arrays["density_l"][index],
            core.lognormal_pdf(
                item["forward"],
                arrays["density_strikes"][index],
                years,
                item["sigma_lognormal"],
            ),
            atol=1e-10,
        )
        np.testing.assert_allclose(
            arrays["cdf_l"][index],
            core.lognormal_cdf(item["forward"], grid, years, item["sigma_lognormal"]),
            atol=1e-10,
        )
        assert arrays["cdf_c"][index, 0] == pytest.approx(item["left_tail"], abs=1e-12)
        assert arrays["cdf_c"][index, -1] == pytest.approx(1.0 - item["right_tail"], abs=1e-12)
        step = float(grid[1] - grid[0])
        integrated = float(
            arrays["density_c"][index].sum() * step + item["left_tail"] + item["right_tail"]
        )
        assert integrated == pytest.approx(1.0, abs=1e-6)


def test_default_analysis_matches_committed_arrays():
    metadata = _load_json("metadata.json")
    surfaces = {item["key"]: (index, item) for index, item in enumerate(metadata["surfaces"])}
    index, meta = surfaces["2022-06-30|30"]
    with np.load(DATA / "surfaces.npz", allow_pickle=False) as data:
        grid = data["grid"][index]
        density_strikes = data["density_strikes"][index]
        density_c = data["density_c"][index]
        density_l = data["density_l"][index]
        cdf_c = data["cdf_c"][index]
        cdf_l = data["cdf_l"][index]
        offsets = data["obs_offsets"]
        start, stop = int(offsets[index]), int(offsets[index + 1])
        obs_k = data["obs_k"][start:stop]
        obs_mid = data["obs_mid"][start:stop]
        obs_lo = data["obs_lo"][start:stop]
        obs_hi = data["obs_hi"][start:stop]
        obs_call_c = data["obs_call_c"][start:stop]
        obs_call_l = data["obs_call_l"][start:stop]

    result = engine.analyze({})
    extra = result["extra"]
    assert extra["date"] == meta["date"] == "2022-06-30"
    assert extra["target_days"] == meta["target"] == 30
    assert extra["expiry"] == meta["expiry"]
    assert extra["dte"] == meta["dte"]
    assert extra["spot"] == round(meta["spot"], 4)
    assert extra["forward"] == round(meta["forward"], 4)
    assert extra["discount_factor"] == round(meta["discount_factor"], 6)
    assert extra["raw_parity_df"] == round(meta["raw_parity_df"], 6)
    assert extra["implied_rate_pct"] == round(meta["implied_rate"] * 100.0, 4)
    assert extra["sigma_lognormal"] == round(meta["sigma_lognormal"], 6)

    density = extra["density_grid"]
    assert density["strikes"] == [round(float(v), 4) for v in density_strikes]
    assert density["constrained_density"] == [round(float(v), 8) for v in density_c]
    assert density["lognormal_density"] == [round(float(v), 8) for v in density_l]
    cdf = extra["cdf_grid"]
    assert cdf["strikes"] == [round(float(v), 4) for v in grid]
    assert cdf["constrained_cdf"] == [round(float(v), 6) for v in cdf_c]
    assert cdf["lognormal_cdf"] == [round(float(v), 6) for v in cdf_l]
    assert extra["support"] == {
        "low": round(float(grid[0]), 4),
        "high": round(float(grid[-1]), 4),
        "grid_points": 81,
        "density_points": 79,
    }

    alpha = 0.025
    lo_c = float(np.interp(alpha, cdf_c, grid))
    hi_c = float(np.interp(1.0 - alpha, cdf_c, grid))
    lo_l = core.lognormal_quantile(
        meta["forward"], meta["dte"] / 365.0, meta["sigma_lognormal"], alpha
    )
    hi_l = core.lognormal_quantile(
        meta["forward"], meta["dte"] / 365.0, meta["sigma_lognormal"], 1.0 - alpha
    )
    intervals = extra["intervals"]
    assert intervals["level"] == 95.0
    assert intervals["model"] == "constrained"
    assert intervals["low"] == round(lo_c, 4)
    assert intervals["high"] == round(hi_c, 4)
    assert intervals["width"] == round(hi_c - lo_c, 4)
    assert intervals["constrained"] == {
        "low": round(lo_c, 4),
        "high": round(hi_c, 4),
        "low_support_limited": False,
        "high_support_limited": False,
    }
    assert intervals["lognormal"] == {"low": round(lo_l, 4), "high": round(hi_l, 4)}

    tail = extra["tail_mass"]
    assert tail == {
        "constrained_left_pct": round(meta["left_tail"] * 100.0, 4),
        "constrained_right_pct": round(meta["right_tail"] * 100.0, 4),
        "constrained_interior_pct": round(meta["interior_mass"] * 100.0, 4),
        "constrained_total_pct": 100.0,
    }
    fit = extra["fit"]
    assert fit == {
        "n_quotes": meta["n_quotes"],
        "n_calls": meta["n_calls"],
        "n_put_parity": meta["n_put_parity"],
        "constrained_rmse": round(meta["rmse_constrained"], 6),
        "lognormal_rmse": round(meta["rmse_lognormal"], 6),
        "holdout_n": meta["holdout_n"],
        "holdout_rmse_constrained": round(meta["holdout_rmse_constrained"], 6),
        "holdout_rmse_lognormal": round(meta["holdout_rmse_lognormal"], 6),
    }
    assert extra["forward_consistency"] == {
        "parity_forward": round(meta["forward"], 4),
        "constrained_implied": round(meta["forward_implied_constrained"], 4),
        "constrained_gap": round(meta["forward_gap_constrained"], 6),
        "lognormal_implied": round(meta["forward"], 4),
    }
    cdf_at_forward = float(np.interp(meta["forward"], grid, cdf_c))
    assert extra["probability_above_forward_pct"] == round((1.0 - cdf_at_forward) * 100.0, 4)

    rows = result["rows"]
    assert [row["Strike"] for row in rows] == [round(float(v), 2) for v in obs_k]
    assert [row["Observed mid"] for row in rows] == [round(float(v), 4) for v in obs_mid]
    assert [row["Bid"] for row in rows] == [round(float(v), 4) for v in obs_lo]
    assert [row["Ask"] for row in rows] == [round(float(v), 4) for v in obs_hi]
    assert [row["Constrained call"] for row in rows] == [round(float(v), 4) for v in obs_call_c]
    assert [row["Lognormal call"] for row in rows] == [round(float(v), 4) for v in obs_call_l]


def test_analysis_for_non_default_surfaces_matches_metadata():
    metadata = _load_json("metadata.json")
    surfaces = {item["key"]: item for item in metadata["surfaces"]}
    for key in ("2020-03-31|90", "2021-06-30|7", "2022-12-30|60"):
        date_part, horizon_part = key.split("|")
        result = engine.analyze({"date": date_part, "horizon": horizon_part})
        extra = result["extra"]
        meta = surfaces[key]
        assert extra["date"] == date_part
        assert extra["target_days"] == int(horizon_part)
        assert extra["expiry"] == meta["expiry"]
        assert extra["dte"] == meta["dte"]
        assert extra["forward"] == round(meta["forward"], 4)
        assert extra["fit"]["constrained_rmse"] == round(meta["rmse_constrained"], 6)
        assert extra["fit"]["lognormal_rmse"] == round(meta["rmse_lognormal"], 6)
        assert extra["fit"]["holdout_rmse_constrained"] == round(
            meta["holdout_rmse_constrained"], 6
        )
        assert extra["tail_mass"]["constrained_left_pct"] == round(meta["left_tail"] * 100.0, 4)
        assert extra["tail_mass"]["constrained_right_pct"] == round(meta["right_tail"] * 100.0, 4)
        assert len(extra["density_grid"]["strikes"]) == 79
        assert len(extra["cdf_grid"]["strikes"]) == 81
        assert len(result["rows"]) == meta["n_quotes"]
        assert len(result["chart"]["points"]) == 79


def test_analysis_is_stable_across_repeated_calls_and_loads():
    first = engine.analyze({"date": "2021-03-31", "horizon": "14", "level": 90})
    second = engine.analyze({"date": "2021-03-31", "horizon": "14", "level": 90})
    assert json.dumps(first, sort_keys=True, allow_nan=False) == json.dumps(
        second, sort_keys=True, allow_nan=False
    )
    # Clearing the in-process artifact cache reproduces identical output.
    engine._load.cache_clear()
    third = engine.analyze({"date": "2021-03-31", "horizon": "14", "level": 90})
    assert json.dumps(first, sort_keys=True, allow_nan=False) == json.dumps(
        third, sort_keys=True, allow_nan=False
    )
