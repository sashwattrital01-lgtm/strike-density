"""Repeatable offline build for Strike Density.

Usage:
    python -m engine.build            # rebuild from verified archive, or verify artifacts offline
    python -m engine.build --verify   # validate committed compact artifacts only
    python -m engine.build --offline  # never download; use raw if present else verify artifacts
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

from . import core, source

DATA_DIR = source.DATA_DIR
ARTIFACTS = ("surfaces.npz", "metadata.json", "evaluation.json", "eda.json")
SCHEMA_VERSION = 1


def _atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def _atomic_write_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temp.replace(path)


def _stats(values):
    vals = [float(v) for v in values]
    if not vals:
        return {"count": 0, "median": None, "mean": None, "min": None, "max": None}
    return {
        "count": len(vals),
        "median": round(statistics.median(vals), 6),
        "mean": round(statistics.mean(vals), 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
    }


def _improvement_pct(constrained, lognormal):
    if constrained <= 0 or lognormal <= 0:
        return 0.0
    return (1.0 - constrained / lognormal) * 100.0


def _provenance():
    return {
        "title": "Strike Density",
        "source": "Kyle Graupe · SPY end-of-day option quotes 2020–2022 · Kaggle v1 (CC0)",
        "source_url": source.SOURCE_URL,
        "dataset_slug": source.SLUG,
        "archive_member": source.MEMBER,
        "archive_sha256": source.DIGEST,
        "raw_rows": source.ROW_COUNT,
        "distinct_dates": source.DATE_COUNT,
        "date_rule": "last trading session of each calendar month",
        "target_horizons": list(core.TARGET_HORIZONS),
        "expiry_rule": "nearest listed expiry to target DTE, distinct within a date",
        "grid_points": core.GRID_POINTS,
        "smoothing_lambda": core.SMOOTHING_LAMBDA,
        "forward_weight": core.FORWARD_WEIGHT,
        "default_date": core.DEFAULT_DATE,
        "default_horizon": core.DEFAULT_HORIZON,
        "build_command": "python -m engine.build",
    }


def build_all(raw_path, *, data_dir=DATA_DIR):
    """Scan raw archive, calibrate every surface, and write compact artifacts."""
    surfaces, scan_diag = source.scan_archive(raw_path, targets=core.TARGET_HORIZONS)
    if not surfaces:
        raise ValueError("No surfaces extracted from archive")
    results = []
    for item in surfaces:
        result = core.build_surface(
            item["date"],
            item["target"],
            item["expiry"],
            item["dte"],
            item["spot"],
            item["rows"],
        )
        result["raw_rows"] = int(len(item["rows"]))
        results.append(result)
    results.sort(key=lambda item: (item["meta"]["date"], item["meta"]["target"]))
    keys = [item["meta"]["key"] for item in results]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate surface key")
    meta_list = [item["meta"] for item in results]

    arrays = {
        "keys": np.asarray(keys, dtype=str),
        "grid": np.stack([item["arrays"]["grid"] for item in results]),
        "density_strikes": np.stack([item["arrays"]["density_strikes"] for item in results]),
        "density_c": np.stack([item["arrays"]["density_c"] for item in results]),
        "density_l": np.stack([item["arrays"]["density_l"] for item in results]),
        "cdf_c": np.stack([item["arrays"]["cdf_c"] for item in results]),
        "cdf_l": np.stack([item["arrays"]["cdf_l"] for item in results]),
        "calls_c": np.stack([item["arrays"]["calls_c"] for item in results]),
        "calls_l": np.stack([item["arrays"]["calls_l"] for item in results]),
    }
    obs_names = (
        "obs_k",
        "obs_mid",
        "obs_lo",
        "obs_hi",
        "obs_kind",
        "obs_call_c",
        "obs_call_l",
    )
    offsets = [0]
    for name in obs_names:
        chunks = [item["arrays"][name] for item in results]
        arrays[name] = np.concatenate(chunks)
        if name == "obs_k":
            offsets = [0]
            for chunk in chunks:
                offsets.append(offsets[-1] + len(chunk))
    arrays["obs_offsets"] = np.asarray(offsets, dtype=np.int64)

    provenance = _provenance()
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "provenance": provenance,
        "surfaces": meta_list,
    }

    full_c = [item["rmse_constrained"] for item in meta_list]
    full_l = [item["rmse_lognormal"] for item in meta_list]
    held_c = [item["holdout_rmse_constrained"] for item in meta_list]
    held_l = [item["holdout_rmse_lognormal"] for item in meta_list]
    by_horizon = []
    for target in core.TARGET_HORIZONS:
        rows = [item for item in meta_list if item["target"] == target]
        c_full = [item["rmse_constrained"] for item in rows]
        l_full = [item["rmse_lognormal"] for item in rows]
        c_hold = [item["holdout_rmse_constrained"] for item in rows]
        l_hold = [item["holdout_rmse_lognormal"] for item in rows]
        by_horizon.append(
            {
                "horizon": int(target),
                "surfaces": len(rows),
                "full_constrained_median_rmse": round(statistics.median(c_full), 6),
                "full_lognormal_median_rmse": round(statistics.median(l_full), 6),
                "holdout_constrained_median_rmse": round(statistics.median(c_hold), 6),
                "holdout_lognormal_median_rmse": round(statistics.median(l_hold), 6),
                "holdout_constrained_better_fraction": round(
                    sum(1 for c, ln in zip(c_hold, l_hold) if c < ln) / len(rows), 4
                ),
            }
        )
    evaluation = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "source_url": provenance["source_url"],
            "archive_sha256": provenance["archive_sha256"],
            "date_rule": provenance["date_rule"],
            "expiry_rule": provenance["expiry_rule"],
            "grid_points": provenance["grid_points"],
            "smoothing_lambda": provenance["smoothing_lambda"],
            "forward_weight": provenance["forward_weight"],
        },
        "full_sample": {
            "surfaces": len(meta_list),
            "constrained_rmse": _stats(full_c),
            "lognormal_rmse": _stats(full_l),
            "constrained_better_fraction": round(
                sum(1 for c, ln in zip(full_c, full_l) if c < ln) / len(full_c), 4
            ),
            "median_rmse_improvement_pct": round(
                statistics.median(_improvement_pct(c, ln) for c, ln in zip(full_c, full_l)), 3
            ),
        },
        "holdout": {
            "split": (
                "deterministic interior split: sorted quote index % 4 == 2 held out; "
                "endpoints and remaining strikes are calibration only"
            ),
            "surfaces": len(meta_list),
            "constrained_rmse": _stats(held_c),
            "lognormal_rmse": _stats(held_l),
            "constrained_better_fraction": round(
                sum(1 for c, ln in zip(held_c, held_l) if c < ln) / len(held_c), 4
            ),
            "median_rmse_improvement_pct": round(
                statistics.median(_improvement_pct(c, ln) for c, ln in zip(held_c, held_l)), 3
            ),
            "by_horizon": by_horizon,
        },
        "forward_consistency": {
            "max_abs_forward_gap": round(
                max(abs(item["forward_gap_constrained"]) for item in meta_list), 6
            ),
            "median_abs_forward_gap": round(
                statistics.median(abs(item["forward_gap_constrained"]) for item in meta_list), 6
            ),
        },
        "mass": {
            "min_total_mass": round(min(item["total_mass"] for item in meta_list), 8),
            "max_total_mass": round(max(item["total_mass"] for item in meta_list), 8),
            "max_left_tail": round(max(item["left_tail"] for item in meta_list), 6),
            "max_right_tail": round(max(item["right_tail"] for item in meta_list), 6),
        },
    }

    eda = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "source_url": provenance["source_url"],
            "archive_sha256": provenance["archive_sha256"],
        },
        "scan": scan_diag,
        "surfaces": len(meta_list),
        "dates": sorted({item["date"] for item in meta_list}),
        "targets": list(core.TARGET_HORIZONS),
        "quote_counts": {
            "raw_rows_in_selected_expiries": int(sum(item["raw_rows"] for item in results)),
            "valid_otm_quotes": int(sum(item["n_quotes"] for item in meta_list)),
            "calls": int(sum(item["n_calls"] for item in meta_list)),
            "put_parity_calls": int(sum(item["n_put_parity"] for item in meta_list)),
            "rows_not_used": int(
                sum(item["raw_rows"] for item in results)
                - sum(item["n_quotes"] for item in meta_list)
            ),
            "quotes_per_surface": _stats(item["n_quotes"] for item in meta_list),
        },
        "dte": {
            "min": int(min(item["dte"] for item in meta_list)),
            "max": int(max(item["dte"] for item in meta_list)),
            "by_target": [
                {
                    "target": int(target),
                    "min_dte": int(
                        min(item["dte"] for item in meta_list if item["target"] == target)
                    ),
                    "max_dte": int(
                        max(item["dte"] for item in meta_list if item["target"] == target)
                    ),
                }
                for target in core.TARGET_HORIZONS
            ],
        },
        "parity": {
            "pairs_per_surface": _stats(item["parity_pairs"] for item in meta_list),
            "raw_df": _stats(item["raw_parity_df"] for item in meta_list),
            "capped_df_fraction": round(
                sum(1 for item in meta_list if item["raw_parity_df"] > 1.0) / len(meta_list), 4
            ),
            "implied_rate_pct": _stats(item["implied_rate"] * 100.0 for item in meta_list),
        },
        "sigma_lognormal": _stats(item["sigma_lognormal"] for item in meta_list),
        "tail_mass": {
            "left_tail": _stats(item["left_tail"] for item in meta_list),
            "right_tail": _stats(item["right_tail"] for item in meta_list),
        },
    }

    _atomic_write_npz(Path(data_dir) / "surfaces.npz", arrays)
    _atomic_write_json(Path(data_dir) / "metadata.json", metadata)
    _atomic_write_json(Path(data_dir) / "evaluation.json", evaluation)
    _atomic_write_json(Path(data_dir) / "eda.json", eda)
    return metadata, evaluation, eda


def artifacts_exist(data_dir=DATA_DIR):
    return all((Path(data_dir) / name).is_file() for name in ARTIFACTS)


def verify_artifacts(data_dir=DATA_DIR):
    """Validate committed compact artifacts without touching raw data."""
    data_dir = Path(data_dir)
    for name in ARTIFACTS:
        if not (data_dir / name).is_file():
            raise ValueError(f"Missing artifact {name}")
    metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    evaluation = json.loads((data_dir / "evaluation.json").read_text(encoding="utf-8"))
    eda = json.loads((data_dir / "eda.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unexpected metadata schema version")
    if metadata["provenance"]["archive_sha256"] != source.DIGEST:
        raise ValueError("Artifact provenance digest differs from pinned source digest")
    surfaces = metadata.get("surfaces", [])
    if len(surfaces) != 180:
        raise ValueError(f"Expected 180 surfaces, found {len(surfaces)}")
    dates = sorted({item["date"] for item in surfaces})
    targets = sorted({item["target"] for item in surfaces})
    if len(dates) != 36 or targets != list(core.TARGET_HORIZONS):
        raise ValueError("Unexpected date or horizon coverage")
    keys = [item["key"] for item in surfaces]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate surface keys in metadata")
    with np.load(data_dir / "surfaces.npz", allow_pickle=False) as data:
        stored_keys = [str(item) for item in data["keys"].tolist()]
        if stored_keys != keys:
            raise ValueError("NPZ keys do not match metadata order")
        offsets = data["obs_offsets"]
        if len(offsets) != len(surfaces) + 1 or offsets[0] != 0:
            raise ValueError("Invalid observation offsets")
        if int(offsets[-1]) != len(data["obs_k"]):
            raise ValueError("Observation offsets do not cover flattened quotes")
        for name in (
            "grid",
            "density_strikes",
            "density_c",
            "density_l",
            "cdf_c",
            "cdf_l",
            "calls_c",
            "calls_l",
        ):
            arr = data[name]
            if arr.shape[0] != len(surfaces) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid array {name}")
        for name in (
            "obs_k",
            "obs_mid",
            "obs_lo",
            "obs_hi",
            "obs_kind",
            "obs_call_c",
            "obs_call_l",
        ):
            arr = data[name]
            if not np.isfinite(arr).all():
                raise ValueError(f"Invalid flattened array {name}")
        for i, item in enumerate(surfaces):
            grid = data["grid"][i]
            if not np.all(np.diff(grid) > 0):
                raise ValueError(f"Non-increasing strike grid on {item['key']}")
            if not np.allclose(data["density_strikes"][i], grid[1:-1]):
                raise ValueError(f"Density grid mismatch on {item['key']}")
            density_c = data["density_c"][i]
            density_l = data["density_l"][i]
            if np.any(density_c < -1e-12) or np.any(density_l < -1e-12):
                raise ValueError(f"Negative density on {item['key']}")
            cdf_c = data["cdf_c"][i]
            cdf_l = data["cdf_l"][i]
            if np.any(np.diff(cdf_c) < -1e-9) or np.any(np.diff(cdf_l) < -1e-9):
                raise ValueError(f"Non-monotone CDF on {item['key']}")
            if cdf_c[0] < -1e-9 or cdf_c[-1] > 1.0 + 1e-9:
                raise ValueError(f"Constrained CDF out of bounds on {item['key']}")
            if abs(cdf_c[0] - item["left_tail"]) > 1e-5:
                raise ValueError(f"Left tail mismatch on {item['key']}")
            if abs(cdf_c[-1] - (1.0 - item["right_tail"])) > 1e-5:
                raise ValueError(f"Right tail mismatch on {item['key']}")
            if abs(item["total_mass"] - 1.0) > 1e-5:
                raise ValueError(f"Total mass not normalized on {item['key']}")
            h = float(grid[1] - grid[0])
            integrated = float(density_c.sum() * h + item["left_tail"] + item["right_tail"])
            if abs(integrated - 1.0) > 1e-4:
                raise ValueError(f"Density integral mismatch on {item['key']}: {integrated}")
            start, stop = int(offsets[i]), int(offsets[i + 1])
            if stop - start != item["n_quotes"]:
                raise ValueError(f"Quote count mismatch on {item['key']}")
            for name in ("rmse_constrained", "rmse_lognormal", "holdout_rmse_constrained"):
                value = item[name]
                if not math.isfinite(float(value)) or float(value) < 0:
                    raise ValueError(f"Invalid metric {name} on {item['key']}")
    if evaluation.get("full_sample", {}).get("surfaces") != len(surfaces):
        raise ValueError("Evaluation surface count mismatch")
    if evaluation.get("holdout", {}).get("surfaces") != len(surfaces):
        raise ValueError("Holdout surface count mismatch")
    if len(eda.get("dates", [])) != 36:
        raise ValueError("EDA date count mismatch")
    return {
        "surfaces": len(surfaces),
        "dates": len(dates),
        "targets": targets,
        "quotes": int(sum(item["n_quotes"] for item in surfaces)),
        "full_median_rmse_constrained": evaluation["full_sample"]["constrained_rmse"]["median"],
        "full_median_rmse_lognormal": evaluation["full_sample"]["lognormal_rmse"]["median"],
        "holdout_median_rmse_constrained": evaluation["holdout"]["constrained_rmse"]["median"],
        "holdout_median_rmse_lognormal": evaluation["holdout"]["lognormal_rmse"]["median"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build or verify Strike Density artifacts.")
    parser.add_argument("--raw", default=None, help="Path to the pinned Kaggle ZIP archive")
    parser.add_argument("--offline", action="store_true", help="Never download raw data")
    parser.add_argument("--verify", action="store_true", help="Verify committed artifacts only")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if raw data is unavailable instead of verifying existing artifacts",
    )
    args = parser.parse_args(argv)
    if args.verify:
        summary = verify_artifacts(DATA_DIR)
        print("Verified Strike Density artifacts:", json.dumps(summary, sort_keys=True))
        return 0
    try:
        raw = source.locate_raw(args.raw, offline=args.offline)
    except Exception as error:
        if args.raw or args.strict or not artifacts_exist(DATA_DIR):
            raise
        summary = verify_artifacts(DATA_DIR)
        print(f"Raw archive unavailable ({error}); verified committed artifacts.")
        print("Verified Strike Density artifacts:", json.dumps(summary, sort_keys=True))
        return 0
    metadata, evaluation, eda = build_all(raw)
    summary = verify_artifacts(DATA_DIR)
    print(
        "Built",
        len(metadata["surfaces"]),
        "surfaces from",
        raw,
        "quotes",
        sum(item["n_quotes"] for item in metadata["surfaces"]),
    )
    print(
        "Full median RMSE constrained/lognormal:",
        summary["full_median_rmse_constrained"],
        summary["full_median_rmse_lognormal"],
    )
    print(
        "Holdout median RMSE constrained/lognormal:",
        summary["holdout_median_rmse_constrained"],
        summary["holdout_median_rmse_lognormal"],
    )
    print("EDA surfaces:", eda["surfaces"], "quotes:", eda["quote_counts"]["valid_otm_quotes"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
